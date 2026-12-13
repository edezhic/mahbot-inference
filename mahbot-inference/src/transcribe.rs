// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The transcription plan: VAD mask, spans, pause-seeking cuts, and regions that tile the input exactly.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context as _, Result, bail};

use crate::ced::{Tag, Tagger};
use crate::graphs;
use crate::host;
use crate::lanes;
use crate::listen;
use crate::loader::{Pair, Role};
use crate::report;
use crate::tokenizer::Decoder;
use crate::vad;

pub const RATE: u32 = listen::SAMPLE_RATE;
pub const MIN_SPEECH_HOPS: usize = 25;
pub const MERGE_GAP_HOPS: usize = 50;
pub const HANGOVER_HOPS: usize = 25;
pub const FRAME_RUNGS: [usize; 6] = [128, 256, 384, 512, 640, 768];
pub const CUT_SECONDS: usize = 5;
pub const CUT_WINDOW_HOPS: usize = 32;
pub const PAUSE_REACH_HOPS: usize = 96;
pub const PAUSE_MIN_HOPS: usize = 13;
pub const PAUSE_LEVEL: f64 = 0.1;
pub const CUT_TWO_SIDED: bool = true;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub struct Cut {
    aim_seconds: usize,
    two_sided: bool,
    rule: Rule,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rule {
    Pause,
    Quietest,
}

impl Cut {
    pub const SHIPPED: Cut = Cut::at(CUT_SECONDS, CUT_TWO_SIDED);

    #[must_use]
    pub const fn at(aim_seconds: usize, two_sided: bool) -> Self {
        Cut::with(aim_seconds, two_sided, Rule::Pause)
    }

    #[must_use]
    pub const fn quietest_at(aim_seconds: usize, two_sided: bool) -> Self {
        Cut::with(aim_seconds, two_sided, Rule::Quietest)
    }

    const fn with(aim_seconds: usize, two_sided: bool, rule: Rule) -> Self {
        assert!(aim_seconds > 0, "a cut's aim is at least one second");
        Cut {
            aim_seconds,
            two_sided,
            rule,
        }
    }

    #[must_use]
    pub(crate) const fn aim_samples(self) -> usize {
        self.aim_seconds * RATE as usize
    }

    const fn reach_hops(self) -> usize {
        match self.rule {
            Rule::Pause => PAUSE_REACH_HOPS,
            Rule::Quietest => CUT_WINDOW_HOPS,
        }
    }

    #[must_use]
    pub(crate) const fn longest_piece_samples(self) -> usize {
        let longest = self.aim_samples() + 2 * CUT_WINDOW_HOPS * HOP_SAMPLES;
        let ladder = FRAME_RUNGS[FRAME_RUNGS.len() - 1] * crate::graphs::MEL_HOP;
        if longest < ladder { longest } else { ladder }
    }
}

const _: () = assert!(
    Cut::SHIPPED.aim_samples() / crate::graphs::MEL_HOP <= FRAME_RUNGS[FRAME_RUNGS.len() - 1]
);

const HOP_SAMPLES: usize = crate::vad::HOP_LENGTH;

const MASK_OVERLAP_SAMPLES: usize = RATE as usize;

const MASK_STACK_BYTES: usize = 128 * 1024;

const DETECTOR_GAIN: f32 = 3.0;

#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct Detector {
    pub threshold: f32,
    pub gain: f32,
}

impl Detector {
    pub const SHIPPED: Self = Self {
        threshold: vad::VAD_THRESHOLD,
        gain: DETECTOR_GAIN,
    };
}

#[doc(hidden)]
pub const RECOGNISER_GAIN: f32 = 3.0;

fn gain(samples: &[f32]) -> f32 {
    let peak = samples.iter().fold(0f32, |m, v| m.max(v.abs()));
    if peak > 0.0 { 1.0 / peak } else { 1.0 }
}

fn mask_of(audio: &[f32], detector: Detector) -> Vec<bool> {
    vad::speech_mask_at(
        audio,
        &mut earshot::Detector::default(),
        detector.gain,
        detector.threshold,
    )
}

fn scaled(samples: &mut [f32], by: f32) {
    samples.iter_mut().for_each(|value| *value *= by);
}

fn condition(audio: &mut Cow<'_, [f32]>) -> f32 {
    let by = gain(audio);
    if by != 1.0 {
        scaled(audio.to_mut(), by);
    }
    by
}

fn untouched_gain(samples: &[f32]) -> f32 {
    let peak = samples.iter().fold(0f32, |m, v| m.max(v.abs()));
    if peak > 1.0 { 1.0 / peak } else { 1.0 }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Span {
    start: usize,
    end: usize,
}

fn speech_spans(mask: &[bool], samples: usize) -> Vec<Span> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut hop = 0;
    while hop < mask.len() {
        if !mask[hop] {
            hop += 1;
            continue;
        }
        let start = hop;
        while hop < mask.len() && mask[hop] {
            hop += 1;
        }
        runs.push((start, hop));
    }
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
    for (start, end) in runs {
        if let Some(last) = merged.last_mut() {
            if start - last.1 < MERGE_GAP_HOPS {
                last.1 = end;
                continue;
            }
        }
        merged.push((start, end));
    }
    let kept: Vec<(usize, usize)> = merged
        .into_iter()
        .filter(|(start, end)| end - start >= MIN_SPEECH_HOPS)
        .collect();
    let mut spans = Vec::with_capacity(kept.len());
    for (i, &(start, end)) in kept.iter().enumerate() {
        let start = start * HOP_SAMPLES;
        if start >= samples {
            break;
        }
        let mut stop = end * HOP_SAMPLES + HANGOVER_HOPS * HOP_SAMPLES;
        if let Some(&(next, _)) = kept.get(i + 1) {
            stop = stop.min(next * HOP_SAMPLES);
        }
        spans.push(Span {
            start,
            end: stop.min(samples),
        });
    }
    spans
}

pub const MIN_CHUNK_SAMPLES: usize = MIN_SPEECH_HOPS * HOP_SAMPLES;

struct Hops {
    rms: Vec<f64>,
    mask: Vec<bool>,
}

impl Hops {
    fn of(audio: &[f32], mask: Vec<bool>) -> Self {
        Hops {
            rms: audio
                .chunks_exact(HOP_SAMPLES)
                .map(|hop| {
                    (hop.iter()
                        .map(|v| f64::from(*v) * f64::from(*v))
                        .sum::<f64>()
                        / HOP_SAMPLES as f64)
                        .sqrt()
                })
                .collect(),
            mask,
        }
    }

    fn energy(&self, hop: usize) -> f64 {
        self.rms.get(hop).copied().unwrap_or(0.0)
    }

    fn speech(&self, hop: usize) -> bool {
        self.mask.get(hop).copied().unwrap_or(false)
    }

    fn on_speech(&self, sample: usize, level: f64) -> bool {
        let floor = level * PAUSE_LEVEL;
        let hop = sample / HOP_SAMPLES;
        (hop.saturating_sub(CUT_EDGE_HOPS)..=hop + CUT_EDGE_HOPS)
            .any(|h| self.speech(h) && self.energy(h) >= floor)
    }

    fn level(&self, span: Span) -> f64 {
        let lo = span.start / HOP_SAMPLES;
        let hi = (span.end / HOP_SAMPLES).min(self.rms.len());
        let mut levels: Vec<f64> = (lo..hi)
            .filter(|hop| self.speech(*hop))
            .map(|hop| self.rms[hop])
            .collect();
        if levels.is_empty() {
            levels = (lo..hi).map(|hop| self.rms[hop]).collect();
        }
        if levels.is_empty() {
            return 0.0;
        }
        levels.sort_by(|a, b| a.total_cmp(b));
        levels[levels.len() / 2]
    }
}

fn nearest_pause(hops: &Hops, level: f64, target: usize, lo: usize, hi: usize) -> Option<usize> {
    let floor = level * PAUSE_LEVEL;
    let target = target / HOP_SAMPLES;
    let last = hops.rms.len().checked_sub(1)?.min(hi / HOP_SAMPLES);
    let mut best: Option<(usize, usize)> = None;
    let mut run: Option<usize> = None;
    for hop in lo / HOP_SAMPLES..=last + 1 {
        if hop <= last && !hops.speech(hop) && hops.rms[hop] < floor {
            run.get_or_insert(hop);
            continue;
        }
        if let Some(start) = run.take()
            && hop - start >= PAUSE_MIN_HOPS
        {
            let middle = (start + hop) / 2;
            let distance = middle.abs_diff(target);
            if best.is_none_or(|(nearest, _)| distance < nearest) {
                best = Some((distance, middle));
            }
        }
    }
    best.map(|(_, middle)| middle * HOP_SAMPLES)
}

fn divide(cut: Cut, span: Span, hops: &Hops) -> Vec<Span> {
    let aim = cut.aim_samples();
    let longest = cut.longest_piece_samples();
    let len = span.end.saturating_sub(span.start);
    let count = len.div_ceil(aim);
    let reach = cut.reach_hops() * HOP_SAMPLES;
    let window = CUT_WINDOW_HOPS * HOP_SAMPLES;
    let level = hops.level(span);
    let mut out = Vec::with_capacity(count);
    let mut start = span.start;
    for k in 1..count {
        let target = span.start + len * k / count;
        let left = span.end.saturating_sub((count - k) * longest);
        let from = target
            .saturating_sub(reach)
            .max(start + MIN_CHUNK_SAMPLES)
            .max(left);
        let to = if cut.two_sided {
            target.saturating_add(reach).min(start + longest)
        } else {
            target.min(start + longest)
        };
        let at = match cut.rule {
            Rule::Pause => nearest_pause(hops, level, target, from, to.max(from)).or_else(|| {
                quietest_hop(
                    hops,
                    from.max(target.saturating_sub(window)),
                    to.min(target.saturating_add(window)),
                )
            }),
            Rule::Quietest => quietest_hop(hops, from, to.max(from)),
        }
        .unwrap_or(from)
        .min(span.end.saturating_sub(MIN_CHUNK_SAMPLES))
        .max(start + MIN_CHUNK_SAMPLES);
        out.push(Span { start, end: at });
        start = at;
    }
    out.push(Span {
        start,
        end: span.end,
    });
    out
}

fn quietest_hop(hops: &Hops, lo: usize, hi: usize) -> Option<usize> {
    let mut best: Option<(f64, usize)> = None;
    let mut hop = lo.div_ceil(HOP_SAMPLES);
    while hop * HOP_SAMPLES <= hi && hop < hops.rms.len() {
        if best.is_none_or(|(lowest, _)| hops.rms[hop] < lowest) {
            best = Some((hops.rms[hop], hop));
        }
        hop += 1;
    }
    best.map(|(_, hop)| hop * HOP_SAMPLES)
}

struct CutPlan {
    hops: Hops,
    spans: Vec<Span>,
    pieces: Vec<Span>,
}

impl CutPlan {
    fn with_mask(audio: &[f32], mask: Vec<bool>, cut: Cut) -> Self {
        let spans = speech_spans(&mask, audio.len());
        Self::with_spans(audio, mask, spans, cut)
    }

    fn whole(audio: &[f32], cut: Cut) -> Self {
        let mask = mask_of(audio, Detector::SHIPPED);
        let spans = vec![Span {
            start: 0,
            end: audio.len(),
        }];
        Self::with_spans(audio, mask, spans, cut)
    }

    fn with_spans(audio: &[f32], mask: Vec<bool>, spans: Vec<Span>, cut: Cut) -> Self {
        let hops = Hops::of(audio, mask);
        let pieces = spans
            .iter()
            .flat_map(|span| divide(cut, *span, &hops))
            .collect();
        CutPlan {
            hops,
            spans,
            pieces,
        }
    }

    fn quality(&self) -> CutQuality {
        let mut on_speech = 0;
        let mut at = 0;
        for span in &self.spans {
            let level = self.hops.level(*span);
            while at < self.pieces.len() && self.pieces[at].start < span.end {
                let piece = self.pieces[at];
                at += 1;
                if piece.end < span.end && self.hops.on_speech(piece.end, level) {
                    on_speech += 1;
                }
            }
        }
        CutQuality {
            cuts: self.pieces.len() - self.spans.len(),
            on_speech,
            longest_samples: self
                .pieces
                .iter()
                .map(|piece| piece.end - piece.start)
                .max()
                .unwrap_or(0),
        }
    }
}

const CUT_EDGE_HOPS: usize = 2;

#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CutQuality {
    pub cuts: usize,
    pub on_speech: usize,
    pub longest_samples: usize,
}

#[doc(hidden)]
pub struct Plan {
    pub spans: Vec<(usize, usize)>,
    pub pieces: Vec<(usize, usize)>,
    pub quality: CutQuality,
}

#[doc(hidden)]
#[must_use]
pub fn plan(audio: &[f32], cut: Cut) -> Plan {
    let mut conditioned = Cow::Borrowed(audio);
    condition(&mut conditioned);
    let plan = CutPlan::with_mask(&conditioned, mask_of(&conditioned, Detector::SHIPPED), cut);
    Plan {
        spans: plan
            .spans
            .iter()
            .map(|span| (span.start, span.end))
            .collect(),
        pieces: plan
            .pieces
            .iter()
            .map(|piece| (piece.start, piece.end))
            .collect(),
        quality: plan.quality(),
    }
}

// The regions tile `[0, samples)` exactly: one per speech chunk and one for each background span
// between them, the first starting at 0 and the last ending at `samples`.
fn tile_indexed(chunks: &[Span], samples: usize) -> Vec<(Span, Option<usize>)> {
    let mut regions = Vec::with_capacity(chunks.len() * 2 + 1);
    let mut cursor = 0;
    for (index, chunk) in chunks.iter().enumerate() {
        let start = chunk.start.min(samples).max(cursor);
        let end = chunk.end.min(samples).max(start);
        if start > cursor {
            regions.push((
                Span {
                    start: cursor,
                    end: start,
                },
                None,
            ));
        }
        if end > start {
            regions.push((Span { start, end }, Some(index)));
        }
        cursor = cursor.max(end);
    }
    if cursor < samples {
        regions.push((
            Span {
                start: cursor,
                end: samples,
            },
            None,
        ));
    }
    regions
}

pub const REPEAT_GRAM: usize = 4;
pub const REPEAT_LIMIT: usize = 3;
pub const WORD_REPEAT_LIMIT: usize = 12;
pub const DENSITY_CEILING: f64 = 30.0;

pub const FILLER_WORDS: usize = 2;

pub const CHUNK_TOKENS_PER_S: f64 = 10.0;

pub const MIN_CHUNK_TOKENS: usize = 48;

pub(crate) fn chunk_budget(seconds: f64) -> usize {
    let tokens = (CHUNK_TOKENS_PER_S * seconds.max(0.0)).ceil();
    if tokens.is_finite() && tokens >= MIN_CHUNK_TOKENS as f64 {
        tokens as usize
    } else {
        MIN_CHUNK_TOKENS
    }
}

fn spoken(text: &str) -> bool {
    text.trim().chars().any(char::is_alphanumeric)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refusal {
    Budget,
    WordRun,
    RepeatGram,
    Density,
    Filler,
}

impl Refusal {
    fn name(self) -> &'static str {
        match self {
            Self::Budget => "budget",
            Self::WordRun => "word-run",
            Self::RepeatGram => "repeat-gram",
            Self::Density => "density",
            Self::Filler => "filler",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Read,
    Silent,
    Refused(Refusal),
}

fn guard(cut: Cut, text: &str, seconds: f64) -> Outcome {
    if !spoken(text) {
        return Outcome::Silent;
    }
    let trimmed = text.trim();
    let words: Vec<String> = trimmed.split_whitespace().map(str::to_lowercase).collect();
    let mut run = 1;
    for pair in words.windows(2) {
        if pair[0] == pair[1] {
            run += 1;
            if run > WORD_REPEAT_LIMIT {
                return Outcome::Refused(Refusal::WordRun);
            }
        } else {
            run = 1;
        }
    }
    if repeat_count(&words).is_some_and(|count| count > REPEAT_LIMIT) {
        return Outcome::Refused(Refusal::RepeatGram);
    }
    let density = trimmed.chars().count() as f64 / seconds;
    if seconds <= 0.0 || !density.is_finite() || density > DENSITY_CEILING {
        return Outcome::Refused(Refusal::Density);
    }
    if seconds >= cut.aim_seconds as f64 && words.len() <= FILLER_WORDS {
        return Outcome::Refused(Refusal::Filler);
    }
    Outcome::Read
}

pub(crate) fn repeat_count(words: &[String]) -> Option<usize> {
    if words.len() < REPEAT_GRAM {
        return None;
    }
    let last = words.len() - REPEAT_GRAM;
    let mut worst: Option<usize> = None;
    for i in 0..=last {
        let gram = &words[i..i + REPEAT_GRAM];
        let count = 1
            + (i + 1..=last)
                .filter(|&j| &words[j..j + REPEAT_GRAM] == gram)
                .count();
        if worst.is_none_or(|most| count > most) {
            worst = Some(count);
        }
    }
    worst
}

fn rung_frames(frames: usize) -> Result<usize> {
    FRAME_RUNGS
        .iter()
        .copied()
        .find(|rung| *rung >= frames)
        .with_context(|| {
            format!(
                "a chunk of {frames} frames is longer than the ladder's top rung ({})",
                FRAME_RUNGS[FRAME_RUNGS.len() - 1]
            )
        })
}

fn pad_to(audio: &[f32], samples: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(samples);
    out.extend_from_slice(&audio[..audio.len().min(samples)]);
    out.resize(samples, 0.0);
    out
}

fn frames_of(samples: usize) -> usize {
    samples / graphs::MEL_HOP
}

fn untouched_frames(samples: usize, rows: usize) -> Result<usize> {
    let frames = samples.div_ceil(graphs::MEL_HOP);
    let cap = rows * 8;
    if frames > cap {
        bail!(
            "a recording of {:.2} s is {frames} mel frames; one pass reads at most {cap} ({:.2} s, \
             the encoder's {rows}-row position table)",
            samples as f64 / f64::from(RATE),
            cap as f64 * graphs::MEL_HOP as f64 / f64::from(RATE),
        );
    }
    Ok(frames)
}

#[derive(Clone, PartialEq, Debug)]
pub struct Region {
    pub start: usize,
    pub end: usize,
    pub text: Option<String>,
    pub label: Option<String>,
    pub read: bool,
}

#[derive(Clone, PartialEq, Debug)]
pub struct Transcription {
    pub sample_rate: u32,
    pub samples: usize,
    pub gain: f32,
    pub regions: Vec<Region>,
}

impl Transcription {
    /// The witness a stand row pins: every region's bounds, whether it was read, and its text or
    /// label, in one SHA-256. The harnesses hold a recording's two arms to the same figure.
    pub fn digest(&self) -> String {
        use sha2::{Digest as _, Sha256};
        let mut hasher = Sha256::new();
        for region in &self.regions {
            let text = region
                .text
                .as_deref()
                .or(region.label.as_deref())
                .unwrap_or("");
            hasher.update(format!(
                "{}:{}:{}:{text}\n",
                region.start, region.end, region.read
            ));
        }
        crate::measurements::hex(&hasher.finalize())
    }

    pub fn duration_s(&self) -> f64 {
        self.samples as f64 / f64::from(self.sample_rate)
    }

    pub fn seconds(&self, at: usize) -> f64 {
        at as f64 / f64::from(self.sample_rate)
    }

    pub fn check(&self) -> Result<()> {
        let (Some(first), Some(last)) = (self.regions.first(), self.regions.last()) else {
            bail!("the result has no region");
        };
        if first.start != 0 {
            bail!("the first region starts at {} instead of 0", first.start);
        }
        if last.end != self.samples {
            bail!(
                "the last region ends at {} instead of the input's {} samples",
                last.end,
                self.samples
            );
        }
        let mut cursor = 0usize;
        for region in &self.regions {
            let at = self.seconds(region.start);
            if region.read != region.text.is_some() {
                bail!(
                    "the region at {at:.3} s says read={} with {} text",
                    region.read,
                    if region.text.is_some() { "a" } else { "no" }
                );
            }
            if !region.read && region.label.is_none() {
                bail!(
                    "the region at {at:.3} s was not read and carries no label: a caller could \
                     not tell what the audio is"
                );
            }
            if region.read && region.label.is_some() {
                bail!("the region at {at:.3} s carries a label beside its transcript");
            }
            if region.start != cursor || region.end <= region.start {
                bail!(
                    "the region at {at:.3} s does not meet its neighbour or has no length \
                     ({}..{} after {cursor})",
                    region.start,
                    region.end
                );
            }
            if region.end > self.samples {
                bail!(
                    "the region at {at:.3} s ends at {} samples, past the input's {}",
                    region.end,
                    self.samples
                );
            }
            cursor = region.end;
        }
        Ok(())
    }
}

pub struct Transcriber {
    pair: Arc<Pair>,
    decoder: Decoder,
    tagger: Tagger,
    ceiling: u64,
    tail_cap: usize,
}

impl Transcriber {
    pub fn open(pair: Arc<Pair>, tagger: Tagger, ceiling_mib: u64) -> Result<Self> {
        let decoder = Self::decoder(&pair)?;
        Self::with_decoder(pair, decoder, tagger, ceiling_mib)
    }

    fn decoder(pair: &Pair) -> Result<Decoder> {
        Decoder::from_file(&pair.body.file).context("the recognition decoder")
    }

    fn with_decoder(
        pair: Arc<Pair>,
        decoder: Decoder,
        tagger: Tagger,
        ceiling_mib: u64,
    ) -> Result<Self> {
        Ok(Self {
            pair,
            decoder,
            tagger,
            ceiling: ceiling_mib.saturating_mul(1024 * 1024),
            tail_cap: listen::tail_group()?.0,
        })
    }

    pub fn open_product(ceiling_mib: u64) -> Result<Self> {
        let tagger_path = crate::loader::models_dir()?.join(crate::ced::CED_MODEL);
        let (tagger, (pair, decoder)) = crate::overlap::opens(
            "tagger-open",
            || Tagger::open(&tagger_path),
            || {
                let pair = Arc::new(Pair::of_role(Role::Recognition)?);
                let decoder = Self::decoder(&pair)?;
                Ok((pair, decoder))
            },
        )?;
        Self::with_decoder(pair, decoder, tagger, ceiling_mib)
    }

    pub fn transcribe(&mut self, audio: &[f32], sample_rate: u32) -> Result<Transcription> {
        self.transcribe_with_cut(audio, sample_rate, Cut::SHIPPED)
    }

    #[doc(hidden)]
    pub fn transcribe_with_cut(
        &mut self,
        audio: &[f32],
        sample_rate: u32,
        cut: Cut,
    ) -> Result<Transcription> {
        self.transcribe_measured(audio, sample_rate, cut, Detector::SHIPPED, None)
    }

    #[doc(hidden)]
    pub fn transcribe_measured(
        &mut self,
        audio: &[f32],
        sample_rate: u32,
        cut: Cut,
        detector: Detector,
        measure: Option<&mut Measure>,
    ) -> Result<Transcription> {
        let samples = audio.len();
        let mut audio16 = self.resampled(audio, sample_rate)?;
        let by = condition(&mut audio16);
        let audio16: &[f32] = &audio16;

        let extended;
        let signal: &[f32] = if audio16.len() <= vad::HOP_LENGTH {
            extended = pad_to(audio16, vad::HOP_LENGTH + self.tagger.samples_per_frame());
            &extended
        } else {
            audio16
        };
        let t_tag = report::Stopwatch::start();
        let (tags, mask) = std::thread::scope(|scope| -> Result<_> {
            let spawned = (audio16.len() >= MASK_OVERLAP_SAMPLES)
                .then(|| {
                    std::thread::Builder::new()
                        .stack_size(MASK_STACK_BYTES)
                        .spawn_scoped(scope, || mask_of(audio16, detector))
                })
                .and_then(std::result::Result::ok);
            let mel = self
                .tagger
                .log_mel(signal)
                .context("the tagger's log-mel")?;
            let tags = self.tagger.tags(&mel).context("the tagger's windows")?;
            let mask = match spawned {
                Some(handle) => match handle.join() {
                    Ok(mask) => mask,
                    Err(panic) => std::panic::resume_unwind(panic),
                },
                None => mask_of(audio16, detector),
            };
            Ok((tags, mask))
        })?;
        let tagger_ms = t_tag.ms();

        let t_plan = report::Stopwatch::start();
        let plan = CutPlan::with_mask(audio16, mask, cut);
        let tiling = tile_indexed(&plan.pieces, audio16.len());
        let plan_ms = t_plan.ms();

        let split = std::env::var("MAHBOT_PHASE_SPLIT").is_ok_and(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "" | "0" | "false" | "off" | "no"
            )
        });
        let (passes_before, tokens_before) = (lanes::passes(), lanes::tokens());
        let Pieces {
            walk,
            answers,
            rungs,
            lanes,
        } = read_pieces(
            &self.pair,
            &self.decoder,
            audio16,
            &plan.pieces,
            self.tail_cap,
            split,
            cut,
            measure,
        )?;
        if split {
            let decode_ms: f64 = walk.decode_times.iter().sum();
            let lanes = match lanes {
                Batched::Taken(how) => how,
                Batched::Open => format!("none (fewer than {} pieces)", lanes::MIN_LANES),
                Batched::None(why) => format!("none ({why})"),
            };
            let (passes, tokens) = (
                lanes::passes() - passes_before,
                lanes::tokens() - tokens_before,
            );
            eprintln!(
                "phases: tagger+mask {tagger_ms:.1} ms · plan {plan_ms:.1} ms · encoder front \
                 {:.1} ms · prefill {:.1} ms · decode {decode_ms:.1} ms over {} tokens · build \
                 {:.1} ms · rungs {} · lanes {lanes} ({tokens} tokens in {passes} passes)",
                walk.front_ms,
                walk.prefill_ms,
                walk.decode_times.len(),
                walk.build_ms,
                rungs.join(" "),
            );
        }

        let mut regions: Vec<Region> = Vec::with_capacity(tiling.len());
        for (span, chunk) in &tiling {
            let text = chunk
                .map(|index| answers[index].clone())
                .unwrap_or_default();
            let label = if text.is_none() {
                region_label(&self.tagger, &tags, *span)
            } else {
                None
            };
            regions.push(Region {
                start: span.start,
                end: span.end,
                read: text.is_some(),
                text,
                label,
            });
        }
        let out = Transcription {
            sample_rate,
            samples,
            gain: by,
            regions: retime(merge(regions), sample_rate, samples),
        };
        out.check().context("the transcription's own regions")?;

        Ok(out)
    }

    fn resampled<'a>(&self, audio: &'a [f32], sample_rate: u32) -> Result<Cow<'a, [f32]>> {
        if audio.is_empty() {
            bail!("the input has no samples");
        }
        if sample_rate == 0 {
            bail!("the input declares a zero sample rate, so no mark in it is a time");
        }
        let samples = audio.len();
        let projected = samples.saturating_mul(RATE as usize) / sample_rate as usize;
        let source = if sample_rate == RATE { 0 } else { samples };
        self.ceiling(projected, source, 0, None)?;
        Ok(if sample_rate == RATE {
            Cow::Borrowed(audio)
        } else {
            Cow::Owned(host::resample(audio, sample_rate, RATE))
        })
    }

    pub fn transcribe_file(&mut self, path: &Path) -> Result<Transcription> {
        let name = path.display().to_string();
        let (rate, frames) =
            host::wav_header(&name).with_context(|| format!("reading the header of `{name}`"))?;
        let projected = usize::try_from(frames.saturating_mul(u64::from(RATE)) / u64::from(rate))
            .unwrap_or(usize::MAX);
        let disk = std::fs::metadata(path).map_or(0, |file| file.len());
        let source = if rate == RATE {
            0
        } else {
            usize::try_from(frames).unwrap_or(usize::MAX)
        };
        self.ceiling(projected, source, disk, Some(path))?;
        let audio = host::wav_mono_16k(&name, 0, projected.saturating_add(1))
            .with_context(|| format!("reading `{name}`"))?;
        self.transcribe(&audio, RATE)
    }

    #[doc(hidden)]
    pub fn reading_without_spans(&self, audio: &[f32], sample_rate: u32) -> Result<String> {
        let audio16 = self.resampled(audio, sample_rate)?;
        Ok(listen::recognise(&self.pair, &self.decoder, audio16)?.text)
    }

    #[doc(hidden)]
    pub fn transcribe_untouched(&self, audio: &[f32], sample_rate: u32) -> Result<Untouched> {
        let mut audio16 = self.resampled(audio, sample_rate)?;
        let gain = untouched_gain(&audio16);
        if gain != 1.0 {
            scaled(audio16.to_mut(), gain);
        }
        let rows = graphs::asr_position_rows(&self.pair.sound)?;
        let frames = untouched_frames(audio16.len(), rows)?;
        let whole = Span {
            start: 0,
            end: audio16.len(),
        };
        let piece = pad_to(&audio16, frames * graphs::MEL_HOP);
        let mut clip = listen::Clip::once(&self.pair, &self.decoder, frames)
            .with_context(|| format!("building the {frames}-frame recognition graphs"))?;
        let Some(walk) = clip
            .run_group(vec![(piece, chunk_budget(span_seconds(whole)))])?
            .pop()
        else {
            bail!("a one-piece pass answered no walk");
        };
        Ok(Untouched {
            reading: piece_reading(&walk, verdict(&walk, whole, Cut::SHIPPED)),
            frames,
            gain,
        })
    }

    fn ceiling(&self, samples: usize, source: usize, disk: u64, path: Option<&Path>) -> Result<()> {
        let need = self.need(samples, source, disk);
        if need > self.ceiling {
            return Err(self.too_large(need, samples, source, path, disk));
        }
        Ok(())
    }

    fn need(&self, samples: usize, source: usize, disk: u64) -> u64 {
        let frames = samples / self.tagger.samples_per_frame().max(1);
        let mask = if samples >= MASK_OVERLAP_SAMPLES {
            MASK_STACK_BYTES as u64
        } else {
            0
        };
        let plan = (samples / HOP_SAMPLES) as u64 * 9;
        let held = if source > 0 { source } else { samples };
        disk.saturating_add(held as u64 * 4)
            .saturating_add(samples as u64 * 4)
            .saturating_add(self.tagger.mel_bytes(frames))
            .saturating_add(self.tagger.mel_thread_bytes(samples))
            .saturating_add(mask)
            .saturating_add(plan)
            .saturating_add(crate::host::rope_memo_bytes())
    }

    fn too_large(
        &self,
        need: u64,
        samples: usize,
        source: usize,
        path: Option<&Path>,
        disk: u64,
    ) -> anyhow::Error {
        let name = match path {
            Some(path) => format!("`{}`", path.display()),
            None => "the input".to_string(),
        };
        let disk = if disk > 0 {
            format!(
                ", and the file's own bytes ({:.0} MiB) while it is read",
                disk as f64 / 1048576.0
            )
        } else {
            String::new()
        };
        let source = if source > 0 {
            format!(
                ", and the input at its own rate ({:.0} MiB) beside its converted copy while \
                 it is converted",
                source as f64 * 4.0 / 1048576.0
            )
        } else {
            String::new()
        };
        anyhow::anyhow!(
            "{name} of {:.0} s ({samples} samples at {RATE} Hz) needs ~{} MiB of host memory — \
             its audio, the copy it is read from, its tagger log-mel, and the threads, the cut \
             plan and the rotary memo the call runs beside them{disk}{source} — past the run's \
             {} MiB resident-set ceiling",
            samples as f64 / f64::from(RATE),
            need / (1024 * 1024),
            self.ceiling / (1024 * 1024),
        )
    }
}

pub(crate) fn read_whole(
    pair: &Arc<Pair>,
    decoder: &Decoder,
    mut audio: Cow<'_, [f32]>,
) -> Result<listen::Walk> {
    let _ = condition(&mut audio);
    if audio.len() <= Cut::SHIPPED.aim_samples() {
        let frames = frames_of(audio.len());
        let piece = chunk_audio(
            &audio,
            Span {
                start: 0,
                end: audio.len(),
            },
            frames,
        );
        return listen::Clip::once(pair, decoder, frames)?.run(piece);
    }
    let plan = CutPlan::whole(&audio, Cut::SHIPPED);
    let cap = listen::tail_group()?.0;
    Ok(read_pieces(
        pair,
        decoder,
        &audio,
        &plan.pieces,
        cap,
        false,
        Cut::SHIPPED,
        None,
    )?
    .walk)
}

type Reading = (listen::Walk, Outcome);

#[doc(hidden)]
#[derive(Clone, Debug)]
pub enum PieceReading {
    Read(String),
    Silent,
    Refused { rule: &'static str, text: String },
}

#[doc(hidden)]
#[derive(Default)]
pub struct Measure {
    pub pieces: Vec<PieceReading>,
}

#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct Untouched {
    pub reading: PieceReading,
    pub frames: usize,
    pub gain: f32,
}

fn kept(walk: &listen::Walk, outcome: Outcome) -> Option<String> {
    matches!(outcome, Outcome::Read).then(|| walk.text.clone())
}

fn piece_reading(walk: &listen::Walk, outcome: Outcome) -> PieceReading {
    match outcome {
        Outcome::Refused(rule) => PieceReading::Refused {
            rule: rule.name(),
            text: walk.text.clone(),
        },
        Outcome::Read | Outcome::Silent => {
            kept(walk, outcome).map_or(PieceReading::Silent, PieceReading::Read)
        }
    }
}

fn measured(readings: &[(usize, Reading)]) -> Vec<PieceReading> {
    readings
        .iter()
        .map(|(_, (walk, outcome))| piece_reading(walk, *outcome))
        .collect()
}

struct Pieces {
    walk: listen::Walk,
    answers: Vec<Option<String>>,
    rungs: Vec<String>,
    lanes: Batched,
}

enum Batched {
    /// A batch ran, with the figure that admitted the route, as the phase line states it.
    Taken(String),
    /// Admitted, not yet run: the route is only stated as taken once it has been.
    Open,
    None(String),
}

fn read_pieces(
    pair: &Arc<Pair>,
    decoder: &Decoder,
    audio: &[f32],
    chunks: &[Span],
    cap: usize,
    census: bool,
    cut: Cut,
    measure: Option<&mut Measure>,
) -> Result<Pieces> {
    let mut shapes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (index, chunk) in chunks.iter().enumerate() {
        shapes.entry(chunk_frames(*chunk)?).or_default().push(index);
    }
    let speech: f64 = chunks.iter().map(|chunk| span_seconds(*chunk)).sum();
    let arm = lanes::resolved()?.0;
    let (hold, _) = resolved()?;
    // The graphics device prices a batch per millisecond of row removed; the processor states a fixed
    // budget instead, which its own admission prints.
    let gpu_price = crate::device::on_gpu()
        .then(|| lanes::price(pair.body.config(), listen::RUNG_CAPACITY, speech));
    let (mut batched, admitted) = if !arm {
        (Batched::None("MAHBOT_LANES=0".to_string()), None)
    } else if let Some(price) = gpu_price {
        if price.pays() {
            (
                Batched::Open,
                Some(format!("at {:.3} MiB/ms", price.per_ms())),
            )
        } else {
            (Batched::None(price.refuse(chunks.len())), None)
        }
    } else {
        let rungs: Vec<usize> = shapes.values().map(Vec::len).collect();
        match listen::processor_admission(pair, &rungs) {
            Ok(how) => (Batched::Open, Some(how)),
            Err(why) => (Batched::None(format!("{why:#}")), None),
        }
    };
    let mut failed = false;
    let mut readings: Vec<(usize, Reading)> = Vec::with_capacity(chunks.len());
    let mut rungs: Vec<String> = Vec::new();
    for (frames, indexes) in &shapes {
        let group = listen::rung_group_size(indexes.len(), cap);
        if census {
            rungs.push(format!("{}@{frames}×{group}", indexes.len()));
        }
        let groups: Vec<&[usize]> = indexes.chunks(group).collect();
        let mut clip = listen::Clip::rung(pair, decoder, *frames, &group_sizes(&groups))
            .with_context(|| format!("building the {frames}-frame recognition graphs"))?;
        if !failed && !matches!(batched, Batched::None(_)) && indexes.len() >= lanes::MIN_LANES {
            match read_in_lanes(&mut clip, pair, &groups, audio, chunks, *frames) {
                Ok(walks) => {
                    // The figure that admitted the route, stated only now that a batch has run:
                    // admission alone does not make the phase line say the route was taken.
                    if let (Batched::Open, Some(how)) = (&batched, &admitted) {
                        batched = Batched::Taken(how.clone());
                    }
                    for (&index, walk) in indexes.iter().zip(walks) {
                        push_reading(&mut readings, index, walk, chunks[index], cut);
                    }
                    drop(clip);
                    continue;
                }
                Err(error) => {
                    eprintln!("lanes: {error:#} — reading the rung one piece at a time");
                    failed = true;
                    if !matches!(batched, Batched::Taken(_)) {
                        batched = Batched::None("the route failed".to_string());
                    }
                }
            }
        }
        read_groups(
            &mut clip,
            &groups,
            audio,
            chunks,
            *frames,
            &mut readings,
            cut,
        )?;
        drop(clip);
    }
    readings.sort_unstable_by_key(|&(index, _)| index);
    let language = if hold {
        recording_language(&readings)
    } else {
        Language::None("MAHBOT_LANGUAGE=0".to_string())
    };
    match language {
        Language::One(language) => {
            let re_read = strays(&readings, language);
            if census {
                eprintln!(
                    "language: {} over {} pieces, {} of them read again",
                    language.name,
                    chunks.len(),
                    re_read.len()
                );
            }
            if !re_read.is_empty() {
                let mut again = Vec::with_capacity(re_read.len());
                if let Err(error) = read_declared(
                    pair,
                    decoder,
                    audio,
                    chunks,
                    &re_read,
                    &language.declaration(),
                    &mut again,
                    cut,
                ) {
                    eprintln!(
                        "language: {error:#} — the pieces it did not read keep their first reading"
                    );
                }
                hold_language(&mut readings, again);
            }
        }
        Language::None(why) => {
            if census {
                eprintln!("language: none ({why})");
            }
        }
    }
    if let Some(measure) = measure {
        measure.pieces = measured(&readings);
    }
    let pieces: Vec<(listen::Walk, Option<String>)> = readings
        .into_iter()
        .map(|(_, (walk, outcome))| {
            let text = kept(&walk, outcome);
            (walk, text)
        })
        .collect();
    let (walk, answers) = listen::Walk::pieces(frames_of(audio.len()), pieces);
    Ok(Pieces {
        walk,
        answers,
        rungs,
        lanes: batched,
    })
}

fn evidence(reading: &Reading) -> Option<&listen::Verdict> {
    reading.0.language.as_ref()
}

enum Language<'a> {
    One(&'a listen::Verdict),
    None(String),
}

pub(crate) fn resolved() -> Result<(bool, bool)> {
    resolved_of(std::env::var_os("MAHBOT_LANGUAGE"))
}

fn resolved_of(value: Option<std::ffi::OsString>) -> Result<(bool, bool)> {
    let Some(value) = value else {
        return Ok((true, false));
    };
    let enabled = match value.to_string_lossy().trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        other => bail!("MAHBOT_LANGUAGE `{other}` is not a boolean (0/1, off/on)"),
    };
    Ok((enabled, true))
}

fn recording_language(readings: &[(usize, Reading)]) -> Language<'_> {
    let mut tally: Vec<(usize, &listen::Verdict)> = Vec::new();
    for verdict in readings.iter().filter_map(|(_, reading)| evidence(reading)) {
        match tally
            .iter_mut()
            .find(|(_, held)| held.name.eq_ignore_ascii_case(&verdict.name))
        {
            Some((count, _)) => *count += 1,
            None => tally.push((1, verdict)),
        }
    }
    let most = tally.iter().map(|(count, _)| *count).max().unwrap_or(0);
    let mut top = tally.iter().filter(|(count, _)| *count == most);
    match (top.next(), top.next()) {
        (None, _) => Language::None("no piece named a language".to_string()),
        (Some((_, language)), None) => Language::One(language),
        (Some(_), Some(_)) => Language::None(format!(
            "a tie between {}",
            tally
                .iter()
                .filter(|(count, _)| *count == most)
                .map(|(_, verdict)| verdict.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

fn strays(readings: &[(usize, Reading)], language: &listen::Verdict) -> Vec<usize> {
    readings
        .iter()
        .filter(|(_, reading)| {
            evidence(reading).is_some_and(|own| !own.name.eq_ignore_ascii_case(&language.name))
        })
        .map(|&(index, _)| index)
        .collect()
}

fn read_declared(
    pair: &Arc<Pair>,
    decoder: &Decoder,
    audio: &[f32],
    chunks: &[Span],
    indexes: &[usize],
    declaration: &[usize],
    again: &mut Vec<(usize, Reading)>,
    cut: Cut,
) -> Result<()> {
    let mut shapes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &index in indexes {
        shapes
            .entry(chunk_frames(chunks[index])?)
            .or_default()
            .push(index);
    }
    for (frames, indexes) in &shapes {
        let mut clip = listen::Clip::declaring(pair, decoder, *frames, declaration)
            .with_context(|| format!("building the {frames}-frame declared-language graphs"))?;
        read_groups(
            &mut clip,
            &[indexes.as_slice()],
            audio,
            chunks,
            *frames,
            again,
            cut,
        )?;
    }
    Ok(())
}

fn hold_language(readings: &mut [(usize, Reading)], again: Vec<(usize, Reading)>) {
    for (index, (mut walk, outcome)) in again {
        let Some((_, (first, held))) = readings.iter_mut().find(|(at, _)| *at == index) else {
            continue;
        };
        if outcome == Outcome::Read {
            walk.join(first);
            *first = walk;
            *held = Outcome::Read;
        } else {
            first.join(&walk);
        }
    }
}

fn read_in_lanes(
    clip: &mut listen::Clip<'_>,
    pair: &Arc<Pair>,
    groups: &[&[usize]],
    audio: &[f32],
    chunks: &[Span],
    frames: usize,
) -> Result<Vec<listen::Walk>> {
    let shared = listen::shared_lanes(pair, listen::RUNG_CAPACITY)?;
    let mut pieces = Vec::with_capacity(groups.iter().map(|slice| slice.len()).sum());
    for slice in groups {
        let windows: Vec<Vec<f32>> = slice
            .iter()
            .map(|&index| chunk_audio(audio, chunks[index], frames))
            .collect();
        let (rows, front_ms) = clip.front_pass(windows)?;
        for (projected, &index) in rows.into_iter().zip(slice.iter()) {
            let chunk = chunks[index];
            pieces.push(listen::Piece {
                projected,
                budget: chunk_budget(span_seconds(chunk)),
                front_ms,
            });
        }
    }
    shared.run(clip, pieces)
}

/// Reads a rung's pieces: the front end takes one encoder group at a time, and the prompt pass takes
/// `listen::PROMPT_GROUP` pieces at a time whatever groups the front end left them in, so pieces of
/// one frame size share a pass over the weights even when the front end read them singly — where the
/// device and the memory allow it.
fn read_groups(
    clip: &mut listen::Clip<'_>,
    groups: &[&[usize]],
    audio: &[f32],
    chunks: &[Span],
    frames: usize,
    readings: &mut Vec<(usize, Reading)>,
    cut: Cut,
) -> Result<()> {
    let mut pending: Vec<(usize, listen::Piece)> = Vec::with_capacity(listen::PROMPT_GROUP);
    for slice in groups {
        let windows: Vec<Vec<f32>> = slice
            .iter()
            .map(|&index| chunk_audio(audio, chunks[index], frames))
            .collect();
        let budgets: Vec<usize> = slice
            .iter()
            .map(|&index| chunk_budget(span_seconds(chunks[index])))
            .collect();
        let first = chunks[slice[0]];
        let (projected, front_ms) = clip.front_pass(windows).with_context(|| {
            format!(
                "transcribing a group of {} chunks of the {frames}-frame rung, the first at \
                 samples {}..{}",
                slice.len(),
                first.start,
                first.end
            )
        })?;
        for ((projected, budget), &index) in projected.into_iter().zip(budgets).zip(*slice) {
            pending.push((
                index,
                listen::Piece {
                    projected,
                    budget,
                    front_ms,
                },
            ));
        }
        while pending.len() >= listen::PROMPT_GROUP {
            read_pending(clip, &mut pending, chunks, frames, readings, cut)?;
        }
    }
    read_pending(clip, &mut pending, chunks, frames, readings, cut)
}

fn read_pending(
    clip: &mut listen::Clip<'_>,
    pending: &mut Vec<(usize, listen::Piece)>,
    chunks: &[Span],
    frames: usize,
    readings: &mut Vec<(usize, Reading)>,
    cut: Cut,
) -> Result<()> {
    let take = pending.len().min(listen::PROMPT_GROUP);
    if pending.is_empty() {
        return Ok(());
    }
    let (indexes, pieces): (Vec<usize>, Vec<listen::Piece>) = pending.drain(..take).unzip();
    let first = chunks[indexes[0]];
    let walks = clip.read(pieces).with_context(|| {
        format!(
            "transcribing {} pieces of the {frames}-frame rung at once, the first at samples {}..{}",
            indexes.len(),
            first.start,
            first.end
        )
    })?;
    for (&index, walk) in indexes.iter().zip(walks) {
        push_reading(readings, index, walk, chunks[index], cut);
    }
    Ok(())
}

fn verdict(walk: &listen::Walk, piece: Span, cut: Cut) -> Outcome {
    if walk.truncated {
        Outcome::Refused(Refusal::Budget)
    } else {
        guard(cut, &walk.text, span_seconds(piece))
    }
}

fn push_reading(
    readings: &mut Vec<(usize, Reading)>,
    index: usize,
    walk: listen::Walk,
    chunk: Span,
    cut: Cut,
) {
    let outcome = verdict(&walk, chunk, cut);
    readings.push((index, (walk, outcome)));
}

fn group_sizes(groups: &[&[usize]]) -> Vec<usize> {
    let mut sizes: Vec<usize> = groups.iter().map(|group| group.len()).collect();
    sizes.sort_unstable();
    sizes.dedup();
    sizes
}

fn chunk_frames(chunk: Span) -> Result<usize> {
    rung_frames(frames_of(chunk.end - chunk.start))
}

fn chunk_audio(audio: &[f32], read: Span, frames: usize) -> Vec<f32> {
    let mut out = pad_to(
        audio.get(read.start..read.end).unwrap_or(&[]),
        frames * graphs::MEL_HOP,
    );
    scaled(&mut out, RECOGNISER_GAIN);
    out
}

fn span_seconds(span: Span) -> f64 {
    (span.end - span.start) as f64 / f64::from(RATE)
}

fn region_label(tagger: &Tagger, tags: &[Tag], span: Span) -> Option<String> {
    let hop = tagger.samples_per_frame();
    let start = span.start / hop;
    let end = (span.end / hop).max(start + 1);
    let index = match tagger.label_of(tags, start, end) {
        Some((index, _)) => index,
        None => tags.first()?.index,
    };
    tagger.labels().get(index).cloned()
}

fn merge(regions: Vec<Region>) -> Vec<Region> {
    let mut out: Vec<Region> = Vec::with_capacity(regions.len());
    for region in regions {
        if let Some(last) = out.last_mut() {
            if !last.read && !region.read && last.label == region.label {
                last.end = region.end;
                continue;
            }
        }
        out.push(region);
    }
    out
}

fn at_rate(at: usize, rate: u32, samples: usize) -> usize {
    let scaled = (at as u64 * u64::from(rate) + u64::from(RATE) / 2) / u64::from(RATE);
    (scaled as usize).min(samples)
}

fn retime(regions: Vec<Region>, rate: u32, samples: usize) -> Vec<Region> {
    let last = regions.len().saturating_sub(1);
    let mut out: Vec<Region> = Vec::with_capacity(regions.len());
    let mut cursor = 0usize;
    for (i, mut region) in regions.into_iter().enumerate() {
        region.start = if i == 0 {
            0
        } else {
            at_rate(region.start, rate, samples).max(cursor)
        };
        region.end = if i == last {
            samples
        } else {
            at_rate(region.end, rate, samples).max(region.start)
        };
        cursor = region.end;
        if region.end > region.start {
            out.push(region);
        }
    }
    if let Some(first) = out.first_mut() {
        first.start = 0;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_conditioning_gain_brings_every_input_to_one_peak() {
        let quiet = [0.0025, -0.001, 0.001];
        assert!((gain(&quiet) - 400.0).abs() < 1e-3);
        let loud = [0.5, -0.25, 0.1];
        assert!((gain(&loud) - 2.0).abs() < 1e-6);
        assert_eq!(gain(&[0.0, 0.0]), 1.0);
        assert_eq!(gain(&[1.0, -0.5]), 1.0);
    }

    fn walk(text: &str) -> listen::Walk {
        listen::Walk {
            frames: 96,
            prompt_rows: 95,
            capacity: 16,
            generated: Vec::new(),
            next: listen::ASR_EOS,
            truncated: false,
            text: text.to_string(),
            language: None,
            values: Vec::new(),
            build_ms: 0.0,
            front_ms: 0.0,
            prefill_ms: 0.0,
            decode_times: Vec::new(),
        }
    }

    #[test]
    fn a_refused_reading_keeps_its_rule_and_text() {
        let mut readings = Vec::new();
        push_reading(
            &mut readings,
            0,
            walk("Okay."),
            Span {
                start: 0,
                end: CUT_SECONDS * RATE as usize,
            },
            Cut::SHIPPED,
        );
        push_reading(
            &mut readings,
            1,
            walk("..."),
            Span {
                start: 0,
                end: CUT_SECONDS * RATE as usize,
            },
            Cut::SHIPPED,
        );
        assert_eq!(readings[0].1.1, Outcome::Refused(Refusal::Filler));
        let pieces = measured(&readings);
        let PieceReading::Refused { rule, text } = &pieces[0] else {
            panic!("a refused reading is not returned as a reading");
        };
        assert_eq!(*rule, "filler", "the rule is nameable");
        assert_eq!(text, "Okay.", "the refused text is observable");
        assert_eq!(readings[1].1.1, Outcome::Silent);
        assert!(
            matches!(pieces[1], PieceReading::Silent),
            "silence is not a refusal"
        );
    }

    fn chunks(spans: Vec<Span>, audio: &[f32], mask: &[bool]) -> Vec<Span> {
        let hops = Hops::of(audio, mask.to_vec());
        spans
            .into_iter()
            .flat_map(|span| divide(Cut::SHIPPED, span, &hops))
            .collect()
    }

    fn tile(chunks: &[Span], samples: usize) -> Vec<Span> {
        tile_indexed(chunks, samples)
            .into_iter()
            .map(|(span, _)| span)
            .collect()
    }

    fn assert_tiling(cuts: &[Span], samples: usize) {
        let regions = tile(cuts, samples);
        if regions.is_empty() {
            assert_eq!(samples, 0, "only an empty input may have no region");
            return;
        }
        assert_eq!(regions[0].start, 0, "the first region starts at 0");
        assert_eq!(
            regions
                .last()
                .expect("a non-empty tiling has a last region")
                .end,
            samples,
            "the last region ends at the input's length"
        );
        let mut total = 0;
        let mut cursor = 0;
        for region in &regions {
            assert!(region.start < region.end, "a region has a positive length");
            assert_eq!(
                region.start, cursor,
                "regions meet without a hole or an overlap"
            );
            total += region.end - region.start;
            cursor = region.end;
        }
        assert_eq!(total, samples, "the regions cover the input exactly once");
    }

    #[test]
    fn an_empty_mask_marks_no_speech() {
        assert!(speech_spans(&[], 10_000).is_empty(), "nothing is marked");
    }

    #[test]
    fn one_full_mask_is_one_span_clamped_to_the_input() {
        let mask = vec![true; 40];
        let samples = 40 * 256;
        let spans = speech_spans(&mask, samples);
        assert_eq!(spans.len(), 1, "one run is one span");
        assert_eq!(
            spans[0],
            Span {
                start: 0,
                end: samples
            },
            "the end is the input's"
        );
    }

    #[test]
    fn a_run_shorter_than_the_minimum_is_dropped() {
        assert!(
            speech_spans(&[true; MIN_SPEECH_HOPS - 1], 100 * 256).is_empty(),
            "a burst under 0.4 s is not worth a pass"
        );
        assert_eq!(
            speech_spans(&[true; MIN_SPEECH_HOPS], 100 * 256).len(),
            1,
            "exactly the minimum is kept",
        );
    }

    #[test]
    fn a_short_gap_merges_and_a_long_one_does_not() {
        let mut short = vec![true; 30];
        short.extend(std::iter::repeat_n(false, MERGE_GAP_HOPS - 1));
        short.extend(std::iter::repeat_n(true, 30));
        let merged = speech_spans(&short, 200 * 256);
        assert_eq!(merged.len(), 1, "a 0.79 s pause is inside one utterance");
        assert_eq!(merged[0].start, 0, "the merged run begins at its first hop");

        let mut long = vec![true; 30];
        long.extend(std::iter::repeat_n(false, MERGE_GAP_HOPS));
        long.extend(std::iter::repeat_n(true, 30));
        let split = speech_spans(&long, 200 * 256);
        assert_eq!(split.len(), 2, "a 0.8 s gap is a region boundary");
        assert!(
            split[0].end <= split[1].start,
            "spans never overlap after a split"
        );
    }

    #[test]
    fn hangover_extends_an_end_without_crossing_the_next_start_or_the_input() {
        let mut mask = vec![true; 30];
        mask.extend(std::iter::repeat_n(false, MERGE_GAP_HOPS));
        mask.extend(std::iter::repeat_n(true, 30));
        let samples = 200 * 256;
        let spans = speech_spans(&mask, samples);
        assert_eq!(
            spans[0].end,
            30 * 256 + HANGOVER_HOPS * 256,
            "the end reaches one hangover into the silence"
        );
        let clipped = speech_spans(&[true; 40], 40 * 256 + 100);
        assert_eq!(
            clipped[0].end,
            40 * 256 + 100,
            "hangover is clamped to the samples that exist"
        );
    }

    #[test]
    fn a_start_is_the_first_true_hop_and_is_never_moved() {
        let mut mask = vec![false; 7];
        mask.extend(std::iter::repeat_n(true, 30));
        let spans = speech_spans(&mask, 100 * 256);
        assert_eq!(spans[0].start, 7 * 256, "a start is the detector's own hop");
    }

    fn pause(audio: &mut [f32], mask: &mut [bool], at: usize, hops: usize, level: f32) -> usize {
        let start = at / HOP_SAMPLES * HOP_SAMPLES;
        let quiet = level * PAUSE_LEVEL as f32 / 2.0;
        audio[start..start + hops * HOP_SAMPLES].fill(quiet);
        mask[start / HOP_SAMPLES..start / HOP_SAMPLES + hops].fill(false);
        (start / HOP_SAMPLES + hops / 2) * HOP_SAMPLES
    }

    #[test]
    fn a_pause_out_of_reach_is_not_taken() {
        const TONE: f32 = 0.5;
        let cut = Cut::SHIPPED;
        let aim = cut.aim_samples();
        let mut audio = vec![TONE; 2 * aim];
        let mut mask = vec![true; audio.len() / HOP_SAMPLES];
        let share = aim;
        let dip = (share + 4 * HOP_SAMPLES) / HOP_SAMPLES * HOP_SAMPLES;
        audio[dip..dip + HOP_SAMPLES].fill(0.0);
        pause(&mut audio, &mut mask, share + 2 * RATE as usize, 20, TONE);
        let cuts = chunks(
            vec![Span {
                start: 0,
                end: audio.len(),
            }],
            &audio,
            &mask,
        );
        assert_eq!(cuts.len(), 2, "two aims are two pieces");
        assert_eq!(
            cuts[0].end, dip,
            "the cut takes the dip in its half second, not the pause out of reach"
        );
    }

    #[test]
    fn spans_that_fit_a_chunk_are_returned_unchanged() {
        let audio = vec![0.1f32; 600_000];
        let exact = Span {
            start: 0,
            end: CUT_SECONDS * RATE as usize,
        };
        assert_eq!(
            chunks(vec![exact], &audio, &[]),
            vec![exact],
            "exactly one pass is left alone"
        );
        let shorter = Span {
            start: 1_000,
            end: 1_000 + CUT_SECONDS * RATE as usize,
        };
        assert_eq!(
            chunks(vec![shorter], &audio, &[]),
            vec![shorter],
            "a span under the limit is left alone"
        );
    }

    #[test]
    fn no_division_leaves_a_piece_past_the_bound() {
        let cut = Cut::SHIPPED;
        let longest = cut.longest_piece_samples();
        let mut audio = vec![0.0f32; 61 * RATE as usize];
        for (index, hop) in audio.chunks_mut(HOP_SAMPLES).enumerate() {
            hop.fill(0.15 + 0.8 * ((index * 37 % 11) as f32 / 10.0));
        }
        let mut mask = vec![true; audio.len() / HOP_SAMPLES];
        for at in (30..mask.len()).step_by(40) {
            let level = audio[at * HOP_SAMPLES];
            let quiet = level * PAUSE_LEVEL as f32 / 2.0;
            audio[at * HOP_SAMPLES..(at + 20) * HOP_SAMPLES].fill(quiet);
            mask[at..at + 20].fill(false);
        }
        for tenth in 1..=610 {
            let len = audio.len() * tenth / 610;
            let span = Span { start: 0, end: len };
            let pieces = divide(cut, span, &Hops::of(&audio[..len], mask.clone()));
            let mut at = 0;
            for piece in &pieces {
                assert_eq!(piece.start, at, "a {len}-sample span's pieces tile it");
                let piece_len = piece.end - piece.start;
                assert!(
                    piece_len <= longest,
                    "a {len}-sample span left a {piece_len}-sample piece, past {longest}"
                );
                if pieces.len() > 1 {
                    assert!(
                        piece_len >= MIN_CHUNK_SAMPLES,
                        "a {len}-sample span left a {piece_len}-sample fragment, under \
                         {MIN_CHUNK_SAMPLES}"
                    );
                }
                assert!(
                    rung_frames(frames_of(piece_len)).is_ok(),
                    "a {piece_len}-sample piece of a {len}-sample span has a rung"
                );
                at = piece.end;
            }
            assert_eq!(
                at, len,
                "the last piece of a {len}-sample span ends at its end"
            );
        }
    }

    #[test]
    fn each_region_takes_its_own_chunk() {
        let plan = tile_indexed(
            &[
                Span {
                    start: 0,
                    end: 4 * RATE as usize,
                },
                Span {
                    start: 4 * RATE as usize,
                    end: 5 * RATE as usize,
                },
            ],
            6 * RATE as usize,
        );
        for (span, index) in plan {
            match index {
                Some(0) => assert!(span.start == 0 && span.end == 4 * RATE as usize),
                Some(1) => assert!(span.start == 4 * RATE as usize),
                _ => assert!(span.end > 5 * RATE as usize, "the tail is background"),
            }
        }
    }

    #[test]
    fn regions_tile_the_input_without_a_hole_or_an_overlap() {
        for (cuts, samples) in [
            (Vec::new(), 1_000usize),
            (Vec::new(), 0),
            (
                vec![Span {
                    start: 200,
                    end: 400,
                }],
                1_000,
            ),
            (
                vec![
                    Span { start: 0, end: 100 },
                    Span {
                        start: 100,
                        end: 900,
                    },
                ],
                1_000,
            ),
            (
                vec![Span {
                    start: 0,
                    end: 1_000,
                }],
                1_000,
            ),
        ] {
            assert_tiling(&cuts, samples);
        }
        assert_eq!(
            tile(
                &[Span {
                    start: 200,
                    end: 400
                }],
                1_000
            ),
            vec![
                Span { start: 0, end: 200 },
                Span {
                    start: 200,
                    end: 400
                },
                Span {
                    start: 400,
                    end: 1_000
                },
            ],
            "background and speech alternate in order"
        );
        assert!(tile(&[], 0).is_empty(), "an empty input has no region");
    }

    #[test]
    fn every_mask_tiles_its_input_exactly() {
        use rand::rngs::StdRng;
        use rand::{Rng as _, SeedableRng as _};

        let mut rng = StdRng::seed_from_u64(0x5eed_1234_abcd_0001);
        let audio = vec![0.0f32; 1_500_000];
        for case in 0..200 {
            let samples = rng.random_range(0..=1_500_000usize);
            let mask: Vec<bool> = (0..samples.div_ceil(256))
                .map(|_| rng.random_ratio(9, 10))
                .collect();
            let cuts = chunks(speech_spans(&mask, samples), &audio, &mask);
            assert!(
                cuts.iter().all(|c| c.start < c.end && c.end <= samples),
                "case {case}: every chunk lies inside the input with a positive length"
            );
            assert_tiling(&cuts, samples);
        }
    }

    #[test]
    fn an_empty_transcript_is_no_speech_and_not_distrusted() {
        for text in ["", "   ", "\n\t ", ".", "。", " — ", "..."] {
            assert!(
                guard(Cut::SHIPPED, text, 1.0) == Outcome::Silent,
                "an empty transcript is the model's own no-speech"
            );
        }
    }

    #[test]
    fn a_repeated_gram_is_refused() {
        assert!(
            guard(Cut::SHIPPED, "la la la la la la la", 2.0)
                == Outcome::Refused(Refusal::RepeatGram),
            "a four-word gram four times over is a loop"
        );
    }

    #[test]
    fn one_word_written_thirteen_times_is_refused() {
        assert!(
            guard(Cut::SHIPPED, &"word ".repeat(13), 5.0) == Outcome::Refused(Refusal::WordRun),
            "a run of 13 words is a loop"
        );
    }

    #[test]
    fn density_refuses_text_that_outruns_its_audio() {
        let text = "the meeting starts in ten minutes tod";
        assert!(
            guard(Cut::SHIPPED, text, 0.5) == Outcome::Refused(Refusal::Density),
            "38 characters in 0.5 s is 76 per second"
        );
        assert!(
            guard(Cut::SHIPPED, text, 3.0) == Outcome::Read,
            "the same 38 characters over 3 s are 12.7 per second, and eight words is a sentence"
        );
    }

    fn region(start: usize, end: usize, text: Option<&str>, label: Option<&str>) -> Region {
        Region {
            start,
            end,
            read: text.is_some(),
            text: text.map(str::to_string),
            label: label.map(str::to_string),
        }
    }

    #[test]
    fn adjacent_textless_regions_with_one_label_collapse() {
        let merged = merge(vec![
            region(0, 100, None, Some("Music")),
            region(100, 200, None, Some("Music")),
            region(200, 300, None, Some("Speech")),
        ]);
        assert_eq!(
            merged,
            vec![
                region(0, 200, None, Some("Music")),
                region(200, 300, None, Some("Speech")),
            ],
            "a run of one label is one region, and the next label still splits it"
        );
    }

    #[test]
    fn two_labels_do_not_collapse() {
        let merged = merge(vec![
            region(0, 100, None, Some("Music")),
            region(100, 200, None, Some("Singing")),
        ]);
        assert_eq!(
            merged.len(),
            2,
            "two different labels are two answers and stay two regions"
        );
        assert_eq!(
            merged[1].start, 100,
            "the second region keeps its own start"
        );
    }

    #[test]
    fn a_region_with_text_never_collapses() {
        let merged = merge(vec![
            region(0, 100, None, Some("Music")),
            region(100, 200, Some("hello"), None),
            region(200, 300, None, Some("Music")),
        ]);
        assert_eq!(
            merged.len(),
            3,
            "a transcript is a boundary a merge may not cross"
        );
        assert_eq!(
            merged[1].text.as_deref(),
            Some("hello"),
            "the transcript is untouched by the merge"
        );
    }

    #[test]
    fn the_time_base_scales_sixteen_kilohertz_boundaries_three_fold() {
        let regions = vec![
            region(0, 100, None, Some("Music")),
            region(100, 1_000, Some("hello"), None),
            region(1_000, 16_000, None, Some("Speech")),
        ];
        let out = retime(regions, 48_000, 48_000);
        assert_eq!(out.len(), 3, "three regions in, three regions out");
        assert_eq!(out[0].start, 0, "the first region starts at 0");
        assert_eq!(
            out.last().map(|r| r.end),
            Some(48_000),
            "the last region ends at the input's own length"
        );
        assert_eq!(
            out[1].start, 300,
            "a boundary is three samples of 48 kHz for one of 16 kHz"
        );
        assert_eq!(out[1].end, 3_000, "and the end scales the same way");
        assert_eq!(out[2].end, 48_000, "16 s of 16 kHz is 48 s of 48 kHz");
    }

    #[test]
    fn the_untouched_path_reads_its_own_length_and_refuses_past_the_table() {
        let rows = 1_500;
        assert_eq!(
            untouched_frames(14_890 * 16, rows).unwrap(),
            1_489,
            "14.89 s is its own frame count, and no rung"
        );
        assert_eq!(
            untouched_frames(1_489 * graphs::MEL_HOP + 1, rows).unwrap(),
            1_490,
            "a partial hop is read as silence rather than dropped"
        );
        assert_eq!(
            untouched_frames(12_000 * graphs::MEL_HOP, rows).unwrap(),
            12_000,
            "1500 rows of eight frames each is the last pass the table holds"
        );
        let refused = untouched_frames(12_000 * graphs::MEL_HOP + 1, rows).unwrap_err();
        let message = format!("{refused:#}");
        assert!(
            message.contains("120.00 s") && message.contains("1500-row"),
            "the refusal names the limit: {message}"
        );
    }
}
