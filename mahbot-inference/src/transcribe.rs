// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! "Transcribe any audio": where the speech is, how a long recording is cut into
//! recognition chunks, which regions tile the input, which transcripts are readings of
//! the audio rather than the model's placeholders — and the model-backed call that runs
//! the detector, the tagger and the recogniser over that plan.
//!
//! The plan is pure. The span builder takes the detector's per-hop mask as an
//! argument, the cut takes the audio and that mask to find a pause near it, and the
//! guard takes the region's own duration — so it is testable on a machine with no
//! models and no audio. [`Transcriber`] wires the recogniser and the tagger to the
//! plan, and `read_whole` is the same plan without the spans and the tagger: the
//! input cut and read piece by piece, which is what the one-shot listening path
//! answers with. One call over one input returns the regions tiling it exactly, or an
//! error saying why the call could not finish. The dependency runs both ways on
//! purpose: [`crate::listen`] owns the recogniser, and what decides whether a pass's
//! words stand — the cut and the guards — belongs to the plan, so that is where
//! `listen::recognise` comes for it.
//!
//! The rules are deliberately asymmetric. A start is the detector's own hop and
//! is never moved: conditioning and hangover may not shift where speech begins.
//! An end reaches into the silence after it, clamped to the next run and to the
//! input. A transcript the guards refuse is not returned at all: it is the model's
//! placeholder or a loop, not a reading of the audio, and the region says so with
//! its label and `read = false` rather than handing a caller words nobody said.
//!
//! It does establish one thing about a transcript's content — its language, decided once
//! from the pieces' own verdicts and held for the whole recording (`read_pieces`). What
//! the guards do not establish is anything about the words: loops, density and
//! placeholders, not wrong words. The pinned music pool the music check reads lives in
//! [`crate::music`], not in this surface.
//!
//! # The untouched path
//!
//! [`Transcriber::transcribe_untouched`] is the measurement's third arrangement and nothing the
//! product calls: one recording, read once, whole, with the audio handed to the recogniser as it
//! arrives — no peak conditioning, no recogniser level, no detector, no cut — and with the encoder
//! reading it at its own frame count instead of at a rung of [`FRAME_RUNGS`]. It answers what the
//! model scores on this material when nothing is done to the audio, which no take on the shipped
//! path can. It is not the reference implementation's own path either: that chunks its front end
//! and windows its attention, and this reads the recording at its natural length through the
//! encoder the product ships.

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

// ── the plan ────────────────────────────────────────────────────────

/// The analysis rate of every model in this crate — [`listen::SAMPLE_RATE`]'s,
/// not a second copy of it.
pub const RATE: u32 = listen::SAMPLE_RATE;
/// A speech run shorter than this (0.4 s) is not worth a recognition pass.
pub const MIN_SPEECH_HOPS: usize = 25;
/// A gap shorter than this (0.8 s) inside a run is a pause, not a region boundary.
pub const MERGE_GAP_HOPS: usize = 50;
/// How far a run's end reaches into the silence that follows it (0.4 s), so the
/// last phoneme is inside the chunk.
pub const HANGOVER_HOPS: usize = 25;
/// The frame counts a chunk's graphs are compiled at, in the encoder's own frames
/// (eight per audio token). A chunk is padded up to the next rung and no further, so
/// the graphs a transcription compiles come from this closed set and each rung's
/// compile serves every chunk of the rung — a chunk's exact length is not a shape.
///
/// The padding is silence past the end of the piece: it cannot move a word, and the
/// measure that keeps it honest is the reading itself — every product call runs with it
/// in place. The top rung is above the longest piece a cut can leave
/// (`Cut::longest_piece_samples` is capped at it), so no piece is ever truncated to fit.
///
/// The product's own pieces reach the 640-frame rung — the aim plus two half-second allowances,
/// the bound `Cut::longest_piece_samples` is derived from and not the 1.5 s a cut may search for
/// a pause, 6.02 s or 602 frames, padded to that rung — and the shorter rungs serve the pieces a
/// division leaves shorter than that. A rung no call reaches is never compiled: 768 is kept for
/// the accuracy measurement's longer aims, and as the cap `Cut::longest_piece_samples` is held to.
pub const FRAME_RUNGS: [usize; 6] = [128, 256, 384, 512, 640, 768];
/// The length every cut aims at, in seconds: a stretch of speech longer than it is divided into
/// the **fewest equal pieces whose even share respects it**, so pieces are typically shorter than
/// the aim — the shipped row's medians are 0.58–0.68 of it — and a cut moves a share by up to
/// [`PAUSE_REACH_HOPS`] each way, so a piece can run past the aim, up to the bound
/// `Cut::longest_piece_samples` holds it to (6.02 s at a 5 s aim) and no further. That is why
/// the accuracy measurement reports the median piece beside every arm, per source: the aim
/// bounds the share, not the piece.
///
/// The aim is chosen for accuracy across the measured sources with real voice messages first,
/// inside the 4–5 s band the product holds it to. The sweep read one second at a time from the
/// 7 s the tree shipped down to 1 s, each arm with the filler guard scaled to its own aim, the
/// shipped cut first. Each cell is that source's **median piece** and its wrong-word count; the
/// counts are per source and never pooled:
///
/// | arm | voice messages (726) | far field (424) |
/// |---|---|---|
/// | 7 s, one-sided | 4.1 s · 127 | 3.0 s · 149 |
/// | 7 s, two-sided | 4.2 s · 114 | 3.0 s · 149 |
/// | 6 s, one-sided | 3.6 s · 132 | 3.0 s · 151 |
/// | 6 s, two-sided | 3.6 s · 118 | 3.0 s · 145 |
/// | 5 s, one-sided | 3.4 s · 123 | 2.9 s · 150 |
/// | **5 s, two-sided (shipped)** | **3.4 s · 113** | **2.9 s · 139** |
/// | 4 s, one-sided | 2.9 s · 125 | 2.6 s · 151 |
/// | 4 s, two-sided | 2.9 s · 130 | 2.7 s · 132 |
/// | 3 s, one-sided | 2.3 s · 130 | 2.2 s · 141 |
/// | 3 s, two-sided | 2.4 s · 144 | 2.3 s · 127 |
/// | 2 s, one-sided | 1.7 s · 176 | 1.5 s · 168 |
/// | 2 s, two-sided | 1.8 s · 156 | 1.7 s · 144 |
/// | 1 s, one-sided | 0.8 s · 372 | 0.8 s · 264 |
/// | 1 s, two-sided | 1.0 s · 324 | 1.0 s · 219 |
///
/// Every median is at or below its aim, which is what the aim bounding the share means (the
/// 1 s arm's voice-message cell prints 1.0 s because the median rounds up to it). The far
/// field's clips are mostly under the 5–7 s aims — their median is 3.39 s — so most come
/// back whole, and the ten of 63 longer than 5 s (two longer than 7 s, the longest 14.89 s)
/// are cut. Its median piece is 2.9 s there, below the clips' own median because a piece is
/// the clip's speech rather than the clip; from 4 s down the aim cuts more of them, and the
/// two-sided cut's median falls from 2.7 s at 4 s to 1.0 s at 1 s.
///
/// Inside the band the sources disagree: the voice-message set reads best at 5 s (113, against
/// 130 at 4 s), while the far field keeps falling to 3 s (127, against 132 at 4 s and 139 at
/// 5 s) — below the band, where the voice-message set is 31 words worse (144 against 113). The
/// shipped value is the voice-message set's best length — the realistic material the product is
/// for — so the band's other end costs that set 17 words. The band is the product's bound, not a
/// measured optimum, and what it costs is stated rather than hidden.
///
/// **The table is measured under the pause rule** (`divide`), and the rule the tree shipped
/// before it — the quietest hop in the half second — runs beside it at the shipped aim;
/// `divide`'s note states both counts, what each rule costs per source and the cut-quality count
/// behind it. Only arms of one table compare with each other.
///
/// Every row is today's division at its own aim, so the rows compare with each other; the
/// division that reads a stretch 1.5 aims long as one piece was measured and not taken, and
/// `divide`'s note states that comparison.
///
/// The 7 s the tree shipped was not an accuracy or a speed reading: it was the longest whole
/// second the ladder's top rung admitted, and the transcript is the product's first duty, so
/// the aim follows the count. `tests/transcript_accuracy.rs` is the measurement.
///
/// The cost is measured, not assumed: the 7 s → 5 s aim took `STAND.md`'s 318 s row from 19.51 s
/// cold and 18.86 s warm to 21.73 s / 20.86 s in the take that measured it — about a tenth more on
/// both columns, not the share the piece count suggests, because the encoder is
/// padding-dominated and the pieces decode in batches.
pub const CUT_SECONDS: usize = 5;
/// How far a cut may move a piece's even share when it finds no pause (0.5 s): back from the
/// share always, and past it when [`CUT_TWO_SIDED`] is set. This constant is both the fallback
/// search's half width and the allowance `Cut::longest_piece_samples` is derived from, which is
/// why the pause search is a constant of its own: [`PAUSE_REACH_HOPS`] may reach further without
/// moving the longest piece a cut can leave.
pub const CUT_WINDOW_HOPS: usize = 32;
/// How far a cut may look for a pause, either side of a piece's even share (1.5 s). The search
/// reaches past the share when [`CUT_TWO_SIDED`] is set, exactly as the fallback window does,
/// and a piece is still held to `Cut::longest_piece_samples` by the clamps in `divide`: a
/// wider search moves where the cut lands, never how long a piece may be.
pub const PAUSE_REACH_HOPS: usize = 96;
/// The shortest run of quiet hops that is a pause (208 ms: the 200 ms floor rounded up to the
/// detector's own 256-sample grid; it resolves nothing below about 64 ms in any case).
pub const PAUSE_MIN_HOPS: usize = 13;
/// A pause hop's energy as a fraction of its span's own speech level (−20 dB): below it the hop
/// is silence rather than a word. Measured against the span, not the input: one input may hold a
/// loud passage and a quiet one, and an absolute level would call the quiet span's every hop
/// silence — a pause across the whole of it.
pub const PAUSE_LEVEL: f64 = 0.1;
/// Whether the window reaches past a piece's even share as well as back from it. Two-sided, the
/// cut finds a pause in either direction, and a piece may run past its share by the reach on
/// either side (still inside `Cut::longest_piece_samples`).
///
/// The shape is chosen by the same measurement the aim is: [`CUT_SECONDS`]' table carries both
/// shapes at every aim. Two-sided is better on every measured source at 5 s and better or level
/// on the far field at every aim. It is worse on the voice-message set at 4 s (125 → 130) and
/// 3 s (130 → 144).
pub const CUT_TWO_SIDED: bool = true;

/// The cut and the text guards one recognition call runs.
///
/// The product has one cut — [`Cut::SHIPPED`] — and every recording is read by it. The type
/// exists so the accuracy measurement (`tests/transcript_accuracy.rs`) can read one recording
/// at several aims, window shapes and rules and compare the counts; nothing in the product
/// chooses a cut per recording, speaker or language. Hidden from the crate's public
/// documentation: it is the measurement's hook, not the product's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub struct Cut {
    /// The length every cut aims at, in seconds.
    aim_seconds: usize,
    /// Whether the window reaches past a piece's even share as well as back from it.
    two_sided: bool,
    /// How the hop a piece ends on is chosen.
    rule: Rule,
}

/// How a cut chooses the hop a piece ends on. Private: [`Cut::quietest_at`] is the only way to
/// ask for anything but the shipped rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rule {
    /// The shipped rule: the middle of the pause nearest a piece's even share, and the quietest
    /// hop in the half second when no pause is in reach ([`divide`] states both).
    Pause,
    /// The rule [`Rule::Pause`] replaced, kept so the measurement counts both on one tree: the
    /// quietest hop in the half second around the share, whether it is a pause or a dip inside
    /// a word.
    Quietest,
}

impl Cut {
    /// The cut every product call runs: the constants above, and no other.
    pub const SHIPPED: Cut = Cut::at(CUT_SECONDS, CUT_TWO_SIDED);

    /// A cut at `aim_seconds` with the given window shape, under the shipped rule — the
    /// measurement's arms.
    ///
    /// # Panics
    /// On an aim of zero seconds: a span is divided by the aim, and there are no zero-second
    /// pieces to divide it into.
    #[must_use]
    pub const fn at(aim_seconds: usize, two_sided: bool) -> Self {
        Cut::with(aim_seconds, two_sided, Rule::Pause)
    }

    /// The same cut under the rule the tree shipped before it — the quietest hop in the half
    /// second around the share, pause or not: the measurement's "before" arm, so the two are
    /// counted on the same audio and the same tree.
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

    /// The length a cut aims at, in samples.
    #[must_use]
    pub(crate) const fn aim_samples(self) -> usize {
        self.aim_seconds * RATE as usize
    }

    /// How far a cut looks either side of a piece's even share, in hops: the pause reach for
    /// the shipped rule, and the window [`Cut::longest_piece_samples`] is derived from for the
    /// rule that has no pause to look for.
    const fn reach_hops(self) -> usize {
        match self.rule {
            Rule::Pause => PAUSE_REACH_HOPS,
            Rule::Quietest => CUT_WINDOW_HOPS,
        }
    }

    /// An upper bound on the longest piece a cut can leave, in samples: the aim plus two
    /// [`CUT_WINDOW_HOPS`] allowances, the two-sided cut's bound and one allowance more than a
    /// one-sided cut's, capped at the top of the ladder so the cut respects it rather than
    /// widens it. [`divide`] clamps every cut to it, so no piece passes it however far the cut
    /// searched for its pause.
    #[must_use]
    pub(crate) const fn longest_piece_samples(self) -> usize {
        let longest = self.aim_samples() + 2 * CUT_WINDOW_HOPS * HOP_SAMPLES;
        let ladder = FRAME_RUNGS[FRAME_RUNGS.len() - 1] * crate::graphs::MEL_HOP;
        if longest < ladder { longest } else { ladder }
    }
}

/// The shipped aim is one the ladder serves: a longer one would be capped at the top rung,
/// and every piece would come out shorter than the aim the constant names.
const _: () = assert!(
    Cut::SHIPPED.aim_samples() / crate::graphs::MEL_HOP <= FRAME_RUNGS[FRAME_RUNGS.len() - 1]
);

const HOP_SAMPLES: usize = crate::vad::HOP_LENGTH;

/// One second at [`RATE`]: the input below which the mask is not worth a thread. The
/// mask is ~0.26 ms per second of audio and a spawn is a few hundredths of a
/// millisecond, so on a very short input the thread is a material share of the work it
/// would hide; the caller runs it inline there instead.
const MASK_OVERLAP_SAMPLES: usize = RATE as usize;

/// The stack the mask thread is given, and all it reserves beside the three buffers
/// [`Transcriber::need`] counts: `mask_of`'s detector (~8 KiB of `earshot` state) and its
/// hop frame live on it, and the loop over hops recurses nowhere. Small on purpose, so
/// the recognition call's ceiling can count the reservation rather than the platform's
/// 2 MiB default.
const MASK_STACK_BYTES: usize = 128 * 1024;

/// The gain the detector's input gets on top of the conditioning: the detector reads best at this
/// level, measured on the far-field clips. The input peaks at three times full scale here, so
/// [`vad::speech_mask`] clamps the loudest samples while the rest of the signal reaches the
/// detector's range; whether the clamp is what helps is a guess, not a measurement.
const DETECTOR_GAIN: f32 = 3.0;

/// The detector's operating point: the level its input is lifted to and the score at or above
/// which a hop is speech. [`Detector::SHIPPED`] is the product's; the threshold is also the
/// measurement's to vary (`vad::speech_mask_at`), while no caller today varies the gain — it is
/// [`DETECTOR_GAIN`], and no switch selects another.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct Detector {
    /// At or above this `earshot` score a hop is speech.
    pub threshold: f32,
    /// The gain the detector's copy of the audio gets on top of the conditioning.
    pub gain: f32,
}

impl Detector {
    /// The product's operating point: [`vad::VAD_THRESHOLD`] and [`DETECTOR_GAIN`].
    pub const SHIPPED: Self = Self {
        threshold: vad::VAD_THRESHOLD,
        gain: DETECTOR_GAIN,
    };
}

/// The gain the recogniser's pieces get on top of the conditioning: the level the model reads at.
/// A gain is a constant offset on the log-mel ([`graphs::MelStage`] describes the front end): the
/// front end takes the power spectrum, so a gain of `g` shifts every bin by `log10(g)/2` of the
/// two units its `max − 8` clamp spans — 0.24 at three, and on the quietest far-field clip the
/// conditioning adds six times as much again, 1.68 of the two units in all — and nothing
/// normalises it away. Applied to the piece alone, after the plan's boundaries are fixed, so it
/// moves no mark.
///
/// **Chosen by a sweep**, not inherited: the wrong-word count per source against this gain, with
/// the conditioning, [`DETECTOR_GAIN`], the cut rule and the guards held where they ship, on the
/// graphics path. The count is an integer from a fixed decode on fixed material, so one word
/// between two points is a real difference. The conditioning has already brought every input's
/// peak to full scale, so at the recording level the sweep is one uniform offset over the whole
/// set — the far field's preference below is the model's, not a spread of input levels. Per
/// source, never pooled (`tests/transcript_accuracy.rs` is the measurement):
///
/// | gain | voice messages (726) | far field (424) |
/// |---|---|---|
/// | 0.5 | 128 | 152 |
/// | 0.75 | 125 | 150 |
/// | 1 | 133 | 149 |
/// | 1.25 | 132 | 141 |
/// | 1.5 | 123 | 147 |
/// | 1.75 | 121 | 151 |
/// | 2 | 115 | 154 |
/// | 2.25 | 114 | 147 |
/// | 2.5 | 112 | 145 |
/// | 2.75 | 113 | 143 |
/// | 2.875 | 112 | 140 |
/// | **3 (shipped)** | **113** | **139** |
/// | 3.125 | 115 | 141 |
/// | 3.25 | 116 | 144 |
/// | 3.375 | 114 | 143 |
/// | 3.5 | 116 | 144 |
/// | 4 | 116 | 153 |
/// | 5 | 111 | 150 |
/// | 6 | 109 | 159 |
/// | 8 | 112 | 175 |
/// | 10 | 115 | 177 |
/// | 12 | 112 | 199 |
/// | 16 | 113 | 194 |
///
/// The far field is the sensitive source and its minimum is here, bracketed at 2.875 and 3.125.
/// The voice-message set is flat around it but has a minimum of its own further out, four words
/// below three at 6 — where the far field is twenty words worse. No other point keeps both
/// sources at or below the shipped counts, and without the recogniser gain the counts are 133 and
/// 149 — twenty voice-message and ten far-field words worse than here.
///
/// **Set per recording, not per piece.** A piece is lifted by its recording's own peak, so a piece
/// quieter than its recording reads below the level above. Bringing each piece's own peak to the
/// same level instead was measured at eight of the sweep's gains, bracketing three:
///
/// | gain | voice messages, per recording → per piece | far field, per recording → per piece |
/// |---|---|---|
/// | 1.25 | 132 → 131 | 141 → 138 |
/// | 2.5 | 112 → 112 | 145 → 145 |
/// | 2.75 | 113 → 116 | 143 → 142 |
/// | **3 (shipped)** | **113 → 115** | **139 → 139** |
/// | 3.5 | 116 → 115 | 144 → 145 |
/// | 4 | 116 → 112 | 153 → 158 |
/// | 5 | 111 → 105 | 150 → 158 |
/// | 6 | 109 → 102 | 159 → 160 |
///
/// The two policies stay within three words of each other on both sources at every tabulated
/// point from 1.25 to 3.5, and the shipped point is two voice words worse under per-piece for the
/// same far field. Above it they trade: 4 to 6 reads the voice messages 4–7 words better and the
/// far field up to 8 words worse. Per-piece is ahead on both only at 1.25, by one word and three.
///
/// On the pinned 318 s recording both policies tile the input into 90 regions and read 70 of
/// them; a level per piece moves 14 of 692 words and no region boundary, and the 70 pieces it
/// lifts peak between 0.44 and 0.985 once the recording's own conditioning has run. No published
/// text exists to say which reading is closer.
///
/// The measurement changed nothing: a level per piece does not beat the shipped value, and the
/// tree keeps this one with no switch, arm or variable selecting another.
#[doc(hidden)]
pub const RECOGNISER_GAIN: f32 = 3.0;

/// The gain the conditioning applies to `samples`: the input's own peak brought to full scale,
/// and nothing for a silent input. One scalar over the samples it is given, so applying it once
/// over a whole input is time-preserving and moves no mark in it.
///
/// One peak for every input — attenuating a loud one as well as lifting a quiet one — because the
/// level the audio arrives at is an input to the reading ([`RECOGNISER_GAIN`]): the model reads at
/// one level, so every input is brought to it rather than left at its own.
fn gain(samples: &[f32]) -> f32 {
    let peak = samples.iter().fold(0f32, |m, v| m.max(v.abs()));
    if peak > 0.0 { 1.0 / peak } else { 1.0 }
}

/// One input's per-hop speech mask, on a detector of its own: what the mask thread runs
/// and what the calling thread runs when there is no thread or no need for one.
fn mask_of(audio: &[f32], detector: Detector) -> Vec<bool> {
    vad::speech_mask_at(
        audio,
        &mut earshot::Detector::default(),
        detector.gain,
        detector.threshold,
    )
}

/// Scales `samples` in place by `by`.
fn scaled(samples: &mut [f32], by: f32) {
    samples.iter_mut().for_each(|value| *value *= by);
}

/// The one conditioning an input gets before a cut reads it: a single gain over the whole input
/// ([`gain`]), so every mark the plan finds stays where it is. Nothing is trimmed and nothing is
/// dropped — a trim would move every boundary in the file. Copies the input only when the gain
/// is not 1.0, and returns the gain it applied.
fn condition(audio: &mut Cow<'_, [f32]>) -> f32 {
    let by = gain(audio);
    if by != 1.0 {
        scaled(audio.to_mut(), by);
    }
    by
}

/// The gain the untouched path applies to the audio it is handed: the peak divided out only when
/// it is past full scale, and nothing otherwise — what arrives is what the encoder reads, at the
/// level it arrived at. No conditioning, no level of the tree's own ([`RECOGNISER_GAIN`]).
fn untouched_gain(samples: &[f32]) -> f32 {
    let peak = samples.iter().fold(0f32, |m, v| m.max(v.abs()));
    if peak > 1.0 { 1.0 / peak } else { 1.0 }
}

/// A span of the analysed input, in samples.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Span {
    start: usize,
    end: usize,
}

/// The speech spans a per-hop detector mask marks, in samples.
///
/// Runs of consecutive `true` hops are merged across gaps shorter than
/// `MERGE_GAP_HOPS`, runs shorter than `MIN_SPEECH_HOPS` are dropped, and each
/// surviving run's end reaches `HANGOVER_HOPS` into the silence after it —
/// clamped to the next run's start and to `samples`. A start boundary is the
/// detector's own hop and is never moved: conditioning and hangover may not shift
/// where speech begins.
fn speech_spans(mask: &[bool], samples: usize) -> Vec<Span> {
    // Every maximal run of `true` hops, as half-open hop ranges.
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
    // A short gap is a pause inside one utterance, not a region boundary.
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
    // A run has to be long enough to be worth a pass; the filter runs after the
    // merge, so a burst broken by small pauses is judged as the whole it is.
    let kept: Vec<(usize, usize)> = merged
        .into_iter()
        .filter(|(start, end)| end - start >= MIN_SPEECH_HOPS)
        .collect();
    let mut spans = Vec::with_capacity(kept.len());
    for (i, &(start, end)) in kept.iter().enumerate() {
        let start = start * HOP_SAMPLES;
        // A run that begins at or past the end of the analysed input describes
        // audio the caller does not have; it is not a span of it.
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

/// The shortest piece a cut may leave, in samples (0.4 s — the shortest run
/// segmentation keeps at all): a span cut into pass-length pieces can otherwise end
/// on a 0.2 s fragment that is inside the hangover and near-silent, which is not a
/// piece of speech and must not be reported as one.
pub const MIN_CHUNK_SAMPLES: usize = MIN_SPEECH_HOPS * HOP_SAMPLES;

/// The per-hop energy of one input, and the detector's mask beside it: what a cut reads to tell
/// a pause from a dip inside a word. Built once per input — one pass over the audio — and read
/// by every cut of every span.
struct Hops {
    /// The RMS of each whole hop, on the detector's own grid: entry `h` is the hop that starts
    /// at `h * HOP_SAMPLES`.
    rms: Vec<f64>,
    /// The detector's per-hop answer, [`crate::vad::speech_mask`]'s.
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

    /// Whether `sample` lands on speech: a hop within [`CUT_EDGE_HOPS`] of it is one the detector
    /// marks and whose energy reaches [`PAUSE_LEVEL`] of `level`, its span's own speech level
    /// ([`Hops::level`]) — the threshold [`nearest_pause`] reads. This is the cut-quality metric's
    /// whole definition: a cut in a pause is further than two hops from any word, and one in a stop
    /// closure is not.
    fn on_speech(&self, sample: usize, level: f64) -> bool {
        let floor = level * PAUSE_LEVEL;
        let hop = sample / HOP_SAMPLES;
        (hop.saturating_sub(CUT_EDGE_HOPS)..=hop + CUT_EDGE_HOPS)
            .any(|h| self.speech(h) && self.energy(h) >= floor)
    }

    /// The span's own speech level: the median hop energy over the hops the detector marks
    /// speech in it, so a quiet passage is measured against itself rather than against the
    /// recording's loudest minute. A span with no speech hop falls back to all of them.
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

/// **A pause**, defined once and read by every cut: a maximal run of at least [`PAUSE_MIN_HOPS`]
/// hops that the detector does not mark speech and whose energy stays below [`PAUSE_LEVEL`] of
/// the span's own speech level ([`Hops::level`]). All three are needed. The length is what rules
/// out a stop closure inside a word (30–80 ms, and deeper than any gap between words); the energy
/// is what rules out speech that is merely quiet; and the mask is what keeps a stretch the
/// detector hears as speech — a low voiced passage, the hangover after a word — from being read
/// as silence. Dropping the mask alone moves the measured clips' cuts back onto speech.
///
/// The hop `nearest_pause` returns is the run's **middle**, the hop furthest from speech on both
/// sides, so a piece boundary in a pause loses neither the word before it nor the one after. A run
/// is at least [`PAUSE_MIN_HOPS`] long, so its middle is at least six hops past the window's
/// start, and a cut never falls below the `lo` the caller clamped the piece bound with.
fn nearest_pause(hops: &Hops, level: f64, target: usize, lo: usize, hi: usize) -> Option<usize> {
    let floor = level * PAUSE_LEVEL;
    let target = target / HOP_SAMPLES;
    // The last hop the input has, and the last one the window reaches.
    let last = hops.rms.len().checked_sub(1)?.min(hi / HOP_SAMPLES);
    // The distance of the nearest middle seen so far, and that middle: the first pause wins a
    // tie, so two runs equally close to the share do not make the cut depend on scan order.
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

/// `span` divided into the **fewest whole equal pieces the aim allows** — every even share is at
/// most the aim, so a stretch of 1.1 aims is two pieces of 0.55, not one of 1.1 — and each cut
/// lands in the **middle of the pause nearest that share** within [`PAUSE_REACH_HOPS`] either
/// side of it (past it too when [`CUT_TWO_SIDED`] is set), so a cut sits in a silence and not in
/// a word, and the span's trailing silence never becomes a piece of its own. When no pause is in
/// reach the cut falls back to the quietest hop in the half second around the share
/// ([`CUT_WINDOW_HOPS`]) — the rule the tree shipped everywhere, kept for the places speech does
/// not pause.
///
/// **Why not the quietest hop everywhere.** In speech the quietest hop is almost never a pause:
/// it is a stop closure inside a word, deeper than any gap between words. Cutting there tears a
/// word across two pieces, and a torn word is lost twice. [`Plan::quality`] carries how many cuts
/// land on speech ([`Hops::on_speech`]), and the count per source, at the shipped aim and shape and
/// on the same audio, is:
///
/// | source | quietest hop | pause |
/// |---|---|---|
/// | the stand's 318 s recording (51) | 16 | 8 |
/// | the voice-message clips (34) | 23 | 23 |
/// | the far-field clips (7) | 6 | 5 |
///
/// The long recording is what this moves; the voice-message set holds few clean pauses to find —
/// the detector's own threefold gain marks its pauses as speech often enough that the fallback
/// finds every cut — and the far-field set is barely cut at all, so its seven cuts are a
/// regression guard that constrains almost nothing.
///
/// **The product's measure is the wrong words**, and [`CUT_SECONDS`]' table is where they are
/// counted per source. At the shipped configuration, under the two rules on the same audio, they
/// are a wash: the voice-message clips 111 → 113 (two more of 726) and the far-field clips 140 →
/// 139 (one fewer of 424) — the measured clips are barely cut, so their count cannot choose
/// between the rules. What the rule rests on is where the cuts land: the table above, and its
/// long-recording row in particular, where the cuts on speech halve (16 → 8), together with the
/// piece lengths that row leaves (**What the rule costs**, below).
///
/// The aim is **the most a share may be, not the length a piece is**: a cut moves the share by up
/// to the reach, so a piece lands shorter than the aim, or past it up to
/// [`Cut::longest_piece_samples`]; [`CUT_SECONDS`]' table reports each source's median piece
/// beside its count.
///
/// **The division that was not taken**: cutting a stretch into as many whole pieces as the aim
/// fits into it, so that a stretch 1.5 aims long is read as one piece, was measured at the shipped
/// aim with the guard held at its aim and under the rule this one replaced — 169 / 178 wrong
/// words on the voice-message set and the far field, where dividing by the aim read 128 / 171,
/// worse on both by 41 and 7 words (the figures are from the conditioning the tree carried before
/// the lift was brought to one level for every input). Longer pieces are not better readings, so a
/// share stays at most the aim.
///
/// Equal shares are kept, because what they replaced — a run of full pieces and a short
/// remainder — was answered with nothing. No piece passes [`Cut::longest_piece_samples`]: each
/// cut is clamped to what the pieces still to come can serve, so neither the piece a cut ends
/// nor the tail after it overruns it, however far the cut looked for its pause.
/// `tests/transcript_accuracy.rs` is the count.
///
/// **What the rule costs.** The pinned 318 s recording read under both rules in one process
/// ([`Cut::quietest_at`] is the arm, `Cut::SHIPPED` the product's) puts the pause rule's median
/// 0.34 s longer — 22.83 s against 22.49 s over four paired rounds whose pairs straddle zero. The
/// mechanism is the piece mix: a cut in a pause leaves pieces nearer the aim, and so more of them
/// at the 640-frame rung, which is the padding the encoder pays; `MAHBOT_PHASE_SPLIT`'s rung census
/// prints the count. A take's own row moves by more than this with no code of its own changed, so
/// `STAND.md` alone does not attribute it.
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
        // The even share, and the pause nearest it. The window is clamped to what the pieces
        // still to come can serve: this piece may not pass the longest, and the stretch left
        // after it may not need more pieces than remain.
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
                // No pause in reach: the quietest hop of the half second around the share,
                // which is the rule the tree shipped everywhere.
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

/// The first hop in `[lo, hi]` with the lowest energy, on the detector's own
/// 256-sample grid. `None` when the range holds no whole hop inside the input.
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

/// One input's cut plan: the detector's mask and the per-hop energy beside it, the speech spans
/// they mark, and the pieces `cut` divides those spans into. The reading path
/// ([`CutPlan::with_mask`]), the one-shot path ([`CutPlan::whole`]) and the measurement
/// ([`plan`]) all plan through here, so the count cannot disagree with the cuts a call makes.
struct CutPlan {
    hops: Hops,
    spans: Vec<Span>,
    pieces: Vec<Span>,
}

impl CutPlan {
    /// The plan of `audio`, whose mask the caller already has: the reading path overlaps the
    /// detector with the tagger's windows and brings its own, having conditioned the input first
    /// ([`condition`]) because the detector's per-hop answer can move with the level;
    /// `read_whole` conditions the audio it is given and so plans that.
    fn with_mask(audio: &[f32], mask: Vec<bool>, cut: Cut) -> Self {
        let spans = speech_spans(&mask, audio.len());
        Self::with_spans(audio, mask, spans, cut)
    }

    /// The plan of `audio` read as one stretch rather than as the detector's spans: the one-shot
    /// path has no spans to divide (`read_whole`), so its pieces divide the input itself and its
    /// pause is measured against the whole input's own speech level.
    fn whole(audio: &[f32], cut: Cut) -> Self {
        let mask = mask_of(audio, Detector::SHIPPED);
        let spans = vec![Span {
            start: 0,
            end: audio.len(),
        }];
        Self::with_spans(audio, mask, spans, cut)
    }

    /// The plan of `audio` whose mask and spans the caller has: one pass over the audio for the
    /// energy, then every span's cuts.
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

    /// The plan's cut-quality count, the [`Plan::quality`] field: the cuts, how many land on speech
    /// ([`Hops::on_speech`], each span measured against its own level), and the longest piece.
    fn quality(&self) -> CutQuality {
        let mut on_speech = 0;
        // The pieces are in span order and each span's lie inside it, so one cursor walks them.
        let mut at = 0;
        for span in &self.spans {
            let level = self.hops.level(*span);
            // The span's own end is not a cut: the pieces meet there because the detector said
            // the speech stopped, not because the plan put a boundary there.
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

/// How far either side of a cut [`Hops::on_speech`] looks for speech (two hops, 32 ms): a cut
/// inside a pause is further than that from the nearest word, and one in a stop closure is not.
const CUT_EDGE_HOPS: usize = 2;

/// One input's cut-quality count, and the bound it was counted inside: the [`Plan::quality`] field.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CutQuality {
    /// The cuts the plan makes — a piece boundary inside a span, the span's own ends aside.
    pub cuts: usize,
    /// How many of them land on speech: [`Hops::on_speech`]'s count.
    pub on_speech: usize,
    /// The longest piece the plan leaves, in samples: what [`Cut::longest_piece_samples`]
    /// bounds.
    pub longest_samples: usize,
}

/// One input's plan without the recogniser: the detector's speech spans, the pieces the cut
/// divides them into, and the cut-quality count beside them, in samples at [`RATE`]. Hidden
/// like [`Cut`].
#[doc(hidden)]
pub struct Plan {
    /// The detector's speech spans, in samples.
    pub spans: Vec<(usize, usize)>,
    /// The pieces the cut divides them into, in samples.
    pub pieces: Vec<(usize, usize)>,
    /// The cut-quality count over the same pieces.
    pub quality: CutQuality,
}

/// [`Transcriber::transcribe`]'s own plan for `audio` at [`RATE`] under `cut`, without the
/// recogniser: the conditioning, the detector's mask, the spans and the cut. The mask is
/// deterministic, so this reproduces the call's plan exactly — the accuracy measurement's window
/// on the plan (`tests/transcript_accuracy.rs`); nothing in the product calls it.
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

/// The regions that tile `[0, samples)` with no hole and no overlap: one region
/// per speech chunk and one for each span of background between them, in order.
/// The first region starts at 0 and the last ends at exactly `samples`, so the
/// total coverage is the input's length by construction. Each region carries its
/// chunk index — `Some` for a recognition chunk's own region, `None` for
/// background — and a caller that has a transcript per chunk takes it from here
/// rather than by comparing spans: the clamp below is defensive, and a clamp that
/// fired would silently pair a chunk's answer with its neighbour's region.
fn tile_indexed(chunks: &[Span], samples: usize) -> Vec<(Span, Option<usize>)> {
    let mut regions = Vec::with_capacity(chunks.len() * 2 + 1);
    let mut cursor = 0;
    for (index, chunk) in chunks.iter().enumerate() {
        // The clamp costs nothing on ordered chunks (the only kind `chunks`
        // returns) and keeps the invariant even if a caller hands over a list
        // that overlaps or begins before 0.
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

// ── the text guards ─────────────────────────────────────────────────

/// The repetition and density limits of the text guards.
pub const REPEAT_GRAM: usize = 4;
pub const REPEAT_LIMIT: usize = 3;
pub const WORD_REPEAT_LIMIT: usize = 12;
/// Characters per second of the region's audio above which a transcript is
/// denser than anyone can speak.
pub const DENSITY_CEILING: f64 = 30.0;

/// Words in a transcript at or below which, over a piece at least the cut's aim long, it is the
/// model's placeholder rather than a reading of what is there: the recogniser answers audio it
/// cannot read with one generic word ("Okay.", "Hello.", "Thank you.") over seconds of it.
///
/// Three words and up is kept, and the threshold is the aim rather than a fixed number of
/// seconds, so a piece shorter than the aim is kept whatever it says. That exemption is the
/// judgement that a short utterance can be one or two words, where the same words over a piece
/// at least the aim long are the model's answer to audio it could not read.
pub const FILLER_WORDS: usize = 2;

/// Generated tokens a chunk may spend per second of its own audio. Dense speech
/// generates about 3.7 tokens a second of audio, so ten leaves a wide margin; what it
/// stops is a loop — eighteen seconds of solfège once generated four thousand `la`
/// and cost forty-five seconds of decoding.
///
/// At the shipped aim the rate binds: the longest piece a cut can leave is 6.02 s, which the
/// rate budgets 61 tokens for, above [`MIN_CHUNK_TOKENS`], and a piece above 4.8 s is
/// budgeted more than the floor. The floor is what a short piece gets.
pub const CHUNK_TOKENS_PER_S: f64 = 10.0;

/// The floor of a chunk's token budget, so a half-second region can still say a
/// short sentence.
pub const MIN_CHUNK_TOKENS: usize = 48;

/// One chunk's decode budget from its own length, in tokens.
pub(crate) fn chunk_budget(seconds: f64) -> usize {
    let tokens = (CHUNK_TOKENS_PER_S * seconds.max(0.0)).ceil();
    if tokens.is_finite() && tokens >= MIN_CHUNK_TOKENS as f64 {
        tokens as usize
    } else {
        MIN_CHUNK_TOKENS
    }
}

/// Whether a reading says anything a language is written with: the model's own
/// "no speech" answer arrives empty, as whitespace, or as a lone punctuation mark.
fn spoken(text: &str) -> bool {
    text.trim().chars().any(char::is_alphanumeric)
}

/// The rule that refused a chunk's transcript: the model circling (`WordRun`, `RepeatGram`),
/// a placeholder over a piece at least the aim long (`Filler`), a reading faster than anyone
/// speaks (`Density`), or a walk that ran out of its own budget (`Budget`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refusal {
    Budget,
    WordRun,
    RepeatGram,
    Density,
    Filler,
}

impl Refusal {
    /// The rule's name, as the accuracy measurement states it.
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

/// What the guards left of one chunk's transcript: the reading the call stands behind, the
/// model's own "no speech" answer, or the rule that refused it.
///
/// The text is the walk's own in every case — a refusal does not alter what the model said —
/// so the reason is the whole of what a measurement needs and a caller never receives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    /// The call stands behind the walk's text.
    Read,
    /// The model answered nothing a language is written with: empty, whitespace, or a lone
    /// punctuation mark.
    Silent,
    /// A rule refused the walk's text.
    Refused(Refusal),
}

/// What the guards make of one chunk's transcript: a reading the call stands behind, the
/// model's own silence, or the rule that refused it.
///
/// A transcript is refused when it
/// * holds nothing a language is written with — empty, whitespace, or punctuation only,
///   which is the model's own "no speech" answer ([`Outcome::Silent`], not a rule);
/// * loops — any [`REPEAT_GRAM`]-word gram more than [`REPEAT_LIMIT`] times, or one word
///   run more than [`WORD_REPEAT_LIMIT`] times — the model circling instead of reading;
/// * is denser than [`DENSITY_CEILING`] characters per second of its own audio, which is
///   faster than anyone speaks;
/// * holds [`FILLER_WORDS`] words or fewer over a piece at least the cut's aim long — the
///   placeholder rule, whose reason and threshold are stated there.
///
/// A refused transcript is never returned to a caller, not even marked: a caller that cannot
/// tell filler from a reading has no use for either. The region is then speech found and not
/// read, and carries its label. The measurement observes the rule and the refused text.
fn guard(cut: Cut, text: &str, seconds: f64) -> Outcome {
    // Nothing at all, or nothing a language is written with: the model's own
    // "no speech" answer arrives both ways, and a lone punctuation mark is not a
    // reading of the audio either.
    if !spoken(text) {
        return Outcome::Silent;
    }
    let trimmed = text.trim();
    let words: Vec<String> = trimmed.split_whitespace().map(str::to_lowercase).collect();
    // One word held for more than a dozen turns.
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
    // Any short gram that keeps coming back.
    if repeat_count(&words).is_some_and(|count| count > REPEAT_LIMIT) {
        return Outcome::Refused(Refusal::RepeatGram);
    }
    // A region with no audio and text is infinitely dense; so is one whose
    // duration is not a number. Both are marks, not crashes.
    let density = trimmed.chars().count() as f64 / seconds;
    if seconds <= 0.0 || !density.is_finite() || density > DENSITY_CEILING {
        return Outcome::Refused(Refusal::Density);
    }
    // The placeholder: two words, or one, over a piece at least the aim long.
    if seconds >= cut.aim_seconds as f64 && words.len() <= FILLER_WORDS {
        return Outcome::Refused(Refusal::Filler);
    }
    Outcome::Read
}

/// How often the most repeated [`REPEAT_GRAM`]-word phrase in `words` occurs — the loop a
/// pass that saw too much audio produces, and the figure [`guard`] refuses past
/// [`REPEAT_LIMIT`]. The words arrive lowercased; occurrences may overlap. Also the count
/// [`crate::reference::round_trip`] holds a whole hearing to, against the same limit.
pub(crate) fn repeat_count(words: &[String]) -> Option<usize> {
    if words.len() < REPEAT_GRAM {
        return None;
    }
    // Overlapping occurrences count, which is what makes "la la la la la la la" four
    // four-grams and not one.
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

// ── the aligned input ───────────────────────────────────────────────

/// The frame count a chunk of `frames` mel frames is compiled at: the first rung of
/// [`FRAME_RUNGS`] at or above it. A chunk longer than the top rung is refused rather
/// than truncated — [`divide`] never leaves one, so this is the refusal that keeps a
/// future change to [`CUT_SECONDS`] from silently dropping the tail of every piece.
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

/// `audio` truncated (or zero-padded) to exactly `samples` samples — the
/// `frames * 160` a rung's graph takes.
fn pad_to(audio: &[f32], samples: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(samples);
    out.extend_from_slice(&audio[..audio.len().min(samples)]);
    out.resize(samples, 0.0);
    out
}

/// A mel frame count from a sample count at the crate's hop (`graphs::MEL_HOP`).
/// A partial trailing hop is not a frame; the caller pads to the alignment so the
/// count it compiles at is whole.
fn frames_of(samples: usize) -> usize {
    samples / graphs::MEL_HOP
}

/// The frame count the untouched path reads a recording at: its own length in mel frames, the
/// trailing partial hop padded with silence rather than dropped so the whole recording is read,
/// and no rung — [`FRAME_RUNGS`] is the product's ladder, not this path's.
///
/// The encoder adds a learned position table of `rows` rows to its tokens, and its front halves
/// the mel axis three times, so one pass reads at most eight mel frames a row ([`graphs::asr_tokens`]
/// inverted): past that the pass is refused here, naming the limit, rather than failing deep in a
/// graph build on a prefix the table does not hold.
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

// ── the model-backed half ───────────────────────────────────────────

/// One region of the returned result.
#[derive(Clone, PartialEq, Debug)]
pub struct Region {
    /// Start of the region, in samples at [`Transcription::sample_rate`].
    pub start: usize,
    /// End of the region, exclusive.
    pub end: usize,
    /// The transcript of the audio in this region, as the model produced it —
    /// `Some` exactly when [`Region::read`]: a reading the call stands behind. A refused
    /// transcript is not returned (`transcribe::guard`), so there is no third state.
    pub text: Option<String>,
    /// What the tagger heard here: always on a region no reading produced — what the
    /// audio is, which may be a non-speech class or a speech one. A region that was read
    /// carries no label.
    pub label: Option<String>,
    /// `true` when the plan sent this region's audio to the recogniser and came back with a
    /// transcript. A region with `read: false` is not silence: it is audio the plan found
    /// no reading for — speech the model answered nothing on, speech whose answer the
    /// guards refused, or audio segmentation never called speech. Its label says what the
    /// audio is, not why no reading came back: the reason is the measurement's
    /// ([`Measure`]), and a caller receives the same `read: false` either way.
    pub read: bool,
}

/// What one call produced, in the input's own time base. The regions tile the
/// input exactly: the first starts at 0, each starts where the last ended, and
/// the last ends at `samples`.
#[derive(Clone, PartialEq, Debug)]
pub struct Transcription {
    pub sample_rate: u32,
    pub samples: usize,
    /// The gain the conditioning applied to the whole input (1.0: none). A gain
    /// is time-preserving, so it cannot move a boundary.
    pub gain: f32,
    pub regions: Vec<Region>,
}

impl Transcription {
    /// The input's length in seconds.
    pub fn duration_s(&self) -> f64 {
        self.samples as f64 / f64::from(self.sample_rate)
    }

    /// `at` — a sample of [`Transcription::sample_rate`] — as seconds.
    pub fn seconds(&self, at: usize) -> f64 {
        at as f64 / f64::from(self.sample_rate)
    }

    /// The result's own contract, checked in every build: a region answers with a text or
    /// with a label and never both, the regions are ordered without a hole or an overlap
    /// inside `[0, samples]`, the first starts at 0 and the last ends at `samples`. A
    /// caller that composes a `Transcription` — the tests do — gets the same check the
    /// call itself runs, rather than a `debug_assert` a release build strips.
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

/// The detector, the tagger and the recogniser over one recognition pair.
///
/// The three are held together because one call uses all three: the detector
/// answers where the speech is, the tagger what the region sounds like, the
/// recogniser what was said. All three are the caller's — the pair, its tagger —
/// so a caller that opened a pair from an explicit path cannot be paired with a
/// tagger resolved from somewhere else.
///
/// What a call compiles is the **ladder's** rungs and nothing else: a chunk is padded
/// up to one of [`FRAME_RUNGS`] and that rung's graphs are compiled once for the group of
/// chunks that share the frame count, so a pass pays one compile per distinct rung rather
/// than a graph set per chunk length. The group is the whole call's, so a rung is built at
/// most once per call and its graphs are given back when its last chunk has run: a call's
/// residency is the rung it is running, not every rung it has visited. A later call
/// rebuilds, which is the accepted price of returning the memory.
/// [`crate::release_process_memory`] gives back the rest: the pair's decode graph, the mel
/// graphs and the caches the weights are read through.
///
/// The one exception is [`Transcriber::transcribe_untouched`], the measurement's instrument: it
/// reads one recording at its own frame count, so it compiles one graph set per recording it
/// reads. No product call reaches it.
pub struct Transcriber {
    pair: Arc<Pair>,
    decoder: Decoder,
    tagger: Tagger,
    /// The resident-set ceiling an input is refused against: the bound the caller's
    /// run is held to, so an input is refused against the figure that run enforces
    /// rather than against a second read of the environment.
    ceiling: u64,
    /// The encoder-tail group cap this transcriber builds its rungs at
    /// ([`listen::tail_group`]), resolved once here beside the ceiling: the arm a call
    /// measures is the arm the run named, and no chunk of it reads the environment again.
    tail_cap: usize,
}

impl Transcriber {
    /// Open the decoder over `pair` and hold `tagger`. Both are required:
    /// without the tagger a non-speech region could not carry a label, and a region
    /// never comes back empty. `ceiling_mib` is the resident-set bound the run is
    /// held to — [`crate::guard::Bounds::max_rss_mib`] for a run whose bounds were
    /// resolved once. The encoder-tail cap is resolved here as well, so this transcriber's
    /// rungs are built at one arm and a mistyped `MAHBOT_TAIL_GROUP` stops it before any audio
    /// is read.
    pub fn open(pair: Arc<Pair>, tagger: Tagger, ceiling_mib: u64) -> Result<Self> {
        let decoder = Self::decoder(&pair)?;
        Self::with_decoder(pair, decoder, tagger, ceiling_mib)
    }

    /// The vocabulary, with the one context string a failure to build it carries.
    fn decoder(pair: &Pair) -> Result<Decoder> {
        Decoder::from_model(&pair.body).context("the recognition decoder")
    }

    /// The constructor over a vocabulary already built — [`Self::open`]'s own body, so the
    /// product's open can build the vocabulary beside the tagger's open rather than after it.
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

    /// The product's recogniser, opened from the inputs a run resolves: the
    /// recognition pair and the audio tagger every recognition call depends on, and
    /// the resident-set bound the run itself enforces.
    ///
    /// The tagger compiles, so it opens whole on its own thread while this one opens the
    /// pair and builds the vocabulary from it: `overlap::opens` carries the measurement and
    /// the rule that keeps the overlap sound.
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

    /// Transcribe any length of `audio` at `sample_rate`. Whole input, every
    /// time: the result's regions tile it, or the call returns an error saying
    /// why it could not. It never truncates.
    pub fn transcribe(&mut self, audio: &[f32], sample_rate: u32) -> Result<Transcription> {
        self.transcribe_with_cut(audio, sample_rate, Cut::SHIPPED)
    }

    /// [`Transcriber::transcribe`] under another [`Cut`]: the accuracy measurement
    /// (`tests/transcript_accuracy.rs`) reads one recording at several aims, window shapes and
    /// cut rules and compares the wrong-word counts. Nothing in the product chooses a cut per
    /// recording; [`Cut::SHIPPED`] is the product's.
    ///
    /// # Errors
    /// `MAHBOT_LANGUAGE` is set and is not a boolean.
    #[doc(hidden)]
    pub fn transcribe_with_cut(
        &mut self,
        audio: &[f32],
        sample_rate: u32,
        cut: Cut,
    ) -> Result<Transcription> {
        self.transcribe_measured(audio, sample_rate, cut, Detector::SHIPPED, None)
    }

    /// One reading under the parameters the accuracy measurement varies: the cut and the
    /// detector's operating point. `measure` receives each piece's reading and refusal; the
    /// product passes `None` and pays nothing for it. Nothing in the product calls this with a
    /// value other than the shipped ones — [`Transcriber::transcribe`] and
    /// [`Transcriber::transcribe_with_cut`] are the product's entry points.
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
        // The input validated and refused against the ceiling, brought to [`RATE`], then
        // conditioned: the copy is the conversion when the rate differs and the conditioning
        // otherwise, and an input already at the peak is read where it is.
        let mut audio16 = self.resampled(audio, sample_rate)?;
        let by = condition(&mut audio16);
        let audio16: &[f32] = &audio16;

        // The tagger's log-mel and its windows, once each, over the whole input: one
        // mel for every label lookup below, and the windows every lookup reads. What
        // the audio holds is the recogniser's to answer; the label only describes a
        // region that came back without text. A signal no longer than one detector
        // hop is shorter than the tagger's own reflect pad, so its copy is extended
        // with silence — which moves no boundary and no transcript — because a region
        // that short still has to come back labelled.
        let extended;
        let signal: &[f32] = if audio16.len() <= vad::HOP_LENGTH {
            extended = pad_to(audio16, vad::HOP_LENGTH + self.tagger.samples_per_frame());
            &extended
        } else {
            audio16
        };
        // The voice-activity mask runs on its own thread while the tagger's windows
        // hold this one. The two use opposite resources — the mask is 82–84 ms of
        // `earshot` over the whole input, the 62 window passes are ~645 ms of which most
        // is a blocking wait on the device — so the mask hides under the passes
        // entirely. Over eight interleaved paired takes of the whole phase on an
        // M3 Pro (the pinned 318 s recording) the mask alone is worth 80.6 ms and the
        // mel's own threads 56.5 ms; together they take the phase from 779.8 ms to
        // 646.8 ms — 133.0 ms, 17.1 %, or 0.47 % of the ~28.5 s long row. The two are
        // separate stretches of that phase, and the 4.1 ms they give up against their sum
        // is the mel's workers and the mask sharing the machine for the ~16 ms they
        // overlap.
        //
        // **The premise is Metal's**, and this is the one place in the crate where a
        // host thread is worth starting beside a device-bound one: a backend that routes
        // elementwise work to the host keeps the calling thread busy through the same
        // passes, so a mask thread contends there instead of hiding, and the prize is
        // not the same. What the thread costs the device is under the take-to-take spread
        // of the passes themselves: six interleaved takes of the mel and the windows with
        // a mask looping continuously beside them measured 640.4 ms against 661.3 ms
        // quiet, and 643.3 against 641.0 ms on a second run — the sign of the difference
        // is the machine's, not the thread's. A thread blocked on a fence is genuinely
        // idle, and the mask reads the input once — 20 MB over the whole recording,
        // nothing beside the device's own traffic.
        //
        // Below [`MASK_OVERLAP_SAMPLES`] the thread is a material share of the mask it
        // hides, and a spawn that fails at all leaves the mask to this thread: nothing
        // here may fail because a thread did not start.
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
            // Joined after the passes, which is the whole point: the mask was already
            // running while they were submitted and waited on.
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

        // Where the speech is, how it is cut, and how the cuts tile the input. The detector
        // alone decides what is read: every span it marks is cut and sent. The per-hop energy
        // beside the mask is what tells a cut where a pause is; it is one pass over the input,
        // and every span's cuts read it.
        let t_plan = report::Stopwatch::start();
        let plan = CutPlan::with_mask(audio16, mask, cut);
        let tiling = tile_indexed(&plan.pieces, audio16.len());
        let plan_ms = t_plan.ms();

        // The recognition phase split, on stderr when `MAHBOT_PHASE_SPLIT` is set: the
        // front, prefill and decode are separate graphs, summed by `Walk::pieces`, and the
        // rung census beside them is what `read_pieces` read — each rung's chunks and the
        // group size it was compiled at, the number the encoder-tail arrangement is chosen
        // on, which no record column carries. `read_pieces` prints the recording's language
        // beside it: the one its pieces agreed on and how many of them were read again, or
        // why nothing was declared.
        // The `tagger+mask` field is the mel, the window passes and the mask overlapped
        // under them; `plan` is the spans, the tiling and the cut alone. The value is read
        // truthily, as `mahbot_rlx_ir::env::flag` spells it: `=0`, `=false`, `=off` and `=no` are
        // off.
        let split = std::env::var("MAHBOT_PHASE_SPLIT").is_ok_and(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "" | "0" | "false" | "off" | "no"
            )
        });
        // Each chunk read once, on its own prompt, and its words kept only where the guards
        // stand behind them — then the pieces that named another language than the
        // recording's read once more with it declared.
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
                Batched::At(per_ms) => format!("at {per_ms:.3} MiB/ms"),
                Batched::Open => format!("none (fewer than {} pieces)", lanes::MIN_LANES),
                Batched::None(why) => format!("none ({why})"),
            };
            eprintln!(
                "phases: tagger+mask {tagger_ms:.1} ms · plan {plan_ms:.1} ms · encoder front \
                 {:.1} ms · prefill {:.1} ms · decode {decode_ms:.1} ms over {} tokens · build \
                 {:.1} ms · rungs {} · lanes {lanes}",
                walk.front_ms,
                walk.prefill_ms,
                walk.decode_times.len(),
                walk.build_ms,
                rungs.join(" "),
            );
        }

        // The tiling's regions, each with the answer that speaks for it: a speech
        // region takes its own chunk's transcript (the tiling carries the index, so
        // no two regions can be confused for each other), a background region has
        // none and is described by the tagger alone.
        let mut regions: Vec<Region> = Vec::with_capacity(tiling.len());
        for (span, chunk) in &tiling {
            // A speech region takes its own chunk's reading; `None` is a chunk the pass
            // produced no reading for, which the region says with its label and `read`.
            let text = chunk
                .map(|index| answers[index].clone())
                .unwrap_or_default();
            // A region with no transcript says what it is: the tagger's label over its
            // own extent. A region that was read carries no label — there is nothing to
            // explain.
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
        // The result's contract, checked here rather than only in a debug build: a
        // caller gets the same guarantee the measurement checks read.
        out.check().context("the transcription's own regions")?;

        Ok(out)
    }

    /// The input validated, refused against the run's ceiling before any buffer exists, and
    /// brought to [`RATE`]: borrowed when it already is, converted otherwise. The conditioning is
    /// not part of it — [`Transcriber::transcribe_with_cut`] applies it right after this, and
    /// [`Transcriber::reading_without_spans`] hands the result to [`listen::recognise`], which
    /// conditions it inside [`read_whole`] — so the conversion is the only copy taken here.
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

    /// A WAV file read whole, at [`RATE`], through [`Transcriber::transcribe`] —
    /// no offset and no limit, so the result describes the file.
    pub fn transcribe_file(&mut self, path: &Path) -> Result<Transcription> {
        let name = path.display().to_string();
        // Refused from the header, before the file is read: what the input will
        // occupy at [`RATE`], the file's own bytes, and — when the file is not already
        // at [`RATE`] — its own frames beside the converted copy, against the run's
        // resident-set ceiling. A file too large to hold is a diagnostic here rather than
        // an allocation the guard stops, and the length in it is the one the header
        // declares, which is also what the read is bounded by.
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

    /// One input's reading with no detector spans: the one-shot path
    /// ([`listen::recognise`]) over the conditioning [`Transcriber::transcribe`] applies. The
    /// accuracy measurement reads a clip both ways, so a word the span path dropped can be shown
    /// to be in the audio; nothing in the product calls it.
    #[doc(hidden)]
    pub fn reading_without_spans(&self, audio: &[f32], sample_rate: u32) -> Result<String> {
        let audio16 = self.resampled(audio, sample_rate)?;
        Ok(listen::recognise(&self.pair, &self.decoder, audio16)?.text)
    }

    /// One recording read the way the model's reference implementation hands audio over: once,
    /// whole, at its own length, with nothing done to the audio but the division a peak past full
    /// scale needs ([`untouched_gain`]).
    ///
    /// The measurement's instrument, not a second product path: no detector, no cut, no region, no
    /// label, and no caller receives one — [`Transcriber::transcribe`] is the product's reading and
    /// nothing here is reachable from it. It answers what the model scores on a recording when the
    /// audio reaches it untouched, which is the one question the shipped path's conditioning, its
    /// level, its gating, its cut and its rung padding make unanswerable on this tree.
    ///
    /// The guards stay on ([`guard`] is what the product reads by, and a take without them would
    /// not be the same reading), and the budget is the one a piece of the recording's own length
    /// gets. One piece is one recording here, so a refusal discards a whole recording rather than a
    /// piece, and [`Untouched::reading`] names the rule that refused it.
    ///
    /// A recording's language is not held over it: the hold-over is decided from the pieces a
    /// recording was cut into (`read_pieces`), and there is one piece here, so this path reads
    /// every recording on its own verdict — the take's difference from the shipped figures is the
    /// handover and the hold together.
    ///
    /// # Errors
    /// A recording longer than one encoder pass reads ([`untouched_frames`]), an input the run's
    /// resident-set ceiling cannot hold, a zero sample rate, or a graph that will not build.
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

    /// Refuse an input the run cannot hold, naming every figure the sum holds: the
    /// call's own whole-input buffers (the input it is given, the working copy at
    /// [`RATE`], the tagger's log-mel over that copy, and `disk` bytes of the file being
    /// read) and what the call runs beside them. Called before those buffers are
    /// allocated, so an impossible input is a diagnostic rather than an allocation the
    /// guard stops.
    fn ceiling(&self, samples: usize, source: usize, disk: u64, path: Option<&Path>) -> Result<()> {
        let need = self.need(samples, source, disk);
        if need > self.ceiling {
            return Err(self.too_large(need, samples, source, path, disk));
        }
        Ok(())
    }

    /// What a whole input of `samples` at [`RATE`] needs of host memory: the input it is
    /// given, the working copy the call reads from, the tagger's log-mel over that copy,
    /// and `disk` bytes of file while it is read — the whole-input buffers the call holds
    /// at once — plus what it runs beside them and still holds: the mel's worker stacks
    /// and scratch ([`Tagger::mel_thread_bytes`]), the mask thread's stack and detector
    /// when the input is long enough to spawn it, the rotary memo the process keeps
    /// ([`host::rope_memo_bytes`]), and the cut plan's per-hop energy and mask, which
    /// live until the call returns (nine bytes a hop, ~0.9 % of the audio's own bytes).
    ///
    /// The two audio buffers are the input at its own rate and the working copy: the
    /// conversion's output when `source` is the input's own sample count (it arrives at
    /// another rate than [`RATE`], so a 48 kHz input holds three times the audio it
    /// becomes), or the conditioning's copy of the caller's audio when `source` is zero
    /// (every input is scaled but one already peaking at full scale, so a same-rate input is
    /// copied whole). The copy is counted either way, the one input that needs none included.
    fn need(&self, samples: usize, source: usize, disk: u64) -> u64 {
        let frames = samples / self.tagger.samples_per_frame().max(1);
        let mask = if samples >= MASK_OVERLAP_SAMPLES {
            MASK_STACK_BYTES as u64
        } else {
            0
        };
        // The plan's per-hop energy (`f64`) and the detector's mask (a byte a hop).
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

    /// The one refusal the ceiling gives, so an input refused before its conversion
    /// and one refused as a file say the same thing — and the `need` figure it prints
    /// is the one that was just compared with the ceiling, named the way it was summed:
    /// the file's own bytes only when a file is being read, and the input at its own
    /// rate only when it arrives at another one.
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

/// One input read as a whole, with no speech spans and no tagger: the input cut at
/// [`CUT_SECONDS`] and each piece read on its own prompt, so no pass ever sees a piece longer
/// than `Cut::longest_piece_samples`. It is the cut and the guards the product runs; what it
/// does not have is the detector's spans, which is why the pieces divide the input rather than
/// the speech, and the tagger, which is why no region carries a label.
///
/// The input is brought to one peak first ([`gain`]), the same gain the
/// reading path applies, so one recording reads at one level through either entry point. The
/// detector runs, and only for the cut — and only when there is a cut to place: an input no
/// longer than the aim is one piece. A pause is the detector's mask and the hops' energy
/// together ([`nearest_pause`]), so the one-shot path cuts audio with the same rule as the
/// reading path rather than a second notion of where a pause is. The pass costs ~0.26 ms per
/// second of audio, nothing beside the pieces it reads.
///
/// A cut input's words are kept only when the guards stand behind them ([`guard`], and a
/// walk that ran out of its own budget is not a reading either); a piece they refuse
/// contributes no words, so the reading comes back shorter than the audio rather than
/// filled with plausible-sounding ones. An input that fits one piece is read through
/// [`chunk_audio`] as a piece is, so it takes the recogniser's gain exactly as a cut input's
/// pieces do, and no guard — a piece that short is read whole.
///
/// An input long enough to be cut is read by the product's own piece path ([`read_pieces`]),
/// rung groups and all: it goes through the grouped encoder tail a transcription's chunks
/// do, so its reading depends on how many pieces share a rung exactly as a transcription's
/// does.
///
/// `audio` must be a whole number of mel hops: a piece is read from exactly `frames ·
/// MEL_HOP` samples. [`listen::recognise`] truncates to whole hops before calling this.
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

/// One piece's guarded reading: the walk and what the guards made of its text.
type Reading = (listen::Walk, Outcome);

/// One piece as the accuracy measurement sees it: the reading the call stands behind, the
/// model's own silence, or the rule that refused it — so a refused reading is told from
/// silence, which leaves neither.
///
/// Measurement-only; the product never asks for one.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub enum PieceReading {
    /// The transcript the call stands behind.
    Read(String),
    /// The model answered nothing a language is written with.
    Silent,
    /// A rule refused this piece's reading: its own name, and the text it refused.
    Refused {
        /// The rule's own name.
        rule: &'static str,
        /// The text the rule refused.
        text: String,
    },
}

/// What a measured call saw that a caller does not receive: every piece's reading, silence or
/// refusal. Filled only when [`Transcriber::transcribe_measured`] is asked for it.
#[doc(hidden)]
#[derive(Default)]
pub struct Measure {
    /// One entry per speech piece, in the plan's own order.
    pub pieces: Vec<PieceReading>,
}

/// One recording read by [`Transcriber::transcribe_untouched`]: the take's own view of it, with no
/// region and no label, because nothing a caller receives comes from that path.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct Untouched {
    /// The reading, the model's silence, or the rule that refused it.
    pub reading: PieceReading,
    /// The mel frames the recording was read at: its own length, not a rung of [`FRAME_RUNGS`].
    pub frames: usize,
    /// The gain the audio arrived with: 1.0 unless its peak was past full scale
    /// ([`untouched_gain`]).
    pub gain: f32,
}

/// The transcript a caller receives for one piece: the walk's own text, and only where the call
/// stands behind it. [`measured`] builds its reading from this too, so the measurement's view and
/// the caller's answer cannot disagree about which pieces have text.
fn kept(walk: &listen::Walk, outcome: Outcome) -> Option<String> {
    matches!(outcome, Outcome::Read).then(|| walk.text.clone())
}

/// The measurement's view of one piece's walk: the reading the call stands behind, the model's own
/// silence, or the rule that refused it and the text it refused.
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

/// The measurement's view of a call's readings, one entry per piece in the plan's own order.
fn measured(readings: &[(usize, Reading)]) -> Vec<PieceReading> {
    readings
        .iter()
        .map(|(_, (walk, outcome))| piece_reading(walk, *outcome))
        .collect()
}

/// One call's readings from [`read_pieces`]: the joined walk, each chunk's guarded reading, and
/// the rung census the phase line prints — empty unless the caller asked for it — with what the
/// call did about the decode's lanes.
struct Pieces {
    walk: listen::Walk,
    answers: Vec<Option<String>>,
    rungs: Vec<String>,
    lanes: Batched,
}

/// What a call's pieces have done about the decode's lanes ([`crate::lanes`]) — the phase
/// line's last field. A row that formed no batch says why, so a refusal is never read as the
/// switch.
enum Batched {
    /// A batch ran, at this many MiB of added footprint per millisecond of row removed.
    At(f64),
    /// None yet, and a later rung may still form one.
    Open,
    /// None, and why: a few words, or the price's own refusal with its figure.
    None(String),
}

/// Every chunk of a plan read once, in the plan's own order. The census [`Pieces`] carries,
/// when `census` asks for it, is one `chunks@frames×group` entry per rung, in frame order, built
/// from the pass's own grouping decision: that is what the phase line prints — the number the
/// encoder-tail arrangement is chosen on, which no record column carries.
///
/// The chunks are grouped by the rung their graphs are compiled at, so a plan whose chunks
/// share a rung — most of them, since a full piece is always the same length — compiles
/// that rung once and gives it back after its last chunk: the call's residency is the rung
/// it is running, not every rung it has visited. A rung holds the chunks scattered through
/// the plan, so the readings are put back in the chunk's own order before they are returned
/// — a reading attached to its neighbour's region would hold the region times right and the
/// text wrong.
///
/// A row whose lane batches pay the price ([`crate::lanes`]) reads each rung's front end whole
/// and then decodes its pieces in lanes: the batch's planes are the pair's, so the graph is
/// built by the first row that pays for it and held until
/// [`crate::release_process_memory`] gives it back. A row that forms no batch reads exactly as
/// it did — one group's front end, then its chunks' prompts, prefills and decodes, in order —
/// and builds nothing extra. So does a row whose lane route will not build or feed on this
/// adapter: the route is never the reason a call fails.
///
/// The reading is then held to one language ([`recording_language`]): the pieces that named
/// another are read once more with the recording's language declared ([`read_declared`]), and
/// only those — a piece that agreed is not read twice. That is the one place in the product
/// where a recording's language is decided, and it is decided from the recording itself, so
/// nothing is calibrated per recording, speaker or voice. `measure`, when asked for, receives
/// every piece's guarded reading and refusal.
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
    // The row's own price, decided before anything is built: the footprint a batch adds against
    // the time it is predicted to remove. A row that does not pay forms no batch, so it holds
    // nothing extra and compiles nothing extra.
    let speech: f64 = chunks.iter().map(|chunk| span_seconds(*chunk)).sum();
    let price = lanes::price(pair.body.config(), listen::RUNG_CAPACITY, speech);
    // The A/B arm, resolved once: a value that is neither `0` nor `1` stops the call by name.
    let arm = lanes::resolved()?.0;
    // The language rule's own arm, resolved the same way and before any work: `MAHBOT_LANGUAGE=0`
    // reads every piece on its own verdict, the route the rule replaced, so the two arms can be
    // compared in one process.
    let (hold, _) = resolved()?;
    // What the pieces have done about the lanes so far: the arm and the price decide whether a
    // rung may try at all, and a rung that cannot batch says why.
    let mut batched = if !arm {
        Batched::None("MAHBOT_LANES=0".to_string())
    } else if !price.pays() {
        Batched::None(price.refuse(chunks.len()))
    } else {
        Batched::Open
    };
    // A lane route that failed is not retried by a later rung: it can only fail the same way,
    // and a retry that fails at the feed has already paid that rung's whole front end.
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
        // The device is settled by now — the rung's graphs are this call's first compile — so a
        // lane batch, which is the graphics device's route alone, is asked for here and not
        // before anything ran: an automatic run that fell back to the processor must not build
        // one. Settled once: a processor run keeps the reason for every later rung.
        if matches!(batched, Batched::Open) && !crate::device::on_gpu() {
            batched = Batched::None("the processor path".to_string());
        }
        // A batch is the arm's and the price's to allow — `None` says one of them refused — and
        // a rung's failure has closed the route for the rest of the call. Such a failure is not
        // the row's: the one-row decode reads the same pieces, so the call falls back to it
        // rather than turning the longest job into an error.
        if !failed && !matches!(batched, Batched::None(_)) && indexes.len() >= lanes::MIN_LANES {
            match read_in_lanes(&mut clip, pair, &groups, audio, chunks, *frames) {
                Ok(walks) => {
                    batched = Batched::At(price.per_ms());
                    for (&index, walk) in indexes.iter().zip(walks) {
                        push_reading(&mut readings, index, walk, chunks[index], cut);
                    }
                    drop(clip);
                    continue;
                }
                Err(error) => {
                    eprintln!("lanes: {error:#} — reading the rung one piece at a time");
                    failed = true;
                    // A batch that already ran is the call's outcome; only a route that never
                    // produced one is reported as the reason.
                    if !matches!(batched, Batched::At(_)) {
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
                // A second pass that cannot run is not a reason to lose a transcript the call
                // already has: the pieces it did read take their new reading, and every other
                // keeps the first pass's.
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

/// The verdict a piece is evidence with: its own, when it named a language. A piece that named
/// none — hum, silence and noise, which the recogniser answers `language None` or with no text
/// marker at all — is audio the model declined to read: its verdict says nothing about the
/// recording, and declaring a language to it would remove its escape hatch and make it invent
/// words. What the guards said about the words is not consulted: a piece that named a language
/// is not hum, and a re-read the guards refuse again leaves the first reading standing
/// ([`hold_language`]).
fn evidence(reading: &Reading) -> Option<&listen::Verdict> {
    reading.0.language.as_ref()
}

/// The verdict a recording's pieces reached on its language, as the phase line states it.
enum Language<'a> {
    /// The one most pieces named.
    One(&'a listen::Verdict),
    /// Nothing is declared, and why: no piece named a language, or a tie for the most.
    None(String),
}

/// The recording-language rule as this call resolved it: whether a recording's language is held
/// over its pieces, and whether `MAHBOT_LANGUAGE` was named at all — which screens a take,
/// because a record carries the shipped arrangement's numbers only. `MAHBOT_LANGUAGE=0` reads
/// every piece on its own verdict, the route the rule replaced, so the two arms can be compared
/// in one process. Read per call rather than latched, which is what lets a check do that.
///
/// # Errors
/// `MAHBOT_LANGUAGE` is set and is not a boolean.
pub(crate) fn resolved() -> Result<(bool, bool)> {
    resolved_of(std::env::var_os("MAHBOT_LANGUAGE"))
}

/// [`resolved`] over an explicit value, so the parse is testable without touching the
/// process's environment: unset is on and unnamed, and a value that is not a boolean is refused
/// by name rather than defaulted, like every other `MAHBOT_*` switch.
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

/// The recording's language: the one most of its pieces named, compared without case — the
/// model's spelling of a name is not the name. A tie for the most is not a majority — declaring
/// one of two tied languages would translate the other half of the recording — and a recording
/// whose pieces named none has no language, so nothing is declared and it is read exactly as it
/// was before the rule existed.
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

/// The pieces whose own verdict named a language other than the recording's: the only pieces
/// the recording's language is declared to. Compared without case, as the vote is, so a piece
/// that spelled the recording's language differently is not read again for it.
fn strays(readings: &[(usize, Reading)], language: &listen::Verdict) -> Vec<usize> {
    readings
        .iter()
        .filter(|(_, reading)| {
            evidence(reading).is_some_and(|own| !own.name.eq_ignore_ascii_case(&language.name))
        })
        .map(|&(index, _)| index)
        .collect()
}

/// The pieces `indexes` read again with the recording's language declared: their front end
/// built once per frame count, each piece's prompt closed by `declaration`, the tag the model
/// wrote. A second pass over a handful of pieces does not pay the lane price
/// ([`crate::lanes`]), so every piece here is read one at a time, on the single-window front end
/// [`listen::Clip::declaring`] builds — one group per frame count is the whole grouping.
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

/// Hold the recording's language over the pieces it re-read: a second reading that came back
/// with words replaces the first, and one that came back with nothing leaves the first pass's
/// reading standing — a piece the call had read must never end up unread because of this rule.
fn hold_language(readings: &mut [(usize, Reading)], again: Vec<(usize, Reading)>) {
    for (index, (mut walk, outcome)) in again {
        let Some((_, (first, held))) = readings.iter_mut().find(|(at, _)| *at == index) else {
            continue;
        };
        // A re-read with words is the reading, carrying the first pass's cost with its own; one
        // that said nothing leaves the first pass's reading standing, with the second pass's
        // cost joined to it. Either way the sums are the call's whole work.
        if outcome == Outcome::Read {
            walk.join(first);
            *first = walk;
            *held = Outcome::Read;
        } else {
            first.join(&walk);
        }
    }
}

/// One rung's pieces through the lanes: the lane graph, then the rung's whole front end, then
/// the pieces stepping together.
///
/// The graph is asked for before any front-end work, because a build that will not run is this
/// adapter's and not the row's, and the one-row read that follows such a failure must not pay
/// for a front end the build could have refused first. The lanes need every piece's rows before
/// any of them decodes, so the front end runs whole here rather than interleaved with each
/// group's decode.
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

/// A rung's `groups` read the one-row way: one group's front end, then its chunks' prompts,
/// prefills and decodes, in order. This is the path every row that forms no batch takes, and the
/// one a lane route that cannot run falls back to.
fn read_groups(
    clip: &mut listen::Clip<'_>,
    groups: &[&[usize]],
    audio: &[f32],
    chunks: &[Span],
    frames: usize,
    readings: &mut Vec<(usize, Reading)>,
    cut: Cut,
) -> Result<()> {
    for slice in groups {
        // The chunk's own length bounds what it can say: a walk capped there cannot spend a
        // minute looping over eighteen seconds of singing, and the loop, if it happens, is still
        // in the words.
        let pass: Vec<(Vec<f32>, usize)> = slice
            .iter()
            .map(|&index| {
                let chunk = chunks[index];
                (
                    chunk_audio(audio, chunk, frames),
                    chunk_budget(span_seconds(chunk)),
                )
            })
            .collect();
        // A rung's chunks are interleaved through the plan with other rungs' chunks, so the
        // group is named by its own first chunk rather than by a sample range that would hold
        // the chunks between them.
        let first = chunks[slice[0]];
        let walks = clip.run_group(pass).with_context(|| {
            format!(
                "transcribing a group of {} chunks of the {frames}-frame rung, the first at \
                 samples {}..{}",
                slice.len(),
                first.start,
                first.end
            )
        })?;
        for (&index, walk) in slice.iter().zip(walks) {
            push_reading(readings, index, walk, chunks[index], cut);
        }
    }
    Ok(())
}

/// The guards' verdict on one piece's walk: a walk that ran out of its own budget was circling, not
/// reading, so what it said is not a reading of the piece either.
fn verdict(walk: &listen::Walk, piece: Span, cut: Cut) -> Outcome {
    if walk.truncated {
        Outcome::Refused(Refusal::Budget)
    } else {
        guard(cut, &walk.text, span_seconds(piece))
    }
}

/// One chunk's reading with the verdict [`verdict`] made of it, at the chunk's own index.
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

/// The tail sizes a rung's `groups` need, in ascending order: one per distinct group length.
/// Taken from the same slices the pass runs, so a size the front was built for cannot fall out
/// of step with the split.
fn group_sizes(groups: &[&[usize]]) -> Vec<usize> {
    let mut sizes: Vec<usize> = groups.iter().map(|group| group.len()).collect();
    sizes.sort_unstable();
    sizes.dedup();
    sizes
}

/// The frame count a chunk's graphs are compiled at: its own length rounded up to the
/// next rung ([`FRAME_RUNGS`]).
fn chunk_frames(chunk: Span) -> Result<usize> {
    rung_frames(frames_of(chunk.end - chunk.start))
}

/// The audio one chunk is recognised from: the samples of `read` (its own, or one of its
/// pieces), padded to the frame count it is compiled at, and scaled to the level the recogniser
/// reads at ([`RECOGNISER_GAIN`]).
fn chunk_audio(audio: &[f32], read: Span, frames: usize) -> Vec<f32> {
    let mut out = pad_to(
        audio.get(read.start..read.end).unwrap_or(&[]),
        frames * graphs::MEL_HOP,
    );
    scaled(&mut out, RECOGNISER_GAIN);
    out
}

/// How long a span of audio is, in seconds: what a chunk's budget and its guard are set from.
fn span_seconds(span: Span) -> f64 {
    (span.end - span.start) as f64 / f64::from(RATE)
}

/// The tagger's label for a region: the windows overlapping it, weighted by how
/// much of it each covers ([`Tagger::label_of`]), with mel frames from samples at
/// the tagger's own hop — not the ASR front end's, which is a different number in
/// general ([`Tagger::samples_per_frame`]). A region shorter than one frame is
/// widened to a frame, and a region no window overlaps at all takes the first
/// window's label: every region this call returns is described by its text or by
/// its label.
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

/// Adjacent regions that say nothing and carry the same label are one region: a
/// background run and the textless speech chunk beside it make the same answer
/// about the same audio, so the seam between them is not a boundary the caller
/// can use. A region with text never merges — its transcript is the boundary.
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

/// A sample index of [`RATE`] in the caller's own time base: scaled to `rate`,
/// rounded to the nearest sample and clamped to `samples`, so a boundary never
/// names a sample the caller does not have.
fn at_rate(at: usize, rate: u32, samples: usize) -> usize {
    let scaled = (at as u64 * u64::from(rate) + u64::from(RATE) / 2) / u64::from(RATE);
    (scaled as usize).min(samples)
}

/// The plan's boundaries in the caller's own time base. The first region starts
/// at exactly 0 and the last ends at exactly `samples` — the two are the input's
/// own ends, not rounded — and every region is at least as late as the one
/// before it. A region whose boundaries round onto the same sample has no audio
/// in it and is not a region of the result.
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
    // A first region that rounded away would otherwise leave the result starting
    // in the middle of the input.
    if let Some(first) = out.first_mut() {
        first.start = 0;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The conditioning rule: every input is brought to one peak — a quiet one lifted, a loud one
    /// attenuated — and a silent input is left alone rather than divided by zero.
    #[test]
    fn the_conditioning_gain_brings_every_input_to_one_peak() {
        let quiet = [0.0025, -0.001, 0.001];
        assert!((gain(&quiet) - 400.0).abs() < 1e-3);
        let loud = [0.5, -0.25, 0.1];
        assert!((gain(&loud) - 2.0).abs() < 1e-6);
        assert_eq!(gain(&[0.0, 0.0]), 1.0);
        // An input already at the peak is read where it is.
        assert_eq!(gain(&[1.0, -0.5]), 1.0);
    }

    /// A walk carrying `text` and no language verdict: what the guards judge.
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

    /// One piece's reading for the language rules below: the language it named and the words
    /// the guards kept of it.
    fn reading(index: usize, language: Option<&str>, words: Option<&str>) -> (usize, Reading) {
        let walk = listen::Walk {
            language: language.map(|name| listen::Verdict {
                name: name.to_string(),
                ids: vec![11528, 8522],
            }),
            ..walk(words.unwrap_or_default())
        };
        let outcome = match words {
            Some(_) => Outcome::Read,
            None => Outcome::Silent,
        };
        (index, (walk, outcome))
    }

    /// A refused reading keeps the rule that refused it and the text it refused, for the
    /// measurement alone: a caller receives no text either way, and the model's own silence is
    /// told from a refusal.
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

    /// The recording's language is the one most of its pieces named, and the pieces that named
    /// another are the only ones read again. A tie is not a majority, and a recording whose
    /// pieces named none has no language.
    #[test]
    fn the_recording_speaks_the_language_most_of_its_pieces_named() {
        let pieces = [
            reading(0, Some("Russian"), Some("первый")),
            reading(1, Some("Russian"), Some("второй")),
            // The stray: its own verdict, and words the guards kept.
            reading(2, Some("English"), Some("We left, brother.")),
            // The same language in another case is the same language, not a second one.
            reading(3, Some("russian"), Some("третий")),
            // No verdict: not evidence, and never read again.
            reading(4, None, Some("четвёртый")),
            // A verdict whose piece kept no words still votes, and is read again.
            reading(5, Some("English"), None),
        ];
        let Language::One(language) = recording_language(&pieces) else {
            panic!("most pieces named Russian");
        };
        assert_eq!(language.name, "Russian");
        assert_eq!(
            language.declaration(),
            [11528, 8522, listen::ASR_TEXT],
            "the declaration is the model's own tag, closed by the marker"
        );
        assert_eq!(
            strays(&pieces, language),
            [2, 5],
            "the pieces that disagreed, and no other"
        );

        let tied = [
            reading(0, Some("Russian"), Some("раз")),
            reading(1, Some("English"), Some("one")),
        ];
        match recording_language(&tied) {
            Language::None(why) => assert!(why.contains("tie"), "{why}"),
            Language::One(language) => panic!(
                "a tie is not a majority, but {} was declared",
                language.name
            ),
        }
        let none = [reading(0, None, Some("шум")), reading(1, None, None)];
        assert!(
            matches!(recording_language(&none), Language::None(_)),
            "no verdicts, nothing declared"
        );
    }

    /// A second pass never loses a reading: the pieces it re-read take their new reading when
    /// it has words, and keep the first pass's when it has none. The reading that stands is
    /// priced by both passes, so the phase line's sums remain the call's whole work.
    #[test]
    fn a_second_pass_that_says_nothing_leaves_the_first_reading_standing() {
        let mut readings = [
            reading(0, Some("English"), Some("We left, brother.")),
            reading(1, Some("English"), Some("And nowhere to evacuate.")),
            reading(2, Some("Russian"), Some("не тронуто")),
        ];
        for index in 0..2 {
            let walk = &mut readings[index].1.0;
            walk.build_ms = 10.0;
            walk.front_ms = 20.0;
            walk.prefill_ms = 30.0;
            walk.decode_times = vec![1.0, 2.0];
        }
        let mut first = reading(0, Some("Russian"), Some("Уехали, брат."));
        first.1.0.build_ms = 5.0;
        first.1.0.front_ms = 6.0;
        first.1.0.prefill_ms = 7.0;
        first.1.0.decode_times = vec![3.0];
        // The declaration made the piece say nothing at all: not a reason to lose it.
        let mut silent = reading(1, Some("Russian"), None);
        silent.1.0.build_ms = 4.0;
        silent.1.0.front_ms = 5.0;
        silent.1.0.prefill_ms = 6.0;
        silent.1.0.decode_times = vec![4.0];
        hold_language(&mut readings, vec![first, silent]);
        assert_eq!(
            readings[0].1.1,
            Outcome::Read,
            "a re-read with words is the reading"
        );
        assert_eq!(
            readings[0].1.0.text, "Уехали, брат.",
            "the reading is the second pass's text"
        );
        assert_eq!(
            (
                readings[0].1.0.build_ms,
                readings[0].1.0.front_ms,
                readings[0].1.0.prefill_ms
            ),
            (15.0, 26.0, 37.0),
            "the standing reading carries both passes' cost"
        );
        let mut steps = readings[0].1.0.decode_times.clone();
        steps.sort_by(f64::total_cmp);
        assert_eq!(steps, [1.0, 2.0, 3.0], "both passes' steps are in the sum");
        assert_eq!(
            readings[1].1.1,
            Outcome::Read,
            "a re-read with nothing leaves the first pass's reading standing"
        );
        assert_eq!(
            readings[1].1.0.text, "And nowhere to evacuate.",
            "the first pass's text stands"
        );
        assert_eq!(
            (
                readings[1].1.0.build_ms,
                readings[1].1.0.front_ms,
                readings[1].1.0.prefill_ms
            ),
            (14.0, 25.0, 36.0),
            "a re-read that said nothing is still the call's work"
        );
        assert_eq!(readings[1].1.0.decode_times, [1.0, 2.0, 4.0]);
        assert_eq!(
            readings[2].1.1,
            Outcome::Read,
            "a piece that agreed is not read twice"
        );
        assert_eq!(readings[2].1.0.text, "не тронуто");
    }

    /// The rule's own arm: unset is the shipped route and unnamed, a boolean picks an arm and
    /// names it (which screens a take), and anything else is refused rather than defaulted.
    #[test]
    fn the_language_arm_parses_like_every_other_switch() {
        assert_eq!(resolved_of(None).unwrap(), (true, false));
        assert_eq!(resolved_of(Some("1".into())).unwrap(), (true, true));
        assert_eq!(resolved_of(Some("off".into())).unwrap(), (false, true));
        let error = format!("{:#}", resolved_of(Some("2".into())).unwrap_err());
        assert!(error.contains("MAHBOT_LANGUAGE `2`"), "{error}");
    }

    /// Spans walked through [`divide`] one by one: the production path the tests below take,
    /// with the span's label left out (that is what the call itself carries). The mask is the
    /// caller's, so a test says where the detector hears speech instead of hoping a synthetic
    /// signal makes `earshot` answer as it would on a voice; an empty mask marks no hop speech,
    /// which leaves a pause to the energy and the length alone.
    fn chunks(spans: Vec<Span>, audio: &[f32], mask: &[bool]) -> Vec<Span> {
        let hops = Hops::of(audio, mask.to_vec());
        spans
            .into_iter()
            .flat_map(|span| divide(Cut::SHIPPED, span, &hops))
            .collect()
    }

    fn rms(audio: &[f32]) -> f32 {
        (audio.iter().map(|v| v * v).sum::<f32>() / audio.len() as f32).sqrt()
    }

    /// The plan's regions without their chunk indexes: what the tiling tests
    /// compare against.
    fn tile(chunks: &[Span], samples: usize) -> Vec<Span> {
        tile_indexed(chunks, samples)
            .into_iter()
            .map(|(span, _)| span)
            .collect()
    }

    /// The whole-file-coverage invariant, in the form every tiling must hold.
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

    /// The tail sizes a rung's groups are built at, and the sizes it therefore runs: one per
    /// distinct group length. The sizes come from the same slices the pass runs, so they cannot
    /// disagree with the split.
    #[test]
    fn a_rungs_tail_sizes_follow_its_groups() {
        let sizes = |chunks: usize, group: usize| -> Vec<usize> {
            let indexes: Vec<usize> = (0..chunks).collect();
            let groups: Vec<&[usize]> = indexes.chunks(group).collect();
            group_sizes(&groups)
        };
        assert_eq!(sizes(4, 4), [4], "a rung that divides runs one size");
        assert_eq!(sizes(8, 4), [4], "and so does one with several full groups");
        assert_eq!(
            sizes(5, 4),
            [1, 4],
            "five chunks at a cap of four end in one"
        );
        assert_eq!(sizes(9, 4), [1, 4], "nine too");
        assert_eq!(sizes(6, 4), [2, 4], "six end in two");
        assert_eq!(sizes(3, 3), [3], "a rung the cap cannot fill");
        assert_eq!(sizes(1, 1), [1], "the per-chunk arm is one window");
        assert_eq!(sizes(7, 8), [7], "a rung narrower than its cap");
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

    /// A pause in `audio`: `hops` quiet hops from `at` snapped to the detector's grid, the
    /// detector marking none of them speech — and the middle hop of the run it makes, which is
    /// where a cut belongs. `level` is the span's tone; the run is filled at half the pause floor
    /// ([`PAUSE_LEVEL`] of `level`), so it is a pause with room to spare and a dip at zero is still
    /// the quieter of the two.
    fn pause(audio: &mut [f32], mask: &mut [bool], at: usize, hops: usize, level: f32) -> usize {
        let start = at / HOP_SAMPLES * HOP_SAMPLES;
        let quiet = level * PAUSE_LEVEL as f32 / 2.0;
        audio[start..start + hops * HOP_SAMPLES].fill(quiet);
        mask[start / HOP_SAMPLES..start / HOP_SAMPLES + hops].fill(false);
        (start / HOP_SAMPLES + hops / 2) * HOP_SAMPLES
    }

    /// A dip inside a word is not a boundary, however quiet it is: a stop closure is deeper than
    /// any gap between words, so a cut that maximises quietness tears a word in half. The cut
    /// takes the pause nearest its share even when the dip is quieter and nearer.
    #[test]
    fn a_cut_takes_a_pause_over_a_deeper_dip() {
        const TONE: f32 = 0.1;
        const DIP: usize = 8 * HOP_SAMPLES;
        const PAUSE: usize = 20;
        let aim = CUT_SECONDS * RATE as usize;
        let mut audio = vec![TONE; 3 * aim];
        let mut mask = vec![true; audio.len() / HOP_SAMPLES];
        // A closure at zero amplitude, eight hops either side of the share, and a genuine pause
        // — quieter than speech, louder than the closure — thirty hops past it.
        let mut expected = Vec::new();
        for at in [aim, 2 * aim] {
            audio[at - DIP..at + DIP].fill(0.0);
            expected.push(pause(
                &mut audio,
                &mut mask,
                at + 20 * HOP_SAMPLES,
                PAUSE,
                TONE,
            ));
        }
        let cuts = chunks(
            vec![Span {
                start: 0,
                end: audio.len(),
            }],
            &audio,
            &mask,
        );
        assert_eq!(cuts.len(), 3, "three aims are three pieces");
        for (i, (cut, want)) in cuts.iter().zip(&expected).enumerate() {
            assert_eq!(
                cut.end, *want,
                "cut {i} lands in the middle of the pause at {want}, not in the deeper dip"
            );
            assert!(
                rms(&audio[cut.end..cut.end + HOP_SAMPLES]) < rms(&audio[..HOP_SAMPLES]) / 10.0,
                "cut {i} is in silence, not in speech"
            );
        }
    }

    /// A cut lands in the middle of the pause nearest its even share of the span, on either side
    /// of the share; every piece stays inside the bound, and none is a fragment.
    #[test]
    fn a_cut_lands_in_the_pause_nearest_its_share() {
        const TONE: f32 = 0.5;
        const PAUSE: usize = 20;
        let cut = Cut::SHIPPED;
        let aim = cut.aim_samples();
        let span = 5 * aim;
        let mut audio = vec![TONE; span];
        let mut mask = vec![true; span / HOP_SAMPLES];
        // The first pause before its share and the rest after it: the window has to look both
        // ways to take them all.
        let mut expected = Vec::new();
        for k in 1..5 {
            let share = k * span / 5;
            let at = if k % 2 == 1 {
                share - 30 * HOP_SAMPLES
            } else {
                share + 6 * HOP_SAMPLES
            };
            expected.push(pause(&mut audio, &mut mask, at, PAUSE, TONE));
        }
        let cuts = chunks(
            vec![Span {
                start: 0,
                end: audio.len(),
            }],
            &audio,
            &mask,
        );
        assert_eq!(cuts.len(), 5, "five aims are five pieces");
        for (i, (cut, want)) in cuts.iter().zip(&expected).enumerate() {
            assert_eq!(
                cut.end, *want,
                "cut {i} lands in the middle of the pause nearest its share"
            );
        }
        // The window is two-sided: a pause after a share is taken as well as one before it.
        let shares: Vec<usize> = (1..5).map(|k| k * span / 5).collect();
        assert!(
            cuts.iter()
                .zip(&shares)
                .any(|(cut, share)| cut.end > *share),
            "a two-sided cut reaches a pause after its share"
        );
        assert!(
            cuts.iter()
                .zip(&shares)
                .any(|(cut, share)| cut.end < *share),
            "and one before it"
        );
        for piece in &cuts {
            let len = piece.end - piece.start;
            assert!(
                len >= MIN_CHUNK_SAMPLES,
                "no piece is a fragment: {piece:?}"
            );
            assert!(
                len <= cut.longest_piece_samples(),
                "no piece reaches past the bound: {piece:?}"
            );
        }
    }

    /// With no pause in reach the cut is the rule the tree shipped: the quietest hop of the half
    /// second around the share. The detector marks every hop speech here, so no run of quiet hops
    /// can be a pause whatever its length.
    #[test]
    fn a_cut_with_no_pause_in_reach_takes_the_quietest_hop() {
        let cut = Cut::SHIPPED;
        let aim = cut.aim_samples();
        let span = 5 * aim;
        // On the detector's own hop grid, the first notch before its share and the rest
        // after it: the fallback window has to look both ways to take them all.
        let notches: Vec<usize> = (1..5)
            .map(|k| {
                let offset = if k % 2 == 0 { 8 } else { -8 };
                ((k * span / 5) as isize + offset * HOP_SAMPLES as isize) as usize / HOP_SAMPLES
                    * HOP_SAMPLES
            })
            .collect();
        let average = 0.5f32;
        let audio: Vec<f32> = (0..span)
            .map(|i| {
                let hop = i / HOP_SAMPLES * HOP_SAMPLES;
                if notches.contains(&hop) { 0.0 } else { average }
            })
            .collect();
        let mask = vec![true; span / HOP_SAMPLES];
        let cuts = chunks(
            vec![Span {
                start: 0,
                end: audio.len(),
            }],
            &audio,
            &mask,
        );
        assert_eq!(cuts.len(), 5, "five aims are five pieces");
        for (i, (cut, notch)) in cuts.iter().zip(&notches).enumerate() {
            assert_eq!(
                cut.end, *notch,
                "cut {i} takes the quietest hop of the half second around its share"
            );
        }
    }

    /// A pause further away than the reach is not taken: the cut falls back to the half second
    /// around its share, which is what keeps the search from wandering to the far end of a span.
    #[test]
    fn a_pause_out_of_reach_is_not_taken() {
        const TONE: f32 = 0.5;
        let cut = Cut::SHIPPED;
        let aim = cut.aim_samples();
        let mut audio = vec![TONE; 2 * aim];
        let mut mask = vec![true; audio.len() / HOP_SAMPLES];
        // A dip inside the half second, and a pause two seconds past the share — past the
        // 1.5 s reach and inside the bound.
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

    /// The cut-quality count sees a word torn in half and does not see a cut in a pause: a span
    /// whose only quiet hop is a closure inside a word is cut there by the fallback and counted,
    /// while the same span with a genuine pause is cut in the pause and not counted.
    #[test]
    fn a_cut_on_speech_is_counted_and_a_cut_in_a_pause_is_not() {
        const TONE: f32 = 0.5;
        let aim = Cut::SHIPPED.aim_samples();
        let share = aim / HOP_SAMPLES * HOP_SAMPLES;
        // No pause anywhere: the detector marks every hop speech and the only quiet hop is a
        // closure — quieter than the tone, far above a pause — so the cut lands on speech.
        let mut audio = vec![TONE; 2 * aim];
        let mask = vec![true; audio.len() / HOP_SAMPLES];
        audio[share - 2 * HOP_SAMPLES..share + 2 * HOP_SAMPLES].fill(TONE / 4.0);
        let quality = CutPlan::with_mask(&audio, mask, Cut::SHIPPED).quality();
        assert_eq!(quality.cuts, 1, "two aims are one cut");
        assert_eq!(
            quality.on_speech, 1,
            "a cut in a closure is a cut on speech"
        );

        // A genuine pause at the share is a boundary the count does not see as speech.
        let mut audio = vec![TONE; 2 * aim];
        let mut mask = vec![true; audio.len() / HOP_SAMPLES];
        let at = pause(&mut audio, &mut mask, share, 20, TONE);
        let plan = CutPlan::with_mask(&audio, mask, Cut::SHIPPED);
        let quality = plan.quality();
        assert_eq!(quality.cuts, 1);
        assert_eq!(plan.pieces[0].end, at, "the cut is the pause's middle");
        assert_eq!(quality.on_speech, 0, "a cut in a pause is not on speech");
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

    /// The aim is the most a piece's share may be, not a divisor of the stretch: one aim is one
    /// piece, and a fragment over it is two halves — the fewest equal pieces that keep every share
    /// at most the aim.
    #[test]
    fn a_stretch_over_the_aim_is_two_halves() {
        let aim = CUT_SECONDS * RATE as usize;
        let audio = vec![0.1f32; 2 * aim];
        let over = Span {
            start: 0,
            end: aim + MIN_CHUNK_SAMPLES,
        };
        let pieces = chunks(vec![over], &audio, &[]);
        assert_eq!(
            pieces.len(),
            2,
            "an aim and a fragment more is two pieces, not one whose share is over the aim"
        );
        for piece in &pieces {
            let len = piece.end - piece.start;
            assert!(
                len <= Cut::SHIPPED.longest_piece_samples(),
                "a piece of a stretch just over the aim stays inside the bound"
            );
        }
    }

    /// No span length leaves a piece past the bound, the tail included: a cut clamps the piece
    /// it ends but the stretch after it is the one an early pause lengthens, and a piece past the
    /// bound needs a rung the ladder does not have. The mask marks a twenty-hop pause every forty
    /// hops, so every share has a pause middle within twenty hops of it: this sweeps the bound
    /// with a pause close at hand, and the reach's own edge — a pause just past it — is
    /// [`a_pause_out_of_reach_is_not_taken`]'s.
    #[test]
    fn no_division_leaves_a_piece_past_the_bound() {
        let cut = Cut::SHIPPED;
        let longest = cut.longest_piece_samples();
        // Varying hop levels, not a flat tone: a flat one leaves every hop equally quiet, so
        // the cut always takes the first in its window and the branch that moves a cut later
        // never runs.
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

    /// The one-sided arm searches only backwards — the reach before its share — so a span of
    /// nearly two aims is two pieces and its cut stays at or before the share.
    #[test]
    fn a_one_sided_cut_never_reaches_past_its_share() {
        let cut = Cut::at(CUT_SECONDS, false);
        let aim = cut.aim_samples();
        let audio = vec![0.1f32; 2 * aim - aim / 3];
        let cuts = divide(
            cut,
            Span {
                start: 0,
                end: audio.len(),
            },
            &Hops::of(&audio, Vec::new()),
        );
        assert_eq!(cuts.len(), 2, "a span of nearly two aims is two pieces");
        assert!(
            cuts[0].end <= audio.len() / 2,
            "the cut stayed at or before its share: {} against {}",
            cuts[0].end,
            audio.len() / 2
        );
    }

    /// The plan gives each region the index of the chunk it was cut from, and the background
    /// regions none.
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

        // A fixed seed makes a failure reproducible; the generator is the crate's
        // own (`wake` seeds `StdRng` the same way).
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
        // The same answer arrives as punctuation: the model answered nothing, and a
        // lone mark is not a reading of the audio either.
        for text in ["", "   ", "\n\t ", ".", "。", " — ", "..."] {
            assert!(
                guard(Cut::SHIPPED, text, 1.0) == Outcome::Silent,
                "an empty transcript is the model's own no-speech"
            );
        }
    }

    #[test]
    fn an_ordinary_sentence_is_a_reading() {
        assert_eq!(
            guard(Cut::SHIPPED, "the meeting starts in ten minutes", 2.5),
            Outcome::Read,
            "an ordinary sentence is a reading"
        );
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

    /// The failure this feature exists to remove: a generic word over seconds of
    /// unclear audio is the model's placeholder, and it is never returned as a reading.
    /// The threshold is the aim, so a piece shorter than one keeps its one- or two-word
    /// reading.
    #[test]
    fn a_generic_word_over_seconds_of_audio_is_refused() {
        // The aim, and the longest piece a cut can leave: both are at or over it, and both
        // are refused.
        let longest_seconds = Cut::SHIPPED.longest_piece_samples() as f64 / f64::from(RATE);
        for seconds in [CUT_SECONDS as f64, longest_seconds] {
            for text in ["Okay.", "Hello.", "Yeah.", "Thank you."] {
                assert!(
                    guard(Cut::SHIPPED, text, seconds) == Outcome::Refused(Refusal::Filler),
                    "`{text}` over {seconds} s of audio is not a reading of it"
                );
            }
        }
        // A piece shorter than the aim keeps its short reading: a whole span that short is a
        // short utterance, not a placeholder over seconds of audio.
        assert!(
            guard(Cut::SHIPPED, "Yes.", 1.0) == Outcome::Read,
            "one word in a second is speech"
        );
        assert!(
            guard(Cut::SHIPPED, "Да нет.", CUT_SECONDS as f64 - 0.5) == Outcome::Read,
            "two words over a piece shorter than the aim is speech"
        );
        assert!(
            guard(Cut::SHIPPED, "Okay, let us begin.", 2.0) == Outcome::Read,
            "four words in two seconds is speech"
        );
    }

    // ── the result, without a model ────────────────────────────────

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
    fn merging_leaves_the_tiled_coverage_alone() {
        let samples = 1_000;
        let plan = tile(
            &[
                Span {
                    start: 200,
                    end: 400,
                },
                Span {
                    start: 700,
                    end: 900,
                },
            ],
            samples,
        );
        let regions: Vec<Region> = plan
            .iter()
            .map(|span| region(span.start, span.end, None, Some("Music")))
            .collect();
        let merged = merge(regions.clone());
        assert_eq!(
            merged,
            vec![region(0, samples, None, Some("Music"))],
            "one label over the whole input is one region"
        );
        let covered = |list: &[Region]| list.iter().map(|r| r.end - r.start).sum::<usize>();
        assert_eq!(
            covered(&merged),
            covered(&regions),
            "a merge changes the seams, not the coverage"
        );
        assert_eq!(
            (merged[0].start, merged[0].end),
            (0, samples),
            "the merged region spans exactly what its parts did"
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
    fn every_region_list_retimes_to_an_ordered_time_base() {
        for seed in 0..200u64 {
            let values = crate::report::pseudo_rand(64, seed);
            let total = 1_600 + (values[0].abs() * 100_000.0) as usize;
            let mut cuts: Vec<usize> = vec![0];
            for (i, value) in values.iter().enumerate().skip(1) {
                let step = ((value + 1.0) / 2.0 * 1_000.0) as usize + 1;
                cuts.push((cuts[i - 1] + step).min(total));
            }
            cuts.push(total);
            cuts.dedup();
            let regions: Vec<Region> = cuts
                .windows(2)
                .map(|pair| region(pair[0], pair[1], None, None))
                .collect();
            let samples = total * 3;
            let out = retime(regions, 48_000, samples);
            assert!(
                out.first().is_some_and(|region| region.start == 0),
                "seed {seed}: the first region starts at 0"
            );
            assert_eq!(
                out.last().map(|region| region.end),
                Some(samples),
                "seed {seed}: the last region ends at the input's length"
            );
            assert!(
                out.iter().all(|region| region.start < region.end),
                "seed {seed}: every region has a positive length"
            );
            assert!(
                out.windows(2).all(|pair| pair[0].end == pair[1].start),
                "seed {seed}: regions meet without a hole or an overlap"
            );
        }
    }

    fn transcription(regions: Vec<Region>) -> Transcription {
        Transcription {
            sample_rate: RATE,
            samples: 300,
            gain: 1.0,
            regions,
        }
    }

    #[test]
    fn the_result_contract_holds_in_every_build() {
        let good = transcription(vec![
            region(0, 100, None, Some("Music")),
            region(100, 300, Some("hello"), None),
        ]);
        assert!(good.check().is_ok(), "a tiling result is accepted");

        let mut hole = good.clone();
        hole.regions[1].start = 120;
        assert!(hole.check().is_err(), "a gap between regions is refused");

        let mut short = good.clone();
        short.regions[1].end = 299;
        assert!(
            short.check().is_err(),
            "a result short of its input ends early is refused"
        );

        // A reading that produced nothing keeps its text out of the answer and must say
        // what the audio is instead: the label is the whole answer of an unread region.
        let mut unread = good.clone();
        unread.regions[1] = region(100, 300, None, None);
        assert!(
            unread.check().is_err(),
            "a region with neither a transcript nor a label is refused"
        );

        // "Speech, found but not read" is a legal region: the label says the audio holds
        // words and nothing says they were read.
        let mut claimed = good.clone();
        claimed.regions[1] = region(100, 300, None, Some("Speech"));
        assert!(
            claimed.check().is_ok(),
            "\"speech, found but not read\" is a legal region"
        );
        claimed.regions[1].read = true;
        assert!(
            claimed.check().is_err(),
            "a region marked read with no transcript is refused"
        );

        let mut both = good.clone();
        both.regions[1].label = Some("Speech".to_string());
        assert!(
            both.check().is_err(),
            "a label beside a transcript is refused"
        );
    }

    #[test]
    fn the_ladder_covers_the_cut_and_refuses_a_longer_chunk() {
        // The refusal instead of a clamp: a chunk longer than the top rung would
        // otherwise have its tail cut off silently by the padding.
        assert!(
            rung_frames(FRAME_RUNGS[FRAME_RUNGS.len() - 1]).is_ok(),
            "the top rung is a rung"
        );
        assert!(
            rung_frames(FRAME_RUNGS[FRAME_RUNGS.len() - 1] + 1).is_err(),
            "a chunk past the ladder is refused, not truncated"
        );
        // And no cut can leave one: with a span far longer than the aim, every piece is
        // inside the bound the cut holds a piece to, which the top rung covers.
        let aim = CUT_SECONDS * RATE as usize;
        let audio = vec![0.5f32; 4 * aim + 1_234];
        let span = Span {
            start: 0,
            end: audio.len(),
        };
        let pieces = divide(Cut::SHIPPED, span, &Hops::of(&audio, Vec::new()));
        assert_eq!(pieces.len(), 5, "four aims and a remainder are five pieces");
        for piece in &pieces {
            let frames = frames_of(piece.end - piece.start);
            assert!(
                piece.end - piece.start <= Cut::SHIPPED.longest_piece_samples(),
                "a piece is inside the bound the cut holds it to"
            );
            assert!(
                frames <= FRAME_RUNGS[FRAME_RUNGS.len() - 1],
                "a piece of {frames} frames is inside the ladder"
            );
            assert!(
                rung_frames(frames).is_ok(),
                "every piece a cut leaves has a rung"
            );
        }
    }

    /// The untouched path's own handover: a peak past full scale is divided out, and nothing else
    /// about the audio's level is touched — no conditioning, no recogniser gain.
    #[test]
    fn the_untouched_path_divides_only_a_peak_past_full_scale() {
        assert_eq!(
            untouched_gain(&[]),
            1.0,
            "a silent input has no peak to divide"
        );
        assert_eq!(
            untouched_gain(&[0.008, -0.004]),
            1.0,
            "a quiet clip is left quiet"
        );
        assert_eq!(
            untouched_gain(&[0.5, -1.0]),
            1.0,
            "full scale is not past it"
        );
        assert_eq!(
            untouched_gain(&[0.5, -2.0]),
            0.5,
            "a peak past it is divided out"
        );
    }

    /// The untouched path reads a recording at its own length — a trailing partial hop padded, not
    /// dropped — and refuses a recording longer than one encoder pass by name, at the table's own
    /// limit.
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
