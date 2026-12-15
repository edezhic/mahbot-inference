// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Listening: mel front end, the encoder tail in groups, the rung ladder that decodes a recording in
//! pieces, and the prompt pass that several pieces share.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use anyhow::{Context as _, Result, anyhow, bail, ensure};

use crate::graphs::{self, Compiled};
use crate::host;
use crate::lanes;
use crate::loader::{Class, Config, Head, Pair, Store};
use crate::report;
use crate::tokenizer::Decoder;

pub const SAMPLE_RATE: u32 = 16_000;

pub const MEL_FRAMES: usize = 76;

pub const WINDOW_SAMPLES: usize = 12_160;
const _: () = assert!(WINDOW_SAMPLES == MEL_FRAMES * graphs::MEL_HOP);

pub const SCORE_STRIDE_SAMPLES: usize = 16 * graphs::MEL_HOP;

pub const PASS_SAMPLES: usize = 30 * SAMPLE_RATE as usize;

pub const ASR_MAX_NEW: usize = 2_048;

pub const ASR_HEAD_IDS: [usize; 3] = [151644, 8948, 198];
pub const ASR_TEXT_IDS: [usize; 6] = [151645, 198, 151644, 872, 198, 151669];
pub const ASR_TAIL_IDS: [usize; 6] = [151670, 151645, 198, 151644, 77091, 198];
pub const ASR_EOS: usize = 151645;
pub const ASR_TEXT: usize = 151704;

const NO_LANGUAGE: &str = "None";

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Verdict {
    pub name: String,
    pub(crate) ids: Vec<usize>,
}

impl Verdict {
    pub fn declaration(&self) -> Vec<usize> {
        let mut ids = self.ids.clone();
        ids.push(ASR_TEXT);
        ids
    }
}

fn name_of(tag: &str) -> Option<&str> {
    let rest = tag.trim().strip_prefix("language")?;
    if !rest.starts_with(|c: char| c.is_whitespace()) {
        return None;
    }
    let name = rest.trim();
    (!name.is_empty() && !name.eq_ignore_ascii_case(NO_LANGUAGE)).then_some(name)
}

fn tag_of(decoder: &Decoder, ids: &[usize]) -> Option<Verdict> {
    let name = name_of(&decoder.decode(ids))?.to_string();
    Some(Verdict {
        name,
        ids: ids.to_vec(),
    })
}

pub const ASR_EOS_ALSO: usize = 151643;

pub fn is_asr_eos(id: usize) -> bool {
    id == ASR_EOS || id == ASR_EOS_ALSO
}

fn prompt_len(tokens: usize, declared: usize) -> usize {
    ASR_HEAD_IDS.len() + ASR_TEXT_IDS.len() + tokens + ASR_TAIL_IDS.len() + declared
}

pub(crate) struct Front {
    mel: Arc<Mutex<Compiled>>,
    encoder: Arc<Mutex<Compiled>>,
    projector: Arc<Mutex<Compiled>>,
    batch: usize,
    samples: usize,
    build_ms: f64,
}

/// The mel graphs a process keeps, keyed by `(frames, bins, batch)` — a small LRU: an evicted
/// entry is a recompile, never a wrong answer.
const MEL_GRAPH_ENTRIES: usize = 4;

type MelGraphs = (
    HashMap<(usize, usize, usize), Arc<Mutex<Compiled>>>,
    std::collections::VecDeque<(usize, usize, usize)>,
);

fn mel_graphs() -> &'static Mutex<MelGraphs> {
    static MEL: OnceLock<Mutex<MelGraphs>> = OnceLock::new();
    MEL.get_or_init(|| Mutex::new((HashMap::new(), std::collections::VecDeque::new())))
}

fn mel_graph(frames: usize, bins: usize, batch: usize) -> Result<Arc<Mutex<Compiled>>> {
    let batch = batch.max(1);
    let mut guard = mel_graphs().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(graph) = guard.0.get(&(frames, bins, batch)) {
        let graph = Arc::clone(graph);
        guard.1.retain(|key| *key != (frames, bins, batch));
        guard.1.push_back((frames, bins, batch));
        return Ok(graph);
    }
    let graph = Arc::new(Mutex::new(crate::report::compiled("mel", || {
        graphs::mel_frontend(frames, bins, batch)
    })?));
    while guard.0.len() >= MEL_GRAPH_ENTRIES {
        let Some(oldest) = guard.1.pop_front() else {
            break;
        };
        guard.0.remove(&oldest);
    }
    guard.0.insert((frames, bins, batch), Arc::clone(&graph));
    guard.1.push_back((frames, bins, batch));
    Ok(graph)
}

impl Front {
    pub(crate) fn build(pair: &Arc<Pair>, frames: usize, batch: usize) -> Result<Self> {
        let batch = batch.max(1);
        let t = crate::report::Stopwatch::start();
        let tokens = graphs::asr_tokens(frames);
        let samples = graphs::MEL_HOP * frames;
        let mel = mel_graph(frames, pair.sound.clip().mel_bins, batch)?;
        let encoder = Arc::new(Mutex::new(crate::report::compiled("encoder", || {
            graphs::asr_encoder(pair.sound.clone(), frames, batch)
        })?));
        let projector = Arc::new(Mutex::new(crate::report::compiled("projector", || {
            graphs::projector_chain(pair.clone(), batch * tokens)
        })?));
        Ok(Self {
            mel,
            encoder,
            projector,
            batch,
            samples,
            build_ms: t.ms(),
        })
    }

    pub(crate) fn build_ms(&self) -> f64 {
        self.build_ms
    }

    fn forward(&self, windows: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        let (batch, samples) = (self.batch, self.samples);
        if windows.len() != batch {
            return Err(anyhow!(
                "{} windows in a front end built for {batch}",
                windows.len()
            ));
        }
        let mut audio = Vec::with_capacity(batch * samples);
        for window in windows {
            if window.len() != samples {
                return Err(anyhow!(
                    "a {}-sample window in a front end built for {samples}",
                    window.len()
                ));
            }
            audio.extend_from_slice(window);
        }
        split_windows(self.pass(audio)?, batch)
    }

    fn pass(&self, audio: Vec<f32>) -> Result<Vec<f32>> {
        let mel = self
            .mel
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .run(&[("audio".into(), audio)]);
        let encoder = self
            .encoder
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .run(&[("mel".into(), first(mel, "mel front end")?)]);
        first(
            self.projector
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .run(&[("features".into(), first(encoder, "encoder")?)]),
            "projector",
        )
    }

    pub(crate) fn run(&self, audio: Vec<f32>) -> Result<Vec<f32>> {
        let samples = self.samples;
        if audio.len() != samples {
            return Err(anyhow!(
                "a {}-sample chunk in a front end built for {samples}",
                audio.len()
            ));
        }
        self.pass(audio)
    }
}

struct Rung {
    front: RungFront,
    decode: Arc<Shared>,
    tokens: usize,
}

enum RungFront {
    Fused(Front),
    Grouped(GroupFront),
}

// 160: the longest piece a cut can leave (`CUT_SECONDS` plus two half-second allowances) at its
// rung's prompt rows and token budget, rounded up to eight; `the_capacity_is_the_longest_pieces_need`
// derives it, so retuning the aim without the capacity fails there.
pub const RUNG_CAPACITY: usize = 160;

// Four: the pieces one prompt pass carries. A pass runs the body's weights once per call whatever its
// row count, so part of it is cost several pieces can share — a larger share of a short pass than of
// a long one, because a few rows do not saturate the multiply. The processor groups pieces this way;
// the graphics device gives each lane its own plane instead. Measured on an M3 Pro (11 cores,
// Accelerate BLAS, one-minute load 3.5-8.2 across the takes), a pass costs 325, 378, 403 and 417 ms
// at 47, 63, 79 and 95 prompt rows, and four pieces cost 2.42, 2.84 and 3.25 of those passes at 63,
// 79 and 95 rows — 1.65x, 1.41x and 1.23x — with three pieces at 47 rows at 1.71x and two at 79 at
// 1.16-1.43x across takes. Four is where the gain and the transient meet: the transient grows with
// the group — four pieces hold four pieces' rows — and eight were not measured. Four is also the
// tail group's default size (`MAHBOT_TAIL_GROUP` moves it over 3..=8), so a full tail group's pieces
// share one pass; a rung the front end reads one piece at a time still batches through the caller's
// buffer, which is why it has one.
//
// The recording, alternating the tree before and after: a prompt pass is 0.37, 0.43 and 0.41 of the
// 10 s, 30 s and 318 s recognition rows' warm arms taken a piece at a time, and 0.31-0.37, 0.37 and
// 0.33-0.39 of them once four pieces share it. The pinned long recording's passes come out 1.39x
// faster: its warm arm 58.99 and 54.33 s against 47.59 and 51.41 s, the 30 s row 6.73 and 5.84 s
// against 5.08 and 5.41 s, the 10 s row 1.94 and 1.95 s against 1.75 and 1.82 s. The per-rung
// figures are medians of 8, 16 and 6 passes, and their spread across this machine's other load is
// 0.76-1.9 of the median — one take's ratio is worth nothing here, a rung's medians are what is
// quoted; the shares are one take each, the machine at load 3.5-8.2 throughout.
//
// It holds four pieces' key/value rows — 18 to 22 MiB each by rung — until the last of them has been
// decoded: a fixed ~90 MiB whatever the recording, and because freed pages are not returned the long
// row's peak footprint carries one such transient per rung that batches.
pub const PROMPT_GROUP: usize = 4;

impl Rung {
    fn build(pair: &Arc<Pair>, frames: usize, sizes: &[usize]) -> Result<Self> {
        let front = if sizes == [1] {
            RungFront::Fused(Front::build(pair, frames, 1)?)
        } else {
            RungFront::Grouped(GroupFront::build(pair, frames, sizes)?)
        };
        Ok(Self {
            front,
            decode: shared_decode(pair)?,
            tokens: graphs::asr_tokens(frames),
        })
    }
}

/// The pair is held **weakly** and matched by `Arc::ptr_eq`, never by path: a second `Pair`
/// over the same files is a second set of weights.
fn decode_slot() -> &'static Mutex<Option<(Weak<Pair>, Arc<Shared>)>> {
    static DECODE: OnceLock<Mutex<Option<(Weak<Pair>, Arc<Shared>)>>> = OnceLock::new();
    DECODE.get_or_init(|| Mutex::new(None))
}

fn shared_decode(pair: &Arc<Pair>) -> Result<Arc<Shared>> {
    let mut guard = decode_slot().lock().unwrap_or_else(|e| e.into_inner());
    if let Some((held, decode)) = guard.as_ref() {
        if held.upgrade().is_some_and(|held| Arc::ptr_eq(&held, pair)) {
            return Ok(Arc::clone(decode));
        }
    }
    let decode = Shared::new(decode_graph(pair, RUNG_CAPACITY)?);
    *guard = Some((Arc::downgrade(pair), Arc::clone(&decode)));
    Ok(decode)
}

pub(crate) fn clear_graph_caches() {
    *decode_slot().lock().unwrap_or_else(|e| e.into_inner()) = None;
    *lane_slot().lock().unwrap_or_else(|e| e.into_inner()) = None;
    let mut mel = mel_graphs().lock().unwrap_or_else(|e| e.into_inner());
    mel.0.clear();
    mel.1.clear();
}

pub(crate) struct GroupFront {
    mel: Arc<Mutex<Compiled>>,
    convs: Compiled,
    sizes: BTreeMap<usize, GroupGraphs>,
    tokens: usize,
    samples: usize,
    dim: usize,
    flat: usize,
}

struct GroupGraphs {
    tail: Compiled,
    projector: Compiled,
}

impl GroupFront {
    pub(crate) fn build(pair: &Arc<Pair>, frames: usize, sizes: &[usize]) -> Result<Self> {
        let tokens = graphs::asr_tokens(frames);
        let bins = pair.sound.clip().mel_bins;
        let mel = mel_graph(frames, bins, 1)?;
        let convs = crate::report::compiled("encoder-convs", || {
            graphs::asr_encoder_front(pair.sound.clone(), frames)
        })?;
        let mut built = BTreeMap::new();
        for &size in sizes {
            let mut tail = crate::report::compiled("encoder-tail", || {
                graphs::asr_encoder_tail(pair.sound.clone(), frames, size)
            })?;
            if !tail.runner.bind_resident_input("flat") {
                bail!("the {size}-window encoder tail has no `flat` input to gather rows into");
            }
            let projector = crate::report::compiled("projector-group", || {
                graphs::projector_chain(pair.clone(), size * tokens)
            })?;
            built.insert(size, GroupGraphs { tail, projector });
        }
        Ok(Self {
            mel,
            convs,
            sizes: built,
            tokens,
            samples: graphs::MEL_HOP * frames,
            dim: pair.sound.clip().projection_dim,
            flat: graphs::flat_width(bins),
        })
    }

    fn forward_group(&mut self, windows: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        if windows.is_empty() {
            return Ok(Vec::new());
        }
        let wanted = windows.len();
        let Some((&size, graphs)) = self.sizes.range_mut(wanted..).next() else {
            bail!("a group of {wanted} windows in a front end with no tail that wide");
        };
        let (tokens, flat, samples) = (self.tokens, self.flat, self.samples);
        let mut mel_graph = self.mel.lock().unwrap_or_else(|e| e.into_inner());
        for (slot, window) in windows.iter().enumerate() {
            if window.len() != samples {
                bail!(
                    "a {}-sample window in a front end built for {samples}",
                    window.len()
                );
            }
            let mel = first(mel_graph.run_slices(&[("audio", window)]), "mel front end")?;
            let front = first(self.convs.run_slices(&[("mel", &mel)]), "conv front")?;
            if front.len() != tokens * flat {
                bail!(
                    "the conv front answered {} values for {} rows of {flat}",
                    front.len(),
                    tokens
                );
            }
            if !graphs
                .tail
                .runner
                .write_resident_rows("flat", slot * tokens, flat, &front)
            {
                bail!("the encoder tail refused window {slot}'s rows");
            }
        }
        if wanted < size {
            let zeros = vec![0f32; (size - wanted) * tokens * flat];
            if !graphs
                .tail
                .runner
                .write_resident_rows("flat", wanted * tokens, flat, &zeros)
            {
                bail!("the encoder tail refused its {} empty slots", size - wanted);
            }
        }
        let encoded = first(graphs.tail.run(&[]), "encoder tail")?;
        let projected = first(
            graphs.projector.run(&[("features".into(), encoded)]),
            "projector",
        )?;
        let mut split = split_windows(projected, size)?;
        split.truncate(wanted);
        Ok(split)
    }
}

// 16: where a group stops paying for itself — 2.75× sixteen single-window passes, no better at 32.
pub const GROUP: usize = 16;

pub const PAIR: usize = 2;

pub const TAIL_GROUP: usize = 4;

pub const MAX_TAIL_GROUP: usize = 8;

pub const MIN_TAIL_GROUP: usize = 3;

pub(crate) fn tail_group() -> Result<(usize, bool)> {
    tail_group_of(std::env::var_os("MAHBOT_TAIL_GROUP"))
}

fn tail_group_of(value: Option<std::ffi::OsString>) -> Result<(usize, bool)> {
    let named = value.is_some();
    let cap = crate::guard::whole_number(value, TAIL_GROUP as u64, "MAHBOT_TAIL_GROUP")?;
    if cap > MAX_TAIL_GROUP as u64 {
        bail!("MAHBOT_TAIL_GROUP `{cap}` is above the {MAX_TAIL_GROUP}-chunk ceiling");
    }
    Ok((cap as usize, named))
}

pub(crate) fn rung_group_size(chunks: usize, cap: usize) -> usize {
    let cap = cap.min(chunks);
    if cap < MIN_TAIL_GROUP {
        return 1;
    }
    cap
}

pub struct Listener {
    pair: Arc<Pair>,
    tokens: usize,
    dim: usize,
    single: Option<Front>,
    paired: Option<Front>,
}

impl Listener {
    pub fn new(pair: Arc<Pair>) -> Self {
        Self {
            tokens: graphs::asr_tokens(MEL_FRAMES),
            dim: pair.sound.clip().projection_dim,
            pair,
            single: None,
            paired: None,
        }
    }

    fn front(&mut self, batch: usize) -> Result<&mut Front> {
        let slot = match batch {
            1 => &mut self.single,
            PAIR => &mut self.paired,
            other => {
                return Err(anyhow!(
                    "a {other}-window pass in a listener that holds a one-window and a \
                     {PAIR}-window front end"
                ));
            }
        };
        if slot.is_none() {
            *slot = Some(Front::build(&self.pair, MEL_FRAMES, batch)?);
        }
        Ok(slot.as_mut().expect("the front end was built just above"))
    }

    pub(crate) fn bring_up(&mut self) -> Result<()> {
        self.front(PAIR)?;
        Ok(())
    }

    fn embed_windows(&mut self, batch: usize, windows: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        let (tokens, dim) = (self.tokens, self.dim);
        let projected = self.front(batch)?.forward(windows)?;
        projected
            .iter()
            .map(|rows| embed_rows(rows, tokens, dim))
            .collect()
    }

    pub fn embed(&mut self, samples_16k: &[f32]) -> Result<Vec<f32>> {
        let window = trailing_window(samples_16k);
        Ok(self.embed_windows(1, &[&window])?.remove(0))
    }

    pub fn embed_pair(&mut self, first: &[f32], second: &[f32]) -> Result<[Vec<f32>; PAIR]> {
        let both = [trailing_window(first), trailing_window(second)];
        Ok(self
            .embed_windows(PAIR, &[&both[0], &both[1]])?
            .try_into()
            .expect("a two-window pass answers two embeddings"))
    }
}

pub(crate) trait Embedder {
    fn embed_group(&mut self, windows: &[Vec<f32>]) -> Result<Vec<Vec<f32>>>;
}

impl Embedder for GroupFront {
    fn embed_group(&mut self, windows: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let windows: Vec<Vec<f32>> = windows.iter().map(|w| trailing_window(w)).collect();
        let refs: Vec<&[f32]> = windows.iter().map(Vec::as_slice).collect();
        let (tokens, dim) = (self.tokens, self.dim);
        self.forward_group(&refs)?
            .into_iter()
            .map(|projected| embed_rows(&projected, tokens, dim))
            .collect()
    }
}

impl Embedder for Listener {
    fn embed_group(&mut self, windows: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        if let [first, second] = windows {
            return Ok(self.embed_pair(first, second)?.to_vec());
        }
        windows.iter().map(|window| self.embed(window)).collect()
    }
}

pub(crate) fn trailing_window(samples_16k: &[f32]) -> Vec<f32> {
    let mut window = vec![0f32; WINDOW_SAMPLES];
    let take = samples_16k.len().min(WINDOW_SAMPLES);
    window[WINDOW_SAMPLES - take..].copy_from_slice(&samples_16k[samples_16k.len() - take..]);
    window
}

fn embed_rows(projected: &[f32], tokens: usize, dim: usize) -> Result<Vec<f32>> {
    Ok(l2(&mean_pool(projected, tokens, dim)?))
}

fn first(outs: Vec<Vec<f32>>, what: &str) -> Result<Vec<f32>> {
    outs.into_iter()
        .next()
        .ok_or_else(|| anyhow!("the {what} returned no output"))
}

fn split_windows(projected: Vec<f32>, batch: usize) -> Result<Vec<Vec<f32>>> {
    let per_window = projected.len() / batch;
    if per_window == 0 || !projected.len().is_multiple_of(batch) {
        return Err(anyhow!(
            "the projector returned {} values for {batch} windows",
            projected.len()
        ));
    }
    Ok((0..batch)
        .map(|slot| projected[slot * per_window..(slot + 1) * per_window].to_vec())
        .collect())
}

pub fn mean_pool(values: &[f32], rows: usize, dim: usize) -> Result<Vec<f32>> {
    if rows == 0 || dim == 0 {
        return Err(anyhow!("mean pool over {rows} rows of width {dim}"));
    }
    if values.len() != rows * dim {
        return Err(anyhow!(
            "mean pool over {rows} rows of width {dim} needs {} values, the buffer has {}",
            rows * dim,
            values.len()
        ));
    }
    let mut out = vec![0f32; dim];
    for r in 0..rows {
        for i in 0..dim {
            out[i] += values[r * dim + i];
        }
    }
    let inv = 1.0 / rows as f32;
    for v in &mut out {
        *v *= inv;
    }
    Ok(out)
}

pub fn l2(v: &[f32]) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter().map(|x| x / n).collect()
}

pub struct Walk {
    pub frames: usize,
    pub prompt_rows: usize,
    pub capacity: usize,
    pub generated: Vec<usize>,
    pub next: usize,
    pub truncated: bool,
    pub text: String,
    pub language: Option<Verdict>,
    pub values: Vec<f32>,
    pub build_ms: f64,
    pub front_ms: f64,
    pub prefill_ms: f64,
    pub decode_times: Vec<f64>,
}

impl Walk {
    pub(crate) fn pieces(
        frames: usize,
        pieces: Vec<(Walk, Option<String>)>,
    ) -> (Walk, Vec<Option<String>>) {
        let mut read = Walk {
            frames,
            prompt_rows: 0,
            capacity: 0,
            generated: Vec::new(),
            next: ASR_EOS,
            truncated: false,
            text: String::new(),
            language: None,
            values: Vec::new(),
            build_ms: 0.0,
            front_ms: 0.0,
            prefill_ms: 0.0,
            decode_times: Vec::new(),
        };
        let mut readings: Vec<String> = Vec::new();
        let mut answers = Vec::with_capacity(pieces.len());
        for (walk, answer) in pieces {
            read.build_ms += walk.build_ms;
            read.front_ms += walk.front_ms;
            read.prefill_ms += walk.prefill_ms;
            read.prompt_rows += walk.prompt_rows;
            read.capacity = read.capacity.max(walk.capacity);
            read.truncated |= walk.truncated;
            read.generated.extend(walk.generated);
            read.values.extend(walk.values);
            read.decode_times.extend(walk.decode_times);
            read.next = walk.next;
            if let Some(answer) = &answer {
                readings.push(answer.trim().to_string());
            }
            answers.push(answer);
        }
        read.text = readings.join(" ");
        (read, answers)
    }

    pub(crate) fn join(&mut self, other: &Walk) {
        self.build_ms += other.build_ms;
        self.front_ms += other.front_ms;
        self.prefill_ms += other.prefill_ms;
        self.decode_times.extend(other.decode_times.iter().copied());
    }
}

fn answer(
    decoder: &Decoder,
    generated: &[usize],
    next: usize,
    budget: usize,
    written: usize,
) -> (bool, String, Option<Verdict>, Vec<f32>) {
    let finished = is_asr_eos(next);
    let truncated = !finished && generated.len() >= budget;
    let (text, language) = match generated.iter().position(|&id| id == ASR_TEXT) {
        Some(at) => (
            decoder.decode(&generated[at + 1..]),
            tag_of(decoder, &generated[..at]),
        ),
        None => (decoder.decode(generated), None),
    };
    let mut values: Vec<f32> = generated.iter().map(|&v| v as f32).collect();
    values.push(next as f32);
    values.push(if finished { 1.0 } else { 0.0 });
    values.push(written as f32);
    (truncated, text, language, values)
}

pub(crate) struct Shared {
    graph: Mutex<Compiled>,
    walk: Mutex<()>,
}

impl Shared {
    fn new(graph: Compiled) -> Arc<Self> {
        Arc::new(Self {
            graph: Mutex::new(graph),
            walk: Mutex::new(()),
        })
    }

    fn graph(&self) -> std::sync::MutexGuard<'_, Compiled> {
        self.graph.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn walk(&self) -> std::sync::MutexGuard<'_, ()> {
        self.walk.lock().unwrap_or_else(|e| e.into_inner())
    }
}

pub(crate) struct Clip<'a> {
    pair: Arc<Pair>,
    decoder: &'a Decoder,
    front: Option<Front>,
    shared: Option<Rung>,
    decode: Option<Arc<Shared>>,
    /// The prompt graph this clip has built, one per number of pieces it carries: a group of pieces
    /// is a graph of its own, and a group that shrinks to one piece is today's graph.
    prompt_graphs: BTreeMap<usize, Arc<Mutex<Compiled>>>,
    /// Set when a group's graph would not build: a rung that cannot group then reads its pieces one
    /// at a time instead of retrying the build once per group.
    prompt_refused: bool,
    cfg: Config,
    frames: usize,
    tokens: usize,
    hkv: usize,
    capacity: usize,
    declaration: Vec<usize>,
    reuse_front: bool,
    owed_ms: f64,
}

fn prefill_graph(pair: &Arc<Pair>, prompt_rows: usize, pieces: usize) -> Result<Compiled> {
    crate::report::compiled("prefill", || {
        graphs::body_new_rows_head_chain(pair.body.clone(), prompt_rows, pieces, 0, true)
    })
    .context("prompt build")
}

fn decode_graph(pair: &Arc<Pair>, capacity: usize) -> Result<Compiled> {
    crate::report::compiled("decode", || {
        graphs::body_capacity_chain_planes(pair.body.clone(), capacity)
    })
    .context("decode build")
}

impl<'a> Clip<'a> {
    pub(crate) fn build(pair: &Arc<Pair>, decoder: &'a Decoder, frames: usize) -> Result<Self> {
        Self::new(pair, decoder, frames, true, Vec::new())
    }

    pub(crate) fn once(pair: &Arc<Pair>, decoder: &'a Decoder, frames: usize) -> Result<Self> {
        Self::new(pair, decoder, frames, false, Vec::new())
    }

    pub(crate) fn rung(
        pair: &Arc<Pair>,
        decoder: &'a Decoder,
        frames: usize,
        sizes: &[usize],
    ) -> Result<Self> {
        let t = report::Stopwatch::start();
        let rung = Rung::build(pair, frames, sizes)?;
        let owed_ms = t.ms();
        let decode = Arc::clone(&rung.decode);
        let tokens = rung.tokens;
        let cfg = pair.body.config().clone();
        let hkv = cfg.kv_heads * cfg.head_dim;
        Ok(Self {
            pair: Arc::clone(pair),
            decoder,
            front: None,
            decode: Some(decode),
            shared: Some(rung),
            prompt_graphs: BTreeMap::new(),
            prompt_refused: false,
            cfg,
            frames,
            tokens,
            hkv,
            capacity: RUNG_CAPACITY,
            declaration: Vec::new(),
            reuse_front: true,
            owed_ms,
        })
    }

    pub(crate) fn declaring(
        pair: &Arc<Pair>,
        decoder: &'a Decoder,
        frames: usize,
        declaration: &[usize],
    ) -> Result<Self> {
        let mut clip = Self::new(pair, decoder, frames, true, declaration.to_vec())?;
        if prompt_len(clip.tokens, clip.declaration.len()) < RUNG_CAPACITY {
            clip.capacity = RUNG_CAPACITY;
            clip.decode = Some(shared_decode(pair)?);
        }
        Ok(clip)
    }

    fn new(
        pair: &Arc<Pair>,
        decoder: &'a Decoder,
        frames: usize,
        reuse_front: bool,
        declaration: Vec<usize>,
    ) -> Result<Self> {
        let tokens = graphs::asr_tokens(frames);
        let cfg = pair.body.config().clone();
        let hkv = cfg.kv_heads * cfg.head_dim;
        let prompt_rows = prompt_len(tokens, declaration.len());
        let capacity = prompt_rows + graphs::CACHE_BUCKET;
        let front = Front::build(pair, frames, 1).context("front build")?;
        let build_ms = front.build_ms();
        Ok(Self {
            pair: Arc::clone(pair),
            decoder,
            front: Some(front),
            decode: None,
            shared: None,
            prompt_graphs: BTreeMap::new(),
            prompt_refused: false,
            cfg,
            frames,
            tokens,
            hkv,
            capacity,
            declaration,
            reuse_front,
            owed_ms: build_ms,
        })
    }

    pub(crate) fn run(&mut self, mut audio: Vec<f32>) -> Result<Walk> {
        audio.truncate(self.frames * graphs::MEL_HOP);
        self.run_group(vec![(audio, ASR_MAX_NEW)])?
            .pop()
            .ok_or_else(|| anyhow!("a one-chunk pass answered no walk"))
    }

    /// One front pass and one prompt pass over `chunks`, at most `PROMPT_GROUP` of them: the prompt
    /// pass carries no more in one call.
    pub(crate) fn run_group(&mut self, chunks: Vec<(Vec<f32>, usize)>) -> Result<Vec<Walk>> {
        let (windows, budgets): (Vec<Vec<f32>>, Vec<usize>) = chunks.into_iter().unzip();
        let (projected, front_ms) = self.front_pass(windows)?;
        let pieces: Vec<Piece> = projected
            .into_iter()
            .zip(budgets)
            .map(|(projected, budget)| Piece {
                projected,
                budget,
                front_ms,
            })
            .collect();
        self.read(pieces)
    }

    /// Reads pieces whose projections are already in hand — at most [`PROMPT_GROUP`] of them, one
    /// prompt group: they share one pass over the weights where the device and the memory allow it,
    /// then each is decoded on its own.
    pub(crate) fn read(&mut self, pieces: Vec<Piece>) -> Result<Vec<Walk>> {
        let rows: Vec<&[f32]> = pieces
            .iter()
            .map(|piece| piece.projected.as_slice())
            .collect();
        let mut walks = Vec::with_capacity(pieces.len());
        for (seed, piece) in self.seed_pieces(&rows)?.into_iter().zip(&pieces) {
            walks.push(self.decode(seed, piece.budget.max(1), piece.front_ms)?);
        }
        Ok(walks)
    }

    pub(crate) fn front_pass(&mut self, windows: Vec<Vec<f32>>) -> Result<(Vec<Vec<f32>>, f64)> {
        let frames = self.frames;
        if let Some(Rung {
            front: RungFront::Grouped(group),
            ..
        }) = &mut self.shared
        {
            let refs: Vec<&[f32]> = windows.iter().map(Vec::as_slice).collect();
            let t = report::Stopwatch::start();
            let projected = group.forward_group(&refs)?;
            return Ok((projected, t.ms() / windows.len().max(1) as f64));
        }
        let owns = self.shared.is_none();
        if owns && self.front.is_none() {
            let build = report::Stopwatch::start();
            self.front = Some(Front::build(&self.pair, frames, 1).context("front build")?);
            self.owed_ms += build.ms();
        }
        let front = if let Some(Rung {
            front: RungFront::Fused(front),
            ..
        }) = &self.shared
        {
            front
        } else {
            self.front
                .as_ref()
                .expect("a clip of its own built its front end above")
        };
        let mut projected = Vec::with_capacity(windows.len());
        let mut ms = 0.0;
        for window in windows {
            let t = report::Stopwatch::start();
            projected.push(front.run(window)?);
            ms += t.ms();
        }
        if owns && !self.reuse_front {
            self.front = None;
        }
        let served = projected.len().max(1) as f64;
        Ok((projected, ms / served))
    }

    pub(crate) fn walk(
        &mut self,
        projected: Vec<f32>,
        budget: usize,
        front_ms: f64,
    ) -> Result<Walk> {
        let prefill = self.seed(&projected)?;
        self.decode(prefill, budget.max(1), front_ms)
    }

    /// One piece's prompt pass, which is the pass it always was.
    fn seed(&mut self, projected: &[f32]) -> Result<Prefill> {
        Ok(self
            .seed_group(&[projected], 1)?
            .pop()
            .expect("one piece, one seed"))
    }

    /// The prompt rows of `pieces` pieces in one pass: each piece's block is the same text and
    /// declaration rows with its own projected rows, so one pass over the weights carries them all.
    /// `real` is how many of them are pieces rather than padding, and it is what the pass's time is
    /// shared across.
    fn seed_group(&mut self, pieces: &[&[f32]], real: usize) -> Result<Vec<Prefill>> {
        let (graph, build) = self.prefill(pieces.len())?;
        self.seed_one_pass(&graph, pieces, build, real)
    }

    /// The prompt rows of `pieces` pieces in one buffer: each piece's block is the same text and
    /// declaration rows with its own projected rows, so one gather of the token table serves them
    /// all.
    fn prompt(&self, pieces: &[&[f32]]) -> Result<Vec<f32>> {
        let rows = prompt_len(self.tokens, self.declaration.len());
        let d = self.cfg.d;
        let mut text_ids: Vec<(usize, usize)> = Vec::new();
        for (i, id) in ASR_HEAD_IDS.iter().enumerate() {
            text_ids.push((i, *id));
        }
        for (i, id) in ASR_TEXT_IDS.iter().enumerate() {
            text_ids.push((ASR_HEAD_IDS.len() + i, *id));
        }
        for (i, id) in ASR_TAIL_IDS.iter().enumerate() {
            text_ids.push((
                ASR_HEAD_IDS.len() + ASR_TEXT_IDS.len() + self.tokens + i,
                *id,
            ));
        }
        let tag_at = prompt_len(self.tokens, 0);
        for (i, id) in self.declaration.iter().enumerate() {
            text_ids.push((tag_at + i, *id));
        }
        let picks: Vec<(usize, usize)> = text_ids.iter().map(|(_, id)| (0, *id)).collect();
        let rows_of = self
            .pair
            .body
            .table_rows_f32("token_embd.weight", &picks, d)
            .with_context(|| "reading prompt embeddings")?;

        let mut prompt = vec![0f32; rows * pieces.len() * d];
        for (piece, projected) in pieces.iter().enumerate() {
            let base = piece * rows * d;
            for ((at, _), row) in text_ids.iter().zip(&rows_of) {
                prompt[base + at * d..base + (at + 1) * d].copy_from_slice(row);
            }
            let audio = ASR_HEAD_IDS.len() + ASR_TEXT_IDS.len();
            for a in 0..self.tokens {
                let at = base + (audio + a) * d;
                prompt[at..at + d].copy_from_slice(&projected[a * d..(a + 1) * d]);
            }
        }
        Ok(prompt)
    }

    /// One prompt graph per number of pieces: a group's graph is the same body over `pieces` blocks
    /// of prompt rows, and one piece's is the graph it always was. The cache lives on the `Clip`,
    /// which a transcription makes for itself, so a rung that both groups and falls back builds both
    /// graphs on every call — the group size costs build time in the warm column as well as the cold
    /// one.
    fn prefill(&mut self, pieces: usize) -> Result<(Arc<Mutex<Compiled>>, f64)> {
        let t = report::Stopwatch::start();
        if let Some(graph) = self.prompt_graphs.get(&pieces) {
            return Ok((Arc::clone(graph), t.ms()));
        }
        let rows = prompt_len(self.tokens, self.declaration.len());
        let graph = Arc::new(Mutex::new(prefill_graph(&self.pair, rows, pieces)?));
        self.prompt_graphs.insert(pieces, Arc::clone(&graph));
        Ok((graph, t.ms()))
    }

    /// Whether `pieces` pieces share one prompt pass here: on the processor, two or more of them,
    /// above the machine's free-memory floor, and with no group build already refused. Decided before
    /// the pass starts, so a refused group's pieces are read one at a time.
    fn groups(&self, pieces: usize) -> bool {
        pieces > 1 && !self.prompt_refused && !crate::device::on_gpu() && crate::guard::has_room()
    }

    fn seed_pieces(&mut self, pieces: &[&[f32]]) -> Result<Vec<Prefill>> {
        if pieces.len() > PROMPT_GROUP {
            bail!(
                "a prompt group is at most {PROMPT_GROUP} pieces, not {}",
                pieces.len()
            );
        }
        // Admission is the build: a group whose graph cannot be built is refused here, before a
        // prompt row is computed, and its pieces are then read one at a time. A failure after this
        // point belongs to the run: it takes the whole group's prefills with it rather than re-reading
        // rows already computed.
        let graph = if self.groups(pieces.len()) {
            match self.prefill(pieces.len()) {
                Ok(graph) => Some(graph),
                Err(error) => {
                    eprintln!(
                        "prompt: {error:#} — reading the {} pieces one at a time",
                        pieces.len()
                    );
                    self.prompt_refused = true;
                    None
                }
            }
        } else {
            None
        };
        match graph {
            Some((graph, build)) => self.seed_one_pass(&graph, pieces, build, pieces.len()),
            None => pieces.iter().map(|rows| self.seed(rows)).collect(),
        }
    }

    /// One pass over the model's weights carrying every piece in `pieces`. Each weight multiply sees
    /// all the pieces' rows at once, so the group pays the tiled route's widening of the packed
    /// weight once instead of once a piece, while attention and the head stay per piece: a piece's
    /// keys are only ever its own rows, and each piece's logits come from a multiply of their own, so
    /// no piece's summation order moves.
    ///
    /// Verified exactly: at the rung the long recording's cut produces most, every piece's keys,
    /// values and logits are bit for bit what a pass carrying it alone answers, at every group size a
    /// call can carry — two through [`lanes::LANES`], the prompt group's four and the lane route's
    /// six, a shrunk group included — so a reading cannot depend on how many pieces shared the pass
    /// or on whether a group had to shrink. What makes that hold: the tiled route picks its tiles and
    /// stripes from the weight's shape, the row count entering only a scratch clamp that does not bind
    /// at these sizes, so the group changes the multiply's `m` and nothing else. Inferred from that:
    /// that another vendor's BLAS keeps a row's dot product independent of how many rows it is asked
    /// for — this one does, which is the whole of why the group's answer is its pieces' answers.
    /// `a_prompt_pass_carries_several_pieces_without_moving_a_row` holds it.
    ///
    /// The one place a group does change the arithmetic is attention's kernel, not its maths: the
    /// processor takes its sequential path only for a batch of one at 32 rows or fewer, so at the
    /// 31-row rung a piece read alone and the same piece inside a group of four run different kernels
    /// and may differ in their last digits. Nothing here depends on that: the long recording's only
    /// such rung carries a single piece, and every pinned digest held. The pass's time is shared
    /// evenly across the pieces; the build is charged to the first.
    fn seed_one_pass(
        &mut self,
        graph: &Arc<Mutex<Compiled>>,
        pieces: &[&[f32]],
        build: f64,
        real: usize,
    ) -> Result<Vec<Prefill>> {
        let group = pieces.len();
        let vocab = match self.cfg.head {
            Head::Separate { vocab, .. } | Head::Tied { vocab, .. } => vocab,
        };
        let rows = prompt_len(self.tokens, self.declaration.len());
        let mut build_ms = std::mem::take(&mut self.owed_ms);
        build_ms += build;

        let prompt = self.prompt(pieces)?;
        let (cos, sin) =
            host::rope_tables_at(0, rows, self.cfg.head_dim, self.cfg.rope_base as f64, &[]);
        let inputs = vec![
            ("x".into(), prompt),
            ("cos".into(), cos.iter().map(|v| *v as f32).collect()),
            ("sin".into(), sin.iter().map(|v| *v as f32).collect()),
        ];
        let t = report::Stopwatch::start();
        let p = graph.lock().unwrap_or_else(|e| e.into_inner()).run(&inputs);
        let pass_ms = t.ms();

        let mut outputs = p.into_iter();
        let _hidden = outputs.next();
        let mut k = outputs
            .next()
            .ok_or_else(|| anyhow!("the prompt prefill answered no K rows"))?;
        let mut v = outputs
            .next()
            .ok_or_else(|| anyhow!("the prompt prefill answered no V rows"))?;
        let logits = outputs
            .next()
            .ok_or_else(|| anyhow!("the prompt prefill answered no logits"))?;
        // The graph is built for `group` pieces of `rows` rows, so a mismatch is a shape regression:
        // an error, not a panic, because a daemon must not die on one.
        let per = self.cfg.layers * rows * self.hkv;
        ensure!(
            k.len() == group * per && v.len() == group * per,
            "the prompt prefill answered {} keys and {} values for {group} pieces of {rows} rows, \
             not {} of each",
            k.len(),
            v.len(),
            group * per
        );
        ensure!(
            logits.len() == group * vocab,
            "the prompt prefill answered {} logits for {group} pieces of {vocab}",
            logits.len()
        );
        let mut seeds = Vec::with_capacity(group);
        for piece in 0..group {
            // One piece hands its rows over; a group copies each block out, which is the price of a
            // pass that carries several pieces.
            let (k_piece, v_piece) = if group == 1 {
                (std::mem::take(&mut k), std::mem::take(&mut v))
            } else {
                let at = piece * per..(piece + 1) * per;
                (k[at.clone()].to_vec(), v[at].to_vec())
            };
            seeds.push(Prefill {
                next: host::argmax(&logits[piece * vocab..(piece + 1) * vocab]),
                rows,
                k: k_piece,
                v: v_piece,
                prefill_ms: pass_ms / real as f64,
                build_ms: 0.0,
            });
        }
        seeds[0].build_ms = build_ms;
        Ok(seeds)
    }

    fn decode(&mut self, prefill: Prefill, max_new: usize, front_ms: f64) -> Result<Walk> {
        let mut build_ms = prefill.build_ms;
        let decode = self.adopt(&mut build_ms)?;
        let held = Arc::clone(&decode);
        let _walk = held.walk();
        let mask = decode.graph().runner.resident_cache_planes(
            self.cfg.layers,
            self.capacity,
            prefill.rows,
            self.hkv,
            &prefill.k,
            &prefill.v,
        )?;
        drop(prefill.k);
        drop(prefill.v);
        let start = Start {
            next: prefill.next,
            rows: prefill.rows,
            generated: Vec::new(),
            decode_times: Vec::new(),
            prefill_ms: prefill.prefill_ms,
            build_ms,
        };
        self.walk_on(decode, mask, start, max_new, front_ms)
    }

    fn resume<F>(&mut self, start: Start, budget: usize, front_ms: f64, mut read: F) -> Result<Walk>
    where
        F: FnMut(std::ops::Range<usize>) -> Result<Vec<Vec<f32>>>,
    {
        let rows = start.rows;
        let mut build_ms = start.build_ms;
        let decode = self.adopt(&mut build_ms)?;
        let held = Arc::clone(&decode);
        let _walk = held.walk();
        {
            let mut graph = decode.graph();
            for l in 0..self.cfg.layers {
                graph
                    .runner
                    .write_plane_rows_range(l..l + 1, self.hkv, &read(l..l + 1)?)?;
            }
            graph.runner.register_plane_feeds(self.cfg.layers)?;
        }
        let mask = graphs::resident_mask(rows, self.capacity);
        self.walk_on(decode, mask, Start { build_ms, ..start }, budget, front_ms)
    }

    fn adopt(&mut self, build_ms: &mut f64) -> Result<Arc<Shared>> {
        match &self.decode {
            Some(decode) => Ok(Arc::clone(decode)),
            None => {
                let t = report::Stopwatch::start();
                let decode = decode_graph(&self.pair, self.capacity)?;
                *build_ms += t.ms();
                Ok(Shared::new(decode))
            }
        }
    }

    fn walk_on(
        &mut self,
        mut decode: Arc<Shared>,
        mut mask: Vec<f32>,
        start: Start,
        max_new: usize,
        front_ms: f64,
    ) -> Result<Walk> {
        let frames = self.frames;
        let cfg = self.cfg.clone();
        let hkv = self.hkv;
        let vocab = match cfg.head {
            Head::Separate { vocab, .. } | Head::Tied { vocab, .. } => vocab,
        };
        let Start {
            mut next,
            rows: prompt_rows,
            mut generated,
            mut decode_times,
            prefill_ms,
            mut build_ms,
        } = start;
        let mut capacity = self.capacity;
        let mut written = prompt_rows;
        while !is_asr_eos(next) && generated.len() < max_new && written < capacity {
            let t_row = report::Stopwatch::start();
            let mut row = self
                .pair
                .body
                .table_rows_f32("token_embd.weight", &[(0, next)], cfg.d)
                .with_context(|| format!("reading token {next}"))?;
            let hidden = row.remove(0);
            let row_read_ms = t_row.ms();
            let (cos, sin) =
                host::rope_tables_at(written, 1, cfg.head_dim, cfg.rope_base as f64, &[]);
            let cos: Vec<f32> = cos.iter().map(|v| *v as f32).collect();
            let sin: Vec<f32> = sin.iter().map(|v| *v as f32).collect();
            let t = report::Stopwatch::start();
            let inputs = vec![
                ("x".into(), hidden),
                ("cos".into(), cos.clone()),
                ("sin".into(), sin.clone()),
                ("mask".into(), mask.clone()),
            ];
            let o = decode
                .graph()
                .runner
                .run_resident_planes(
                    &inputs,
                    written,
                    hkv,
                    &[graphs::plane_step_logits(cfg.layers)],
                )
                .ok_or_else(|| anyhow!("resident feeder refused at {written}"))?;
            decode_times.push(t.ms() + row_read_ms);
            generated.push(next);
            next = host::argmax(&o[0][..vocab]);
            mask[written] = 1.0;
            written += 1;
            if written == capacity && !is_asr_eos(next) && generated.len() < max_new {
                let rows = decode
                    .graph()
                    .runner
                    .read_plane_rows(cfg.layers, written, hkv)?;
                let cap = capacity + graphs::CACHE_BUCKET;
                let t = report::Stopwatch::start();
                let mut grown = decode_graph(&self.pair, cap)?;
                build_ms += t.ms();
                grown.runner.write_plane_rows(cfg.layers, hkv, &rows)?;
                mask = graphs::resident_mask(written, cap);
                decode = Shared::new(grown);
                capacity = cap;
            }
        }
        let (truncated, text, language, values) =
            answer(self.decoder, &generated, next, max_new, written);
        self.capacity = capacity;
        self.decode = Some(decode);
        Ok(Walk {
            frames,
            prompt_rows,
            capacity,
            generated,
            next,
            truncated,
            text,
            language,
            values,
            build_ms,
            front_ms,
            prefill_ms,
            decode_times,
        })
    }
}

struct Prefill {
    next: usize,
    rows: usize,
    k: Vec<f32>,
    v: Vec<f32>,
    prefill_ms: f64,
    build_ms: f64,
}

struct Start {
    next: usize,
    rows: usize,
    generated: Vec<usize>,
    decode_times: Vec<f64>,
    prefill_ms: f64,
    build_ms: f64,
}

pub(crate) struct Piece {
    pub projected: Vec<f32>,
    pub budget: usize,
    pub front_ms: f64,
}

struct Lane {
    at: usize,
    budget: usize,
    front_ms: f64,
    start: Start,
}

impl Lane {
    fn finished(&self) -> bool {
        is_asr_eos(self.start.next) || self.start.generated.len() >= self.budget
    }
}

/// The inputs a lane pass writes from the host every step. Every other input of the lane graph is a
/// resident handle, which is what the batch's budget is made of.
///
/// This repeats what `graphs::body_lanes_chain_planes` decides, and the two must move together: a
/// new host-written input left out of this list is counted as resident and inflates the budget by
/// its bytes.
const HOST_INPUTS: [&str; 4] = ["x", "cos", "sin", "mask"];

pub(crate) struct Lanes {
    graph: Compiled,
    cfg: Config,
    capacity: usize,
    hkv: usize,
    vocab: usize,
    live: Vec<Option<Lane>>,
    mask: Vec<f32>,
    written: Vec<usize>,
    build_ms: f64,
    budget_mib: f64,
}

impl Lanes {
    pub(crate) fn new(pair: &Arc<Pair>, capacity: usize) -> Result<Self> {
        let cfg = pair.body.config().clone();
        let hkv = cfg.kv_heads * cfg.head_dim;
        let vocab = match cfg.head {
            Head::Separate { vocab, .. } | Head::Tied { vocab, .. } => vocab,
        };
        let t = report::Stopwatch::start();
        let mut graph = report::compiled("lanes", || {
            graphs::body_lanes_chain_planes(pair.body.clone(), capacity, lanes::LANES)
        })?;
        let build_ms = t.ms();
        graph.runner.register_plane_feeds(cfg.layers)?;
        // A resident handle is a graph input the pass does not write from the host: the planes, and
        // any state family beside them. Read off the graph rather than a formula, so a layer that
        // keeps state is counted too, and at the width the plan gives the slot.
        let resident: usize = graph
            .runner
            .graph
            .nodes()
            .iter()
            .filter_map(|n| match &n.op {
                mahbot_rlx_ir::Op::Input { name } if !HOST_INPUTS.contains(&name.as_str()) => {
                    // The lane graph holds no native-width plane, so the processor's plan gives
                    // every input at least a four-byte slot whatever width it declares.
                    n.shape
                        .num_elements()
                        .map(|elems| elems * n.shape.dtype().size_bytes().max(4))
                }
                _ => None,
            })
            .sum();
        let budget_mib = lanes::processor_budget_mib(resident);
        Ok(Self {
            graph,
            cfg,
            capacity,
            hkv,
            vocab,
            live: (0..lanes::LANES).map(|_| None).collect(),
            mask: vec![0f32; lanes::LANES * (capacity + 1)],
            written: vec![0; lanes::LANES],
            build_ms,
            budget_mib,
        })
    }

    pub(crate) fn run(&mut self, clip: &mut Clip<'_>, pieces: Vec<Piece>) -> Result<Vec<Walk>> {
        let owed = clip.owed_ms;
        let passes = crate::lanes::passes();
        match self.batch(clip, pieces) {
            Ok(walks) => {
                // A batch that broke before a pass — fewer lanes ready than a pass needs — read its
                // pieces one at a time, and the phase line must not claim otherwise.
                if crate::lanes::passes() > passes {
                    crate::lanes::note_batch();
                }
                Ok(walks)
            }
            Err(error) => {
                self.build_ms = 0.0;
                clip.owed_ms += owed;
                Err(error)
            }
        }
    }

    fn batch(&mut self, clip: &mut Clip<'_>, pieces: Vec<Piece>) -> Result<Vec<Walk>> {
        self.live.iter_mut().for_each(|lane| *lane = None);
        self.written.fill(0);
        self.mask.fill(0.0);
        let mut done: Vec<Option<Walk>> = (0..pieces.len()).map(|_| None).collect();
        let mut queue = pieces.into_iter().enumerate();
        // The processor's prefetch: a lane takes the next piece without paying a pass of its own.
        let mut ready: VecDeque<(usize, Piece, Prefill)> = VecDeque::new();
        let slots: Vec<usize> = (0..lanes::LANES).collect();
        self.fill(clip, &mut queue, &mut ready, &slots)?;
        self.admit(&slots, &mut ready)?;
        loop {
            let finished: Vec<usize> = (0..lanes::LANES)
                .filter(|slot| self.live[*slot].as_ref().is_some_and(Lane::finished))
                .collect();
            if !finished.is_empty() {
                for &slot in &finished {
                    let lane = self.live[slot].take().expect("listed as finished");
                    let at = lane.at;
                    done[at] = Some(self.reading(clip.decoder, clip.frames, lane));
                    self.mask[slot * (self.capacity + 1) + self.capacity] = 0.0;
                }
                self.fill(clip, &mut queue, &mut ready, &finished)?;
                self.admit(&finished, &mut ready)?;
                continue;
            }
            let live = self.live.iter().filter(|lane| lane.is_some()).count();
            if live < lanes::MIN_LANES || self.full() {
                break;
            }
            self.step(clip, live)?;
        }
        for slot in 0..lanes::LANES {
            if let Some(lane) = self.live[slot].take() {
                let at = lane.at;
                done[at] = Some(self.hand_off(clip, slot, lane)?);
            }
        }
        // A piece whose prompt rows were read but which no lane ever took is decoded on its own: the
        // batch breaks when fewer lanes are live than a pass needs, and its prefetch is still full.
        for (at, piece, prefill) in ready {
            done[at] = Some(clip.decode(prefill, piece.budget.max(1), piece.front_ms)?);
        }
        for (at, piece) in queue {
            let walk = clip.walk(piece.projected, piece.budget, piece.front_ms)?;
            done[at] = Some(walk);
        }
        done.into_iter()
            .enumerate()
            .map(|(at, walk)| walk.ok_or_else(|| anyhow!("piece {at} of a rung was never read")))
            .collect()
    }

    /// Tops the lanes up with the next pieces, their prompt rows computed before a lane takes them.
    ///
    /// The processor computes a whole width's rows in one pass: a rung's pieces carry the same prompt
    /// rows, so a pass over several of them costs less than several passes over one, and the rows wait
    /// in `ready` for a lane to take them. Every pass is the same shape — a short group is padded with a
    /// repeat of its last piece — because a prompt graph's arena is never returned to the OS on this
    /// platform and one shape per group size over five rungs is gigabytes; the padded pieces' rows are
    /// computed and dropped.
    ///
    /// The graphics device gives each piece its own pass, as it always has, and places it before the
    /// next one is seeded: there a lane's plane is what the batch shares, and a width of prefetched
    /// rows is memory the record counts. Either device falls back to one piece a pass below the guard's
    /// free-memory floor, because a grouped pass's arena is the larger part of what a rung adds.
    fn fill(
        &mut self,
        clip: &mut Clip<'_>,
        queue: &mut impl Iterator<Item = (usize, Piece)>,
        ready: &mut VecDeque<(usize, Piece, Prefill)>,
        slots: &[usize],
    ) -> Result<()> {
        if !ready.is_empty() {
            return Ok(());
        }
        if crate::device::on_gpu() || !crate::guard::has_room() {
            for &slot in slots {
                let Some((at, piece)) = queue.next() else {
                    break;
                };
                let prefill = clip.seed(&piece.projected)?;
                self.place(slot, at, piece, prefill)?;
            }
            return Ok(());
        }
        let batch: Vec<(usize, Piece)> = queue.by_ref().take(lanes::LANES).collect();
        if batch.is_empty() {
            return Ok(());
        }
        let mut projected: Vec<&[f32]> = batch
            .iter()
            .map(|(_, piece)| piece.projected.as_slice())
            .collect();
        while projected.len() < lanes::LANES {
            let last = projected[projected.len() - 1];
            projected.push(last);
        }
        let seeds = clip.seed_group(&projected, batch.len())?;
        for ((at, piece), prefill) in batch.into_iter().zip(seeds) {
            ready.push_back((at, piece, prefill));
        }
        Ok(())
    }

    /// Places the prefetched pieces in `slots`, in order; a prefetch shorter than the slots leaves the
    /// rest empty.
    fn admit(
        &mut self,
        slots: &[usize],
        ready: &mut VecDeque<(usize, Piece, Prefill)>,
    ) -> Result<()> {
        for &slot in slots {
            let Some((at, piece, prefill)) = ready.pop_front() else {
                break;
            };
            self.place(slot, at, piece, prefill)?;
        }
        Ok(())
    }

    fn place(&mut self, slot: usize, at: usize, piece: Piece, prefill: Prefill) -> Result<()> {
        self.graph.runner.seed_lane_planes(
            self.cfg.layers,
            self.capacity,
            slot,
            prefill.rows,
            self.hkv,
            &prefill.k,
            &prefill.v,
        )?;
        let base = slot * (self.capacity + 1);
        self.mask[base..base + self.capacity + 1]
            .copy_from_slice(&graphs::resident_mask(prefill.rows, self.capacity));
        self.written[slot] = prefill.rows;
        self.live[slot] = Some(Lane {
            at,
            budget: piece.budget.max(1),
            front_ms: piece.front_ms,
            start: Start {
                next: prefill.next,
                rows: prefill.rows,
                generated: Vec::new(),
                decode_times: Vec::new(),
                prefill_ms: prefill.prefill_ms,
                build_ms: prefill.build_ms,
            },
        });
        Ok(())
    }

    fn step(&mut self, clip: &mut Clip<'_>, live: usize) -> Result<()> {
        let (lanes, d, hd) = (lanes::LANES, self.cfg.d, self.cfg.head_dim);
        let t = report::Stopwatch::start();
        let picks: Vec<(usize, usize)> = (0..lanes)
            .map(|slot| {
                (
                    0,
                    self.live[slot]
                        .as_ref()
                        .map_or(ASR_EOS, |lane| lane.start.next),
                )
            })
            .collect();
        let rows = clip
            .pair
            .body
            .table_rows_f32("token_embd.weight", &picks, d)
            .with_context(|| "reading the lanes' token embeddings")?;
        let mut x = vec![0f32; lanes * d];
        for (slot, row) in rows.iter().enumerate() {
            x[slot * d..(slot + 1) * d].copy_from_slice(row);
        }
        let mut cos = vec![0f32; lanes * (hd / 2)];
        let mut sin = vec![0f32; lanes * (hd / 2)];
        for slot in 0..lanes {
            let (c, s) =
                host::rope_tables_at(self.written[slot], 1, hd, self.cfg.rope_base as f64, &[]);
            for i in 0..hd / 2 {
                cos[slot * (hd / 2) + i] = c[i] as f32;
                sin[slot * (hd / 2) + i] = s[i] as f32;
            }
        }
        let inputs = vec![
            ("x".into(), x),
            ("cos".into(), cos),
            ("sin".into(), sin),
            ("mask".into(), self.mask.clone()),
        ];
        let o = self
            .graph
            .runner
            .run_resident_lanes(
                &inputs,
                &self.written,
                self.capacity + 1,
                self.hkv,
                &[graphs::plane_step_logits(self.cfg.layers)],
            )
            .ok_or_else(|| anyhow!("the lane feeder refused a step"))?;
        let ms = t.ms();
        crate::lanes::note_pass(live);
        let share = ms / live as f64;
        let vocab = self.vocab;
        for slot in 0..lanes {
            let Some(lane) = self.live[slot].as_mut() else {
                continue;
            };
            let next = host::argmax(&o[0][slot * vocab..(slot + 1) * vocab]);
            lane.start.generated.push(lane.start.next);
            lane.start.decode_times.push(share);
            lane.start.next = next;
        }
        for slot in 0..lanes {
            if self.live[slot].is_some() {
                self.written[slot] += 1;
                self.mask[slot * (self.capacity + 1) + self.written[slot] - 1] = 1.0;
            }
        }
        Ok(())
    }

    fn full(&self) -> bool {
        self.live
            .iter()
            .enumerate()
            .any(|(slot, lane)| lane.is_some() && self.written[slot] >= self.capacity)
    }

    fn reading(&mut self, decoder: &Decoder, frames: usize, lane: Lane) -> Walk {
        let start = lane.start;
        let (truncated, text, language, values) = answer(
            decoder,
            &start.generated,
            start.next,
            lane.budget,
            start.rows + start.generated.len(),
        );
        let build_ms = std::mem::take(&mut self.build_ms) + start.build_ms;
        Walk {
            frames,
            prompt_rows: start.rows,
            capacity: self.capacity,
            generated: start.generated,
            next: start.next,
            truncated,
            text,
            language,
            values,
            build_ms,
            front_ms: lane.front_ms,
            prefill_ms: start.prefill_ms,
            decode_times: start.decode_times,
        }
    }

    fn hand_off(&mut self, clip: &mut Clip<'_>, slot: usize, lane: Lane) -> Result<Walk> {
        let written = self.written[slot];
        let mut start = lane.start;
        start.rows = written;
        start.build_ms += std::mem::take(&mut self.build_ms);
        clip.resume(start, lane.budget, lane.front_ms, |layers| {
            self.graph
                .runner
                .read_lane_rows(layers, slot, self.capacity, written, self.hkv)
        })
    }
}

fn lane_slot() -> &'static Mutex<Option<(Weak<Pair>, Arc<SharedLanes>)>> {
    static SLOT: OnceLock<Mutex<Option<(Weak<Pair>, Arc<SharedLanes>)>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

/// The lane graph this process has built for `pair` at `capacity`, built on the first ask and reused
/// after that. Only a built graph is remembered: a failure is returned and retried on the next ask, so
/// the route a call takes is a property of the pair and the machine rather than of what an earlier call
/// in the same process happened to hit.
///
/// A graph is only ever built into a machine with room for it, and only on the processor: there the
/// graph is a further 225 MiB held once, while the graphics device admits its lanes on its own price
/// and behaves as it always has. The guard aborts a run that drops below
/// [`crate::guard::MIN_FREE_PERCENT`], and a batch that was built first would take the reading with it.
pub(crate) fn shared_lanes(pair: &Arc<Pair>, capacity: usize) -> Result<Arc<SharedLanes>> {
    let mut guard = lane_slot().lock().unwrap_or_else(|e| e.into_inner());
    if let Some((held, lanes)) = guard.as_ref()
        && held.upgrade().is_some_and(|held| Arc::ptr_eq(&held, pair))
        && lanes.capacity() == capacity
    {
        return Ok(Arc::clone(lanes));
    }
    if !crate::device::on_gpu() && !crate::guard::has_room() {
        bail!(
            "memory is below the {}% the guard leaves free",
            crate::guard::MIN_FREE_PERCENT
        );
    }
    let lanes = Arc::new(SharedLanes {
        lanes: Mutex::new(Lanes::new(pair, capacity)?),
    });
    *guard = Some((Arc::downgrade(pair), Arc::clone(&lanes)));
    Ok(lanes)
}

/// Whether the processor forms a batch for a recording whose rungs carry `rungs` pieces each, and the
/// figure it pays when it does — the processor's admission, where the graphics device's is
/// [`crate::lanes::price`].
///
/// A resident plane is held once on the processor, as on the graphics device, so a batch there
/// states a fixed budget ([`SharedLanes::budget_mib`]) where the graphics device prices a row per
/// millisecond.
/// It is admitted on one rung filling the width, because that is the unit a batch is formed in — a
/// recording whose pieces are spread thinner than that holds no batch and must not hold the planes —
/// and on the multi-row multiply covering every packed matrix the decoder walks at the lane width,
/// tied head included: a batch that fell back to the one-row route on one shape would pay the lanes'
/// memory and get none of the sharing on that shape. The graph is built here, before the front end
/// runs, because the fallback re-runs the front end and a batch that failed after it would cost more
/// than an unbatched call — and only into a machine with room for it: below the guard's free-memory
/// floor the build is refused, because the guard would otherwise abort the run and lose the reading
/// outright.
pub(crate) fn processor_admission(pair: &Arc<Pair>, rungs: &[usize]) -> Result<String> {
    let widest = rungs.iter().copied().max().unwrap_or(0);
    if widest < crate::lanes::MIN_LANES {
        bail!(
            "no rung carries the {} pieces a batch fills; the widest carries {widest}",
            crate::lanes::MIN_LANES
        );
    }
    let mut packed = 0;
    for plan in &pair.body.plans {
        if plan.store != Store::Packed || !matches!(plan.class, Class::Linear2D | Class::Embedding)
        {
            continue;
        }
        packed += 1;
        let (k, n) = plan.in_out();
        let scheme = crate::loader::quant_of(plan.file)
            .ok_or_else(|| anyhow!("{} is packed but has no quantised scheme", plan.name))?;
        if let Some(why) =
            mahbot_rlx_cpu::routing::multi_row_refusal(crate::lanes::LANES, k, n, scheme)
        {
            bail!(
                "{} ({k}x{n}) does not take the multi-row multiply: {why}",
                plan.name
            );
        }
    }
    if packed == 0 {
        bail!("the body carries no packed matrix to share a read across");
    }
    let lanes = shared_lanes(pair, RUNG_CAPACITY)?;
    Ok(format!("under a {:.0} MiB budget", lanes.budget_mib()))
}

pub(crate) struct SharedLanes {
    lanes: Mutex<Lanes>,
}

impl SharedLanes {
    pub(crate) fn capacity(&self) -> usize {
        self.lanes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .capacity
    }

    pub(crate) fn budget_mib(&self) -> f64 {
        self.lanes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .budget_mib
    }

    pub(crate) fn run(&self, clip: &mut Clip<'_>, pieces: Vec<Piece>) -> Result<Vec<Walk>> {
        let mut lanes = self.lanes.lock().unwrap_or_else(|e| e.into_inner());
        lanes.run(clip, pieces)
    }
}

pub fn recognise(pair: &Arc<Pair>, decoder: &Decoder, mut audio: Cow<'_, [f32]>) -> Result<Walk> {
    let frames = audio.len() / graphs::MEL_HOP;
    if frames == 0 {
        bail!("the audio gave no speech");
    }
    if audio.len() != frames * graphs::MEL_HOP {
        audio.to_mut().truncate(frames * graphs::MEL_HOP);
    }
    crate::transcribe::read_whole(pair, decoder, audio)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_batched_mel_clamps_each_window_on_its_own() {
        if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available()) {
            return;
        }
        crate::device::pin_gpu();
        let (frames, bins) = (MEL_FRAMES, 128);
        let samples = graphs::MEL_HOP * frames;
        let tone = |amplitude: f32, hz: f32| -> Vec<f32> {
            (0..samples)
                .map(|n| {
                    let t = n as f32 / SAMPLE_RATE as f32;
                    amplitude * (2.0 * std::f32::consts::PI * hz * t).sin()
                })
                .collect()
        };
        let quiet = tone(0.05, 220.0);
        let loud = tone(0.9, 660.0);
        let mut batched = Compiled::new(
            graphs::mel_frontend(frames, bins, PAIR).expect("the batched mel front end"),
        )
        .expect("the batched mel compiles");
        let mut single =
            Compiled::new(graphs::mel_frontend(frames, bins, 1).expect("the mel front end"))
                .expect("the mel compiles");
        let mut audio = quiet.clone();
        audio.extend_from_slice(&loud);
        let two = batched
            .run(&[("audio".into(), audio)])
            .pop()
            .expect("the batched mel answers");
        for (slot, window) in [quiet, loud].into_iter().enumerate() {
            let alone = single
                .run(&[("audio".into(), window)])
                .pop()
                .expect("the mel answers");
            assert_eq!(alone.len(), two.len() / PAIR, "one block per window");
            let block = &two[slot * alone.len()..(slot + 1) * alone.len()];
            let delta = alone
                .iter()
                .zip(block)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("slot {slot}: batch 2 vs batch 1 max|Δ| {delta:e}");
            assert!(
                delta <= 1e-6,
                "slot {slot}: the batched mel is the window's own mel (max|Δ| {delta:e})"
            );
        }
    }

    #[test]
    fn a_rung_groups_at_its_cap_until_the_rung_is_smaller() {
        assert_eq!(rung_group_size(1, 4), 1, "one chunk is not a group");
        assert_eq!(rung_group_size(2, 8), 1, "nor two, however wide the cap");
        assert_eq!(rung_group_size(3, 4), 3, "a rung the cap cannot fill");
        assert_eq!(rung_group_size(23, 4), 4, "twenty-three at a cap of four");
        assert_eq!(rung_group_size(23, 8), 8, "twenty-three at a cap of eight");
        assert_eq!(
            rung_group_size(23, 1),
            1,
            "a cap of one is the per-chunk arm"
        );
    }

    #[test]
    fn the_capacity_is_the_longest_pieces_need() {
        let cut = crate::transcribe::Cut::SHIPPED;
        let longest = cut.longest_piece_samples();
        let frames = crate::transcribe::FRAME_RUNGS
            .iter()
            .copied()
            .find(|rung| *rung >= longest / graphs::MEL_HOP)
            .expect("the ladder covers the longest piece");
        let prompt = prompt_len(graphs::asr_tokens(frames), 0);
        let seconds = longest as f64 / f64::from(crate::transcribe::RATE);
        let need =
            prompt_len(graphs::asr_tokens(frames), 3) + crate::transcribe::chunk_budget(seconds);
        assert_eq!(
            RUNG_CAPACITY,
            need.div_ceil(8) * 8,
            "the {frames}-frame rung's {prompt}-row prompt and {need}-row need price at a \
             different capacity"
        );
        assert_eq!(
            crate::reference::LISTEN_PIECE_PROMPT_ROWS,
            prompt,
            "the prompt shape the loop checks build at is the one this capacity is derived from"
        );
    }
}
