// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The listening path: mel front end, encoder and recognition on this crate's
//! own ASR pair.
//!
//! [`Listener::embed`] is the wake decision's input — one VAD-gated speech
//! window through the sound encoder and the projector, mean-pooled and
//! L2-normalized — and [`Listener::embed_pair`] scores two consecutive windows in
//! one batched pass, which is the form the detector runs. The real-audio sweep and a
//! recognition rung with several chunks both take the same front end cut in two
//! (`GroupFront`): the mel front end and the conv front per window, the encoder tail
//! and the projector once for a group of windows.
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use anyhow::{Context as _, Result, anyhow, bail};

use crate::graphs::{self, Compiled};
use crate::host;
use crate::lanes;
use crate::loader::{Config, Head, Pair};
use crate::report;
use crate::tokenizer::Decoder;

/// Audio rate the listening path takes.
pub const SAMPLE_RATE: u32 = 16_000;

/// Mel frames in the wake window: 76 frames at a 10 ms hop. The mel front end
/// computes one frame past the window and drops it.
pub const MEL_FRAMES: usize = 76;

/// Samples in the wake window: [`MEL_FRAMES`] hops.
pub const WINDOW_SAMPLES: usize = 12_160;
/// The front end refuses a window that is not whole hops, so the wake window's own
/// length and the front end's must be the same number.
const _: () = assert!(WINDOW_SAMPLES == MEL_FRAMES * graphs::MEL_HOP);

/// Samples between two consecutive scoring windows: 16 mel frames at the
/// encoder's 160-sample hop, i.e. the 160 ms stride a live ear advances by. It is
/// also the distance between the two windows of one [`PAIR`] and, therefore, the
/// most a fire can be resolved later than a one-window pass would resolve it.
pub const SCORE_STRIDE_SAMPLES: usize = 16 * graphs::MEL_HOP;

/// The most audio the harnesses that read a pinned recording take: 30 s (3 000 mel
/// frames) — a bound on the fixture, not a limit of the reading path, which cuts any
/// length into pieces.
pub const PASS_SAMPLES: usize = 30 * SAMPLE_RATE as usize;

/// The decode budget — the most tokens one segment may generate; the cache is
/// sized in 128-row buckets above the prompt, not by this number.
pub const ASR_MAX_NEW: usize = 2_048;

/// The recognition prompt's fixed ends, in the tokenizer's own ids: 3 head rows
/// and 6 text rows before the encoder's audio rows, 6 tail rows after them. The
/// audio count is the piece's (80 rows for a 640-frame piece), so the prompt's
/// length is not a constant.
pub const ASR_HEAD_IDS: [usize; 3] = [151644, 8948, 198];
pub const ASR_TEXT_IDS: [usize; 6] = [151645, 198, 151644, 872, 198, 151669];
pub const ASR_TAIL_IDS: [usize; 6] = [151670, 151645, 198, 151644, 77091, 198];
pub const ASR_EOS: usize = 151645;
/// The `<asr_text>` token a recognition answer's own language tag ends with: the
/// recogniser writes `language <name> <asr_text>` and the transcript follows, so
/// everything up to this marker is stripped (`answer`). A `language None` answer —
/// what unintelligible or non-speech audio gets — leaves nothing after the marker, and
/// the chunk comes back with nothing read.
pub const ASR_TEXT: usize = 151704;

/// The name the recogniser writes for a piece it heard no language in — hum, silence,
/// low-level noise. It is the model's own escape hatch and not a language: a piece that
/// answers it named no language at all.
const NO_LANGUAGE: &str = "None";

/// The language one piece's answer named, as the recogniser wrote it. Every answer opens
/// with a `language <name>` tag in front of its text marker, which is the model's own
/// verdict on the piece's language; the transcript follows the marker and never carries the
/// tag, so this is the only place the verdict exists.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Verdict {
    /// The name the model wrote — `English`, `Russian` — which is what two pieces' verdicts
    /// are compared by. A name written with several tokens still compares as the one name.
    pub name: String,
    /// The ids the tag was written with, the text marker excluded.
    pub(crate) ids: Vec<usize>,
}

impl Verdict {
    /// What a second reading of a piece is prefilled with: the tag the model itself wrote,
    /// closed by the text marker — `language <name><asr_text>`. The model's own spelling,
    /// so a name this crate could not encode is still declared exactly.
    pub fn declaration(&self) -> Vec<usize> {
        let mut ids = self.ids.clone();
        ids.push(ASR_TEXT);
        ids
    }
}

/// The name a decoded `language <name>` tag names: `language English` answers `English`,
/// `language None` answers nothing (the model heard no language), and text that is not the
/// tag — `languages: English`, or a name with no tag in front of it — answers nothing either.
fn name_of(tag: &str) -> Option<&str> {
    let rest = tag.trim().strip_prefix("language")?;
    // The word, then whitespace, then the name: a longer word that merely starts the same
    // way is not this tag.
    if !rest.starts_with(|c: char| c.is_whitespace()) {
        return None;
    }
    let name = rest.trim();
    (!name.is_empty() && !name.eq_ignore_ascii_case(NO_LANGUAGE)).then_some(name)
}

/// One piece's verdict from the tag ids its answer was written with, or `None` when those
/// ids are not a tag this crate can read.
fn tag_of(decoder: &Decoder, ids: &[usize]) -> Option<Verdict> {
    let name = name_of(&decoder.decode(ids))?.to_string();
    Some(Verdict {
        name,
        ids: ids.to_vec(),
    })
}

/// The ASR config's `eos_token_id` is 151645; 151643 is the vocabulary's
/// `<|endoftext|>`, not a second config EOS. The path stops on either.
pub const ASR_EOS_ALSO: usize = 151643;

pub fn is_asr_eos(id: usize) -> bool {
    id == ASR_EOS || id == ASR_EOS_ALSO
}

/// The prompt's length in rows for a piece of `tokens` audio rows: [`ASR_HEAD_IDS`],
/// [`ASR_TEXT_IDS`], the piece's own rows, [`ASR_TAIL_IDS`] and — for a piece read again
/// with the recording's language declared — the `declared` tag ids after the assistant's
/// turn opener.
fn prompt_len(tokens: usize, declared: usize) -> usize {
    ASR_HEAD_IDS.len() + ASR_TEXT_IDS.len() + tokens + ASR_TAIL_IDS.len() + declared
}

/// The front end's three graphs for one frame count: mel, encoder and projector.
/// Built and run in this order everywhere the path measures — the ear's window, a
/// recognition segment, the tagger's own front — so the input names and the frame
/// arithmetic are stated once.
///
/// `batch` independent windows ride one pass over each stage: the mel front end and
/// the convs carry their own batch axis and the tail and projector take the rows of
/// the whole batch, so a window's result does not depend on which slot it took.
///
/// The mel graph is not this clip's own: it has no weights and its shape is the frame
/// count and the batch, so every clip that reads the same shape runs the same compiled
/// graph ([`mel_graph`]). A transcription cuts its chunks onto a closed ladder of frame
/// counts ([`crate::transcribe::FRAME_RUNGS`]), so the one-window mel graphs a process
/// compiles are that ladder's — one each, however many chunks the pass reads, and shared
/// by every call rather than recompiled with the rung — and the ear's pair adds one more,
/// at its own batch.
pub(crate) struct Front {
    mel: Arc<Mutex<Compiled>>,
    encoder: Arc<Mutex<Compiled>>,
    projector: Arc<Mutex<Compiled>>,
    /// Independent windows one pass carries.
    batch: usize,
    /// Samples one independent window of this front is (`MEL_HOP * frames`), so a
    /// recognition chunk of `frames` frames is read in full rather than as a wake
    /// window. A pass hands the mel graph `batch` of them, `batch * samples` values.
    samples: usize,
    build_ms: f64,
}

/// The mel graphs a process keeps, keyed by `(frames, bins, batch)`: a small LRU, so the
/// ear's two (its window and its pair) stay warm while a transcription walks the rungs of
/// [`crate::transcribe::FRAME_RUNGS`], whose six are more than this holds — a mel graph it
/// comes back to is recompiled. An evicted entry is a recompile, never a wrong answer.
const MEL_GRAPH_ENTRIES: usize = 4;

/// The process's mel graphs and their least-recently-used order.
type MelGraphs = (
    HashMap<(usize, usize, usize), Arc<Mutex<Compiled>>>,
    std::collections::VecDeque<(usize, usize, usize)>,
);

fn mel_graphs() -> &'static Mutex<MelGraphs> {
    static MEL: OnceLock<Mutex<MelGraphs>> = OnceLock::new();
    MEL.get_or_init(|| Mutex::new((HashMap::new(), std::collections::VecDeque::new())))
}

/// The mel graph for one frame count, bin count and batch, compiled once for the process:
/// it has no weights, so two clips of the same shape share it exactly. Held behind a lock
/// because a run needs `&mut`.
///
/// Keyed by the caller's own audio shape, so the cache could otherwise collect one graph
/// per length a long-lived process is handed. It is bounded instead ([`MEL_GRAPH_ENTRIES`])
/// and cleared with the decode graph ([`clear_graph_caches`]).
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

    /// One pass of the three graphs over `batch` windows, each exactly this front's
    /// own length ([`Self::samples`]), in slot order: each window's projected token
    /// rows (`tokens × projection_dim`). The caller pads — [`trailing_window`] is the
    /// wake path's own — so a window of another length is a named error, never a
    /// silent trim.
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

    /// The three graphs over one mel input of [`Self::batch`] windows: the projected
    /// token rows of the whole pass, `batch × tokens × projection_dim` values.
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

    /// The three runs for one recognition chunk: its mel, the encoder and the projector.
    /// The caller's buffer is the mel graph's input — a chunk of exactly this front's
    /// length ([`Self::samples`]) is handed over rather than copied into a batch of one,
    /// and a chunk of any other length is a named error, never a silent trim. Only a
    /// one-window front serves this path; every caller here builds one
    /// ([`Self::build`] with `batch = 1`).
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

/// One frame count of the transcription ladder: the front end and the prompt prefill, over
/// the pair's one shared decode graph. A transcription cuts its chunks onto the closed
/// ladder of [`crate::transcribe::FRAME_RUNGS`], so the ladder's rungs are the only frame
/// counts it ever compiles — each compiled once, held for the chunks that need it, and
/// dropped with the last of them ([`Clip::rung`]) instead of for the life of the process.
struct Rung {
    /// The pair every graph of this rung was built over.
    pair: Arc<Pair>,
    front: RungFront,
    /// The prompt prefill, compiled the first time one of the rung's chunks asks for it
    /// and kept for the rung's life. Every chunk of a rung has the rung's own prompt
    /// length, so a rung never holds a second one.
    prefill: Mutex<Option<Arc<Mutex<Compiled>>>>,
    /// The decode graph: one per pair, shared by every rung of the ladder, because the
    /// capacity is one value for all of them. A step is weight-read bound, so the
    /// attention reading a few more masked rows costs a fraction of the step, and a
    /// decode graph per rung would park an arena, a k/v plane pair and a weight layout
    /// apiece for no arithmetic gain.
    decode: Arc<Shared>,
    tokens: usize,
}

/// The front end a rung runs: the fused conv+tail graph the one-shot path also uses, or the
/// grouped front end, whose tail runs once per group of chunks ([`GroupFront`]).
enum RungFront {
    Fused(Front),
    Grouped(GroupFront),
}

/// The capacity every rung's decode graph is compiled at: the longest piece a cut can
/// leave — the shipped aim ([`CUT_SECONDS`](crate::transcribe::CUT_SECONDS)) plus two half-second
/// allowances, the bound `Cut::longest_piece_samples` is derived from and not the 1.5 s a cut may
/// search for a pause — at its rung's prompt rows (fifteen fixed rows and the piece's audio
/// tokens), plus that piece's token budget (`crate::transcribe::chunk_budget`)
/// and the three ids a one-token declared language adds, rounded up to the next multiple of
/// eight. A walk that outgrows the capacity grows its own graph, as any clip does.
/// `the_capacity_is_the_longest_pieces_need` derives it from the shipped aim, so retuning the
/// aim or the budget without the capacity fails there.
pub const RUNG_CAPACITY: usize = 160;

impl Rung {
    /// One rung of the ladder: its front end and the pair's decode graph. `sizes` are the
    /// window counts its tail runs at. A rung whose every group is one chunk keeps the fused
    /// conv+tail graph; anything wider takes the grouped front end.
    fn build(pair: &Arc<Pair>, frames: usize, sizes: &[usize]) -> Result<Self> {
        let front = if sizes == [1] {
            RungFront::Fused(Front::build(pair, frames, 1)?)
        } else {
            RungFront::Grouped(GroupFront::build(pair, frames, sizes)?)
        };
        Ok(Self {
            pair: Arc::clone(pair),
            front,
            prefill: Mutex::new(None),
            decode: shared_decode(pair)?,
            tokens: graphs::asr_tokens(frames),
        })
    }

    /// This rung's prefill, compiled on the first ask and kept for the rung's life. Built
    /// over this rung's own pair, so every graph of one rung is one pair's.
    fn prefill(&self) -> Result<Arc<Mutex<Compiled>>> {
        let mut guard = self.prefill.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prefill) = guard.as_ref() {
            return Ok(Arc::clone(prefill));
        }
        let prefill = Arc::new(Mutex::new(prefill_graph(
            &self.pair,
            prompt_len(self.tokens, 0),
        )?));
        *guard = Some(Arc::clone(&prefill));
        Ok(prefill)
    }
}

/// The one decode graph of a pair, built on first ask: every rung of the ladder and every
/// chunk of a rung runs the same `[RUNG_CAPACITY]`-deep body. Held beside the clips rather
/// than inside one because the rungs come and go with the chunk groups, and this graph does
/// not: it is the pair's, not a rung's.
///
/// The pair is held **weakly**: the graph is what a warm call reuses, and it must not keep
/// a model file mapped after its last user has dropped it. A caller that opens the pair
/// again gets a new decode graph, because a second `Pair` over the same files is a second
/// set of weights.
fn decode_slot() -> &'static Mutex<Option<(Weak<Pair>, Arc<Shared>)>> {
    static DECODE: OnceLock<Mutex<Option<(Weak<Pair>, Arc<Shared>)>>> = OnceLock::new();
    DECODE.get_or_init(|| Mutex::new(None))
}

fn shared_decode(pair: &Arc<Pair>) -> Result<Arc<Shared>> {
    let mut guard = decode_slot().lock().unwrap_or_else(|e| e.into_inner());
    if let Some((held, decode)) = guard.as_ref() {
        // Pointer identity, not the file path: a second `Pair` opened over the same files
        // is a second set of weights, and its graphs are not this one's.
        if held.upgrade().is_some_and(|held| Arc::ptr_eq(&held, pair)) {
            return Ok(Arc::clone(decode));
        }
    }
    let decode = Shared::new(decode_graph(pair, RUNG_CAPACITY)?);
    *guard = Some((Arc::downgrade(pair), Arc::clone(&decode)));
    Ok(decode)
}

/// Empty what outlives the rungs: the decode graph, the decode's lane graph and the process's
/// mel graphs — what [`crate::release_process_memory`] asks for, and with the lane graph its
/// refusal too, so a route that failed is tried again by the next call. A clip still holding
/// either graph keeps it alive; nothing else does. A rung's own graphs are not here to clear —
/// they belong to the clip that built them and go when it does.
pub(crate) fn clear_graph_caches() {
    *decode_slot().lock().unwrap_or_else(|e| e.into_inner()) = None;
    *lane_slot().lock().unwrap_or_else(|e| e.into_inner()) = None;
    let mut mel = mel_graphs().lock().unwrap_or_else(|e| e.into_inner());
    mel.0.clear();
    mel.1.clear();
}

/// The same front end cut where a group pass needs it: the mel front end and the conv
/// front run one window per call and the tail — `conv_out`, the position table, the 24
/// CLIP blocks, `post_ln` — runs over the whole group in one pass, which is where a pass's
/// fixed cost amortises ([`TAIL_GROUP`] carries the readings).
///
/// The conv front is left one window per call on purpose: its im2col panel is cut to a fixed
/// budget over the output's spatial axis and the batch shares that budget, so a group pass
/// would narrow every chunk by the group's factor and pay a gather and a multiply for each
/// ([`crate::graphs::asr_encoder_front`] carries that) — and the top rung's front already books
/// 153 MiB for one window.
///
/// The projector is one pass per group: at the top rung a window's own pass is 0.76 ms and a
/// group of four's is 1.61, and the sweep has no per-window arm at all — its flush runs the
/// projector at 160 rows, which the cooperative tile admits where ten rows a window would not.
/// The arena it books at the group's rows is a few MiB beside the tail's tens.
///
/// The group's rows are gathered into the tail's own arena slot one window at a time
/// ([`crate::graphs::Runner::write_resident_rows`]), so the group's rows never exist on the
/// host together: a group of four is a 12 MB host block, and all 23 top-rung chunks of the long
/// row would be 68 MB.
///
/// A window's rows are its own block of the tail's input and its own sequence in the
/// block's attention, so its answer does not depend on which slot it took or on what else
/// the group carries: the three recognition rows' answer digests are byte-identical across
/// this arrangement and the per-chunk one, and no pinned reading moves.
pub(crate) struct GroupFront {
    mel: Arc<Mutex<Compiled>>,
    convs: Compiled,
    /// One tail and one projector per window count this front is built for: a rung passes its
    /// group size and, when its last group is shorter, that size too ([`rung_group_size`] is
    /// where that trade is priced).
    sizes: BTreeMap<usize, GroupGraphs>,
    tokens: usize,
    /// Samples one window is, so a window of another length is a named error.
    samples: usize,
    /// The projector's row width: what a window's embedding pools over.
    dim: usize,
    flat: usize,
}

/// One group size's graphs: the encoder tail over `windows` windows and the projector over
/// `windows * tokens` rows.
struct GroupGraphs {
    tail: Compiled,
    projector: Compiled,
}

impl GroupFront {
    /// The grouped front end over the group sizes `sizes`, each with its own tail and
    /// projector compile.
    ///
    /// The tail's rows are gathered into its own arena slot, which needs the backend to name a
    /// graph input as resident and write its rows — the one thing this arrangement needs and
    /// the fused conv+tail graph does not. The build checks the tail names that slot; a
    /// backend that cannot write it fails at the first write, naming the window, rather than
    /// reading through an arrangement it cannot serve.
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

    /// `windows.len()` windows in one tail pass and one projector pass, each window's
    /// projection taken out of its own token block. A size this front was built for runs at
    /// exactly that size.
    fn forward_group(&mut self, windows: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        if windows.is_empty() {
            return Ok(Vec::new());
        }
        let wanted = windows.len();
        // A size the front was not built for is padded up to the smallest size it has: the
        // sweep's flush, which has no rung to size it, and whose extra slots' results are
        // discarded below.
        let Some((&size, graphs)) = self.sizes.range_mut(wanted..).next() else {
            bail!("a group of {wanted} windows in a front end with no tail that wide");
        };
        let (tokens, flat, samples) = (self.tokens, self.flat, self.samples);
        // The mel front end and the conv front, one window per call, straight into the
        // tail's own input slot. One guard over the loop: the mel graph is the one shared
        // graph here, and the tail's slot is the only thing a window writes.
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
            // Every empty slot in one write: the sweep's flush pads fifteen of them at once,
            // where a write per slot would be fifteen queue writes before the one submit.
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

/// Windows per encoder pass: one weight read for the group instead of one per
/// window per layer. Sixteen is where a group stops paying for itself — on this
/// machine a group of sixteen costs 227 ms against 626 ms for sixteen
/// single-window passes (2.75×), eight windows cost 22.7 ms per window and
/// thirty-two 14.2, no better than sixteen. Those three readings were taken
/// while the split was introduced, with a probe that is not in the tree. The
/// sweep's windows arrive at a 0.16 s stride, so a group of sixteen spans 2.56 s
/// of audio.
pub const GROUP: usize = 16;

/// Windows per scoring pass: one pass through the encoder's weights for two
/// consecutive windows, at the price of a fire resolving up to one stride
/// (0.16 s) later than a one-window pass would. The product stops at two — a
/// wider group amortises more of the pass and delays a fire by the group's whole
/// span, and one stride is the delay the ear accepts. The offline sweep, where no
/// fire has to be on time, buys its amortisation with [`GROUP`].
pub const PAIR: usize = 2;

/// Pieces one grouped encoder-tail pass carries, at most. A rung's chunks are independent,
/// and a chunk hands the tail its own audio rows — 96 at the 768-frame rung these readings
/// were taken on, 80 at the 640 the shipped aim's widest piece compiles at. On this machine
/// that pass is 42.4 ms, 30.0 ms per chunk at four in one pass and 28.3 at eight, with the
/// tail compiled at the group's own size. What a group buys back is the pass's fixed cost,
/// not the weight reads — the tail's packed multiplies are already on the cooperative tile at
/// that width, so a pass reads each weight once whether it carries one chunk or four.
///
/// Four is where the saving per byte of arena stops paying. The tail's arena at that rung is
/// 39 MiB at one chunk, 61 at four (+22) and 91 at eight (+52): four buys 88 % of eight's
/// per-chunk saving — 12.4 of the 14.1 ms — for 42 % of its arena, and the last 1.7 ms per
/// chunk is not worth another 30 MiB of it. Eight is admitted on its arena alone — 91 MiB —
/// and what a wider cap would cost is the peak column, which `STAND.md` carries.
///
/// `STAND.md` and `TRANSCRIPTION-CORPUS.md` carry the arrangement's before/after columns;
/// [`MIN_TAIL_GROUP`] is where the memory rule's own reading, and what it costs on the
/// corpus surface, lives.
///
/// `MAHBOT_TAIL_GROUP` names the cap for an A/B arm — `1` is the shipped per-chunk
/// arrangement — so the two arms can be measured alternately. A run with it set writes no
/// record (`run::screening_reasons`): a take on the arm is not the shipped arrangement's
/// numbers.
pub const TAIL_GROUP: usize = 4;

/// The largest cap `MAHBOT_TAIL_GROUP` may name, and the largest group a rung is ever read
/// at: eight is the widest the memory rule admits ([`TAIL_GROUP`] carries the arena each size
/// books and the peak column it has to fit). A cap beyond this one is refused rather than
/// clamped, because a shell value that allocates hundreds of MiB of tail arena is not an A/B
/// arm.
pub const MAX_TAIL_GROUP: usize = 8;

/// The fewest chunks a rung is grouped at all with: a rung of one chunk keeps the fused
/// conv+tail graph, and so does a rung of two.
///
/// Resting memory is why. The reading that introduced the rule was the 10 s row with its two
/// 512-frame chunks in one tail pass — the grouping this rule now refuses: 1.798 GiB of
/// resting GPU against the per-chunk arm's 1.785 in both paired takes, for a warm call the two
/// arms did not tell apart. Fourteen MiB of a column that may not rise is not bought with a
/// few percent of a row, so the rule is a chunk count and not a lane count.
///
/// The deep rows fall instead, because what they stop holding is the fused encoder at their
/// deep rungs: with the shared weight pool disabled the per-chunk arm reads 2.89 GiB against
/// the grouped arm's 2.36 on the 30 s row, so the fused graph carries ~530 MiB of weight
/// placement the split pair does not. A rung grouped at 512 gets none of that back.
///
/// `STAND.md` and `TRANSCRIPTION-CORPUS.md` carry the columns. The host column is not
/// unchanged either: it rises by a few MiB on the long recognition row — the most grouped
/// rungs — and is flat on the 10 s row, which groups none, so what it holds is the extra graphs
/// a grouped rung compiles (a tail and a projector per group size, where a fused rung compiled
/// one) left in the allocator. That is allocator drift, not memory this
/// arrangement holds. The corpus's resting column is sampled between a row's two calls, in a
/// process that then exits, so it is what the first call left *allocated* rather than the live
/// set — and it is not take-stable.
pub const MIN_TAIL_GROUP: usize = 3;

/// The cap [`TAIL_GROUP`] names for this call — `MAHBOT_TAIL_GROUP`'s own when it is set, the
/// constant otherwise — and whether the environment named it, which is what screens a take
/// (`run::screening_reasons`). One resolution answers both questions, and each reader holds
/// that answer rather than reading the environment again: `run::record_run` refuses and
/// screens on it, and a [`crate::transcribe::Transcriber`] builds its rungs at the cap it
/// resolved when it opened. A value that does not parse, or that is above
/// [`MAX_TAIL_GROUP`], is refused rather than defaulted ([`crate::guard::whole_number`]'s
/// rule): the arm a take measured is not the one the defaults hold. `1` is the per-chunk arm,
/// and `2` is the same arrangement, because a rung below [`MIN_TAIL_GROUP`] is not grouped at
/// any cap.
///
/// # Errors
/// The variable is set and is not a whole number of at least one and at most
/// [`MAX_TAIL_GROUP`].
pub(crate) fn tail_group() -> Result<(usize, bool)> {
    tail_group_of(std::env::var_os("MAHBOT_TAIL_GROUP"))
}

/// [`tail_group`] over an explicit value, so the parse and the ceiling are testable without
/// touching the process's environment.
fn tail_group_of(value: Option<std::ffi::OsString>) -> Result<(usize, bool)> {
    let named = value.is_some();
    let cap = crate::guard::whole_number(value, TAIL_GROUP as u64, "MAHBOT_TAIL_GROUP")?;
    if cap > MAX_TAIL_GROUP as u64 {
        bail!("MAHBOT_TAIL_GROUP `{cap}` is above the {MAX_TAIL_GROUP}-chunk ceiling");
    }
    Ok((cap as usize, named))
}

/// The group size a rung of `chunks` chunks runs the encoder tail at, under `cap`: as many
/// windows as the cap allows. A rung's tail work is its chunks' rows however they are split,
/// so a wider group only buys fewer passes through the weights — the cap, not the rung's
/// remainder, is what keeps the arena inside the memory rule, and it arrives already bounded
/// by [`MAX_TAIL_GROUP`] ([`tail_group`] is where the environment is refused).
///
/// One is the per-chunk arrangement, and a cap below [`MIN_TAIL_GROUP`] asks for it everywhere.
///
/// A rung that does not divide by this size ends in a short group, and that group runs at its
/// own row count — a second tail graph at that size rather than a full group's lanes with
/// some of them empty. Over the long row the padding that avoids would be ~80 ms of the ~440
/// ms of encoder-front time the grouping saves, and the second graph is peak, not resting:
/// `STAND.md`'s peak column carries what it costs.
pub(crate) fn rung_group_size(chunks: usize, cap: usize) -> usize {
    let cap = cap.min(chunks);
    if cap < MIN_TAIL_GROUP {
        return 1;
    }
    cap
}

/// The listening path for the ear: the wake decision's embedding, from one window
/// (the enrolment, the negative pool and the ungrouped streams) or from two
/// consecutive windows in one batched pass ([`PAIR`]). The sweep's group front end
/// (`GroupFront`) is built and held on its own, so neither path compiles a graph
/// the other runs.
///
/// Each front is built on first use: a caller that only ever calls [`embed`](Self::embed)
/// compiles the one-window graphs and not the pair's, and one that only ever calls
/// [`embed_pair`](Self::embed_pair) the other way round. A stream that fed a lone
/// window through the pair's slot would end up holding both, which is what a stream
/// that flushes does — the lone window is the one case a pair has no work for.
pub struct Listener {
    pair: Arc<Pair>,
    tokens: usize,
    dim: usize,
    single: Option<Front>,
    paired: Option<Front>,
}

impl Listener {
    /// The ear's front ends for the wake window (76 frames): the pair's graphs are
    /// compiled by the first [`embed_pair`](Self::embed_pair), the single window's
    /// by the first [`embed`](Self::embed).
    pub fn new(pair: Arc<Pair>) -> Self {
        Self {
            tokens: graphs::asr_tokens(MEL_FRAMES),
            dim: pair.sound.clip().projection_dim,
            pair,
            single: None,
            paired: None,
        }
    }

    /// The front end for `batch` windows, built by the first call that asks for it: a
    /// caller of one form never compiles the other's graphs. The two slots are the only
    /// batches this listener holds, so a third one is refused rather than served from
    /// the wrong front.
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

    /// Build the front end a listening session scores through, so a listener that has not
    /// scored yet still holds its weights and graphs: what a daemon's start-up leaves it
    /// with, and what an idle session never asks for itself. The one-window front end is
    /// the flush's, built when a session ends on a lone window as the product builds it:
    /// compiling it at start-up instead held 214 MiB more graphics-tagged memory on the
    /// stand's wake rows, and a listener that never flushes a lone window has no use for it.
    pub(crate) fn bring_up(&mut self) -> Result<()> {
        self.front(PAIR)?;
        Ok(())
    }

    /// `batch` windows of the front end's own length in one pass → one pooled,
    /// unit-length embedding each, in slot order.
    fn embed_windows(&mut self, batch: usize, windows: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        let (tokens, dim) = (self.tokens, self.dim);
        let projected = self.front(batch)?.forward(windows)?;
        projected
            .iter()
            .map(|rows| embed_rows(rows, tokens, dim))
            .collect()
    }

    /// One window of mono 16 kHz audio → the encoder's window embedding, through
    /// the one-window front end — enrolment and the negative pool embed a clip at
    /// a time, and padding a lone window into a batched pass costs the pass's work.
    pub fn embed(&mut self, samples_16k: &[f32]) -> Result<Vec<f32>> {
        let window = trailing_window(samples_16k);
        Ok(self.embed_windows(1, &[&window])?.remove(0))
    }

    /// Two consecutive windows → their two embeddings from one pass through the
    /// mel front end, the convs, every encoder block and the projector. Each
    /// window keeps its own mel, its own conv rows and its own attention, so a
    /// window's embedding does not depend on the slot it took or on its neighbour.
    pub fn embed_pair(&mut self, first: &[f32], second: &[f32]) -> Result<[Vec<f32>; PAIR]> {
        let both = [trailing_window(first), trailing_window(second)];
        Ok(self
            .embed_windows(PAIR, &[&both[0], &both[1]])?
            .try_into()
            .expect("a two-window pass answers two embeddings"))
    }
}

/// Whatever turns a group of detection windows into one embedding each: the
/// sweep's [`GroupFront`], or a [`Listener`] for the ungrouped and paired streams.
pub(crate) trait Embedder {
    /// Up to [`GROUP`] windows → one embedding each. [`GroupFront`] spends one
    /// encoder tail pass and one projector pass over the whole group; a [`Listener`]
    /// pairs two windows in one pass and embeds a lone one alone.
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

/// The trailing [`WINDOW_SAMPLES`] of a window, zero-padded at the front when it is
/// shorter: the wake path's own pad, so a [`Front`] is only ever handed a window of
/// exactly its length.
pub(crate) fn trailing_window(samples_16k: &[f32]) -> Vec<f32> {
    let mut window = vec![0f32; WINDOW_SAMPLES];
    let take = samples_16k.len().min(WINDOW_SAMPLES);
    window[WINDOW_SAMPLES - take..].copy_from_slice(&samples_16k[samples_16k.len() - take..]);
    window
}

/// One window's projected token rows → its embedding: the tokens pooled over, the result
/// put on the unit sphere. What the ear and the grouped front end both report.
fn embed_rows(projected: &[f32], tokens: usize, dim: usize) -> Result<Vec<f32>> {
    Ok(l2(&mean_pool(projected, tokens, dim)?))
}

fn first(outs: Vec<Vec<f32>>, what: &str) -> Result<Vec<f32>> {
    outs.into_iter()
        .next()
        .ok_or_else(|| anyhow!("the {what} returned no output"))
}

/// One batched pass's projected rows split into one block per window: `batch` blocks of
/// `projected.len() / batch` values from a pass that answered `batch` windows.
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

pub(crate) fn argmax(v: &[f32]) -> u32 {
    let mut best = (f32::NEG_INFINITY, 0u32);
    for (i, x) in v.iter().enumerate() {
        if *x > best.0 {
            best = (*x, i as u32);
        }
    }
    best.1
}

/// The mean of `rows` rows of width `dim`: the pooling [`Listener::embed`] and the group
/// front end do before [`l2`].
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

/// `v` at unit length: what the wake decision compares two embeddings by, once the pooled
/// row is this.
pub fn l2(v: &[f32]) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter().map(|x| x / n).collect()
}

/// What one recognition reading answered: the transcript every caller reads and the
/// reading's own cost.
///
/// A reading is one piece or several — [`recognise`] cuts its input and reads each piece
/// on its own prompt — and a piece the guards refuse contributes no words at all, so the
/// reading is shorter than the audio rather than filled with words nobody said. The pieces'
/// fields are joined in piece order.
pub struct Walk {
    /// The input's own frame count.
    pub frames: usize,
    /// Prompt rows the body read.
    pub prompt_rows: usize,
    /// The widest decode capacity grown to.
    pub capacity: usize,
    /// The generated ids, in piece order.
    pub generated: Vec<usize>,
    /// The greedy choice that stopped the last piece: EOS, or the token its budget ended
    /// on.
    pub next: usize,
    /// Whether any piece ran out of its own budget.
    pub truncated: bool,
    /// The pieces' readings with a space between.
    pub text: String,
    /// The language the answer named — the `language <name>` tag in front of its text marker
    /// — `None` when it named none. A verdict is a piece's: a reading of several pieces
    /// keeps none, and the pieces' own are what the recording's language is decided from.
    pub language: Option<Verdict>,
    /// One piece's answer as floats — its ids, then `next`, its EOS flag and the cache rows
    /// written — concatenated over the pieces: what the answer digest is taken over
    /// ([`crate::report::digest`]).
    pub values: Vec<f32>,
    /// Milliseconds spent building graphs.
    pub build_ms: f64,
    /// Milliseconds the front end ran — its mel, encoder and projector graphs, the
    /// phase between the audio and the prompt prefill — the waits for their shared
    /// graphs' locks included.
    pub front_ms: f64,
    /// Milliseconds the prompt prefill ran, the wait for a shared graph's lock
    /// included.
    pub prefill_ms: f64,
    /// One entry per generated token: the row's own price.
    pub decode_times: Vec<f64>,
}

impl Walk {
    /// One reading from the pieces' own, in piece order: the lists concatenated, the counts
    /// and the three phase times summed, `capacity` the widest any piece's decode grew to,
    /// `next` the last piece's, and `text` the readings the caller kept, a space between.
    /// The pieces' answers come back too, in the same order, so a caller that needs them
    /// does not clone them out of the input.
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

    /// Add `other`'s cost to this reading's: the build, the front end, the prompt prefill and
    /// one entry per generated step. A piece read twice is one reading priced by both passes,
    /// so the sums a caller reports stay the call's whole work.
    pub(crate) fn join(&mut self, other: &Walk) {
        self.build_ms += other.build_ms;
        self.front_ms += other.front_ms;
        self.prefill_ms += other.prefill_ms;
        self.decode_times.extend(other.decode_times.iter().copied());
    }
}

/// One piece's answer from its generated ids and the token that stopped it: whether it ran out
/// of its budget, its transcript, the language it named, and the digest values the answer is
/// taken over — the ids, the stopping token, its EOS flag and the cache rows written. Shared by
/// the one-row decode and a lane's reading, so the pinned witness is built in one place.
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

/// A decode graph more than one chunk runs on, with the lock a walk holds while it uses
/// it. The graph's device buffers are *this walk's* k/v planes once
/// `resident_cache_planes` has bound them, so two walks must not interleave into them:
/// the second waits for the first rather than rewriting its cache, which would produce a
/// plausible, wrong transcript. A walk holds [`Shared::walk`] from its bind to its last
/// step.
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

/// One chunk's compiled recognition path, built for a frame count and run per chunk: the
/// mel front end, the encoder, the projector, the prompt prefill and the one-row decode.
///
/// Three residencies, one per caller. A **ladder chunk** ([`Clip::rung`]) builds the rung of
/// its frame count and holds it, so a pass compiles each rung once and the rung is given back
/// when the group of chunks that share it has run; a rung read in groups runs the grouped front
/// end, whose tail runs once per group ([`GroupFront`]). A **caller with several chunks of one
/// length** ([`Clip::build`]) keeps its front end and its decode graph and rebuilds only the
/// prefill between chunks, because holding all three would keep three compiled graphs whose
/// uploads carry the body. The **one-shot** clip ([`Clip::once`]) drops the front end as soon
/// as it has run, so the front end is never resident beside the prefill.
///
/// A clip is one pass, not a reading: a pass over a long input loops, so the reading
/// entry points ([`recognise`], and the product's [`crate::transcribe::Transcriber`])
/// cut the input and read the pieces through this.
pub(crate) struct Clip<'a> {
    pair: Arc<Pair>,
    decoder: &'a Decoder,
    /// The front end, built with the clip and held across chunks when a caller
    /// transcribes several of them. A one-shot clip ([`Clip::once`]) drops it after
    /// its single run, so the front end's graphs are never resident beside the
    /// prefill.
    front: Option<Front>,
    /// The rung this clip runs on, when it is a ladder chunk: the rung's front end and
    /// prefill are the ones the clip runs, so it builds neither and leaves `front` empty.
    /// The clip owns the rung, so the rung's graphs go with it. A clip of its own leaves
    /// this `None`.
    shared: Option<Rung>,
    /// The decode graph this clip runs. On a rung it is the pair's, cloned here at
    /// construction; a walk that outgrows the compiled capacity grows a graph of its own
    /// and replaces this handle, leaving the pair's as it was. On a clip of its own
    /// it is built by the first `run` that needs it.
    decode: Option<Arc<Shared>>,
    cfg: Config,
    frames: usize,
    tokens: usize,
    hkv: usize,
    capacity: usize,
    /// The ids a declared reading prefills in front of its text marker — the recording's
    /// language, `language <name><asr_text>` — and empty for a reading that declares
    /// nothing, which is every reading of the first pass.
    declaration: Vec<usize>,
    /// `false` for a one-shot clip: the front end goes as soon as it has run.
    reuse_front: bool,
    /// The build the next `run` reports: the construction price, then any graph a
    /// previous run rebuilt. A caller that sums the walks' figures prices every
    /// compile the clip made, exactly once.
    owed_ms: f64,
}

/// The prompt's prefill graph: the whole body over `prompt_rows` rows, logits only on the
/// last, with the fused qkv and gate/up projections the decode graph also uses — the same
/// parameter names, so the device's weight pool holds one copy of the body for both
/// layouts.
fn prefill_graph(pair: &Arc<Pair>, prompt_rows: usize) -> Result<Compiled> {
    crate::report::compiled("prefill", || {
        graphs::body_new_rows_head_chain(pair.body.clone(), prompt_rows, 0, true)
    })
    .context("prompt build")
}

/// The decode graph for one compiled capacity: the whole body, one row per step,
/// on the per-layer plane cache.
fn decode_graph(pair: &Arc<Pair>, capacity: usize) -> Result<Compiled> {
    crate::report::compiled("decode", || {
        graphs::body_capacity_chain_planes(pair.body.clone(), capacity)
    })
    .context("decode build")
}

impl<'a> Clip<'a> {
    /// One chunk's compiled path, for a caller that will run several chunks of this
    /// length: the front end is compiled with the clip and kept, the decode graph by
    /// its first `run` and kept, and every `run` compiles its own prefill and drops
    /// it once it has run rather than hold a third graph whose upload carries the
    /// body.
    pub(crate) fn build(pair: &Arc<Pair>, decoder: &'a Decoder, frames: usize) -> Result<Self> {
        Self::new(pair, decoder, frames, true, Vec::new())
    }

    /// The clip an input that fits one piece is read on ([`recognise`]): [`Clip::build`]'s
    /// graphs, with the front end dropped as soon as it has run, so the front end is not
    /// resident beside the prefill. A second `run` on this
    /// clip rebuilds the front end, so a caller with several chunks uses
    /// [`Clip::build`] instead.
    pub(crate) fn once(pair: &Arc<Pair>, decoder: &'a Decoder, frames: usize) -> Result<Self> {
        Self::new(pair, decoder, frames, false, Vec::new())
    }

    /// A chunk of a **rung** of the transcription ladder: the rung is built by this call and
    /// the clip owns it, so the front end, the prefill and their arenas are given back when
    /// the clip is dropped after the rung's last chunk. The decode graph and the mel graph
    /// are not the rung's — the pair and the process keep those — so they outlive the drop.
    ///
    /// `sizes` are the window counts the rung's tail runs at ([`rung_group_size`] says how many
    /// chunks a group carries): `[1]` keeps the fused conv+tail graph, anything wider takes the
    /// grouped front end. The rung's price is every graph it compiles, so the clock starts
    /// before the front end is built.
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

    /// A piece read again with the recording's language declared: `declaration` — the
    /// recogniser's own `language <name>` ids, closed by the text marker — is prefilled in
    /// front of the answer, so the model writes the piece in that language instead of
    /// choosing one for it. A declaration is an instruction, not a hint: the model writes in
    /// the language it is told, translating audio that is in another, so the caller may only
    /// declare the language most of the recording already agreed on. It holds its own front
    /// end and runs the pair's decode graph, so a second pass costs a front end, a
    /// prompt-length prefill compiled per piece (as [`Clip::build`]'s is) and no new decode
    /// graph.
    pub(crate) fn declaring(
        pair: &Arc<Pair>,
        decoder: &'a Decoder,
        frames: usize,
        declaration: &[usize],
    ) -> Result<Self> {
        let mut clip = Self::new(pair, decoder, frames, true, declaration.to_vec())?;
        // The pair's decode graph is the rung's, so a declared prompt that fits under it costs
        // no decode graph at all; one that does not — a name the model wrote in many tokens —
        // keeps the clip's own capacity and grows a graph of its own, as any clip does.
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
        // The compiled capacity starts one bucket above the prompt and grows only as
        // the walk fills it; a capacity fixed at the token budget would make every
        // step's attention read thousands of masked rows.
        let capacity = prompt_rows + graphs::CACHE_BUCKET;
        let front = Front::build(pair, frames, 1).context("front build")?;
        let build_ms = front.build_ms();
        Ok(Self {
            pair: Arc::clone(pair),
            decoder,
            front: Some(front),
            decode: None,
            shared: None,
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

    /// One chunk of 16 kHz mono audio: exactly `frames * graphs::MEL_HOP` samples (the
    /// caller truncates or pads before calling). A reading of the first pass declares no
    /// language: the recogniser writes its own `language <name> <asr_text>` tag and the
    /// transcript follows it, so the answer's language is the audio's and the tag never
    /// reaches a transcript — everything up to [`ASR_TEXT`] is stripped. A **declared**
    /// reading ([`Clip::declaring`]) prefills that tag instead.
    pub(crate) fn run(&mut self, mut audio: Vec<f32>) -> Result<Walk> {
        audio.truncate(self.frames * graphs::MEL_HOP);
        self.run_group(vec![(audio, ASR_MAX_NEW)])?
            .pop()
            .ok_or_else(|| anyhow!("a one-chunk pass answered no walk"))
    }

    /// `chunks.len()` chunks of one rung in **one** front-end pass: the mel front end and the
    /// conv front once per chunk, and — on a rung whose front end is grouped — the encoder
    /// tail and the projector once for the group ([`GroupFront`]), then each chunk's prompt,
    /// prefill and decode. Each chunk is its audio and its budget together, so the two cannot
    /// disagree, and one walk comes back per chunk, in order.
    ///
    /// The group's front-end time is divided evenly over the chunks it serves, so the phase
    /// line's sum is still the pass's cost.
    pub(crate) fn run_group(&mut self, chunks: Vec<(Vec<f32>, usize)>) -> Result<Vec<Walk>> {
        let (windows, budgets): (Vec<Vec<f32>>, Vec<usize>) = chunks.into_iter().unzip();
        let (projected, front_ms) = self.front_pass(windows)?;
        let mut walks = Vec::with_capacity(budgets.len());
        // `front_pass` answers one projection per window handed in, so the zip is exact.
        debug_assert_eq!(projected.len(), budgets.len(), "one projection per chunk");
        for (rows, budget) in projected.into_iter().zip(budgets) {
            // A chunk's own length bounds what it can say, so a walk capped there cannot
            // spend a minute looping over eighteen seconds of singing.
            walks.push(self.walk(rows, budget, front_ms)?);
        }
        Ok(walks)
    }

    /// The front end over one group: the grouped rung's single pass over `windows`, or — on a
    /// rung whose tail runs one window, and on a one-shot clip, which drops its front end as
    /// soon as it has run — the fused encoder one window per pass. One projection per window
    /// handed in, in the same order.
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
        // A clip of its own builds its front end on first use and, when it does not keep it,
        // drops it once it has run; either way the build is owed to the clip, not to the pass.
        let owns = self.shared.is_none();
        if owns && self.front.is_none() {
            let build = report::Stopwatch::start();
            self.front = Some(Front::build(&self.pair, frames, 1).context("front build")?);
            self.owed_ms += build.ms();
        }
        // One window per pass on an ungrouped front end: a rung's own fused graph, or the one
        // a clip of its own built just above.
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

    /// One chunk's prompt, prefill and decode over its projected rows, with `budget` tokens it
    /// may generate.
    pub(crate) fn walk(
        &mut self,
        projected: Vec<f32>,
        budget: usize,
        front_ms: f64,
    ) -> Result<Walk> {
        let prefill = self.seed(projected)?;
        self.decode(prefill, budget.max(1), front_ms)
    }

    /// One chunk's prompt and its prefill: the state its decode starts from. The prompt is the
    /// tokenizer's real rows with the thirteen audio rows replaced by the encoder's projected
    /// features, and the prefill reads all of them with logits on the last, so the greedy
    /// choice for the first generated token is this call's.
    ///
    /// Answers the cache rows the prefill wrote and the build milliseconds it owes (the rung's
    /// own construction on the first call, plus a prefill graph this clip had to compile).
    fn seed(&mut self, projected: Vec<f32>) -> Result<Prefill> {
        let cfg = self.cfg.clone();
        let vocab = match cfg.head {
            Head::Separate { vocab, .. } | Head::Tied { vocab, .. } => vocab,
        };
        let prompt_rows = prompt_len(self.tokens, self.declaration.len());
        let mut build_ms = std::mem::take(&mut self.owed_ms);

        // The prompt: the tokenizer's real rows, with the thirteen audio rows
        // replaced by the encoder's projected features.
        let mut prompt = vec![0f32; prompt_rows * cfg.d];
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
        // A declared reading's tag sits after the assistant's turn opener, where the model
        // writes its own: `language <name><asr_text>` is the tag plus the marker, and the
        // transcript follows in the language it names.
        let tag_at = prompt_len(self.tokens, 0);
        for (i, id) in self.declaration.iter().enumerate() {
            text_ids.push((tag_at + i, *id));
        }
        let picks: Vec<(usize, usize)> = text_ids.iter().map(|(_, id)| (0, *id)).collect();
        let rows = self
            .pair
            .body
            .table_rows_f32("token_embd.weight", &picks, cfg.d)
            .with_context(|| "reading prompt embeddings")?;
        for ((at, _), row) in text_ids.iter().zip(rows) {
            prompt[at * cfg.d..(at + 1) * cfg.d].copy_from_slice(&row);
        }
        for a in 0..self.tokens {
            let at = ASR_HEAD_IDS.len() + ASR_TEXT_IDS.len() + a;
            prompt[at * cfg.d..(at + 1) * cfg.d]
                .copy_from_slice(&projected[a * cfg.d..(a + 1) * cfg.d]);
        }

        // Prompt prefill on a growing cache: all `prompt_rows` rows, logits on the
        // last. A rung keeps its prefill resident; a clip of its own drops it once it
        // has run, so the prefill is never resident beside the decode graph it seeds.
        let (cos, sin) = host::rope_tables_at(0, prompt_rows, cfg.head_dim, cfg.rope_base as f64);
        let inputs = vec![
            ("x".into(), prompt),
            ("cos".into(), cos.iter().map(|v| *v as f32).collect()),
            ("sin".into(), sin.iter().map(|v| *v as f32).collect()),
        ];
        let (p, prefill_ms) = match &self.shared {
            Some(rung) => {
                let t = report::Stopwatch::start();
                let prefill = rung.prefill()?;
                build_ms += t.ms();
                let t = report::Stopwatch::start();
                let out = prefill
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .run(&inputs);
                (out, t.ms())
            }
            None => {
                let mut prefill = {
                    let t = report::Stopwatch::start();
                    let prefill = prefill_graph(&self.pair, prompt_rows)?;
                    build_ms += t.ms();
                    prefill
                };
                let t = report::Stopwatch::start();
                let p = prefill.run(&inputs);
                let ms = t.ms();
                drop(prefill);
                (p, ms)
            }
        };
        // Output order: `hidden`, the cache rows, then logits. Only the logits are read here;
        // the cache rows are the decode's seed.
        let mut outputs = p.into_iter();
        let _hidden = outputs.next();
        let k = outputs
            .next()
            .ok_or_else(|| anyhow!("the prompt prefill answered no K rows"))?;
        let v = outputs
            .next()
            .ok_or_else(|| anyhow!("the prompt prefill answered no V rows"))?;
        let logits = outputs
            .next()
            .ok_or_else(|| anyhow!("the prompt prefill answered no logits"))?;
        let logits = logits.get(..vocab).ok_or_else(|| {
            anyhow!(
                "the prompt prefill answered {} logits, not the vocabulary's {vocab}",
                logits.len()
            )
        })?;
        Ok(Prefill {
            next: argmax(logits) as usize,
            rows: prompt_rows,
            k,
            v,
            prefill_ms,
            build_ms,
        })
    }

    /// One piece's decode from a prefill's cache: the whole-body one-row graph on a per-layer
    /// plane cache, each layer's `[capacity + 1, hkv]` rows already in the attention's row
    /// layout and the step's own row appended in-graph. `mask[0..written]` is the history the
    /// decode may attend to; `mask[capacity]` is the one query slot, not a cache row.
    fn decode(&mut self, prefill: Prefill, max_new: usize, front_ms: f64) -> Result<Walk> {
        let mut build_ms = prefill.build_ms;
        let decode = self.adopt(&mut build_ms)?;
        let held = Arc::clone(&decode);
        let _walk = held.walk();
        // The prompt's rows go straight from the prefill's output into the decode's own arena
        // slots: the device holds the cache from here, and the rows this walk writes go to it
        // through the row feed, so no host plane is kept.
        let mask = decode.graph().runner.resident_cache_planes(
            self.cfg.layers,
            self.capacity,
            prefill.rows,
            self.hkv,
            &prefill.k,
            &prefill.v,
        )?;
        // `drop` as the synthesis path drops its own seed — `clear` frees the planes too, so
        // what this buys is the two walks agreeing about one object.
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

    /// Continue a lane's reading on the one-row decode: `start` carries the rows the lane's
    /// cache holds and the token, ids and milliseconds it already spent, and `read` answers its
    /// `[k, v]` rows for a range of layers, each `[rows · hkv]` long. The rows are moved
    /// straight into this clip's decode graph, one layer at a time, so the hand-off holds a
    /// chunk of the cache rather than all of it — and they go in under the walk lock, so no
    /// other walk binds the planes this one is filling.
    fn resume<F>(&mut self, start: Start, budget: usize, front_ms: f64, mut read: F) -> Result<Walk>
    where
        F: FnMut(std::ops::Range<usize>) -> Result<Vec<Vec<f32>>>,
    {
        let rows = start.rows;
        let mut build_ms = start.build_ms;
        let decode = self.adopt(&mut build_ms)?;
        let held = Arc::clone(&decode);
        let _walk = held.walk();
        // One layer at a time: a hand-off is a one-off at a batch's tail, so its round trips
        // are free, while the host footprint it leaves behind is what the record's columns
        // would carry for the rest of the call.
        {
            let mut graph = decode.graph();
            for l in 0..self.cfg.layers {
                graph
                    .runner
                    .write_plane_rows_range(l..l + 1, &read(l..l + 1)?)?;
            }
            graph.runner.register_plane_feeds(self.cfg.layers)?;
        }
        let mask = graphs::resident_mask(rows, self.capacity);
        self.walk_on(decode, mask, Start { build_ms, ..start }, budget, front_ms)
    }

    /// The decode graph this clip decodes on, with the walk lock the caller takes through the
    /// returned handle: the graph the clip's rung already holds, or one compiled here for a clip
    /// of its own.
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

    /// The decode loop and the answer it produces, over a graph whose planes already hold
    /// `start.rows` rows and whose walk lock the caller holds.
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
            let (cos, sin) = host::rope_tables_at(written, 1, cfg.head_dim, cfg.rope_base as f64);
            let cos: Vec<f32> = cos.iter().map(|v| *v as f32).collect();
            let sin: Vec<f32> = sin.iter().map(|v| *v as f32).collect();
            let t = report::Stopwatch::start();
            let inputs = vec![
                ("x".into(), hidden),
                ("cos".into(), cos.clone()),
                ("sin".into(), sin.clone()),
                ("mask".into(), mask.clone()),
            ];
            // Output order: `hidden`, each layer's K row, its V row, then logits.
            // Only the logits are read back: the next step's input is the sampled
            // token's embedding, not this row, so asking for it would be a host
            // return nothing consumes. The cache rows are fed device-side.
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
            next = argmax(&o[0][..vocab]) as usize;
            mask[written] = 1.0;
            written += 1;
            // A compiled graph's attention reads its whole `[capacity + 1]` plane, so
            // the cache grows by one bucket when the live rows reach it: the written
            // rows move to the grown graph (one readback, then a write per plane), the
            // rest of the fresh arena stays zero, and the mask is rebuilt with the same
            // key order (history, then the spare row now at `cap`). The arithmetic and
            // the graph are unchanged.
            if written == capacity && !is_asr_eos(next) && generated.len() < max_new {
                // This walk holds its graph's lock through the rebuild, so the old arena
                // outlives the copy and the two overlap for the whole compile. The rows
                // are read out first, and no host plane is kept beyond that one buffer.
                let rows = decode
                    .graph()
                    .runner
                    .read_plane_rows(cfg.layers, written, hkv)?;
                let cap = capacity + graphs::CACHE_BUCKET;
                let t = report::Stopwatch::start();
                let mut grown = decode_graph(&self.pair, cap)?;
                build_ms += t.ms();
                grown.runner.write_plane_rows(cfg.layers, &rows)?;
                mask = graphs::resident_mask(written, cap);
                // A grown capacity is this clip's own: a rung keeps the pair's one graph,
                // which its other chunks still run. The walk lock is still held, so nothing
                // else is inside the graph this replaces.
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

/// A prefill's answer: the greedy choice its logits made, the cache rows it wrote —
/// `[layers, rows, hkv]` each, its own layout — and what the call spent before the decode.
struct Prefill {
    next: usize,
    rows: usize,
    k: Vec<f32>,
    v: Vec<f32>,
    prefill_ms: f64,
    build_ms: f64,
}

/// A decode's state at its next step: the greedy choice that stops it, the rows its cache
/// already holds, the ids and milliseconds spent before that step, and what the walk was
/// charged. A lane's piece carries one of these too, which is what makes a hand-off the same
/// state carried into the one-row graph.
struct Start {
    next: usize,
    rows: usize,
    generated: Vec<usize>,
    decode_times: Vec<f64>,
    prefill_ms: f64,
    build_ms: f64,
}

/// One piece of a rung waiting to be decoded: its front end's projection and the tokens it may
/// generate, with the front-end milliseconds it was charged.
pub(crate) struct Piece {
    pub projected: Vec<f32>,
    pub budget: usize,
    pub front_ms: f64,
}

/// One lane's piece in flight: the piece's own bookkeeping and the decode state it carries.
struct Lane {
    at: usize,
    budget: usize,
    front_ms: f64,
    start: Start,
}

impl Lane {
    /// Whether the piece has said everything it will: an end of text, or its own budget.
    fn finished(&self) -> bool {
        is_asr_eos(self.start.next) || self.start.generated.len() >= self.budget
    }
}

/// The decode's lanes: [`lanes::LANES`] independent caches in one whole-body graph
/// ([`graphs::body_lanes_chain_planes`]), so one step's weight read serves every lane.
///
/// **Resting, not per call.** A lane batch is a property of the pair's body rather than of one
/// call, so this graph and its key/value planes are the pair's — built by the first row whose
/// price pays for them and given back by [`crate::release_process_memory`] — and the price is
/// paid on that footprint. A row that forms no batch never builds one, so a short call on a
/// fresh process carries nothing.
///
/// A lane whose piece ends gives its slot back to the queue, so a batch keeps its lanes busy
/// while pieces are left. When the queue empties and fewer than [`lanes::MIN_LANES`] lanes are
/// still reading, a pass costs more than those pieces read one at a time — so the rest are
/// handed to the one-row decode with their caches intact ([`Clip::resume`]), which is what
/// keeps an unbalanced batch from costing a piece more than reading it alone.
pub(crate) struct Lanes {
    graph: Compiled,
    cfg: Config,
    capacity: usize,
    hkv: usize,
    vocab: usize,
    /// One slot per lane; `None` is a slot no piece is running in.
    live: Vec<Option<Lane>>,
    /// `[lanes, capacity + 1]` key padding: lane `j`'s row is 1 over its written prefix and 1
    /// at the spare row its step is appended to. A finished lane's spare row is 0, so the feed
    /// that keeps parking its row there stays out of its answer.
    mask: Vec<f32>,
    /// Rows written into each lane's cache — that lane's own next position.
    written: Vec<usize>,
    /// What the graph cost to build, owed to the first piece that reads on it.
    build_ms: f64,
}

impl Lanes {
    /// The pair's lane graph at `capacity`: built by the first row whose price pays for it and
    /// held until [`crate::release_process_memory`] gives it back, as [`lane_slot`] describes.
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
        })
    }

    /// Decode `pieces` in lanes, answering one reading per piece in the order given.
    ///
    /// A failed batch is thrown away whole: none of its readings reaches the transcript, so the
    /// graph's compile is not owed to a later call and the clip's build charge goes back, which
    /// leaves the one-row read that replaces it reporting the rung's own construction.
    pub(crate) fn run(&mut self, clip: &mut Clip<'_>, pieces: Vec<Piece>) -> Result<Vec<Walk>> {
        // A batch's prefills take the clip's build charge (`seed` takes `owed_ms`), so a batch
        // that fails hands back what they took.
        let owed = clip.owed_ms;
        match self.batch(clip, pieces) {
            Ok(walks) => {
                crate::lanes::note_batch();
                Ok(walks)
            }
            Err(error) => {
                self.build_ms = 0.0;
                clip.owed_ms += owed;
                Err(error)
            }
        }
    }

    /// [`Self::run`]'s body. Every piece's slot, cursor and padding row are reset first: the
    /// graph is the pair's, so a batch that failed part-way must not leave its lanes behind for
    /// the next call to step.
    fn batch(&mut self, clip: &mut Clip<'_>, pieces: Vec<Piece>) -> Result<Vec<Walk>> {
        self.live.iter_mut().for_each(|lane| *lane = None);
        self.written.fill(0);
        self.mask.fill(0.0);
        let mut done: Vec<Option<Walk>> = (0..pieces.len()).map(|_| None).collect();
        let mut queue = pieces.into_iter().enumerate();
        for slot in 0..lanes::LANES {
            match queue.next() {
                Some((at, piece)) => self.admit(clip, slot, at, piece)?,
                None => break,
            }
        }
        loop {
            // Retire and refill first, so a lane that ended — including one whose prefill's own
            // greedy choice was the end of text, which has nothing to step — hands its reading
            // back before the batch is measured or stepped again. A refill that ends at once
            // retires in the same pass.
            while let Some(slot) =
                (0..lanes::LANES).find(|slot| self.live[*slot].as_ref().is_some_and(Lane::finished))
            {
                let lane = self.live[slot].take().expect("checked above");
                let at = lane.at;
                done[at] = Some(self.reading(clip.decoder, clip.frames, lane));
                // The slot's spare row stops being a visible key: the feed parks a finished
                // lane's row there every step, and it must stay out of the answer.
                self.mask[slot * (self.capacity + 1) + self.capacity] = 0.0;
                if let Some((at, piece)) = queue.next() {
                    self.admit(clip, slot, at, piece)?;
                }
            }
            // A pass costs `PASS_RATIO` one-row passes whatever it is handed, so it is only
            // cheaper than reading the live lanes one at a time from `MIN_LANES` up — which is
            // also the point at which the lanes that are left are handed over.
            let live = self.live.iter().filter(|lane| lane.is_some()).count();
            if live < lanes::MIN_LANES || self.full() {
                break;
            }
            self.step(clip, live)?;
        }
        // What the batch could not finish: a live lane is handed over with its own rows, and a
        // piece never admitted is read the sequential way. Both are the one-row decode, so a
        // batch never costs a piece more than reading it alone.
        for slot in 0..lanes::LANES {
            if let Some(lane) = self.live[slot].take() {
                let at = lane.at;
                done[at] = Some(self.hand_off(clip, slot, lane)?);
            }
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

    /// Start `piece` in `slot`: its prefill, its cache's seed and its own padding row.
    fn admit(&mut self, clip: &mut Clip<'_>, slot: usize, at: usize, piece: Piece) -> Result<()> {
        let prefill = clip.seed(piece.projected)?;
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

    /// One lane pass: every live lane's next token in one whole-body step, each over its own
    /// cache and at its own position, then each lane's new row folded into its own plane. `live`
    /// is the lanes reading, which the caller counted to admit the pass.
    fn step(&mut self, clip: &mut Clip<'_>, live: usize) -> Result<()> {
        let (lanes, d, hd) = (lanes::LANES, self.cfg.d, self.cfg.head_dim);
        // The clock covers the embeddings and the step, as `Clip::decode`'s does: the two arms
        // are compared on the same base.
        let t = report::Stopwatch::start();
        // Each lane's next token's embedding and its own rotary position: the lanes are at
        // different places in their own readings, so the tables are per lane. A slot with no
        // piece feeds a token nothing reads.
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
            let (c, s) = host::rope_tables_at(self.written[slot], 1, hd, self.cfg.rope_base as f64);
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
        let share = ms / live as f64;
        let vocab = self.vocab;
        for slot in 0..lanes {
            let Some(lane) = self.live[slot].as_mut() else {
                continue;
            };
            let next = argmax(&o[0][slot * vocab..(slot + 1) * vocab]) as usize;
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

    /// Whether a live lane's cache has reached the compiled capacity, so a step's row would
    /// have nowhere to go: the batch stops and hands its lanes over.
    ///
    /// A backstop, not a route: at the shipped cut a rung's prompt is at most 95 rows and a
    /// piece's budget at most 61 tokens, so with the three ids a declared language adds a lane
    /// stops at 159 of 160 whatever it reads.
    fn full(&self) -> bool {
        self.live
            .iter()
            .enumerate()
            .any(|(slot, lane)| lane.is_some() && self.written[slot] >= self.capacity)
    }

    /// One finished piece's reading: its ids, its transcript, and the digest the answer is
    /// taken over — the same figures the one-row path would have produced.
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

    /// Hand a live lane to the one-row decode: its written rows move out of its plane into a
    /// one-row cache and its reading continues where it stopped.
    fn hand_off(&mut self, clip: &mut Clip<'_>, slot: usize, lane: Lane) -> Result<Walk> {
        let written = self.written[slot];
        let mut start = lane.start;
        // The resumed cache holds every row the lane wrote, not only its prefill's.
        start.rows = written;
        start.build_ms += std::mem::take(&mut self.build_ms);
        clip.resume(start, lane.budget, lane.front_ms, |layers| {
            self.graph
                .runner
                .read_lane_rows(layers, slot, self.capacity, written, self.hkv)
        })
    }
}

/// The one **lane graph** of a pair, built by the first row whose price pays for it
/// ([`crate::lanes`]), or the refusal that stands in its place.
///
/// A lane batch is a property of the pair's body rather than of one call, so the graph and its
/// key/value planes outlive the call that built them — that is the resting memory the price is
/// paid on, `lanes::planes_mib` plus the graph's own arena — and are given back by
/// [`crate::release_process_memory`]. A row that forms no batch never builds one, so a short
/// call on a fresh process carries nothing. Held **weakly**, as the pair's decode graph is, so
/// a graph never keeps a model file mapped after its last user.
fn lane_slot() -> &'static Mutex<Option<(Weak<Pair>, LaneSlot)>> {
    static SLOT: OnceLock<Mutex<Option<(Weak<Pair>, LaneSlot)>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

/// What [`lane_slot`] holds for one pair.
enum LaneSlot {
    /// The graph the first paying row built.
    Built(Arc<SharedLanes>),
    /// A build that failed while the machine had memory to spare, and why. Remembered for that
    /// pair so a later row reads the one-row way instead of paying the compile again; a failure
    /// under the guard's memory floor is not stored, since the next call may find the room.
    /// [`crate::release_process_memory`] drops it with the graph, so the call that follows tries
    /// the route again — the recompile that function documents as its cost.
    Refused(String),
}

/// [`lane_slot`]'s graph at `capacity`, built by the first row whose price pays for it. A build
/// that refused is answered from the refusal rather than retried — an adapter that cannot build
/// the graph fails the same way — and the caller that follows it reads the pieces the one-row
/// way. A refusal that was the machine's memory at the time is not remembered ([`had_room`]).
pub(crate) fn shared_lanes(pair: &Arc<Pair>, capacity: usize) -> Result<Arc<SharedLanes>> {
    let mut guard = lane_slot().lock().unwrap_or_else(|e| e.into_inner());
    if let Some((held, slot)) = guard.as_ref() {
        // Pointer identity, not the file path, and only while the pair is alive: a second `Pair`
        // over the same files is a second set of weights, and a dead one's address may be a live
        // pair's.
        if held.upgrade().is_some_and(|held| Arc::ptr_eq(&held, pair)) {
            match slot {
                LaneSlot::Built(lanes) if lanes.capacity() == capacity => {
                    return Ok(Arc::clone(lanes));
                }
                LaneSlot::Refused(why) => bail!("the lane graph could not be built: {why}"),
                _ => {}
            }
        }
    }
    let lanes = match Lanes::new(pair, capacity) {
        Ok(lanes) => Arc::new(SharedLanes {
            lanes: Mutex::new(lanes),
        }),
        Err(error) => {
            // An adapter that cannot build the graph fails the same way every time, so the
            // refusal is remembered; one that failed with the machine short of memory is the
            // moment's, and the next call may succeed.
            if had_room() {
                let refusal = LaneSlot::Refused(format!("{error:#}"));
                *guard = Some((Arc::downgrade(pair), refusal));
            }
            return Err(error);
        }
    };
    *guard = Some((Arc::downgrade(pair), LaneSlot::Built(Arc::clone(&lanes))));
    Ok(lanes)
}

/// Whether the machine had room when the build that just failed did — a proxy, read after the
/// fact: the machine's free memory against the guard's own floor, which is the tree's line for
/// "short of memory" (a run below it is stopped). It cannot see what the failure was, and it is
/// read after the failed build's allocations are gone, so a build that fails with room to spare
/// is treated as the adapter's.
fn had_room() -> bool {
    crate::guard::free_percent().is_none_or(|percent| percent >= crate::guard::MIN_FREE_PERCENT)
}

/// The lane graph and the lock a batch holds while it is inside it: one call at a time, as a
/// rung's decode graph is.
pub(crate) struct SharedLanes {
    lanes: Mutex<Lanes>,
}

impl SharedLanes {
    /// The capacity the lane graph was compiled at.
    pub(crate) fn capacity(&self) -> usize {
        self.lanes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .capacity
    }

    /// Run one rung's pieces through the lanes, answering one reading per piece.
    pub(crate) fn run(&self, clip: &mut Clip<'_>, pieces: Vec<Piece>) -> Result<Vec<Walk>> {
        let mut lanes = self.lanes.lock().unwrap_or_else(|e| e.into_inner());
        lanes.run(clip, pieces)
    }
}

/// The one-shot path: any length of 16 kHz mono audio in, its reading out. The input is
/// conditioned to the product's one level and cut and read piece by piece on the transcription
/// path's own plan (`crate::transcribe::read_whole`) — one pass over twenty-six seconds is a loop
/// of invented words, not a reading — and an input that fits one piece is read by the single
/// pass. The audio is taken as a `Cow`, so a caller holding a whole number of mel hops lends it
/// and pays only the conditioning's copy; a `Vec` is read in place and pays none.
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

    /// A reading of several pieces is the pieces' own: a piece the guards refused keeps its
    /// cost and contributes no words, and the fields are joined in piece order.
    #[test]
    fn a_multi_piece_reading_is_its_pieces_in_order() {
        let piece = |prompt_rows: usize, capacity: usize, next: usize, truncated: bool| Walk {
            frames: 96,
            prompt_rows,
            capacity,
            generated: vec![next],
            next,
            truncated,
            text: String::new(),
            language: Some(Verdict {
                name: "English".to_string(),
                ids: vec![11528, 6364],
            }),
            values: vec![next as f32],
            build_ms: 10.0,
            front_ms: 2.0,
            prefill_ms: 3.0,
            decode_times: vec![1.0],
        };
        let (read, answers) = Walk::pieces(
            192,
            vec![
                (piece(95, 16, 7, false), Some("first".to_string())),
                // Ran out of its own budget: what it said is not a reading of the piece.
                (piece(90, 32, 9, true), None),
                (piece(95, 8, 11, false), Some("third".to_string())),
            ],
        );
        assert_eq!(
            answers,
            [Some("first".to_string()), None, Some("third".to_string())],
            "the answers come back in piece order"
        );
        assert_eq!(read.frames, 192);
        assert_eq!(read.prompt_rows, 280);
        assert_eq!(read.build_ms, 30.0);
        assert_eq!(read.front_ms, 6.0, "the pieces' front ends, summed");
        assert_eq!(read.prefill_ms, 9.0, "the pieces' prefills, summed");
        assert_eq!(read.capacity, 32, "the widest piece's decode");
        assert_eq!(read.next, 11, "the last piece's");
        assert!(read.truncated, "one piece ran out");
        assert_eq!(read.text, "first third", "the refused piece says nothing");
        assert_eq!(
            read.language, None,
            "a verdict is a piece's, not a reading's"
        );
        assert_eq!(read.generated, [7, 9, 11]);
        assert_eq!(read.values.len(), 3);
        assert_eq!(read.decode_times.len(), 3);
    }

    /// A verdict is read off the tag the model writes and nothing else: the name after
    /// `language`, never the marker, never `None` (the model saying it heard no language),
    /// and never a piece of text that is not the tag.
    #[test]
    fn a_verdict_is_the_name_the_tag_names() {
        assert_eq!(name_of("language English"), Some("English"));
        assert_eq!(name_of(" language Russian "), Some("Russian"));
        assert_eq!(name_of("language  Russian"), Some("Russian"));
        assert_eq!(
            name_of("language None"),
            None,
            "no language is not a language"
        );
        assert_eq!(
            name_of("language none"),
            None,
            "in whatever case it is written"
        );
        assert_eq!(name_of("language"), None, "the tag with no name");
        assert_eq!(name_of("language "), None);
        assert_eq!(name_of("English"), None, "the name alone is not the tag");
        assert_eq!(
            name_of("languages: English"),
            None,
            "nor a word that starts alike"
        );
        assert_eq!(name_of(""), None);
        assert_eq!(
            Verdict {
                name: "Russian".to_string(),
                ids: vec![11528, 8522],
            }
            .declaration(),
            [11528, 8522, ASR_TEXT],
            "a declaration is the model's own tag, closed by the marker"
        );
    }

    /// A grouped pass must compute what the single-window pass computes: the
    /// bench's decisions are identical only if a window's embedding does not
    /// depend on which slot of the group it took.
    ///
    /// The tree carries no models, so no gate can run this: it is opt-in on both
    /// the models being installed and `MAHBOT_GROUP_PARITY=1`, and the second
    /// exists so a plain `cargo test` in a shell that has the models does not
    /// compile the encoder's graphs by accident. Run it
    /// deliberately with `MAHBOT_GROUP_PARITY=1 cargo test -p mahbot-inference --lib
    /// a_grouped_pass`.
    #[test]
    fn a_grouped_pass_matches_the_single_window_pass() {
        let Ok(models) = crate::loader::models_dir() else {
            eprintln!(
                "skipped: the model directory is not installed, so the grouped-pass equivalence \
                 was not checked"
            );
            return;
        };
        if std::env::var_os("MAHBOT_GROUP_PARITY").is_none() {
            eprintln!(
                "skipped: set MAHBOT_GROUP_PARITY=1 to compile the graphs and check the \
                 grouped-pass equivalence"
            );
            return;
        }
        use crate::loader::Role;
        let Some((body, sound)) = crate::loader::pair_files(Role::Recognition) else {
            eprintln!("skipped: the loader names no ASR pair");
            return;
        };
        let (body, sound) = (models.join(body), models.join(sound));
        if !body.exists() || !sound.exists() {
            eprintln!(
                "skipped: the ASR pair is not under {} — the grouped-pass equivalence was not \
                 checked",
                models.display()
            );
            return;
        }
        let pair = std::sync::Arc::new(Pair::open(body, sound).expect("open the ASR pair"));

        // Five distinguishable windows, each shorter than the wake window so the
        // trailing pad is exercised too.
        let windows: Vec<Vec<f32>> = (0..5)
            .map(|i| {
                let len = 4_000 + i * 1_500;
                (0..len)
                    .map(|n| {
                        let t = n as f32 / 16_000.0;
                        (2.0 * std::f32::consts::PI * (220.0 + 55.0 * i as f32) * t).sin() * 0.4
                    })
                    .collect()
            })
            .collect();

        let tokens = graphs::asr_tokens(MEL_FRAMES);
        let dim = pair.sound.clip().projection_dim;
        let embedding =
            |projected: &[f32]| embed_rows(projected, tokens, dim).expect("a window's rows");
        let single = Front::build(&pair, MEL_FRAMES, 1).expect("the single-window front");
        let paired = Front::build(&pair, MEL_FRAMES, PAIR).expect("the pair front");
        let padded: Vec<Vec<f32>> = windows.iter().map(|w| trailing_window(w)).collect();
        // Every grouped path, each against the single-window pass: a rung that divides into
        // its group size, a rung whose last group is one window (five chunks at a cap of four
        // compile tails at four and one), and a size the front was not built for, which is
        // padded up to the size it has (the sweep's flush).
        for (sizes, groups) in [
            (&[windows.len()][..], &[0..windows.len()][..]),
            (&[1, 4][..], &[0..4, 4..5][..]),
            (&[GROUP][..], &[0..windows.len()][..]),
        ] {
            let mut grouped = GroupFront::build(&pair, MEL_FRAMES, sizes).expect("a group front");
            for range in groups {
                let refs: Vec<&[f32]> = padded[range.clone()].iter().map(Vec::as_slice).collect();
                let batched = grouped.forward_group(&refs).expect("the grouped pass");
                assert_eq!(batched.len(), range.len());
                for (window, out) in padded[range.clone()].iter().zip(batched) {
                    let one = single.run(window.clone()).expect("the single-window pass");
                    let a = embedding(&one);
                    let b = embedding(&out);
                    let cosine: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
                    assert!(
                        cosine > 0.999_9,
                        "a grouped window's embedding matches the single-window pass at \
                         {sizes:?}: cosine {cosine}"
                    );
                }
            }
        }

        // The pair pass, under the same rule: two windows in one batched pass, each
        // slot's embedding what the single-window pass gives that window.
        let batched = paired
            .forward(&[&padded[0], &padded[1]])
            .expect("the pair pass");
        assert_eq!(batched.len(), 2);
        for slot in 0..PAIR {
            let single = single.run(padded[slot].clone()).expect("the single pass");
            let a = embedding(&single);
            let b = embedding(&batched[slot]);
            let cosine: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            assert!(
                cosine > 0.999_9,
                "the pair pass's slot {slot} matches the single-window pass: cosine {cosine}"
            );
        }
    }

    /// A batched mel clamps each window on its own. The log-mel clamp is `max − 8`
    /// over one utterance's every frame and bin, so a pass that reduced over the whole
    /// batch would move every window's mel; two windows at very different levels make
    /// that failure loud. No model is needed — the mel front end carries no weights —
    /// so this runs wherever a wgpu adapter does.
    #[test]
    fn a_batched_mel_clamps_each_window_on_its_own() {
        if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available()) {
            return;
        }
        crate::device::pin_gpu();
        // 128 bins — the recognition front's own — at the wake window's frame count.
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
        // 26 dB apart: a clamp shared by the pair would hold one window's log-mel
        // against the other's maximum.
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

    /// The group a rung's chunks go through the encoder tail in: as many windows as the cap
    /// allows and the rung has, never below [`MIN_TAIL_GROUP`] — a rung too small to pay for
    /// itself keeps the fused graph — and one for the per-chunk arm.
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

    /// The capacity is the longest piece's need, not a second hand-derived figure: the
    /// rung the longest piece is compiled at, its prompt rows, that piece's token budget
    /// and the three ids a declared one-token language adds, rounded up to eight. Retuning
    /// the aim, the window or the budget without the capacity fails here.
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

    /// `MAHBOT_TAIL_GROUP`'s parse and its ceiling: the arm a take measured is named, not
    /// silently replaced by the default — and the same resolution says whether a take is
    /// screened.
    #[test]
    fn the_tail_group_knob_is_named_or_refused() {
        assert_eq!(
            tail_group_of(None).unwrap(),
            (TAIL_GROUP, false),
            "unset is the shipped arm, and a take under it is the record's"
        );
        for (value, cap) in [("1", 1), ("2", 2), ("8", 8)] {
            assert_eq!(
                tail_group_of(Some(value.into())).unwrap(),
                (cap, true),
                "`{value}` is a cap of {cap}, named"
            );
        }
        for (value, names) in [
            ("abc", "is not a whole number"),
            ("0", "at least 1"),
            ("9", "above the 8-chunk ceiling"),
        ] {
            let error = tail_group_of(Some(value.into())).unwrap_err();
            assert!(
                format!("{error:#}").contains(names),
                "`{value}` is refused with `{names}`: {error:#}"
            );
        }
    }
}
