// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The stand: how the models do now.
//!
//! One table, seven rows, each measured in a process of its own:
//!
//! * **recognition** at a short, a typical and a long voice message — audio in, the
//!   regions the product's transcription call returns out;
//! * **synthesis** at a short and a typical text — text in, a 24 kHz waveform out;
//! * **wake word** — one second of streamed audio through the product's own listening
//!   loop, once with no speech in it (the background load) and once with speech that
//!   does not fire (the active load).
//!
//! Every row carries the same figures. Cold time is the short-lived command-line path: a
//! page cache that does not hold the models, so the call loads them — including the
//! listening rows' bring-up, which maps the pair and compiles the wake graphs. Warm time
//! is the same call with the models resident and the engine already loaded: a request on an
//! engine that is up, which is what every request after a daemon's first one costs. The two
//! listening rows are the table's cheapest, so their warm figure is the median of five such
//! requests — each a fresh stream over the same warm listener, the five printed and the
//! middle recorded — while their cold figure stays a single sample: a second cold sample in
//! one process would not be cold.
//! Neither state is inherited from an earlier row or an earlier run — the cold one is made
//! before its arm and the warm one is checked around it (`cold`) — so a row measures what
//! it says it measures. The memory columns are the footprint readings — the system's share,
//! and on the graphics device the GPU's beside it — taken after the cold call and before the
//! warm one. Spread is not recorded; diagnostics go to the console and never enter the file.
//!
//! The cold column's method is this platform's, so a run elsewhere is refused before its
//! first row rather than given a column that means nothing.
//!
//! `mahbot-inference` with no arguments is the complete run: it takes the heavy
//! run's lock, spawns one child per row and writes the record of the device the rows ran
//! on — `STAND.md` on the graphics device, `STAND-CPU.md` on the processor, where every
//! pinned witness is a graphics number and the row is printed rather than compared.
//! `mahbot-inference N…` measures the named rows only and prints them; it writes no record
//! unless it measured the whole table, and neither does a run under a bound larger than the
//! default (a screened run). A row whose input is missing fails the run and names it.
//! A row stopped by a guard makes the run exit [`crate::guard::EXIT_STOPPED`].
//!
//! Inputs: the five model files and the pinned real-audio corpus, at one fixed
//! location per operating system ([`crate::paths`]). The three recognition rows and
//! the active listening row are cut from one pinned recording of that corpus. Nothing
//! is configured and nothing is created; a row whose input is missing fails and
//! names the path.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context as _, Result, bail};
use serde_json::json;

use crate::bench::DetectionStream;
use crate::cold;
use crate::corpus;
use crate::enrolment;
use crate::guard::{Bounds, Deadline};
use crate::listen::{self, Listener};
use crate::loader::{self, Pair, Role};
use crate::measurements;
use crate::reference;
use crate::report::{self, Stopwatch};
use crate::run::{self, Reading};
use crate::synth::Synthesis;
use crate::transcribe::{self, Transcriber};
use crate::wake;

/// Marks a child of the complete run: it measures the one row its argument names.
const ROW_CHILD: &str = "MAHBOT_STAND_ROW";

/// The pinned recording the three recognition messages are cut from, the active
/// listening row's speech, and the first of the two long recordings the product checks
/// read whole: a five-minute speech file of the corpus listing. Named rather than picked
/// out of the listing by position, so a reordering of the bench's table cannot
/// re-point these rows at other material; `corpus::pinned` holds it to its own pin.
pub const RECOGNITION_RECORDING: &str = "speech/librivox/speech-librivox-0027.wav";
/// The short and typical voice messages, in samples at 16 kHz. Named here because the
/// stand's rows are cut to them; a harness that measures a row on its own reads the same
/// prefix, so the lengths are public rather than copied.
pub const SHORT_SAMPLES: usize = 10 * 16_000;
pub const TYPICAL_SAMPLES: usize = 30 * 16_000;

/// The two synthesis requests: a greeting and a sentence about a sentence. The
/// greeting is the short request a read-back harness reads too, so it is named once;
/// the sentence is the long row's request, which the same harness renders and reads
/// back to give that row a word gate of its own.
pub const SHORT_TEXT: &str = "Hello, how are you today?";
pub const TYPICAL_TEXT: &str = "The weather this morning is quiet and cool, so I will walk down to \
     the harbour and watch the boats come in before the shops open.";
/// The draw seed both requests are synthesised from; the read-back harness reads the
/// short request with it, so it is named here too.
pub const SYNTH_SEED: u64 = 1;

/// The speech window in the corpus recording the active listening row streams: the
/// file's speech starts within the first second, so the ear starts where there is speech.
pub const WAKE_OFFSET: usize = 16_000;

/// One second of streamed audio, the length both listening rows hold: their warm figures
/// are the cost of one second at the product's cadence — at most 6.25 windows and 3.125
/// paired encoder passes.
const STREAM_SECONDS: usize = 1;
const STREAM_SAMPLES: usize = STREAM_SECONDS * listen::SAMPLE_RATE as usize;

/// The warm column's samples for the two listening rows, whose warm cell is the middle of five:
/// the cheapest rows in the table, where a stall in the one sample could be several times the
/// measurement. Their cold column stays a single sample.
const WARM_SAMPLES: usize = 5;

/// The background row's microphone floor, as a share of full scale and as a seed: far
/// below speech, so the voice-activity detector decides on every hop and finds none. The
/// row asserts that it found none, because the row is only the background one while it
/// is true.
const IDLE_LEVEL: f32 = 1.0e-3;
const IDLE_SEED: u64 = 7;

/// What one row measures, and the witness its output is printed against.
#[derive(Clone, Copy)]
enum Surface {
    /// A prefix of the pinned recording in samples at 16 kHz (`None` is the
    /// whole recording) and the SHA-256 of the answer the row was recorded with.
    Recognition {
        samples: Option<usize>,
        witness: &'static str,
    },
    /// A text, the waveform digest and the sample count the row was recorded with.
    Synthesis {
        text: &'static str,
        digest: u64,
        samples: usize,
    },
    /// A listening session's audio, and the decisions it must reach.
    Listening {
        audio: Audio,
        witness: reference::WakeWitness,
    },
}

/// The audio a listening row streams at 16 kHz: read or generated before the arm is
/// timed, because audio arrives at a listening session rather than being its work.
#[derive(Clone, Copy)]
enum Audio {
    /// No speech: an idle microphone's floor.
    Idle,
    /// Speech that does not fire: the pinned recording from [`WAKE_OFFSET`].
    Speech,
}

impl Audio {
    fn samples(self) -> Result<Vec<f32>> {
        match self {
            Self::Idle => Ok(report::pseudo_rand(STREAM_SAMPLES, IDLE_SEED)
                .into_iter()
                .map(|sample| sample * IDLE_LEVEL)
                .collect()),
            Self::Speech => {
                let recording = corpus::pinned(RECOGNITION_RECORDING)?;
                let samples = read(&recording, WAKE_OFFSET, STREAM_SAMPLES)?;
                if samples.len() < STREAM_SAMPLES {
                    bail!(
                        "`{}` holds {} samples at {WAKE_OFFSET}, short of the {STREAM_SAMPLES} \
                         a listening session streams",
                        recording.display(),
                        samples.len()
                    );
                }
                Ok(samples)
            }
        }
    }
}

/// One row of the table: its machine name, its label, and the product shape it
/// measures.
struct Row {
    name: &'static str,
    label: &'static str,
    surface: Surface,
}

const ROWS: [Row; 7] = [
    Row {
        name: "recognition.short",
        label: "recognition 10s",
        surface: Surface::Recognition {
            samples: Some(SHORT_SAMPLES),
            witness: reference::STAND_RECOGNITION_SHORT_SHA256,
        },
    },
    Row {
        name: "recognition.typical",
        label: "recognition 30s",
        surface: Surface::Recognition {
            samples: Some(TYPICAL_SAMPLES),
            witness: reference::STAND_RECOGNITION_TYPICAL_SHA256,
        },
    },
    Row {
        name: "recognition.long",
        label: "recognition 318s",
        surface: Surface::Recognition {
            samples: None,
            witness: reference::STAND_RECOGNITION_LONG_SHA256,
        },
    },
    Row {
        name: "synthesis.short",
        label: "synthesis 25 chars",
        surface: Surface::Synthesis {
            text: SHORT_TEXT,
            digest: reference::STAND_SYNTH_SHORT_DIGEST,
            samples: reference::STAND_SYNTH_SHORT_SAMPLES,
        },
    },
    Row {
        name: "synthesis.typical",
        label: "synthesis 129 chars",
        surface: Surface::Synthesis {
            text: TYPICAL_TEXT,
            digest: reference::STAND_SYNTH_TYPICAL_DIGEST,
            samples: reference::STAND_SYNTH_TYPICAL_SAMPLES,
        },
    },
    Row {
        name: "wake.background",
        label: "wake background 1s",
        surface: Surface::Listening {
            audio: Audio::Idle,
            witness: reference::STAND_WAKE_BACKGROUND,
        },
    },
    Row {
        name: "wake.active",
        label: "wake active 1s",
        surface: Surface::Listening {
            audio: Audio::Speech,
            witness: reference::STAND_WAKE_ACTIVE,
        },
    },
];

/// The row a child named, or `None` when the name is not in the table.
fn row(name: &str) -> Option<&'static Row> {
    ROWS.iter().find(|row| row.name == name)
}

/// The stand's entry point: the parent walks the closed row list, a child
/// re-entered with one row index measures that row.
pub fn main_entry() {
    if let Err(error) = cold::supported() {
        eprintln!("stand: {error:#}");
        std::process::exit(1);
    }
    run::record_run(run::Mode {
        label: "stand",
        record: measurements::Record::Stand,
        processor_record: Some(measurements::Record::StandProcessor),
        marker: ROW_CHILD,
        total: ROWS.len(),
        name: |index| ROWS[index].name,
        measure: |index, bounds, deadline| measure(&ROWS[index], bounds, deadline),
        print: print_rows,
        compose: |readings| Ok((table(readings), inputs_note(readings))),
    });
}

/// Measure one row in this process, under the bounds this run resolved and beating the
/// run's stall clock at each of the row's work items.
fn measure(row: &Row, bounds: Bounds, deadline: &Deadline) -> Result<Reading> {
    match row.surface {
        Surface::Recognition { samples, witness } => {
            recognition(row, samples, witness, bounds, deadline)
        }
        Surface::Synthesis {
            text,
            digest,
            samples,
        } => synthesis(row, text, digest, samples, deadline),
        Surface::Listening { audio, witness } => listening(row, audio, witness, deadline),
    }
}

/// The warm column's two premises, checked: nothing the row needs may be first opened inside
/// the arm, and the arm may not have had to fetch most of the model back off the disk.
///
/// The first is a refusal on every device: a file first opened inside the arm would be read
/// cold with nothing watching it, so a model first opened there is an instrument failure
/// rather than a figure.
///
/// The second is measured and stated on the row, and refused only when it is more than half
/// the pages the cold arm read: a warm arm that re-reads most of the model is priced as a
/// cold one and would be recorded as a warm figure, so the take is refused and re-taken. The
/// line is at half rather than at zero because the product releases a call's graphs and the
/// warm arm rebuilds them, so some pages always come back; a row that re-reads most of the
/// file measured the disk, not the product.
///
/// The loader's record is per thread, which is the shape it needs for two concurrent builds —
/// but an open may run one side on a worker (`overlap::opens`: the tagger for a recognition
/// row, the vocabulary for a synthesis one), and whatever a worker read is folded into this
/// thread's record before the check. So the gate covers the files the row opened, not the
/// files this thread opened.
fn warm_checked(row: &Row, cache: &cold::Cache, held: &cold::Held) -> Result<usize> {
    match loader::take_opened().as_slice() {
        [] => {}
        [path, ..] => bail!(
            "`{}` was first opened during the warm arm, so it was not warm",
            path.display()
        ),
    }
    let grown = cache.grown_during_arm(held)?;
    let pages: usize = grown.iter().map(|(_, fresh, _)| fresh).sum();
    let all: usize = held.pages();
    if pages * 2 > all {
        bail!(
            "the warm arm re-read {pages} of the {all} page(s) of the model files — more than \
             half, so the column is a cold measurement wearing a warm label"
        );
    }
    for (path, fresh, total) in &grown {
        eprintln!(
            "stand: {}: the warm arm re-read {fresh} of {total} page(s) of {} ({pages} of {all} \
             across the row) — the row's warm arm includes that read",
            row.name,
            path.display()
        );
    }
    Ok(pages)
}

/// One voice message through the product's transcription call — the recording read
/// and resampled to 16 kHz, then guards, gain, tagger, voice-activity mask, span
/// merge, cut, ladder, text guards and retime — cold and then warm.
fn recognition(
    row: &Row,
    samples: Option<usize>,
    witness: &str,
    bounds: Bounds,
    deadline: &Deadline,
) -> Result<Reading> {
    let recording = corpus::pinned(RECOGNITION_RECORDING)?;
    let cache = cold::Cache::over_models_root()?;
    let limit = samples.unwrap_or(usize::MAX);

    cache.evict()?;
    let t = Stopwatch::start();
    let mut transcriber = Transcriber::open_product(bounds.max_rss_mib)?;
    deadline.beat();
    let cold = call(&mut transcriber, &recording, limit)?;
    let cold_ms = t.ms();
    deadline.beat();
    // The warm column's state, taken rather than assumed: the files the cold arm opened,
    // then the memory reading — so the reading's bitmaps are not in the footprint — then
    // what the cold arm left of them in the cache. The arm afterwards is measured against
    // it, and the pages it had to fetch are stated on the row.
    let opened = loader::take_opened();
    let memory = report::Memory::take();
    let held = cache.reading(opened)?;
    let t = Stopwatch::start();
    let warm = call(&mut transcriber, &recording, limit)?;
    let warm_ms = t.ms();
    deadline.beat();
    let re_read = warm_checked(row, &cache, &held)?;
    cold_warm(row, cold.regions == warm.regions, "regions");
    let digest = answer_digest(&warm);
    let equal = compared(row, digest == witness, || {
        format!("the answer moved from its witness ({digest} against {witness})")
    });
    let mut detail = run::detail([
        ("regions", json!(warm.regions.len())),
        ("samples", json!(warm.samples)),
        ("gain", json!(warm.gain)),
        ("digest", json!(digest)),
        ("warm_reread", json!(re_read)),
    ]);
    pin(&mut detail, witness, equal);
    Ok(Reading::new(
        row.name,
        cold_ms,
        warm_ms,
        memory.finish(),
        detail,
    ))
}

/// Whether this row's answer is compared with its pinned witness — `None` where it is not,
/// which is every processor row: the pins are graphics numbers, and the processor's arithmetic
/// is f32 where the graphics kernels take half paths, so agreement there would pin one
/// machine's rounding rather than the product. A processor row's correctness is the product's
/// own checks and the decisions it reaches, not a digest; its answer is still printed, so a
/// reader can hold it beside the graphics row's console line. A graphics row that moves is
/// reported here and never adjusted.
fn compared(row: &Row, equal: bool, moved: impl FnOnce() -> String) -> Option<bool> {
    if crate::device::of() == mahbot_rlx_runtime::Device::Cpu {
        return None;
    }
    if !equal {
        eprintln!("stand: {}: {}", row.name, moved());
    }
    Some(equal)
}

/// The row's pinned witness and whether the answer matched it, where the row has a comparison
/// at all ([`compared`]): the two fields a record states, written together so neither can
/// appear without the other.
fn pin(
    detail: &mut serde_json::Map<String, serde_json::Value>,
    witness: &str,
    equal: Option<bool>,
) {
    if let Some(equal) = equal {
        detail.insert("witness".to_string(), json!(witness));
        detail.insert("equal".to_string(), json!(equal));
    }
}

/// SHA-256 over the call's answer: each region's bounds, its read flag and its
/// transcript or label, so the witness moves only when the output does.
fn answer_digest(out: &transcribe::Transcription) -> String {
    use sha2::{Digest as _, Sha256};
    let mut hasher = Sha256::new();
    for region in &out.regions {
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
    measurements::hex(&hasher.finalize())
}

/// One text through the product's synthesis call, cold and then warm.
fn synthesis(
    row: &Row,
    text: &str,
    witness: u64,
    witness_samples: usize,
    deadline: &Deadline,
) -> Result<Reading> {
    let cache = cold::Cache::over_models_root()?;
    cache.evict()?;
    let t = Stopwatch::start();
    let pair = Arc::new(Pair::of_role(Role::Synthesis)?);
    let mut engine = Synthesis::new(pair)?;
    deadline.beat();
    let cold = engine.synthesize(text, SYNTH_SEED)?;
    let cold_ms = t.ms();
    deadline.beat();
    let opened = loader::take_opened();
    let memory = report::Memory::take();
    let held = cache.reading(opened)?;
    let t = Stopwatch::start();
    let warm = engine.synthesize(text, SYNTH_SEED)?;
    let warm_ms = t.ms();
    deadline.beat();
    let re_read = warm_checked(row, &cache, &held)?;
    cold_warm(
        row,
        cold.len() == warm.len() && report::digest(&cold) == report::digest(&warm),
        "waveform",
    );
    let peak_abs = report::max_abs(&warm);
    if report::non_finite(&warm) != 0 || !peak_abs.is_finite() || peak_abs > 1.0 {
        bail!(
            "the waveform leaves the PCM range: max|y|={} nonfinite={}",
            report::sci(peak_abs),
            report::non_finite(&warm)
        );
    }
    let digest = report::digest(&warm);
    let equal = compared(
        row,
        digest == witness && warm.len() == witness_samples,
        || {
            format!(
                "the waveform moved from its witness ({digest:016x} · {} samples against \
             {witness:016x} · {witness_samples})",
                warm.len(),
            )
        },
    );
    let mut detail = run::detail([
        (
            "frames",
            json!(warm.len() / crate::graphs::samples_per_frame()),
        ),
        ("samples", json!(warm.len())),
        ("digest", json!(format!("{digest:016x}"))),
        ("warm_reread", json!(re_read)),
    ]);
    pin(&mut detail, &format!("{witness:016x}"), equal);
    Ok(Reading::new(
        row.name,
        cold_ms,
        warm_ms,
        memory.finish(),
        detail,
    ))
}

/// One listening session on the product's own loop (`bench::detect`) — the gate, the
/// spliced windows, the stride, the rolling decision and the flush — cold once and then warm
/// [`WARM_SAMPLES`] times through one listener, which is built once and held: a daemon's
/// form, and the one this row must not measure a rebuild of.
fn listening(
    row: &Row,
    audio: Audio,
    witness: reference::WakeWitness,
    deadline: &Deadline,
) -> Result<Reading> {
    let cache = cold::Cache::over_models_root()?;

    cache.evict()?;
    // Outside the timed arm: reading the recording is input preparation, not what the row
    // measures, so it is read here and nothing timed reads it again.
    let samples = audio.samples()?;
    let t = Stopwatch::start();
    // The daemon's start-up: the pair mapped, the stored enrolment loaded, and the front
    // end a session scores through compiled — so an idle session holds the graphs it is
    // not scoring.
    let pair = Arc::new(Pair::of_role(Role::Recognition)?);
    let enrollment = enrolment::stand(&pair)?;
    let mut listener = Listener::new(pair);
    listener.bring_up()?;
    deadline.beat();
    let cold = session(&mut listener, &enrollment, &samples, deadline)?;
    let cold_ms = t.ms();
    let opened = loader::take_opened();
    let memory = report::Memory::take();
    let held = cache.reading(opened)?;
    // The warm arm: the samples in sequence over the one warm listener, each a fresh
    // detection stream dropped before the next begins, each gated as the single sample was.
    let mut taken: Vec<(f64, reference::WakeWitness, Option<bool>)> =
        Vec::with_capacity(WARM_SAMPLES);
    for _ in 0..WARM_SAMPLES {
        let t = Stopwatch::start();
        let warm = session(&mut listener, &enrollment, &samples, deadline)?;
        let warm_ms = t.ms();
        listening_gates(row, audio, warm, witness)?;
        let equal = compared(row, warm == witness, || {
            format!("the session moved from its witness ({warm} against {witness})")
        });
        taken.push((warm_ms, warm, equal));
    }
    // The spread, printed as taken; the record carries the middle of the five.
    eprintln!(
        "stand: {}: warm samples {}",
        row.name,
        taken
            .iter()
            .map(|(ms, ..)| report::fmt_ms(*ms))
            .collect::<Vec<_>>()
            .join(" ")
    );
    taken.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let (warm_ms, warm, equal) = taken[WARM_SAMPLES / 2];
    let re_read = warm_checked(row, &cache, &held)?;

    if cold != warm {
        eprintln!(
            "stand: {}: the cold and warm sessions decided differently ({} against {})",
            row.name, cold, warm,
        );
    }
    let mut detail = run::detail([
        ("seconds", json!(STREAM_SECONDS)),
        ("session", json!(warm.to_string())),
        ("warm_reread", json!(re_read)),
    ]);
    pin(&mut detail, &witness.to_string(), equal);
    Ok(Reading::new(
        row.name,
        cold_ms,
        warm_ms,
        memory.finish(),
        detail,
    ))
}

/// What one warm sample must be for the row to be the row it says: a session with no speech
/// in it for the background row, one that scored and did not fire for the active row, and on
/// the processor the witness's decisions — no median outvotes a correctness failure.
fn listening_gates(
    row: &Row,
    audio: Audio,
    warm: reference::WakeWitness,
    witness: reference::WakeWitness,
) -> Result<()> {
    match audio {
        Audio::Idle => {
            if warm.vad != 0 {
                bail!(
                    "the idle session found speech on {} of its {} hops — the background row is \
                     a session with no speech in it",
                    warm.vad,
                    warm.hops
                );
            }
            if warm.windows != 0 {
                bail!(
                    "the idle session scored {} windows — nothing of the ear path has work \
                     without speech",
                    warm.windows
                );
            }
            if warm.hops == 0 {
                bail!("the idle session decided on no hop at all — no voice-activity reading");
            }
        }
        Audio::Speech => {
            if warm.fires != 0 {
                bail!(
                    "the active session accepted {} fires in {} s of audio — this row measures \
                     speech that does not fire",
                    warm.fires,
                    STREAM_SECONDS
                );
            }
            if warm.windows == 0 {
                bail!("the active session scored no window — nothing of the ear path ran");
            }
        }
    }
    // The pinned answer is a graphics number, and the scores move on the processor — the
    // *decisions* are what must hold, and they are what the wake path is: every hop, every
    // window, every pass, every fire. On the processor the decision fields are compared and
    // the scores digest is reported.
    let decided = warm.hops == witness.hops
        && warm.vad == witness.vad
        && warm.windows == witness.windows
        && warm.passes == witness.passes
        && warm.fires == witness.fires;
    if crate::device::of() == mahbot_rlx_runtime::Device::Cpu && !decided {
        bail!(
            "{}: the session's decisions moved from the witness ({warm} against {witness})",
            row.name
        );
    }
    Ok(())
}

/// One listening session: the product's detection stream over the row's audio, at the
/// product's two-window pass and flushed at the end of the audio, answering what it
/// decided. The enrolment is the pinned one — a stored prototype, so building it reads no
/// model and cannot warm the arm this row exists to time.
fn session(
    listener: &mut Listener,
    enrollment: &wake::Enrollment,
    samples: &[f32],
    deadline: &Deadline,
) -> Result<reference::WakeWitness> {
    let mut stream = DetectionStream::paired(enrollment.clone());
    stream.feed(samples, listener, deadline, "wake word")?;
    stream.flush(listener, deadline, "wake word")?;
    Ok(reference::WakeWitness {
        hops: stream.hops(),
        vad: stream.take_vad_hops(),
        windows: stream.windows(),
        passes: stream.passes(),
        fires: stream.take_fires(),
        scores: stream.scores(),
    })
}

/// Read one recording at 16 kHz mono, `offset` samples in and at most `limit`.
fn read(path: &Path, offset: usize, limit: usize) -> Result<Vec<f32>> {
    crate::host::wav_mono_16k(&path.display().to_string(), offset, limit)
        .with_context(|| format!("reading `{}`", path.display()))
}

/// One product call on a recording: read and resampled to 16 kHz, then
/// transcribed — the surface `transcribe_file` serves and the corpus run times,
/// with the message's own length in place of the file's.
fn call(
    transcriber: &mut Transcriber,
    path: &Path,
    limit: usize,
) -> Result<transcribe::Transcription> {
    let audio = read(path, 0, limit)?;
    transcriber
        .transcribe(&audio, transcribe::RATE)
        .with_context(|| format!("transcribing `{}`", path.display()))
}

/// Print a cold/warm difference as a witness: the two calls may take different
/// cached routes, and the row is still a reading of the product.
fn cold_warm(row: &Row, same: bool, what: &str) {
    if !same {
        eprintln!(
            "stand: {}: the cold and warm calls differ ({what})",
            row.name
        );
    }
}

/// Print each row's figures: the record's cells in the record's order, with the
/// graphics ones left out of a record that carries none, just as the table leaves
/// them out.
fn print_rows(readings: &[Reading]) {
    let width = readings
        .iter()
        .map(|reading| label(reading).len())
        .max()
        .unwrap_or(0);
    let graphics = carries_graphics(readings);
    for reading in readings {
        println!(
            "{:<width$} {} {}",
            label(reading),
            figures_line(reading, graphics),
            reading.diagnostics(),
        );
    }
}

/// The row's console figures: `key=value` per column, in [`COLUMNS`] order, keyed the
/// way the corpus report keys the same figures.
fn figures_line(reading: &Reading, graphics: bool) -> String {
    kept_cells(&figures(reading), graphics)
        .map(|(column, cell)| format!("{}={cell:>9}", column.key))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The row's figures in [`COLUMNS`] order.
///
/// The resting columns, and why an anonymous reading moves, are `STAND.md`'s. One
/// fact is this cell's own: a resting reading can settle at two levels for the same row
/// with its peak unmoved — a two-decimal boundary, or an allocator that gave a buffer back
/// on one run and not another — and neither is a footprint change. It is not a licence
/// either: this column is where a buffer outliving its call shows up, so a step on another
/// row is a footprint change until it is explained the same way.
///
/// The fixed size is what ties the two lists together: a column added without a cell, or a
/// cell without a column, fails to build rather than quietly losing a figure from the
/// record.
fn figures(reading: &Reading) -> [String; COLUMNS.len()] {
    [
        report::fmt_ms(reading.cold_ms),
        report::fmt_ms(reading.warm_ms),
        reading.memory.system_now_text(),
        reading.memory.gpu_now_text(),
        reading.memory.system_peak_text(),
        reading.memory.gpu_peak_text(),
    ]
}

/// The cells of one row that a record of this kind carries, each with its column, in
/// [`COLUMNS`] order — the one projection the table and the console line share.
fn kept_cells(
    cells: &[String; COLUMNS.len()],
    graphics: bool,
) -> impl Iterator<Item = (&'static Column, &str)> {
    cells
        .iter()
        .map(String::as_str)
        .zip(COLUMNS.iter())
        .filter(move |(_, column)| kept(column, graphics))
        .map(|(cell, column)| (column, cell))
}

/// Whether this record carries a graphics figure anywhere.
///
/// The rows are measured in processes of their own, so one may have a device's figure
/// while another does not: the column set comes from the data, because a token on the
/// first row would drop a cell another row really measured.
fn carries_graphics(readings: &[Reading]) -> bool {
    readings
        .iter()
        .any(|reading| reading.memory.gpu_now.is_some() || reading.memory.gpu_peak.is_some())
}

/// Whether a column's cell belongs in a record that carries `graphics` figures: a
/// graphics column in a record with none could only read "not measured".
fn kept(column: &Column, graphics: bool) -> bool {
    graphics || !column.graphics
}

/// The row's label in the table.
fn label(reading: &Reading) -> &str {
    row(&reading.row).map_or(reading.row.as_str(), |row| row.label)
}

/// One record column: the table's header, the console's key for the same figure, and
/// whether the cell is a graphics figure.
struct Column {
    header: &'static str,
    key: &'static str,
    graphics: bool,
}

/// The record's columns in order. The system columns are the footprint reading minus the
/// GPU half where the row has one; the processor record has none, so there they are the
/// whole.
const COLUMNS: [Column; 6] = [
    Column {
        header: "cold",
        key: "cold",
        graphics: false,
    },
    Column {
        header: "warm",
        key: "warm",
        graphics: false,
    },
    Column {
        header: "resting system",
        key: "resting_system",
        graphics: false,
    },
    Column {
        header: "resting GPU",
        key: "resting_gpu",
        graphics: true,
    },
    Column {
        header: "peak system",
        key: "peak_system",
        graphics: false,
    },
    Column {
        header: "peak GPU",
        key: "peak_gpu",
        graphics: true,
    },
];

/// The record's one table: a row per product shape and the figures it carries.
fn table(readings: &[Reading]) -> String {
    let graphics = carries_graphics(readings);
    let mut header = vec!["row"];
    header.extend(
        COLUMNS
            .iter()
            .filter(|column| kept(column, graphics))
            .map(|column| column.header),
    );
    let mut table = format!(
        "| {} |\n|{}|\n",
        header.join(" | "),
        vec!["---"; header.len()].join("|")
    );
    for reading in readings {
        let cells = figures(reading);
        let mut row = vec![label(reading)];
        row.extend(kept_cells(&cells, graphics).map(|(_, cell)| cell));
        table.push_str(&format!("| {} |\n", row.join(" | ")));
    }
    table
}

/// The run's inputs and its memory basis, as bullets a reader can reproduce the rows
/// from: the static paths themselves, never dropped — a record that omits the
/// material it exists to name would be worse than one that refuses to be written —
/// and the basis the memory columns were taken on.
fn inputs_note(readings: &[Reading]) -> String {
    let basis = report::Basis::of(readings.iter().map(|reading| reading.memory.footprint));
    // The processor record states the width its rows ran at — the one number that says why
    // the same rows are slower on a machine with fewer processors — from what each row's own
    // process reported, never from a width this process would have asked for. A take is the
    // processor's only when its rows ran there, and only then may a width be stated: a
    // graphics record states none even if a row were ever stamped with one.
    let processor = readings.iter().all(|reading| {
        crate::device::from_label(&reading.device) == Some(mahbot_rlx_runtime::Device::Cpu)
    });
    let widths: Vec<usize> = if processor {
        readings.iter().filter_map(|reading| reading.pool).collect()
    } else {
        Vec::new()
    };
    let pool = match (widths.iter().min(), widths.iter().max()) {
        (Some(&low), Some(&high)) if low == high => {
            format!("- pool: {low} worker{}\n", if low == 1 { "" } else { "s" })
        }
        (Some(low), Some(high)) => format!("- pool: {low}–{high} workers\n"),
        _ => String::new(),
    };
    format!(
        "{pool}- memory: {}\n- models: `{}`\n- corpus: `{}`\n",
        basis.field(),
        crate::paths::root().display(),
        crate::paths::corpus().display()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reading(row: &'static Row, memory: report::Memory) -> Reading {
        Reading::new(
            row.name,
            2_000.0,
            1_000.0,
            memory,
            run::detail([("regions", json!(3))]),
        )
    }

    /// The processor record states the pool width its rows ran at, from what each row's own
    /// process reported: one bullet, singular for one worker, both ends when the rows
    /// disagreed, and nothing when no row carried a width — nor on a graphics take, which
    /// states none whatever its rows carry.
    #[test]
    fn the_pool_bullet_states_the_widths_the_rows_reported() {
        let memory = report::Memory {
            now: Some(2 << 30),
            peak: Some(3 << 30),
            gpu_now: None,
            gpu_peak: None,
            footprint: true,
        };
        let mut rows = [reading(&ROWS[0], memory), reading(&ROWS[1], memory)];
        for row in &mut rows {
            row.device = "cpu".to_string();
            row.pool = Some(5);
        }
        assert!(inputs_note(&rows).contains("- pool: 5 workers\n"));
        rows[1].pool = Some(1);
        assert!(inputs_note(&rows).contains("- pool: 1–5 workers\n"));
        rows[0].pool = Some(1);
        assert!(inputs_note(&rows).contains("- pool: 1 worker\n"));
        for row in &mut rows {
            row.device = "gpu".to_string();
        }
        assert!(!inputs_note(&rows).contains("- pool:"));
        for row in &mut rows {
            row.device = "cpu".to_string();
            row.pool = None;
        }
        assert!(!inputs_note(&rows).contains("- pool:"));
    }

    /// A row's label states the magnitude its surface names — the cut in seconds, the
    /// text in characters, the stream in seconds — so a changed cut, text or stream
    /// cannot leave the record's label claiming another. The long row's magnitude is the
    /// pinned recording's own length, read from the corpus; a machine without it skips
    /// that one row rather than the check.
    #[test]
    fn a_label_states_its_own_magnitude() {
        for row in &ROWS {
            match row.surface {
                Surface::Recognition { samples: None, .. } => {
                    if corpus::dir().is_err() {
                        eprintln!("skipped: the pinned corpus is not installed");
                        continue;
                    }
                    let recording = corpus::pinned(RECOGNITION_RECORDING)
                        .expect("the pinned corpus recording is installed");
                    let whole = read(&recording, 0, usize::MAX).expect("the recording");
                    assert_eq!(
                        row.label,
                        format!("recognition {}s", whole.len() / transcribe::RATE as usize)
                    );
                }
                Surface::Recognition {
                    samples: Some(samples),
                    ..
                } => assert_eq!(
                    row.label,
                    format!("recognition {}s", samples / transcribe::RATE as usize)
                ),
                Surface::Synthesis { text, .. } => assert_eq!(
                    row.label,
                    format!("synthesis {} chars", text.chars().count())
                ),
                Surface::Listening { audio, .. } => {
                    let mode = match audio {
                        Audio::Idle => "background",
                        Audio::Speech => "active",
                    };
                    assert_eq!(row.label, format!("wake {mode} {STREAM_SECONDS}s"));
                }
            }
        }
    }

    /// The rows read a recording the corpus listing pins: a name that is not in the
    /// listing would be refused at run time, and one picked by position could move.
    #[test]
    fn the_recognition_rows_read_a_pinned_recording() {
        assert!(
            corpus::files()
                .iter()
                .any(|(path, ..)| *path == RECOGNITION_RECORDING),
            "{RECOGNITION_RECORDING} is not one of the pinned recordings"
        );
    }

    /// A name identifies one row: the table is looked up by it, so a duplicate
    /// would silently place a row's figures under another's label.
    #[test]
    fn a_name_identifies_one_row() {
        let mut names: Vec<&str> = ROWS.iter().map(|row| row.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), ROWS.len());
        let mut labels: Vec<&str> = ROWS.iter().map(|row| row.label).collect();
        labels.sort_unstable();
        labels.dedup();
        assert_eq!(labels.len(), ROWS.len());
    }

    #[test]
    fn a_reading_round_trips() {
        let mut printed = Reading::new(
            "synthesis.typical",
            12_345.6,
            6_789.0,
            report::Memory {
                now: Some(2 << 30),
                peak: Some(3 << 30),
                gpu_now: Some(1 << 30),
                gpu_peak: Some(1_536 << 20),
                footprint: true,
            },
            run::detail([("frames", json!(330)), ("digest", json!("deadbeef"))]),
        );
        // A processor row, so the width has something to carry: the lib-test process has
        // settled on no device, so `Reading::new` stamps a graphics one.
        printed.device = "cpu".to_string();
        printed.pool = Some(5);
        let parsed =
            Reading::parse(&format!("setup line\n{}\n", printed.line())).expect("a reading");
        assert_eq!(parsed.row, printed.row);
        assert_eq!(parsed.cold_ms, printed.cold_ms);
        assert_eq!(parsed.warm_ms, printed.warm_ms);
        assert_eq!(parsed.memory.now, printed.memory.now);
        assert_eq!(parsed.memory.peak, printed.memory.peak);
        assert_eq!(parsed.memory.gpu_now, printed.memory.gpu_now);
        assert_eq!(parsed.memory.gpu_peak, printed.memory.gpu_peak);
        assert!(parsed.memory.footprint);
        assert_eq!(parsed.device, printed.device);
        assert_eq!(parsed.pool, printed.pool);
        assert_eq!(parsed.detail, printed.detail);
    }

    #[test]
    fn a_reading_missing_a_figure_is_refused() {
        // No `cold_ms`.
        assert!(
            Reading::parse(
                r#"{"row":"wake","warm_ms":2,"resting_bytes":3,"peak_bytes":4,"resting_gpu_bytes":5,"peak_gpu_bytes":6,"memory":"footprint"}"#
            )
            .is_err()
        );
        // No GPU half: a graphics row that lost one side would read as a figure
        // nobody measured rather than as a record that lost a figure.
        assert!(
            Reading::parse(
                r#"{"row":"wake","cold_ms":1,"warm_ms":2,"resting_bytes":3,"peak_bytes":4,"memory":"footprint"}"#
            )
            .is_err()
        );
        // A memory basis this binary never prints.
        assert!(
            Reading::parse(
                r#"{"row":"wake","cold_ms":1,"warm_ms":2,"resting_bytes":3,"peak_bytes":4,"resting_gpu_bytes":5,"peak_gpu_bytes":6,"memory":"physical"}"#
            )
            .is_err()
        );
        assert!(Reading::parse("nothing here").is_err());
    }

    /// A figure no platform reading supplied is a dash, never a zero; a figure that
    /// was read is stated under its own heading, and a GPU figure nobody measured
    /// says so instead of reading as a zero.
    #[test]
    fn the_table_states_every_figure_and_a_missing_one_as_a_dash() {
        let readings = [
            reading(
                &ROWS[0],
                report::Memory {
                    now: Some(2 << 30),
                    peak: Some(3 << 30),
                    gpu_now: Some(512 << 20),
                    gpu_peak: Some(1 << 30),
                    footprint: true,
                },
            ),
            reading(
                &ROWS[1],
                report::Memory {
                    now: None,
                    peak: None,
                    gpu_now: None,
                    gpu_peak: None,
                    footprint: false,
                },
            ),
        ];
        let table = table(&readings);
        let mut lines = table.lines();
        assert_eq!(
            lines.next(),
            Some("| row | cold | warm | resting system | resting GPU | peak system | peak GPU |")
        );
        assert_eq!(lines.next(), Some("|---|---|---|---|---|---|---|"));
        let body: Vec<&str> = lines.collect();
        assert_eq!(
            body[0],
            "| recognition 10s | 2.00s | 1.00s | 1.50GiB | 512.0MiB | 2.00GiB | 1.00GiB |"
        );
        assert_eq!(
            body[1],
            "| recognition 30s | 2.00s | 1.00s | - | not measured | - | not measured |"
        );
    }

    /// The column set is the data's, not a token's: a record that measured no graphics
    /// figure carries the system columns alone — a GPU column could only read "not
    /// measured" — while one that measured any keeps the column for every row, and the
    /// row that has none says so. The system columns are the footprint reading, with no
    /// GPU half subtracted: an anonymous figure that can read a few hundred MiB while the
    /// row holds a gigabyte of file-backed model.
    #[test]
    fn the_graphics_columns_follow_the_data() {
        let memory = |gpu: bool| report::Memory {
            now: Some(2 << 30),
            peak: Some(3 << 30),
            gpu_now: gpu.then_some(512 << 20),
            gpu_peak: gpu.then_some(1 << 30),
            footprint: true,
        };
        let lines: Vec<String> = table(&[reading(&ROWS[0], memory(false))])
            .lines()
            .map(str::to_owned)
            .collect();
        assert_eq!(
            lines,
            [
                "| row | cold | warm | resting system | peak system |",
                "|---|---|---|---|---|",
                "| recognition 10s | 2.00s | 1.00s | 2.00GiB | 3.00GiB |",
            ]
        );

        // One row measured a device figure: the column stays, because dropping it would
        // drop a cell that was really measured.
        let lines: Vec<String> = table(&[
            reading(&ROWS[0], memory(true)),
            reading(&ROWS[1], memory(false)),
        ])
        .lines()
        .map(str::to_owned)
        .collect();
        assert_eq!(
            lines[0],
            "| row | cold | warm | resting system | resting GPU | peak system | peak GPU |"
        );
        assert_eq!(
            lines[3],
            "| recognition 30s | 2.00s | 1.00s | 2.00GiB | not measured | 3.00GiB | not measured |"
        );
    }

    /// The console line is the record's row with `name=` in front of each figure, keyed
    /// the way the corpus report keys the same figures, and projected the way the table
    /// projects it.
    #[test]
    fn the_console_line_states_the_records_cells() {
        let row = reading(
            &ROWS[0],
            report::Memory {
                now: Some(2 << 30),
                peak: Some(3 << 30),
                gpu_now: Some(512 << 20),
                gpu_peak: Some(1 << 30),
                footprint: true,
            },
        );
        assert_eq!(
            figures_line(&row, true),
            "cold=    2.00s warm=    1.00s resting_system=  1.50GiB resting_gpu= 512.0MiB \
             peak_system=  2.00GiB peak_gpu=  1.00GiB"
        );
        assert_eq!(
            figures_line(&row, false),
            "cold=    2.00s warm=    1.00s resting_system=  1.50GiB peak_system=  2.00GiB"
        );
    }
}
