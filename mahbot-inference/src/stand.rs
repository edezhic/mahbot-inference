// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The stand's entry point: resolve the bounds, take the run lock, and run each row in its own process.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context as _, Result, bail};
use serde_json::json;

use crate::bench::DetectionStream;
use crate::cold;
use crate::corpus;
use crate::enrolment;
use crate::generate::{Answer, Generator, Phases};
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

const ROW_CHILD: &str = "MAHBOT_STAND_ROW";

pub const RECOGNITION_RECORDING: &str = "speech/librivox/speech-librivox-0027.wav";
pub const SHORT_SAMPLES: usize = 10 * 16_000;
pub const TYPICAL_SAMPLES: usize = 30 * 16_000;

pub const SHORT_TEXT: &str = "Hello, how are you today?";
pub const TYPICAL_TEXT: &str = "The weather this morning is quiet and cool, so I will walk down to \
     the harbour and watch the boats come in before the shops open.";
pub const SYNTH_SEED: u64 = 1;

/// The generation row's fixed shape: one short prompt, greedy, and a fixed number of decode steps,
/// so its time is the time of a fixed amount of work rather than of where the answer happens to end.
pub const GENERATION_PROMPT: &str = "What is 2 + 2?";
pub const GENERATION_STEPS: usize = 128;

pub const WAKE_OFFSET: usize = 16_000;

const STREAM_SECONDS: usize = 1;
const STREAM_SAMPLES: usize = STREAM_SECONDS * listen::SAMPLE_RATE as usize;

const WARM_SAMPLES: usize = 5;

const IDLE_LEVEL: f32 = 1.0e-3;
const IDLE_SEED: u64 = 7;

#[derive(Clone, Copy)]
enum Surface {
    Recognition {
        samples: Option<usize>,
        witness: &'static str,
    },
    Synthesis {
        text: &'static str,
        digest: u64,
        samples: usize,
    },
    Listening {
        audio: Audio,
        witness: reference::WakeWitness,
    },
    Generation {
        text: &'static str,
        steps: usize,
    },
}

#[derive(Clone, Copy)]
enum Audio {
    Idle,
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

struct Row {
    name: &'static str,
    label: &'static str,
    surface: Surface,
}

const ROWS: [Row; 8] = [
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
    Row {
        name: "generation.greedy",
        label: "generation 128 tokens",
        surface: Surface::Generation {
            text: GENERATION_PROMPT,
            steps: GENERATION_STEPS,
        },
    },
];

fn row(name: &str) -> Option<&'static Row> {
    ROWS.iter().find(|row| row.name == name)
}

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
        Surface::Generation { text, steps } => generation(row, text, steps, deadline),
    }
}

fn generation(row: &Row, text: &str, steps: usize, deadline: &Deadline) -> Result<Reading> {
    let requested = crate::generate::prompt_tokens_resolved()?;
    let lever = requested.is_some();
    let cache = cold::Cache::over_models_root()?;
    cache.evict()?;
    let t = Stopwatch::start();
    let mut generator = Generator::open_single_call()?;
    deadline.beat();
    let text = match requested {
        Some(target) => match generator.text_for_prompt_rows(text, target) {
            Ok(text) => text,
            Err(error) => {
                return Ok(refused_generation(
                    row,
                    t.ms(),
                    format!("{error:#}"),
                    target,
                    steps,
                ));
            }
        },
        None => text.to_string(),
    };
    let rows = lever.then(|| generator.prompt_rows(&text));
    if let Some(rows) = rows
        && rows + steps > generator.context()
    {
        let context = generator.context();
        let reason = crate::generate::context_budget_text(rows, steps, context);
        let target = requested.expect("the prompt-length lever named a target");
        return Ok(refused_generation(row, t.ms(), reason, target, steps));
    }
    let cold = match generator.generate_steps(&text, steps) {
        Ok(answer) => answer,
        Err(error) if lever && crate::generate::length_refused(&error) => {
            let target = requested.expect("the prompt-length lever named a target");
            return Ok(refused_generation(
                row,
                t.ms(),
                format!("{error:#}"),
                target,
                steps,
            ));
        }
        Err(error) => return Err(error),
    };
    let cold_ms = t.ms();
    deadline.beat();
    // Both arms must answer the whole fixed step count: a short one measured less work than the
    // row states, so it is a failed row and not a timing.
    let answered = |arm: &str, answer: &Answer| -> Result<()> {
        if answer.tokens.len() != steps {
            bail!(
                "the row asked for {steps} decode steps and the {arm} pass answered {} tokens",
                answer.tokens.len()
            );
        }
        Ok(())
    };
    answered("cold", &cold)?;
    let opened = loader::take_opened();
    let memory = generation_memory();
    let held = cache.reading(opened)?;
    let t = Stopwatch::start();
    let warm = generator.generate_steps(&text, steps)?;
    let warm_ms = t.ms();
    deadline.beat();
    let re_read = warm_checked(row, &cache, &held)?;
    cold_warm(row, cold.tokens == warm.tokens, "tokens");
    answered("warm", &warm)?;
    // Token by token against the pinned answer, on both devices: a difference is reported with where
    // it is and what both tokens were, and is never a reason to fail the row.
    let witness = reference::STAND_GENERATION_TOKENS;
    let moved = reference::first_divergence(&warm.tokens, witness);
    let text = reference::sha256_hex(warm.text.as_bytes());
    let text_moved = text != reference::STAND_GENERATION_TEXT_SHA256;
    let same = moved.is_none() && !text_moved;
    let report = match moved {
        Some(at) => format!(
            "the answer moved at token {at}: {} against the pinned {} ({} tokens against {})",
            warm.tokens
                .get(at)
                .map_or("none".to_string(), |t| t.to_string()),
            witness
                .get(at)
                .map_or("none".to_string(), |t| t.to_string()),
            warm.tokens.len(),
            witness.len(),
        ),
        None if text_moved => format!(
            "the text moved from its witness (sha256 {text} against {})",
            reference::STAND_GENERATION_TEXT_SHA256
        ),
        None => String::new(),
    };
    let equal = compared(row, same, || report.clone());
    // `compared` reports the graphics answer; the processor's is reported here, where it differs.
    if equal.is_none() && !same {
        eprintln!("stand: {}: {report}", row.name);
    }
    let footprint = warm.footprint;
    let mut detail = run::detail([
        ("prompt_rows", json!(footprint.prompt_rows)),
        ("chunks", json!(footprint.chunks)),
        ("part_rows", json!(footprint.part_rows)),
        ("capacity", json!(footprint.capacity)),
        ("tokens", json!(warm.tokens.len())),
        ("reduced_to_fit", json!(warm.reduced_to_fit)),
        (
            "digest",
            json!(format!("{:016x}", reference::token_digest(&warm.tokens))),
        ),
        ("text", json!(text)),
        ("phases", json!(phases_line(&warm.phases))),
        ("warm_reread", json!(re_read)),
        (run::CACHE, json!(crate::device::cache()?.text())),
        ("engine_weights", json!(report::human(footprint.weights))),
        ("engine_state", json!(report::human(footprint.state))),
        (
            "engine_graph_prompt",
            json!(report::human(footprint.prompt_graph)),
        ),
        (
            "engine_graph_step",
            json!(report::human(footprint.step_graph)),
        ),
        (
            "engine_graph_head",
            json!(report::human(footprint.head_graph)),
        ),
        (
            "engine_graph_work",
            json!(report::human(footprint.graph_work)),
        ),
        (
            "engine_attention_scratch",
            json!(report::human(footprint.attention_scratch)),
        ),
        (
            "engine_prompt_host",
            json!(report::human(footprint.prompt_host)),
        ),
    ]);
    if warm.reused_prefix > 0 || warm.shared_prefix > warm.reused_prefix {
        if warm.reused_prefix > 0 {
            detail.insert("reused_prefix".to_string(), json!(warm.reused_prefix));
            detail.insert("divergence".to_string(), json!(warm.reused_prefix));
        }
        detail.insert(
            "prefix_cap".to_string(),
            json!(crate::generate::PREFIX_MAX_TOKENS),
        );
        if warm.shared_prefix > warm.reused_prefix {
            detail.insert("shared_prefix".to_string(), json!(warm.shared_prefix));
        }
    }
    if footprint.bounded() {
        detail.insert(
            "engine_cache_rule".to_string(),
            json!(footprint.rule().name()),
        );
        detail.insert(
            "engine_cache_bound_rows".to_string(),
            json!(footprint.bound_rows),
        );
        detail.insert(
            "engine_cache_kept_rows".to_string(),
            json!(footprint.kept_rows),
        );
        detail.insert(
            "engine_cache_dropped_rows".to_string(),
            json!(footprint.dropped_rows),
        );
    }
    if let Some(at) = moved {
        detail.insert("diverge".to_string(), json!(at));
    }
    pin(&mut detail, reference::STAND_GENERATION_TEXT_SHA256, equal);
    Ok(Reading::new(
        row.name,
        cold_ms,
        warm_ms,
        memory.finish(),
        detail,
    ))
}

/// The processor's two graphs hold one copy of the weights; `report::Memory::take_held` says why
/// the row counts what the process holds rather than its footprint. Graphics keeps the footprint.
/// A refusal can arrive before the first compile: without a graphics backend to settle on, the
/// reading names the processor and its held basis; otherwise no device is settled and the reading
/// says `undecided` with the process footprint.
fn generation_memory() -> report::Memory {
    match crate::device::reading_device() {
        Some(mahbot_rlx_runtime::Device::Cpu) => report::Memory::take_held(),
        _ => report::Memory::take(),
    }
}

/// A prompt length the engine refused is reported as the refusal it is, in the row's own detail,
/// rather than as a failed row: a take at another length measures where the bound lies. The detail
/// names the target that was asked for as `requested_rows`; `prompt_rows` stays the actual count a
/// successful take made.
fn refused_generation(
    row: &Row,
    cold_ms: f64,
    reason: String,
    requested_rows: usize,
    steps: usize,
) -> Reading {
    let memory = generation_memory();
    let detail = run::detail([
        ("refused", json!(reason)),
        ("steps", json!(steps)),
        ("requested_rows", json!(requested_rows)),
    ]);
    Reading::new(row.name, cold_ms, 0.0, memory.finish(), detail)
}

/// The warm call's split in the record's own time units: the pass over the prompt, the decoded
/// steps, and the per-token cost derived from them.
fn phases_line(phases: &Phases) -> String {
    format!(
        "prompt {} · decode {} over {} tokens · {}/token",
        report::fmt_ms(phases.prompt_ms),
        report::fmt_ms(phases.decode_ms),
        phases.steps,
        report::fmt_ms(phases.per_token_ms()),
    )
}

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
    let opened = loader::take_opened();
    let memory = report::Memory::take();
    let held = cache.reading(opened)?;
    let t = Stopwatch::start();
    let warm = call(&mut transcriber, &recording, limit)?;
    let warm_ms = t.ms();
    deadline.beat();
    let re_read = warm_checked(row, &cache, &held)?;
    cold_warm(row, cold.regions == warm.regions, "regions");
    let digest = warm.digest();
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

fn compared(row: &Row, equal: bool, moved: impl FnOnce() -> String) -> Option<bool> {
    if crate::device::of() == mahbot_rlx_runtime::Device::Cpu {
        return None;
    }
    if !equal {
        eprintln!("stand: {}: {}", row.name, moved());
    }
    Some(equal)
}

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

fn listening(
    row: &Row,
    audio: Audio,
    witness: reference::WakeWitness,
    deadline: &Deadline,
) -> Result<Reading> {
    let cache = cold::Cache::over_models_root()?;

    cache.evict()?;
    let samples = audio.samples()?;
    let t = Stopwatch::start();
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

fn read(path: &Path, offset: usize, limit: usize) -> Result<Vec<f32>> {
    crate::host::wav_mono_16k(&path.display().to_string(), offset, limit)
        .with_context(|| format!("reading `{}`", path.display()))
}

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

fn cold_warm(row: &Row, same: bool, what: &str) {
    if !same {
        eprintln!(
            "stand: {}: the cold and warm calls differ ({what})",
            row.name
        );
    }
}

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

fn figures_line(reading: &Reading, graphics: bool) -> String {
    kept_cells(&figures(reading), graphics)
        .map(|(column, cell)| format!("{}={cell:>9}", column.key))
        .collect::<Vec<_>>()
        .join(" ")
}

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

fn carries_graphics(readings: &[Reading]) -> bool {
    readings
        .iter()
        .any(|reading| reading.memory.gpu_now.is_some() || reading.memory.gpu_peak.is_some())
}

fn kept(column: &Column, graphics: bool) -> bool {
    graphics || !column.graphics
}

fn label(reading: &Reading) -> &str {
    row(&reading.row).map_or(reading.row.as_str(), |row| row.label)
}

struct Column {
    header: &'static str,
    key: &'static str,
    graphics: bool,
}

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

fn inputs_note(readings: &[Reading]) -> String {
    let basis = report::Basis::of(readings.iter().map(|reading| reading.memory.basis));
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
    // A row measured on a basis of its own says on the record's line what that basis means.
    let held = readings
        .iter()
        .any(|reading| reading.memory.basis == report::Basis::Held);
    let note = if held {
        " (the generation row counts what the process holds — the footprint plus the pool's one copy \
         of the weights, not the kernel's resident figure, which counts that copy once per mapping)"
    } else {
        ""
    };
    format!(
        "{pool}- memory: {}{note}\n- models: `{}`\n- corpus: `{}`\n",
        basis.field(),
        crate::paths::root().display(),
        crate::paths::corpus().display()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_recognition_rows_read_a_pinned_recording() {
        assert!(
            corpus::files()
                .iter()
                .any(|(path, ..)| *path == RECOGNITION_RECORDING),
            "{RECOGNITION_RECORDING} is not one of the pinned recordings"
        );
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
                basis: report::Basis::Footprint,
            },
            run::detail([("frames", json!(330)), ("digest", json!("deadbeef"))]),
        );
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
        assert_eq!(parsed.memory.basis, report::Basis::Footprint);
        assert_eq!(parsed.device, printed.device);
        assert_eq!(parsed.pool, printed.pool);
        assert_eq!(parsed.detail, printed.detail);
    }

    #[test]
    fn a_reading_missing_a_figure_is_refused() {
        assert!(
            Reading::parse(
                r#"{"row":"wake","warm_ms":2,"resting_bytes":3,"peak_bytes":4,"resting_gpu_bytes":5,"peak_gpu_bytes":6,"memory":"footprint"}"#
            )
            .is_err()
        );
        assert!(
            Reading::parse(
                r#"{"row":"wake","cold_ms":1,"warm_ms":2,"resting_bytes":3,"peak_bytes":4,"memory":"footprint"}"#
            )
            .is_err()
        );
        assert!(
            Reading::parse(
                r#"{"row":"wake","cold_ms":1,"warm_ms":2,"resting_bytes":3,"peak_bytes":4,"resting_gpu_bytes":5,"peak_gpu_bytes":6,"memory":"physical"}"#
            )
            .is_err()
        );
        assert!(Reading::parse("nothing here").is_err());
    }
}
