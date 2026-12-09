// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The wake-word bench: recall, false reactions and false accepts per hour on
//! this crate's own models.
//!
//! One run measures three things:
//!
//! 1. **recall** — 40 bare wake-phrase clips plus 10 wake-phrase-plus-command
//!    clips, in each of eleven voices: the enrolled one and ten clones;
//! 2. **false reactions** — 1 161 clips. Eleven speech streams of 104 clips each
//!    (confusables, unrelated speech, phrase-in-passing), one per voice, plus one
//!    stream of the 17 non-speech clips (silence, noise), which have no voice;
//! 3. **false accepts per hour** — the pinned 33-file real-audio subset, fed in
//!    order through one continuous stream.
//!
//! The enrolment is the one enrolled voice: ten conditioned renderings, a
//! consistency gate, and a negative pool that shares no clip with either
//! measurement set. The ten clones are cut from single-reader corpus recordings
//! the false-accept phase never measures; they are scored against the enrolled
//! voice's prototype, which is the point of the exercise. Everything the report
//! states was measured on the models the run was given; a run that measured nothing
//! is an error, not a report.
//!
//! # Voices and streams
//!
//! Every speech measurement runs in **one stream per voice**, never one shared
//! stream, so the enrolled voice's own negatives run in a stream of their own
//! rather than sharing the non-speech clips. Each clip of the recall,
//! false-reaction and non-speech sets starts from the ear's initial state
//! (`DetectionStream::begin_clip`): those sets measure the decision core one clip
//! at a time, so a clip is heard identically whether or not the clip before it
//! fired, and the inter-clip gap is not a variable in their result. The real-audio
//! sweep is the one continuous stream, and it never resets. The prototype, the
//! calibration pool and the anti-prototypes stay built from the enrolled voice
//! alone.
//!
//! The enrolled voice's row is measured at thresholds fitted on that same voice;
//! the ten clone rows are measured at thresholds fitted on the enrolled voice.
//! That asymmetry is deliberate: the clone rows are the generalisation evidence,
//! the enrolled row is not.
//!
//! # Window groups
//!
//! The real-audio sweep embeds its windows in groups of [`listen::GROUP`]: the
//! mel front end and the conv front run per window, and the encoder tail and the
//! projector run once for the whole group, so the quantised weights are read once
//! per sixteen windows instead of once per window per layer. The decisions are
//! applied in the order the windows arrived: a group that contains a fire drops
//! the windows after it — the stream would not have scored them — and the
//! cooldown starts at the fire's own position in the audio, not at the moment the
//! group was resolved. Anything the stream holds that a segment close would reset
//! is flushed before the reset, so no queued window is ever scored into state it
//! did not see.
//!
//! Recall and false reactions run ungrouped, one window per pass: the ungrouped
//! path keeps their decisions free of any group boundary, which grouping would
//! move at the group's edges.
//!
//! # Guards
//!
//! A run holds an exclusive lock (`--lock` / `MAHBOT_LOCK`, defaulting to the one
//! shared path every heavy run of this crate takes) so a second launch refuses
//! instead of competing for the same device. A measurement carries a stall stop
//! (3 600 s without a completed work item) and a memory guard covering the
//! process's resident set, swap growth since the run started and the system's
//! free-memory percentage; the corpus build carries the memory guard alone,
//! because it has no stall bound.
//!
//! The work items check the deadline at every clip read, detection chunk and
//! corpus file, and the cheap process figure at every clip and corpus file;
//! the system figures run at phase and file boundaries. A guard
//! thread watches the progress clock every second and both figures every five, so a
//! stop fires even while the measuring thread is inside one blocked device call.
//! A report is written once, by whichever thread gets there first — a stop or a
//! fatal error leaves what it measured, names the phase it stopped in, and exits
//! non-zero. The corpus counts a stopped run states on its console come from the
//! same lock the guard reads.
//!
//! # Inputs
//!
//! Every model, corpus and music input is at one fixed path per operating system
//! ([`crate::paths`]); nothing is configured, nothing is crate-relative, and there
//! is no network access. The report and the lock are inputs too, so a run writes
//! nothing into the model root except `wake-corpus/` (below), the one directory the
//! crate may create.
//!
//! # The record
//!
//! One run is this surface's benchmark: it scores with the shipped threshold set
//! over all three measurements and all eleven voices, inside the default bounds,
//! over a corpus the build left complete, reports `complete`, and writes the
//! repository's `WAKE-WORD-BENCH.md` (see [`crate::measurements`]);
//! `MAHBOT_MEASUREMENTS` points that write at another directory, which is how a run
//! can be checked without editing the tree.
//!
//! # What the number is, and is not
//!
//! Three standing properties of this measurement are printed beside a complete run's
//! summary, and they hold for every take. The positives are synthetic renders of a
//! pinned speaker vector, not a person speaking. The prototype is enrolled from the
//! same voice it then scores, so the recall figure is closed-set: it says the decision
//! core recognises this material, not that it generalises to a person. The thresholds
//! are derived from material drawn from the same phrase lists and noise generators as
//! the scored negatives, so the false-reaction rate is fitted and evaluated on one
//! distribution. The record is a table and carries none of this; a run that stopped
//! before it finished says nothing about limits and prints nothing extra.
//!
//! # Measurement aids
//!
//! `--phases` takes a subset of the three measurements and `--voices` measures
//! fewer than the ten clones. Both are measurement aids, and the classification is
//! by value rather than by flag: a run that measures a subset, measures a short
//! voice set, or is given a stall, resident or swap-growth bound larger than
//! the defaults reports `screened`, says why on its console, and
//! leaves `WAKE-WORD-BENCH.md` alone even when it measured all three phases; while
//! a run over all three phases and all eleven voices, inside the defaults, is the
//! benchmark and writes the record. A voice set short of eleven is labelled as such
//! wherever it is printed, so a three-row table cannot be mistaken for the
//! eleven-voice measurement.
//!
//! # The synthesized corpus
//!
//! The corpus is 1 956 clips: the enrolled voice's 396 (ten enrolment clips, its
//! 230 calibration negatives, 50 positives, 104 speech negatives, and the two
//! intelligibility probes), and 156 per clone — 104 speech negatives, 50
//! positives and the two probes — for the ten.
//!
//! It is **built once, deliberately**, by the `wake-word-build` binary: rendering
//! is never a side effect of measuring. That operation's only job is to leave the
//! cache holding every clip a measurement needs and to say how many clips it reused
//! and how many it rendered; it writes no report, and the measurement's stall bound
//! does not apply to it (the memory guards do). A measurement never renders: a clip
//! it finds missing is a stop naming the shortfall and the build, not the start of a
//! ninety-minute synthesis.
//!
//! The cache is one fixed directory below the static root (`wake-corpus/`), not a
//! per-run one. A clip's key is content — the text, the seed, the sample rate, both
//! TTS files, the embedded speaker (or, for a clone, the span it was cut from) and
//! the code lines of the modules that produce it — so one voice's audio can never
//! stand in for another's and a second build renders nothing. The one legitimate
//! rebuild is a change to the generation path itself: the build then sweeps the
//! entries every recorded generation claimed and it did not produce — never a file
//! no record names — so a superseded corpus does not accumulate. A record belongs to
//! the generation that wrote it and survives until a later build reclaims its
//! entries; the record is rewritten only after the sweep, so a build killed mid-sweep
//! leaves the generation it was replacing recorded and reclaimable by the next one.
//! The trade is stated rather than hidden: a measurement of a superseded generation
//! that shares this cache under another lock finds its clips gone and stops with a
//! miss, because the alternative is a cache that grows without bound. The cache is
//! machine-wide while the lock is per-user, so one builder at a time is the working
//! assumption. A cache that cannot be written stops the run instead of quietly
//! costing the corpus again.

mod audio;
pub mod build;
pub(crate) mod config;
mod detect;
mod real_audio;
mod record;
mod sets;
mod voices;

pub(crate) use detect::DetectionStream;

// `crate::corpus` transcribes the same pinned corpus the false-accept phase feeds,
// so it is named from there without opening the bench's private modules.
pub(crate) use sets::REAL_AUDIO_FILES;

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};

use crate::listen;
use crate::loader::Pair;
use crate::measurements;
use crate::wake::{self, Enrollment};

use crate::guard::{Abort, Deadline, EXIT_STOPPED, MemoryCeiling, RunLock, Watch};
use audio::{Category, Synth};
use config::BenchConfig;
use voices::Speaker;

/// The bench's exit contract, shared with the corpus build and the harnesses that
/// call them: a refused input — a flag, a bound, a corpus cache that cannot be
/// created, a record or manifest it holds, a pinned recording that no longer matches
/// its pin — is the stand's argument refusal (2); anything the run reached later is a
/// failed run (1); a guard stop exits 75 from the stop itself.
pub fn exit_code(error: &anyhow::Error) -> i32 {
    if error.is::<config::Refused>() { 2 } else { 1 }
}

/// Run the bench once: measure, write the report atomically.
///
/// # Errors
/// A missing or malformed input; a model or corpus failure; a corpus cache short
/// of the clips the measurement needs (a measurement never renders); an
/// enrolment that fails its consistency gate; the stall stop; or the
/// resident-set ceiling. The report is written for every one of those — a stop
/// or a failure leaves what it measured, and a run whose denominator measured
/// nothing writes its report and then exits non-zero. The device is the one
/// exception: a switch this host cannot honour is refused before anything is
/// measured, so there is nothing to report.
pub fn run() -> Result<()> {
    let started = Instant::now();
    // The one file this mode owns: the record it prepares is the record it writes.
    // Taken before the arguments are read, so a run refused on a bad flag still clears
    // a killed predecessor's temporary; a redirect that is not a directory fails here,
    // not after a 25-minute run, and never from inside the write.
    let file = crate::measurements::Record::WakeWordBench;
    // The switch is read here, once, and before the record: a forced processor take writes
    // nothing — the bench has no processor record — so it only reclaims the file a killed
    // predecessor may have left, while any other take proves it writable, and only the switch
    // says which. Reading it first also means a value that is not understood is refused as the
    // unusable input every other bad argument is, before anything is measured. A *fallback* is
    // only known after a row compiled, and is screened at the gate below.
    let asked = resolve_device("[wake-word] ")?;
    if asked == crate::device::Asked::Cpu {
        file.reclaim();
    } else {
        file.prepare()?;
    }
    let cfg = BenchConfig::from_env(config::Mode::Measure)?;
    // The report is written through the same whole-file writer and is swept the same
    // way, but its path is an input: it is known only now.
    measurements::sweep_beside(cfg.report_path());
    let _lock = RunLock::acquire(&cfg.lock)?;
    let deadline = Deadline::new(cfg.timeout_secs);
    // The swap ceiling the stop enforces comes from `cfg`, never from a second
    // read of the environment.
    let ceiling = MemoryCeiling::with_swap_growth(cfg.max_rss_mib, cfg.swap_growth_mib);
    if let Some(note) = ceiling.unarmed() {
        eprintln!("[wake-word] {note}");
    }
    let progress = Arc::new(Mutex::new(Progress::default()));
    let report = Arc::new(Report::default());
    let watchdog = match Watch::install(
        "wake-word bench",
        deadline.clone(),
        ceiling,
        true,
        {
            let progress = Arc::clone(&progress);
            move || state(&progress).current
        },
        {
            let cfg = cfg.clone();
            let progress = Arc::clone(&progress);
            let report = Arc::clone(&report);
            move |abort: Abort| {
                let phase = abort.phase();
                let message = abort.to_string();
                eprintln!("[wake-word] stopped in `{phase}`: {message}");
                // The corpus counts are printed from the progress lock, not left
                // to a report a stopped run may or may not write: what a cold
                // cache built is the point of the run that stopped on it.
                corpus_line(&cfg, &state(&progress));
                match report.write(&cfg, &progress, started, "aborted", Some(phase)) {
                    Ok(_) => eprintln!(
                        "[wake-word] partial report: {}",
                        cfg.report_path().display()
                    ),
                    Err(error) => eprintln!(
                        "[wake-word] cannot write the report {}: {error:#} — stopping without one",
                        cfg.report_path().display()
                    ),
                }
                std::process::exit(EXIT_STOPPED);
            }
        },
    ) {
        Ok(watchdog) => watchdog,
        Err(error) => {
            // Without the guard thread a single blocked device call could
            // outlive the stop, so the run does not start — and says why.
            eprintln!("[wake-word] cannot start the guard thread: {error:#}");
            let _ = report.write(&cfg, &progress, started, "failed", Some("inputs"));
            return Err(error);
        }
    };
    eprintln!(
        "[wake-word] models {} · corpus {} · up to {} windows per real-audio pass (the clip \
         sets run one per pass) · {} verification voices · stall {}s · ceiling {} MiB · lock {}",
        cfg.models.display(),
        cfg.corpus.display(),
        listen::GROUP,
        cfg.voices,
        deadline.secs(),
        cfg.max_rss_mib,
        cfg.lock.display()
    );
    // Said before the rows run rather than after them, so an operator does not learn hours in
    // that this run cannot write its record — screening decides the record, not the measuring.
    // The device's own reason is one rule — this mode has no processor record — and it joins
    // the list at whichever moment the answer is known: a forced processor take here, a
    // fallback at the gate below.
    let mut screened = cfg.screened_reasons();
    if asked == crate::device::Asked::Cpu {
        screened.push(crate::run::NO_PROCESSOR_RECORD);
    }
    for reason in &screened {
        eprintln!("[wake-word] screened: {reason}");
    }
    // How many reasons have been said; the gate may add one more below, and it is said then.
    let said = screened.len();

    // A panic inside a phase is a failed measurement, not a dead process: the report is
    // written for a failure too, and the reason names the device the run stopped on.
    let measured = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        measure(&cfg, &deadline, ceiling, &progress)
    }))
    .unwrap_or_else(|payload| Err(crate::device::stopped(payload.as_ref())));
    // A denominator that measured nothing: a rate with no denominator.
    let unmeasured = match &measured {
        Ok(()) => require_measured(&state(&progress), cfg.phases).err(),
        Err(_) => None,
    };
    // The device is known only now — a row has compiled — so a take the product put on the
    // processor without being told to writes nothing either, for the same reason. The forced
    // case was stated before the rows; this is the other half of the one rule.
    if asked != crate::device::Asked::Cpu && crate::device::of() == mahbot_rlx_runtime::Device::Cpu
    {
        screened.push(crate::run::NO_PROCESSOR_RECORD);
    }
    let (status, stop) = classify(
        &screened,
        &measured,
        unmeasured.as_ref(),
        state(&progress).current,
    );
    let write = report.write(
        &cfg,
        &progress,
        started,
        status,
        stop.as_ref().map(|(phase, _)| *phase),
    );
    watchdog.finish();
    // The corpus counts are stated on every path this thread reaches — completed,
    // stopped at a work item, or failed — before the outcome lines. A guard-thread stop
    // prints the same line from its own stop action and exits there, without this thread.
    corpus_line(&cfg, &state(&progress));
    if let Some((phase, message)) = &stop {
        eprintln!("[wake-word] stopped in `{phase}`: {message}");
    }
    match (&write, &stop) {
        (Ok(_), Some(_)) => eprintln!(
            "[wake-word] partial report: {}",
            cfg.report_path().display()
        ),
        (Ok(_), None) => eprintln!("[wake-word] report: {}", cfg.report_path().display()),
        (Err(error), _) => eprintln!(
            "[wake-word] cannot write the report {}: {error:#}",
            cfg.report_path().display()
        ),
    }
    if let Err(error) = measured {
        // A guard stop at a work-item boundary exits with the code the guard
        // thread uses, so a caller can tell a stop from a fatal error.
        if error.downcast_ref::<Abort>().is_some() {
            std::process::exit(EXIT_STOPPED);
        }
        return Err(error);
    }
    // The report is the deliverable: a measurement whose report could not be
    // written is not a successful run.
    let written = match write {
        Ok(written) => written,
        Err(error) => {
            return Err(error.context(format!(
                "the measurement completed but the report {} could not be written",
                cfg.report_path().display()
            )));
        }
    };
    if let Some(error) = unmeasured {
        return Err(error);
    }

    let progress = state(&progress);
    if let Some(real) = &progress.real {
        eprintln!(
            "[wake-word] real audio: {} files, {:.2} h audio ({:.2} h speech, {:.2} h VAD-active), \
             {} FA events · {:.4}/h over VAD-active speech (the headline's denominator), \
             {:.4}/h over wall-clock audio · one stream · {:.1}s wall · \
             peak={} · peak GPU {} — {}",
            real.files_fed,
            real.audio_hours,
            real.speech_hours,
            real.vad_active_hours,
            real.events,
            real.events as f64 / real.vad_active_hours,
            real.events as f64 / real.audio_hours,
            real.wall_secs,
            crate::report::shown(crate::report::peak_rss()),
            crate::report::NOT_MEASURED,
            GPU_UNMEASURED,
        );
    }
    // The repository's own record, written from the same JSON this run wrote.
    // It is part of the run, not a courtesy: a change is not complete until the
    // file shows the numbers from after it, so a run that cannot write it says
    // so and fails.
    // `Ok(None)` means the guard thread claimed the report: it writes the stop's
    // own file and exits the process, so this thread never reaches the console if
    // the stop had already fired. A measurement whose report another thread owns
    // is a stopped run, not a successful one, so it exits the way the guard does.
    let Some(written) = written else {
        eprintln!(
            "[wake-word] the guard thread wrote the report {} before the measurement returned",
            cfg.report_path().display()
        );
        std::process::exit(EXIT_STOPPED);
    };
    // The rows, read out of the report this run just wrote.
    record::console(&written);
    // Only a complete run is the record: a screened one — a subset of the phases or
    // voices, or a raised bound — measures like any other and says so instead.
    if status == COMPLETE {
        measurements::write(
            file,
            crate::device::of(),
            crate::device::arrival(),
            &record::block(&written),
            &record::record_inputs(&cfg, &written),
        )
        .with_context(|| {
            format!(
                "the measurement completed but {} could not be written",
                file.file()
            )
        })?;
    } else {
        // A reason the device added after the rows ran was not said before them.
        for reason in &screened[said..] {
            eprintln!("[wake-word] screened: {reason}");
        }
        eprintln!("[wake-word] screened run — no record is written");
    }
    Ok(())
}

/// The status of the benchmark itself — the only one whose numbers the record
/// states. One name for the producer and the gate, so they cannot desynchronize.
const COMPLETE: &str = "complete";

/// Why the bench has no GPU half of its memory pair: its base is the resident set.
/// The report carries this reason and the console prints it; the record's GPU cell
/// is the `not measured` token.
const GPU_UNMEASURED: &str = "the resident set cannot see pages allocated for the GPU";

/// The bench's device, settled: the prefix is this binary's own console prefix, and a switch
/// that is not understood is a bad invocation (the exit code [`exit_code`] gives a
/// [`config::Refused`]). What was asked for comes back, because a forced processor take is a
/// take that writes nothing — knowable here, before the rows, rather than only at the record
/// gate where a fallback's device is read from the run itself.
fn resolve_device(prefix: &str) -> Result<crate::device::Asked> {
    crate::device::resolve(prefix)
        .map_err(|message| config::Refused::new(anyhow!("{message}")).into())
}

/// The one classification that drives the report, the console and the record.
///
/// `complete` is the benchmark itself: all three phases, all eleven voices, inside
/// the default stall, resident and swap-growth bounds, on the graphics device. A
/// run that measured a candidate — a subset of the phases, a short voice set, a larger
/// bound or the processor — is `screened` and never writes the record, even when it
/// measured everything; anything that stopped is named with the phase and the reason.
/// The reasons are the caller's, because the device can add one after the rows have run.
fn classify(
    screened: &[&'static str],
    measured: &Result<()>,
    unmeasured: Option<&anyhow::Error>,
    phase: &'static str,
) -> (&'static str, Option<(&'static str, String)>) {
    let benchmark = screened.is_empty();
    match (&measured, &unmeasured) {
        (Ok(()), None) if benchmark => (COMPLETE, None),
        (Ok(()), None) => ("screened", None),
        (Ok(()), Some(error)) => ("incomplete", Some((phase, format!("{error:#}")))),
        (Err(error), _) => match error.downcast_ref::<Abort>() {
            Some(abort) => ("aborted", Some((abort.phase(), abort.to_string()))),
            None => ("failed", Some((phase, format!("{error:#}")))),
        },
    }
}

/// The corpus line: what this run read from the cache, how much of that it had to
/// render, and what the rendering cost — in the same words the build's own account
/// uses. Stated as **clip reads**, because a run the guard stopped has read only
/// part of the corpus and must not print its own progress as the corpus size.
/// Printed from the progress lock, so a stopped run states the same counts as one
/// that finished.
fn corpus_line(cfg: &BenchConfig, progress: &Progress) {
    let corpus = progress.synthesis;
    eprintln!(
        "[wake-word] corpus {}: {} clip reads — {} reused, {} rendered in {:.1}s",
        cfg.cache.display(),
        corpus.reads,
        corpus.cache_hits,
        corpus.rendered(),
        corpus.synth_secs
    );
}

/// A rate over a denominator a run measured. A zero denominator produces no rate
/// at all in the report's sections — this helper is only reached with a count the
/// run's own rows produced, which is never zero clips.
fn rate(numerator: usize, denominator: usize) -> f64 {
    numerator as f64 / denominator as f64
}

/// What the run has measured so far. The complete and the stopped report are
/// both built from this, so a phase cannot appear in one shape and not the
/// other.
pub(crate) struct Progress {
    /// The phase the run is inside, for a stop or a failure to name.
    current: &'static str,
    inputs: Option<config::Inputs>,
    calibration: Option<wake::Calibration>,
    /// The voices the synthetic side was checked with: the enrolled one's check,
    /// the selected clones, and the witness that they are distinct.
    voices: Option<voices::Selection>,
    recall: Option<Recall>,
    non_phrase: Option<NonPhrase>,
    real: Option<real_audio::RealAudio>,
    /// The corpus cache's counters, updated by [`Synth`] through this same lock:
    /// a report written mid-run counts the clips the phases have already read
    /// instead of the zero they started from.
    synthesis: audio::SynthStats,
    /// The clips this run's plan names — the corpus it measures, which a complete
    /// run needs whole.
    corpus_clips: Option<usize>,
}

impl Default for Progress {
    fn default() -> Self {
        Self {
            current: "inputs",
            inputs: None,
            calibration: None,
            voices: None,
            recall: None,
            non_phrase: None,
            real: None,
            synthesis: audio::SynthStats::default(),
            corpus_clips: None,
        }
    }
}

/// The positive side: one row per voice.
struct Recall {
    voices: Vec<VoicePositives>,
}

impl Recall {
    /// `(detected, of)` over every voice's clips: the pooled figure, which is not
    /// a number of independent utterances.
    fn pooled(&self) -> (usize, usize) {
        self.voices.iter().fold((0, 0), |(detected, of), row| {
            (detected + row.detected, of + row.of)
        })
    }

    fn clips_per_voice(&self) -> Option<usize> {
        self.voices.first().map(|row| row.of)
    }
}

/// One voice's positive row: its own stream, its own 50 clips.
struct VoicePositives {
    voice: String,
    detected: usize,
    of: usize,
    missed: Vec<Miss>,
}

/// A positive the stream did not fire on: the clip, its shape, and what it reached
/// against the bar.
struct Miss {
    label: String,
    kind: PositiveKind,
    turn: detect::Turn,
}

/// The shape of a positive clip: the bare wake phrase, or the phrase followed by a
/// command.
#[derive(Debug, PartialEq, Eq)]
enum PositiveKind {
    Bare,
    PhrasePlusCommand,
}

impl PositiveKind {
    /// The clip's category, from the tag its label carries: the bare phrase
    /// renders are [`sets::HELD_OUT_WAKE_TAG`], the phrase-plus-command ones
    /// [`sets::COMMAND_PLUS_SPEECH_TAG`]. The label is the clip's own identity, so
    /// a reorder of the request list cannot misclassify it; a label carrying
    /// neither tag is refused rather than silently classed.
    fn of(label: &str) -> Option<Self> {
        if label.contains(sets::HELD_OUT_WAKE_TAG) {
            Some(Self::Bare)
        } else if label.contains(sets::COMMAND_PLUS_SPEECH_TAG) {
            Some(Self::PhrasePlusCommand)
        } else {
            None
        }
    }

    /// The key the report states for a miss's shape.
    const fn key(&self) -> &'static str {
        match self {
            Self::Bare => "bare",
            Self::PhrasePlusCommand => "phrase+command",
        }
    }
}

/// The negative side: one row per speech stream, plus the non-speech stream.
struct NonPhrase {
    voices: Vec<VoiceNegatives>,
    non_speech: NonSpeech,
}

impl NonPhrase {
    fn speech_pooled(&self) -> (usize, usize) {
        self.voices.iter().fold((0, 0), |(fired, of), row| {
            (fired + row.fired(), of + row.of())
        })
    }
}

/// One voice's negative row: how many of its clips fired, per category, in
/// [`Category::SPEECH`] order.
struct VoiceNegatives {
    voice: String,
    fired: [usize; 3],
    of: [usize; 3],
    /// Every clip that fired, named with its stream.
    fired_labels: Vec<String>,
    /// Clips that produced no scored window (the gate never marked them as speech,
    /// or their speech was too short to reach a stride): a legitimate non-test,
    /// counted so an untested refusal is not read as a correct one.
    untested: usize,
}

impl VoiceNegatives {
    fn fired(&self) -> usize {
        self.fired.iter().sum()
    }

    fn of(&self) -> usize {
        self.of.iter().sum()
    }
}

/// The 17 non-speech clips, in a stream of their own: they have no voice.
struct NonSpeech {
    fired: usize,
    of: usize,
    fired_labels: Vec<String>,
    /// Clips that produced no scored window: a non-test, not a tested refusal.
    untested: usize,
}

/// Run one phase under its own name, so a stop says which phase it stopped in.
fn phase<T>(
    progress: &Arc<Mutex<Progress>>,
    name: &'static str,
    work: impl FnOnce() -> Result<T>,
) -> Result<T> {
    state(progress).current = name;
    work()
}

/// Both role pairs, opened once: the measurement and the corpus build read the same
/// four inputs and fail with the same words.
fn open_pairs(cfg: &BenchConfig) -> Result<(Arc<Pair>, Arc<Pair>)> {
    let asr = Arc::new(
        Pair::open(&cfg.asr_body, &cfg.asr_sound).context("cannot open the recognition pair")?,
    );
    let tts = Arc::new(
        Pair::open(&cfg.tts_body, &cfg.tts_sound).context("cannot open the synthesis pair")?,
    );
    Ok((asr, tts))
}

/// The synthesized corpus is the run's durable artifact, and `wake-corpus/` is the
/// one directory below the static root the crate may create. An absent root is
/// refused — provisioning is by hand — and `wake-corpus/` is created inside it; the
/// half-written entries no run is writing any more are dropped, under the working
/// assumption that one builder runs at a time (the cache is machine-wide while the
/// lock is per-user). Called before anything reads inside it, so a cache root that
/// is not a directory is named here rather than by the manifest's reader.
pub(crate) fn prepare_cache() -> Result<(), config::Refused> {
    crate::loader::models_dir()?;
    let cache = crate::paths::wake_corpus();
    std::fs::create_dir_all(&cache).with_context(|| {
        format!(
            "cannot create the corpus cache {} — the synthesized corpus is the run's durable \
             artifact",
            cache.display()
        )
    })?;
    crate::measurements::sweep(&cache, None);
    Ok(())
}

/// The synthesis front end over the cache the caller prepared ([`prepare_cache`]): a
/// measurement requires it filled rather than synthesizing quietly somewhere else.
fn open_corpus(
    cfg: &BenchConfig,
    tts: Arc<Pair>,
    synthesis_hash: String,
    missing: audio::Missing,
    progress: &Arc<Mutex<Progress>>,
    deadline: &Deadline,
    ceiling: MemoryCeiling,
) -> Result<Synth> {
    Ok(Synth::new(
        tts,
        cfg.cache.clone(),
        synthesis_hash,
        missing,
        Arc::clone(progress),
        deadline.clone(),
        ceiling,
    ))
}

/// The measurement, phase by phase. Each phase marks itself current, so a stop
/// names where it happened, and every long phase checks the stop at its own work
/// item — a clip read, a detection chunk, a corpus file — on top of the guard
/// thread's own watch.
fn measure(
    cfg: &BenchConfig,
    deadline: &Deadline,
    ceiling: MemoryCeiling,
    progress: &Arc<Mutex<Progress>>,
) -> Result<()> {
    // The cache is the run's durable artifact: created and cleaned here once, before
    // anything reads inside it, so a root that is not a directory is a refused input
    // named as such rather than a failure the manifest reader reports.
    prepare_cache()?;
    let inputs = phase(progress, "inputs", || {
        deadline.check("inputs")?;
        let inputs = config::pin_inputs(cfg)?;
        // The corpus is verified here, before any phase reads it: a bad pin stops
        // the run in its first seconds.
        real_audio::verify(&cfg.corpus, sets::REAL_AUDIO_FILES)
            .context("the pinned real-audio corpus")?;
        Ok(inputs)
    })?;
    let (asr, tts) = open_pairs(cfg)?;
    let mut synth = open_corpus(
        cfg,
        Arc::clone(&tts),
        inputs.synthesis_hash(),
        audio::Missing::Stop,
        progress,
        deadline,
        ceiling,
    )?;
    let mut listener = listen::Listener::new(Arc::clone(&asr));
    // The build's own account of this generation: a manifest that cannot be read is
    // refused here rather than letting a cache of another generation look warm.
    let generation = inputs.synthesis_hash();
    audio::read_build_manifest(&cfg.cache, &generation)?;
    state(progress).inputs = Some(inputs);

    // A measurement renders nothing: a cache short of what it needs is a stop
    // naming the shortfall and the build that fills it, never a synthesis the
    // measurement quietly starts. The pre-flight is its own step — its failure is a
    // missing corpus, not the `inputs` phase, which has already finished.
    let synthetic = cfg.phases.recall || cfg.phases.non_phrase;
    state(progress).current = "corpus pre-flight";
    synth.require_corpus(
        &audio::enrolment_requests(),
        "the enrolment and its calibration pool",
    )?;
    if synthetic {
        // Read by the voices phase's enrolled check, before the plan that lists them
        // is pre-flighted: a broken probe stops here rather than after enrolment.
        synth.require_corpus(
            &audio::probe_requests(&Speaker::Enrolled),
            "the enrolled voice's intelligibility probes",
        )?;
        // The clone spans the voices phase reads: every cut the build recorded for this
        // generation must be there and whole, checked here rather than inside the phase
        // that reads it. The record is read here, not above, because this pre-flight is
        // its only consumer: a phase subset that selects no voice does not need it.
        let records = audio::read_build_keys(&cfg.cache)?;
        voices::require_spans(&cfg.cache, records.get(&generation))?;
    }

    // ── Enrolment: conditioned clips, the consistency gate, and the negative
    // pool that no measurement clip belongs to. ──
    let (enrollment, stats) = phase(progress, "enrolment", || {
        deadline.check("enrolment")?;
        ceiling.check("enrolment")?;
        enroll(&mut synth, &mut listener)
    })?;
    let calibration = enrollment.calibration.clone();
    // The shipped set the enrolment scores with; every figure the report derives is
    // read from this same set.
    let thresholds = enrollment.thresholds;
    let geometry = enrollment.geometry();
    eprintln!(
        "[wake-word] enrolment: {} of {} clips, {} utterances, neg_mean {:.4}, floor {:.4}, \
         fire factor {:.4}, static threshold {:.4}, reset {:.4}",
        stats.configured - stats.skipped.len(),
        stats.configured,
        stats.utterances,
        calibration.neg_mean,
        calibration.soft_floor(&thresholds),
        calibration.fire_soft(&thresholds),
        geometry.static_threshold,
        geometry.reset
    );
    {
        let mut p = state(progress);
        p.calibration = Some(calibration);
    }

    // ── Voices: the enrolled one's own two-sentence check, then the ten clones
    // the pinned pool fills. Both sides go through the same synthesis path and are
    // read back by the same recogniser; the selection's spans are the only thing
    // the clones differ in. ──
    let speakers = if synthetic {
        let selection = phase(progress, "voices", || {
            deadline.check("voices")?;
            ceiling.check("voices")?;
            voices::select(&tts, &asr, &mut synth, cfg, deadline, ceiling)
        })?;
        let speakers = selection.speakers();
        state(progress).voices = Some(selection);
        speakers
    } else {
        Vec::new()
    };
    // A real-audio-only run measures no synthetic clips at all, so it asks the
    // corpus for none of them; a screening run asks only for the phases it reads.
    if synthetic {
        state(progress).current = "corpus pre-flight";
        let plan = audio::plan(&speakers, cfg.phases);
        synth.require_corpus(&plan, "the measured set")?;
        state(progress).corpus_clips = Some(plan.len());
    }

    // ── Recall: one warm continuous stream per voice over that voice's 50
    // phrase clips. ──
    let recall = if cfg.phases.recall {
        let clips = phase(progress, "recall synthesis", || {
            speakers
                .iter()
                .map(|speaker| {
                    audio::recall_clips(&mut synth, speaker).map(|clips| (speaker.clone(), clips))
                })
                .collect::<Result<Vec<_>>>()
        })?;
        let recall = phase(progress, "recall", || {
            deadline.check("recall")?;
            ceiling.check("recall")?;
            let mut rows = Vec::with_capacity(clips.len());
            // One warm stream per voice: a stream carries the rolling window, the
            // adaptive arm and the audio-clock cooldown, so a shared one would let one
            // voice's decision reach another's clips.
            for (speaker, clips) in clips {
                let mut stream = warm_stream(&enrollment);
                rows.push(measure_recognition(
                    &mut stream,
                    &mut listener,
                    &speaker,
                    &clips,
                    deadline,
                    ceiling,
                )?);
            }
            Ok(Recall { voices: rows })
        })?;
        Some(recall)
    } else {
        None
    };

    // ── False reactions: one warm continuous stream per voice over that voice's
    // 104 speech clips, plus one stream over the 17 non-speech clips. ──
    let non_phrase = if cfg.phases.non_phrase {
        let speech = phase(progress, "non-phrase synthesis", || {
            speakers
                .iter()
                .map(|speaker| {
                    audio::speech_negatives(&mut synth, speaker)
                        .map(|clips| (speaker.clone(), clips))
                })
                .collect::<Result<Vec<_>>>()
        })?;
        let non_phrase = phase(progress, "non-phrase", || {
            deadline.check("non-phrase")?;
            ceiling.check("non-phrase")?;
            let mut rows = Vec::with_capacity(speech.len());
            // The same per-voice streams as the recall side, for the same reason.
            for (speaker, clips) in speech {
                let mut stream = warm_stream(&enrollment);
                rows.push(measure_false_reactions(
                    &mut stream,
                    &mut listener,
                    &speaker,
                    &clips,
                    deadline,
                    ceiling,
                )?);
            }
            let non_speech = measure_non_speech(
                &enrollment,
                &mut listener,
                &audio::non_speech_clips()?,
                deadline,
                ceiling,
            )?;
            Ok(NonPhrase {
                voices: rows,
                non_speech,
            })
        })?;
        for row in &non_phrase.voices {
            if !row.fired_labels.is_empty() {
                eprintln!(
                    "[wake-word] false reactions in {}: {}",
                    row.voice,
                    row.fired_labels.join(", ")
                );
            }
        }
        Some(non_phrase)
    } else {
        None
    };
    {
        let mut p = state(progress);
        p.recall = recall;
        p.non_phrase = non_phrase;
    }

    // The synthesis side is done: release its mapped pair and graphs before the
    // phase whose memory cliff this run is bounded for. The real-audio stream
    // compiles its own listener.
    drop(listener);
    drop(synth);

    if !cfg.phases.real_audio {
        return Ok(());
    }
    // ── False accepts per hour: the pinned corpus through one stream. ──
    phase(progress, "real audio", || {
        deadline.check("real audio")?;
        ceiling.check("real audio")?;
        let cut = real_audio::run(cfg, &asr, &enrollment, deadline, ceiling);
        if !cut.audio.failures.is_empty() {
            eprintln!("[wake-word] real audio: {}", cut.audio.failures.join("; "));
        }
        // Stored before the error is propagated: a phase the guard stopped still
        // leaves the files, hours and events it measured.
        state(progress).real = Some(cut.audio);
        match cut.error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    })?;
    Ok(())
}

/// The whole report in one place. A stopped run gets the same shape with only
/// the phases it completed, so an incomplete run cannot borrow a rate from a
/// phase that never ran.
fn report_json(
    p: &Progress,
    status: &str,
    wall_clock_secs: f64,
    aborted_in: Option<&str>,
) -> Value {
    let mut report = serde_json::Map::new();
    report.insert("status".into(), json!(status));
    if let Some(phase) = aborted_in {
        report.insert("aborted_in".into(), json!(phase));
    }
    if let Some(inputs) = &p.inputs {
        report.insert("models".into(), inputs.json());
    }
    if let Some(calibration) = &p.calibration {
        let thresholds = wake::Thresholds::DEFAULT;
        let geometry = wake::DetectionGeometry::for_calibration(calibration, &thresholds);
        report.insert(
            "calibration".into(),
            json!({
                "derived_soft_floor": calibration.soft_floor(&thresholds),
                "fire_factor": calibration.fire_soft(&thresholds),
                "static_match_threshold": geometry.static_threshold,
                "reset_soft": geometry.reset,
            }),
        );
    }
    if let Some(recall) = &p.recall
        && !recall.voices.is_empty()
    {
        let (detected, of) = recall.pooled();
        let voices: Vec<Value> = recall
            .voices
            .iter()
            .map(|row| {
                let missed: Vec<Value> = row
                    .missed
                    .iter()
                    .map(|miss| {
                        json!({
                            "label": miss.label,
                            "kind": miss.kind.key(),
                            "applied": miss.turn.applied,
                            "vetoed": miss.turn.vetoed,
                            "best_cosine": miss.turn.best_cosine,
                            "best_negative_cosine": miss.turn.best_negative_cosine,
                            "best_rolling_sum": miss.turn.best_rolling_sum,
                            "bar": miss.turn.bar,
                        })
                    })
                    .collect();
                json!({
                    "voice": row.voice,
                    "detected": row.detected,
                    "of": row.of,
                    "rate": rate(row.detected, row.of),
                    "missed": missed,
                })
            })
            .collect();
        report.insert(
            "recognition".into(),
            json!({
                "detected": detected,
                "of": of,
                "rate": rate(detected, of),
                "set": {
                    "voices": recall.voices.len(),
                    "clips_per_voice": recall.clips_per_voice(),
                    "distinct_texts": 1 + sets::COMMAND_PLUS_SPEECH_PHRASES.len(),
                },
                "voices": voices,
            }),
        );
    }
    // Each measurement states only what it measured: the synthetic set and the
    // real-audio stream are independent, so a real-audio-only screening still
    // reports its false accepts, and a phase that did not finish is absent,
    // never a null.
    let mut false_reactions = serde_json::Map::new();
    if let Some(non_phrase) = &p.non_phrase
        && !non_phrase.voices.is_empty()
    {
        let voices: Vec<Value> = non_phrase
            .voices
            .iter()
            .map(|row| {
                let mut cell = serde_json::Map::new();
                cell.insert("voice".into(), json!(row.voice));
                cell.insert("of".into(), json!(row.of()));
                cell.insert("false_reactions".into(), json!(row.fired()));
                cell.insert("rate".into(), json!(rate(row.fired(), row.of())));
                cell.insert("untested".into(), json!(row.untested));
                cell.insert("fired".into(), json!(row.fired_labels));
                for category in Category::SPEECH {
                    let slot = category.index();
                    cell.insert(
                        category.key().into(),
                        json!({
                            "false_reactions": row.fired[slot],
                            "of": row.of[slot],
                            "rate": rate(row.fired[slot], row.of[slot]),
                        }),
                    );
                }
                Value::Object(cell)
            })
            .collect();
        let (fired, of) = non_phrase.speech_pooled();
        let mut speech = serde_json::Map::new();
        speech.insert("false_reactions".into(), json!(fired));
        speech.insert("of".into(), json!(of));
        speech.insert("rate".into(), json!(rate(fired, of)));
        for category in Category::SPEECH {
            let slot = category.index();
            let category_fired = non_phrase.voices.iter().map(|row| row.fired[slot]).sum();
            let category_of = non_phrase.voices.iter().map(|row| row.of[slot]).sum();
            speech.insert(
                category.key().into(),
                json!({
                    "false_reactions": category_fired,
                    "of": category_of,
                    "rate": rate(category_fired, category_of),
                }),
            );
        }
        speech.insert("voices".into(), Value::Array(voices));
        false_reactions.insert(
            "non_phrase_set".into(),
            json!({
                "set": {
                    "clips": of + non_phrase.non_speech.of,
                    "speech_clips": of,
                    "non_speech_clips": non_phrase.non_speech.of,
                    "voices": non_phrase.voices.len(),
                    "speech_clips_per_voice": sets::SPEECH_NEGATIVE_CLIPS,
                    "confusable_clips_per_voice": sets::CONFUSABLE_CLIPS,
                    "unrelated_clips_per_voice": sets::UNRELATED_CLIPS,
                    "phrase_in_passing_clips_per_voice": sets::PHRASE_IN_PASSING_CLIPS,
                    "distinct_texts": sets::CONFUSABLE_PHRASES.len()
                        + sets::UNRELATED_PHRASES.len()
                        + sets::PHRASE_IN_PASSING_PHRASES.len(),
                },
                "speech": Value::Object(speech),
                "non_speech": {
                    "false_reactions": non_phrase.non_speech.fired,
                    "of": non_phrase.non_speech.of,
                    "rate": rate(non_phrase.non_speech.fired, non_phrase.non_speech.of),
                    "untested": non_phrase.non_speech.untested,
                    "fired": non_phrase.non_speech.fired_labels,
                },
            }),
        );
    }
    if let Some(real) = &p.real {
        false_reactions.insert("real_audio".into(), real.json());
    }
    if !false_reactions.is_empty() {
        report.insert("false_reactions".into(), Value::Object(false_reactions));
    }
    if let Some(selection) = &p.voices {
        report.insert("voices".into(), selection.json());
    }
    if let Some(clips) = p.corpus_clips {
        report.insert("corpus".into(), json!({ "clips": clips }));
    }
    report.insert("wall_clock_secs".into(), json!(wall_clock_secs));
    report.insert("peak_rss_bytes".into(), json!(crate::report::peak_rss()));
    // The pair's GPU half is absent by construction: the base above cannot see it.
    // The report names the absence and why, rather than a null a reader could take
    // for a zero.
    report.insert("peak_gpu_unmeasured".into(), json!(GPU_UNMEASURED));
    Value::Object(report)
}

/// What the enrolment used: the clips that gated speech and the ones a quiet
/// render left below the gate. A skipped negative is named on the console; it is
/// not carried in the report.
struct EnrollStats {
    configured: usize,
    utterances: usize,
    skipped: Vec<String>,
}

/// The enrolment: ten conditioned clips, each VAD-gated through a **fresh**
/// detector, embedded, gated on consistency, and calibrated against a negative
/// pool built from disjoint clips.
///
/// A clip whose conditioned render carries no VAD-positive speech is skipped and
/// named: a quiet rendering is a property of the model and the seed, not a
/// reason to abandon the run. The consistency gate and
/// [`wake::MIN_ENROLLMENT_UTTERANCES`] are what keep a half-empty enrolment from
/// producing a threshold, and every skipped negative is reported so a shrunken
/// calibration pool cannot look like a full one.
fn enroll(synth: &mut Synth, listener: &mut listen::Listener) -> Result<(Enrollment, EnrollStats)> {
    let clips = audio::enrollment_clips(synth)?;
    let mut utterances = Vec::with_capacity(clips.len());
    let mut skipped = Vec::new();
    for clip in &clips {
        let speech = detect::vad_gate(&clip.samples, &mut earshot::Detector::default());
        if speech.is_empty() {
            eprintln!(
                "[wake-word] enrolment clip `{}`: no VAD-positive speech — skipped",
                clip.label
            );
            skipped.push(clip.label.clone());
            continue;
        }
        utterances.push(listener.embed(&speech)?);
    }
    let prototype = consistency(&utterances)?;

    // Ambient → the pinned calibration pool (non-wake, confusable, unrelated), from
    // the same request list the plan pre-flights and the build renders.
    let mut negatives = audio::ambient_negatives(listener)?;
    negatives.extend(audio::calibration_negatives(synth, listener)?);
    audio::require_negatives(&negatives)?;

    let stats = EnrollStats {
        configured: clips.len(),
        utterances: utterances.len(),
        skipped,
    };
    let calibration = wake::calibrate_negatives(&prototype, &negatives);
    let enrollment = Enrollment::build(
        sets::WAKE_PHRASE.to_string(),
        &utterances,
        calibration,
        &negatives,
    )
    .ok_or_else(|| {
        anyhow!(
            "the enrollment built no prototype from {} utterances",
            utterances.len()
        )
    })?;
    Ok((enrollment, stats))
}

/// The enrolment consistency gate: centroid + the fraction of utterances at
/// cosine ≥ [`wake::ENROLLMENT_CONSISTENCY_MIN_SIMILARITY`] to it, and at least
/// [`wake::MIN_ENROLLMENT_UTTERANCES`] utterances.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn consistency(utterances: &[Vec<f32>]) -> Result<Vec<f32>> {
    if utterances.len() < wake::MIN_ENROLLMENT_UTTERANCES {
        bail!(
            "only {} enrolment utterances (need ≥{}) — the enrolment is too small to gate",
            utterances.len(),
            wake::MIN_ENROLLMENT_UTTERANCES
        );
    }
    let centroid = wake::normalized_centroid(utterances)
        .map_err(|width| anyhow!("an enrolment embedding has width {width}"))?;
    let required =
        (utterances.len() as f32 * wake::ENROLLMENT_CONSISTENCY_MIN_FRACTION).ceil() as usize;
    let passed = utterances
        .iter()
        .filter(|embedding| {
            wake::cosine(embedding, &centroid) >= wake::ENROLLMENT_CONSISTENCY_MIN_SIMILARITY
        })
        .count();
    if passed < required {
        bail!(
            "only {passed}/{} enrolment utterances match the prototype (need ≥{required} at \
             cosine ≥ {})",
            utterances.len(),
            wake::ENROLLMENT_CONSISTENCY_MIN_SIMILARITY
        );
    }
    Ok(centroid)
}

/// One warm, **ungrouped** scoring stream. Groups exist only in the real-audio
/// sweep: grouping the clip sets would move a decision at a group boundary, and
/// `a_clip_set_stream_is_ungrouped` pins that this helper never switches to it.
fn warm_stream(enrollment: &Enrollment) -> DetectionStream {
    DetectionStream::warm(enrollment.clone())
}

/// Feed one voice's positive clips, each from the ear's initial state, with the
/// inter-clip gap of silence after it. The stop and the resident-set ceiling are
/// checked per clip, on top of the per-chunk check inside
/// [`DetectionStream::feed`].
fn measure_recognition(
    stream: &mut DetectionStream,
    listener: &mut listen::Listener,
    speaker: &Speaker,
    clips: &[audio::Clip],
    deadline: &Deadline,
    ceiling: MemoryCeiling,
) -> Result<VoicePositives> {
    let gap = vec![0.0f32; sets::FILE_GAP_SAMPLES];
    let mut detected = 0usize;
    let mut missed = Vec::new();
    for clip in clips {
        ceiling.check_process("recall")?;
        let outcome = feed_clip(stream, listener, &clip.samples, &gap, deadline, "recall")?;
        outcome.require_heard(&clip.label)?;
        if outcome.hit {
            detected += 1;
        } else {
            let kind = PositiveKind::of(&clip.label)
                .with_context(|| format!("positive {} carries neither shape tag", clip.label))?;
            missed.push(Miss {
                label: clip.label.clone(),
                kind,
                turn: outcome.turn,
            });
        }
    }
    Ok(VoicePositives {
        voice: speaker.name().to_string(),
        detected,
        of: clips.len(),
        missed,
    })
}

/// Feed one voice's speech negatives through its own warm stream. Every clip that
/// fired is a false reaction, counted in its category's slot.
fn measure_false_reactions(
    stream: &mut DetectionStream,
    listener: &mut listen::Listener,
    speaker: &Speaker,
    clips: &[(Category, audio::Clip)],
    deadline: &Deadline,
    ceiling: MemoryCeiling,
) -> Result<VoiceNegatives> {
    let gap = vec![0.0f32; sets::FILE_GAP_SAMPLES];
    let mut fired = [0usize; 3];
    let mut of = [0usize; 3];
    let mut fired_labels = Vec::new();
    let mut untested = 0usize;
    for (category, clip) in clips {
        ceiling.check_process("non-phrase")?;
        let slot = category.index();
        of[slot] += 1;
        let outcome = feed_clip(
            stream,
            listener,
            &clip.samples,
            &gap,
            deadline,
            "non-phrase",
        )?;
        if !outcome.heard() {
            untested += 1;
        }
        if outcome.hit {
            fired[slot] += 1;
            fired_labels.push(clip.label.clone());
        }
    }
    Ok(VoiceNegatives {
        voice: speaker.name().to_string(),
        fired,
        of,
        fired_labels,
        untested,
    })
}

/// Feed the non-speech clips through a stream of their own: they have no voice,
/// so they cannot share a stream with one.
fn measure_non_speech(
    enrollment: &Enrollment,
    listener: &mut listen::Listener,
    clips: &[audio::Clip],
    deadline: &Deadline,
    ceiling: MemoryCeiling,
) -> Result<NonSpeech> {
    let mut stream = warm_stream(enrollment);
    let gap = vec![0.0f32; sets::FILE_GAP_SAMPLES];
    let mut fired_labels = Vec::new();
    let mut untested = 0usize;
    for clip in clips {
        ceiling.check_process("non-phrase")?;
        let outcome = feed_clip(
            &mut stream,
            listener,
            &clip.samples,
            &gap,
            deadline,
            "non-phrase",
        )?;
        if !outcome.heard() {
            untested += 1;
        }
        if outcome.hit {
            fired_labels.push(clip.label.clone());
        }
    }
    Ok(NonSpeech {
        fired: fired_labels.len(),
        of: clips.len(),
        fired_labels,
        untested,
    })
}

/// One clip's turn, heard from the ear's initial state.
///
/// The stream is reset before the clip is fed ([`DetectionStream::begin_clip`]), so
/// nothing the previous clip decided reaches this one: the clip sets measure the
/// decision core one clip at a time, and a clip is heard identically whether or not
/// the clip before it fired. The inter-clip gap follows the clip — a fire inside the
/// trailing silence while this clip's segment is still open is this clip's detection,
/// which is how a match on the phrase's last frames is counted — and the next clip
/// starts fresh regardless.
///
/// The clip set is measured one window per resolve ([`warm_stream`]), so each
/// [`feed`](DetectionStream::feed) leaves nothing queued; the flush at the end of
/// the clip's turn is what keeps that true of any grouping — a window still
/// waiting for the neighbour that a paired stream would give it is scored here,
/// inside the clip it belongs to, rather than at the next clip's boundary.
fn feed_clip(
    stream: &mut DetectionStream,
    embed: &mut listen::Listener,
    samples: &[f32],
    gap: &[f32],
    deadline: &Deadline,
    phase: &'static str,
) -> Result<ClipOutcome> {
    stream.begin_clip();
    let mut hit = feed_fired(stream, samples, embed, deadline, phase)?;
    let mut remaining = gap;
    while !remaining.is_empty() {
        let take = remaining.len().min(detect::FRAME_LENGTH);
        let (chunk, rest) = remaining.split_at(take);
        if stream.segment_open() {
            hit |= feed_fired(stream, chunk, embed, deadline, phase)?;
        } else {
            stream.feed(remaining, embed, deadline, phase)?;
            break;
        }
        remaining = rest;
    }
    stream.flush(embed, deadline, phase)?;
    // Read after the flush whatever the clip already had: a fire the flush scored
    // belongs to this clip, and leaving it queued would credit it to the next one.
    let flushed = stream.take_fires();
    Ok(ClipOutcome {
        hit: hit || flushed > 0,
        turn: stream.take_turn(),
    })
}

/// One clip's outcome: whether the stream fired on it, and the best figures the
/// decision reached while it was fed.
struct ClipOutcome {
    hit: bool,
    turn: detect::Turn,
}

impl ClipOutcome {
    /// Whether the clip produced at least one scored window: the gate marked it as
    /// speech and its speech reached a scoring stride. A clip that was not heard is
    /// a deaf measurement for a positive and a non-test for a negative.
    fn heard(&self) -> bool {
        self.turn.applied > 0
    }

    /// Refuse a positive that produced no scored window: that is a broken
    /// measurement, not a miss, so the run stops and names the clip rather than
    /// recording it as a recall failure.
    fn require_heard(&self, label: &str) -> Result<()> {
        if !self.heard() {
            bail!(
                "positive {label} produced no scored window — the measurement is deaf, not a miss"
            );
        }
        Ok(())
    }
}

/// Feed one slice and report whether it fired, whether or not the slice ran to
/// its end.
fn feed_fired(
    stream: &mut DetectionStream,
    samples: &[f32],
    embed: &mut listen::Listener,
    deadline: &Deadline,
    phase: &'static str,
) -> Result<bool> {
    let fed = stream.feed(samples, embed, deadline, phase);
    let fires = stream.take_fires();
    fed.map(|()| fires > 0)
}

/// The honesty floor: a rate the run cannot divide is an error, not a report.
///
/// The clip lists and the file feed are pinned sizes and a failed synthesis or
/// an empty feed already aborts, so what this guards is the one denominator the
/// report divides by: VAD-active speech time. A rate with no denominator is
/// never written.
fn require_measured(p: &Progress, phases: config::Phases) -> Result<()> {
    if !phases.real_audio {
        return Ok(());
    }
    let real = p
        .real
        .as_ref()
        .ok_or_else(|| anyhow!("the real-audio phase did not complete — no false-accept rate"))?;
    if !real.vad_active_hours.is_finite() || real.vad_active_hours <= 0.0 {
        bail!(
            "the real-audio phase fed a {}-file corpus but the VAD marked no speech — the \
             false-accept rate has no denominator",
            real.files_fed
        );
    }
    Ok(())
}

/// Write the report only after the whole measurement completed.
fn write_report(path: &Path, report: &Value) -> Result<()> {
    let text = serde_json::to_string_pretty(report).context("cannot serialise the report")?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("cannot create {}", parent.display()))?;
    }
    crate::measurements::write_atomic(path, |tmp| Ok(std::fs::write(tmp, text.as_bytes())?))
}

/// The progress lock, recovering from a poisoned mutex: a panic elsewhere must
/// not take the guard's own reading, or the report, down with it.
pub(crate) fn state<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The run's report, written at most once: one lock, held across the claim and
/// the write, and set only after the write succeeds — so a failed write (a full
/// disk beside the cache, say) leaves the claim free and the stop keeps watching.
#[derive(Default)]
struct Report {
    written: Mutex<bool>,
}

impl Report {
    /// `Ok(Some(report))` is the JSON this call wrote; `Ok(None)` means an
    /// earlier call had already written it; `Err` means it is not on disk, and
    /// the caller is expected to say so.
    fn write(
        &self,
        cfg: &BenchConfig,
        progress: &Mutex<Progress>,
        started: Instant,
        status: &str,
        stop: Option<&str>,
    ) -> Result<Option<Value>> {
        let mut written = state(&self.written);
        if *written {
            return Ok(None);
        }
        let report = report_json(
            &state(progress),
            status,
            started.elapsed().as_secs_f64(),
            stop,
        );
        write_report(cfg.report_path(), &report)?;
        *written = true;
        Ok(Some(report))
    }
}

/// A voiced signal whose VAD is speech throughout: the bench's own fixtures differ
/// only in when they score a window, so the audio must not differ at all.
#[cfg(test)]
pub(crate) fn speech(seconds: f64) -> Vec<f32> {
    let frames = (seconds * f64::from(listen::SAMPLE_RATE)) as usize;
    (0..frames)
        .map(|n| {
            let t = n as f32 / listen::SAMPLE_RATE as f32;
            (2.0 * std::f32::consts::PI * 220.0 * t).sin() * 0.6
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir =
            std::env::temp_dir().join(format!("mahbot-wake-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    fn test_config() -> BenchConfig {
        BenchConfig {
            mode: config::Mode::Measure,
            models: std::path::PathBuf::from("/models"),
            corpus: std::path::PathBuf::from("/corpus"),
            report: Some(std::path::PathBuf::from("/report.json")),
            cache: std::path::PathBuf::from("/cache"),
            lock: std::path::PathBuf::from("/report.lock"),
            timeout_secs: 900,
            max_rss_mib: 6_144,
            asr_body: std::path::PathBuf::from("/models/asr.gguf"),
            asr_sound: std::path::PathBuf::from("/models/asr-mmproj.gguf"),
            tts_body: std::path::PathBuf::from("/models/tts.gguf"),
            tts_sound: std::path::PathBuf::from("/models/tts-mmproj.gguf"),
            phases: config::Phases::ALL,
            voices: sets::NUM_VERIFICATION_VOICES,
            swap_growth_mib: crate::guard::MAX_SWAP_GROWTH_MIB,
            host_arm: false,
        }
    }

    fn test_voice(index: usize) -> Arc<voices::Voice> {
        Arc::new(voices::Voice {
            name: format!("voice{index:02}"),
            recording: "speech/librivox/speech-librivox-0002.wav",
            sha256: "f907f96e69eb8e680c86964f63ff570d2c24458beacd7d94520c44b2a5c10868",
            offset_secs: 11.4,
            secs: 15.0,
            wav: std::path::PathBuf::from("/cache/voice.wav"),
        })
    }

    fn test_selection(count: usize) -> voices::Selection {
        let voices: Vec<Arc<voices::Voice>> = (1..=count).map(test_voice).collect();
        let similarity = (0..voices.len())
            .flat_map(|a| (a + 1..voices.len()).map(move |b| (a, b, 0.5)))
            .collect();
        voices::Selection {
            voices,
            replacements: Vec::new(),
            similarity,
            spans: Vec::new(),
        }
    }

    /// One negative row for `voice`, with `fired` split over the categories.
    fn test_negatives(voice: &str) -> VoiceNegatives {
        VoiceNegatives {
            voice: voice.to_string(),
            fired: [2, 1, 0],
            of: [
                sets::CONFUSABLE_CLIPS,
                sets::UNRELATED_CLIPS,
                sets::PHRASE_IN_PASSING_CLIPS,
            ],
            fired_labels: vec![format!("{voice}/confusable_s800")],
            untested: 0,
        }
    }

    fn test_positives(voice: &str) -> VoicePositives {
        VoicePositives {
            voice: voice.to_string(),
            detected: 40,
            of: sets::POSITIVE_CLIPS,
            missed: Vec::new(),
        }
    }

    /// The clip sets are measured ungrouped: both phases take their stream from
    /// `warm_stream`, so a phase that switched to the grouped path — or a change to
    /// the helper — would move a decision at a group boundary and fail here. The
    /// sweep's own stream is the one that groups.
    #[test]
    fn a_clip_set_stream_is_ungrouped() {
        let enrollment = enrolment();
        assert_eq!(warm_stream(&enrollment).group(), 1);
        assert_eq!(DetectionStream::grouped(enrollment).group(), listen::GROUP);
    }

    fn enrolment() -> crate::wake::Enrollment {
        use crate::wake::{Calibration, Enrollment};
        let utterances = vec![vec![1.0f32, 0.0]; crate::wake::MIN_ENROLLMENT_UTTERANCES];
        Enrollment::build("wake".into(), &utterances, Calibration::default(), &[])
            .expect("an enrolment of identical utterances")
    }

    /// A report names every missed positive with the bar it failed to clear, the
    /// figures of the window that reached the best sum, and whether it was the bare
    /// phrase or the phrase plus a command.
    #[test]
    fn a_report_carries_each_missed_positive_with_its_figures() {
        let mut positives = vec![test_positives(voices::ENROLLED)];
        positives[0].missed = vec![Miss {
            label: "heldout_wake_s3032".into(),
            kind: PositiveKind::Bare,
            turn: detect::Turn {
                applied: 5,
                vetoed: 2,
                best_rolling_sum: 0.8845,
                bar: 1.056,
                best_cosine: 0.8797,
                best_negative_cosine: 0.8123,
            },
        }];
        let progress = Progress {
            recall: Some(Recall { voices: positives }),
            ..Progress::default()
        };
        let report = report_json(&progress, "complete", 1.0, None);
        let miss = &report["recognition"]["voices"][0]["missed"][0];
        assert_eq!(miss["label"], "heldout_wake_s3032");
        assert_eq!(miss["kind"], "bare");
        assert_eq!(miss["applied"], 5);
        assert_eq!(miss["vetoed"], 2);
        assert!((miss["bar"].as_f64().expect("a bar") - 1.056).abs() < 1e-6);
        assert!((miss["best_rolling_sum"].as_f64().expect("a sum") - 0.8845).abs() < 1e-6);
        assert!((miss["best_cosine"].as_f64().expect("a cosine") - 0.8797).abs() < 1e-6);
        assert!(
            (miss["best_negative_cosine"]
                .as_f64()
                .expect("an anti cosine")
                - 0.8123)
                .abs()
                < 1e-6
        );
    }

    /// A positive is classified by the tag its label carries, not by its position in
    /// the request list; a label with neither tag is refused.
    #[test]
    fn a_positive_is_classified_by_its_label_tag() {
        assert_eq!(
            PositiveKind::of("enrolled/heldout_wake_s3032"),
            Some(PositiveKind::Bare)
        );
        assert_eq!(
            PositiveKind::of("enrolled/command_other_s3106"),
            Some(PositiveKind::PhrasePlusCommand)
        );
        assert_eq!(PositiveKind::of("enrolled/unknown_s1"), None);
    }

    /// A negative the gate never marked as speech is counted as untested, per voice
    /// and on the non-speech stream, in the report and on the console.
    #[test]
    fn an_untested_negative_is_counted_not_read_as_a_refusal() {
        let mut negatives = test_negatives(voices::ENROLLED);
        negatives.untested = 2;
        let progress = Progress {
            non_phrase: Some(NonPhrase {
                voices: vec![negatives],
                non_speech: NonSpeech {
                    fired: 0,
                    of: sets::NON_SPEECH_CLIPS,
                    fired_labels: Vec::new(),
                    untested: 3,
                },
            }),
            ..Progress::default()
        };
        let report = report_json(&progress, "complete", 1.0, None);
        let cells = &report["false_reactions"]["non_phrase_set"];
        assert_eq!(cells["speech"]["voices"][0]["untested"], 2);
        assert_eq!(cells["non_speech"]["untested"], 3);
        let lines = record::lines(&report);
        assert!(
            lines
                .iter()
                .any(|line| line.contains("negatives enrolled") && line.contains("2 untested")),
            "{lines:#?}"
        );
        assert!(
            lines
                .iter()
                .any(|line| line.contains("non-speech") && line.contains("3 untested")),
            "{lines:#?}"
        );
        // The record file carries the caveat too: its "0 of 17" is 0 fires over the
        // clips the gate tested, not seventeen tested refusals.
        assert!(
            record::block(&report).contains("| non-speech | 0/17 (0.0 %) · 3 untested |"),
            "{}",
            record::block(&report)
        );
    }

    /// A clip's outcome carries the turn its windows built, and the run refuses one
    /// that scored no window: that is a deaf measurement, not a recall miss, while a
    /// clip that was heard and still missed is a measured miss.
    #[test]
    fn a_clip_with_no_scored_window_is_refused_not_recorded_as_a_miss() {
        let deaf = ClipOutcome {
            hit: false,
            turn: detect::Turn::default(),
        };
        assert!(!deaf.heard());
        assert!(
            deaf.require_heard("silent").is_err(),
            "a clip that was never heard must stop the run"
        );

        let missed = ClipOutcome {
            hit: false,
            turn: detect::Turn {
                applied: 2,
                ..detect::Turn::default()
            },
        };
        assert!(missed.heard());
        assert!(
            missed.require_heard("missed").is_ok(),
            "a heard clip that missed is a measured miss"
        );
    }

    /// A run stopped before a phase measured anything must not carry that
    /// phase's rate at all — an absent section, never a null or a zero.
    #[test]
    fn an_aborted_run_omits_the_phases_it_did_not_measure() {
        let report = report_json(&Progress::default(), "aborted", 1.0, Some("synthesis"));
        assert_eq!(report["status"], "aborted");
        assert_eq!(report["aborted_in"], "synthesis");
        assert!(report.get("recognition").is_none());
        assert!(report.get("false_reactions").is_none());
        assert_no_null_rates(&report, "$");
    }

    /// Measured phases carry finite rates, and no key named `...rate...` is
    /// ever null.
    #[test]
    fn a_measured_run_carries_finite_rates() {
        let progress = Progress {
            voices: Some(test_selection(2)),
            recall: Some(Recall {
                voices: vec![test_positives("enrolled"), test_positives("voice01")],
            }),
            non_phrase: Some(NonPhrase {
                voices: vec![test_negatives("enrolled"), test_negatives("voice01")],
                non_speech: NonSpeech {
                    fired: 0,
                    of: sets::NON_SPEECH_CLIPS,
                    fired_labels: Vec::new(),
                    untested: 0,
                },
            }),
            ..Progress::default()
        };
        let report = report_json(&progress, "complete", 1.0, None);
        assert_eq!(report["recognition"]["rate"], 0.8);
        assert_eq!(
            report["false_reactions"]["non_phrase_set"]["speech"]["rate"],
            3.0 / 104.0
        );
        assert_eq!(
            report["false_reactions"]["non_phrase_set"]["non_speech"]["rate"],
            0.0
        );
        assert_no_null_rates(&report, "$");
    }

    /// The report's invariant: one row per voice, each over its own clips, and a
    /// pooled figure that is labelled as pooled instead of being read as that many
    /// independent trials. The set size and the population the overall divides are
    /// different things, and both are stated.
    #[test]
    fn the_report_states_one_row_per_voice_and_its_pooled_population() {
        let mut positives = vec![test_positives("enrolled")];
        positives.extend((1..=2).map(|i| test_positives(&format!("voice{i:02}"))));
        let mut negatives = vec![test_negatives("enrolled")];
        negatives.extend((1..=2).map(|i| test_negatives(&format!("voice{i:02}"))));
        let progress = Progress {
            voices: Some(test_selection(2)),
            recall: Some(Recall { voices: positives }),
            non_phrase: Some(NonPhrase {
                voices: negatives,
                non_speech: NonSpeech {
                    fired: 0,
                    of: sets::NON_SPEECH_CLIPS,
                    fired_labels: Vec::new(),
                    untested: 0,
                },
            }),
            ..Progress::default()
        };
        let report = report_json(&progress, "complete", 1.0, None);
        let speech = &report["false_reactions"]["non_phrase_set"]["speech"];
        let rows = speech["voices"].as_array().expect("rows");
        assert_eq!(rows.len(), 3, "enrolled plus two clones");
        for row in rows {
            assert_eq!(row["of"], sets::SPEECH_NEGATIVE_CLIPS);
            assert!(row.get("fired").is_some(), "{row}");
        }
        assert_eq!(speech["of"], 3 * sets::SPEECH_NEGATIVE_CLIPS);
        assert_eq!(speech["false_reactions"], 3 * 3);
        // The set size is what this run measured, and the population the overall
        // divides is stated beside it.
        let set = &report["false_reactions"]["non_phrase_set"]["set"];
        assert_eq!(
            set["clips"],
            3 * sets::SPEECH_NEGATIVE_CLIPS + sets::NON_SPEECH_CLIPS
        );
        assert_eq!(set["voices"], 3);
        assert_eq!(report["recognition"]["of"], 3 * sets::POSITIVE_CLIPS);
    }

    /// The measurement aids are a classification, not a different report: a run
    /// that measures a subset of the phases, a short voice set, or a bound larger
    /// than the defaults is `screened` — the status the record gate and the console
    /// both read, even when the run measured everything.
    #[test]
    fn a_run_that_prices_a_candidate_is_screened() {
        let benchmark = test_config();
        assert_eq!(
            classify(&benchmark.screened_reasons(), &Ok(()), None, "inputs").0,
            "complete"
        );

        let mut subset = test_config();
        subset.phases = config::Phases {
            recall: true,
            non_phrase: true,
            real_audio: false,
        };
        assert_eq!(
            classify(&subset.screened_reasons(), &Ok(()), None, "inputs").0,
            "screened",
            "a subset of the phases is a candidate point"
        );

        let mut short = test_config();
        short.voices = 3;
        assert_eq!(
            classify(&short.screened_reasons(), &Ok(()), None, "inputs").0,
            "screened",
            "a subset of the voices is a screening run"
        );

        let mut raised = test_config();
        raised.timeout_secs = crate::guard::DEFAULT_TIMEOUT_SECS + 1;
        assert_eq!(
            classify(&raised.screened_reasons(), &Ok(()), None, "inputs").0,
            "screened",
            "a run given a larger stall bound produces no recorded measurement"
        );

        // The bench has no processor record, so a take that ran on the processor is screened
        // with that one reason alone: the status is what keeps it from writing a record.
        assert_eq!(
            classify(&[crate::run::NO_PROCESSOR_RECORD], &Ok(()), None, "inputs").0,
            "screened",
            "a take with no record for its device writes nothing"
        );

        let error = anyhow!("no denominator");
        let (status, stop) = classify(
            &benchmark.screened_reasons(),
            &Ok(()),
            Some(&error),
            "real audio",
        );
        assert_eq!(status, "incomplete");
        assert_eq!(stop.expect("named").0, "real audio");
    }

    /// The real-audio phase is independent of the synthetic set: a run that took
    /// only the real audio still states its false accepts, in the JSON and not
    /// only on the console.
    #[test]
    fn a_real_audio_only_run_states_its_false_accepts() {
        let progress = Progress {
            real: Some(measured_real(1.066, 0.807)),
            ..Progress::default()
        };
        let report = report_json(&progress, "screened", 1.0, None);
        assert!(
            report["false_reactions"].get("non_phrase_set").is_none(),
            "{report}"
        );
        assert_eq!(report["false_reactions"]["real_audio"]["fa"]["events"], 2);
        assert_eq!(
            report["false_reactions"]["real_audio"]["fa"]["fa_per_hour_vad_active"],
            2.0 / 0.807
        );
        // A section that did not run leaves no section behind: the recognition side
        // is absent, and the real-audio feed states the hours it measured.
        assert!(report.get("recognition").is_none(), "{report}");
        assert!(
            report["false_reactions"]["real_audio"]["feed"]
                .get("audio_hours_fed")
                .is_some()
        );
        assert_no_null_rates(&report, "$");
    }

    /// A figure the report does not carry is named as unavailable, in the same
    /// words every row uses — never printed as a zero the run did not measure.
    #[test]
    fn a_figure_the_report_lacks_is_named_not_zeroed() {
        let body = record::block(&json!({}));
        let inputs = record::record_inputs(&test_config(), &json!({}));
        for role in ["ASR body", "ASR sound", "TTS body", "TTS sound"] {
            assert!(
                inputs.contains(&format!("- {role}: {}", record::UNAVAILABLE)),
                "the {role} pin does not name its absence:\n{inputs}"
            );
        }
        for row in [
            "negatives",
            "negative overall (pooled speech)",
            "non-speech",
            "positives (pooled)",
            "false accepts",
            "derived point",
            "wall clock",
            "peak resident",
            "peak resident (GPU)",
        ] {
            assert!(
                body.contains(&format!("| {row} | {} |", record::UNAVAILABLE)),
                "the {row} row does not name its missing figure:\n{body}"
            );
        }
    }

    /// A resolved input set: four pins with a byte count and a digest, so the
    /// record's provenance block has the figures a real run states.
    fn test_inputs() -> config::Inputs {
        let pin = |name: &str| config::Pin {
            path: std::path::PathBuf::from(format!("/models/{name}")),
            bytes: 1,
            sha256: "00".into(),
        };
        config::Inputs {
            asr_body: pin("asr.gguf"),
            asr_sound: pin("asr-mmproj.gguf"),
            tts_body: pin("tts.gguf"),
            tts_sound: pin("tts-mmproj.gguf"),
        }
    }

    /// The plan is the corpus: every clip the synthetic side renders is a request,
    /// its labels are unique — so a missed or fired list names one clip — and a
    /// phase the run does not take asks the corpus for nothing.
    #[test]
    fn the_plan_is_the_whole_corpus_and_its_labels_are_unique() {
        let speakers = test_selection(sets::NUM_VERIFICATION_VOICES).speakers();
        let plan = audio::plan(&speakers, config::Phases::ALL);
        assert_eq!(plan.len(), 1_956, "the corpus the module doc states");
        let mut labels: Vec<String> = plan.iter().map(audio::Request::label).collect();
        let planned = labels.len();
        labels.sort();
        labels.dedup();
        assert_eq!(labels.len(), planned, "two requests share a label");
        // The probes a screening run asks each voice for, on top of enrolment.
        let probes: Vec<&str> = audio::probe_requests(&Speaker::Enrolled)
            .iter()
            .map(|request| request.text)
            .collect();
        // A screening run asks for the phases it reads, not the whole corpus.
        let recall_only = audio::plan(
            &speakers,
            config::Phases {
                recall: true,
                non_phrase: false,
                real_audio: false,
            },
        );
        assert_eq!(
            recall_only.len(),
            audio::enrolment_requests().len()
                + sets::SPEECH_VOICES * (probes.len() + sets::POSITIVE_CLIPS)
        );
    }

    /// One voice's negatives land in the category their row reports them under: the
    /// per-category percentages divide those counts, so a category that lost a band
    /// would move a row without moving the overall.
    #[test]
    fn one_voice_gets_the_pinned_clip_counts() {
        let mut categories = [0usize; 3];
        for (category, _) in audio::negative_requests(&Speaker::Enrolled) {
            categories[category.index()] += 1;
        }
        assert_eq!(
            categories,
            [
                sets::CONFUSABLE_CLIPS,
                sets::UNRELATED_CLIPS,
                sets::PHRASE_IN_PASSING_CLIPS
            ]
        );
    }

    /// A measurement never renders: the corpus build is the only writer, and the
    /// sweep is what keeps a superseded corpus from accumulating. It removes the
    /// entries any recorded generation claimed — clips and span cuts alike — and this
    /// one did not produce: never an entry no build of this cache claimed, and never a
    /// half-written one. A generation whose entries could not be removed stays
    /// recorded for the next build.
    #[test]
    fn the_sweep_removes_only_the_corpus_a_recorded_build_replaced() {
        let dir = std::env::temp_dir().join(format!(
            "mahbot-wake-sweep-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let live = "a".repeat(64);
        let dead = "b".repeat(64);
        let replaced = "e".repeat(64);
        let foreign = "d".repeat(64);
        let span = "voice-0123456789abcdef-11.40-15.00-16000.wav".to_string();
        let stale_span = "voice-fedcba9876543210-2.60-15.00-16000.wav".to_string();
        let torn = format!("{}.tmp-999999", "c".repeat(64));
        for name in [
            &live,
            &dead,
            &replaced,
            &foreign,
            &span,
            &stale_span,
            &torn,
            "notes.txt",
        ] {
            std::fs::write(dir.join(name), b"x").expect("a temp file");
        }

        let produced = std::collections::HashSet::from([live.clone(), span.clone()]);
        // Two recorded generations: the corpus this build replaces is claimed by both.
        let records = audio::Records::from([
            (
                "gen-1".to_string(),
                std::collections::HashSet::from([
                    live.clone(),
                    dead.clone(),
                    span.clone(),
                    stale_span.clone(),
                ]),
            ),
            (
                "gen-2".to_string(),
                std::collections::HashSet::from([replaced.clone()]),
            ),
        ]);

        let (removed, survivors) = audio::sweep(&dir, &produced, &records);

        assert_eq!(
            removed,
            Some(3),
            "the replaced clip, the stale span and the other generation's clip go"
        );
        assert!(
            survivors.is_empty(),
            "every entry was reclaimed: {survivors:?}"
        );
        assert!(dir.join(&live).exists(), "the generation stays");
        assert!(dir.join(&span).exists(), "its span stays");
        assert!(!dir.join(&dead).exists(), "a replaced clip goes");
        assert!(
            !dir.join(&replaced).exists(),
            "another generation's clip goes"
        );
        assert!(!dir.join(&stale_span).exists(), "a stale span goes");
        assert!(
            dir.join(&foreign).exists(),
            "a clip no recorded build claimed is kept"
        );
        assert!(dir.join(&torn).exists(), "a half-written entry is not ours");
        assert!(dir.join("notes.txt").exists(), "an unrelated file stays");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A measured run of all eleven voices, as the report writer sees it: one row
    /// per voice on each side, the corpus entirely reused, and a generation whose
    /// build is in the manifest.
    fn eleven_voice_progress() -> Progress {
        let mut positives = vec![test_positives(voices::ENROLLED)];
        let mut negatives = vec![test_negatives(voices::ENROLLED)];
        for index in 1..=sets::NUM_VERIFICATION_VOICES {
            positives.push(test_positives(&format!("voice{index:02}")));
            negatives.push(test_negatives(&format!("voice{index:02}")));
        }
        Progress {
            inputs: Some(test_inputs()),
            voices: Some(test_selection(sets::NUM_VERIFICATION_VOICES)),
            recall: Some(Recall { voices: positives }),
            non_phrase: Some(NonPhrase {
                voices: negatives,
                non_speech: NonSpeech {
                    fired: 1,
                    of: sets::NON_SPEECH_CLIPS,
                    fired_labels: vec!["non-speech/pink_noise_s42".into()],
                    untested: 0,
                },
            }),
            real: Some(measured_real(1.066, 0.807)),
            calibration: Some(wake::Calibration::default()),
            synthesis: audio::SynthStats {
                reads: 1_956,
                cache_hits: 1_956,
                synth_secs: 0.0,
            },
            corpus_clips: Some(1_956),
            ..Progress::default()
        }
    }

    /// The console a completed run prints states both pooled overalls, one line per
    /// voice on each side and the non-speech line — the surfaces the record's own
    /// table cannot vouch for.
    #[test]
    fn the_console_states_both_pooled_overalls_and_every_voice() {
        let report = report_json(&eleven_voice_progress(), "complete", 287.9, None);
        let lines = record::lines(&report);
        assert!(
            !lines.iter().any(|line| line.contains(record::UNAVAILABLE)),
            "{lines:#?}"
        );
        let pooled = |side: &str| {
            lines
                .iter()
                .find(|line| line.contains(&format!("{side} pooled")))
                .unwrap_or_else(|| panic!("no pooled {side} line: {lines:#?}"))
                .clone()
        };
        let negatives = pooled("negatives");
        assert!(
            negatives.contains("33/1144 (2.9 %) — pooled over 104 clips"),
            "{negatives}"
        );
        let positives = pooled("positives");
        assert!(
            positives.contains("440/550 (80.0 %) — pooled over 50 clips"),
            "{positives}"
        );
        let rows = |side: &str| {
            lines
                .iter()
                .filter(|line| {
                    line.starts_with(&format!("[wake-word] {side} ")) && !line.contains(" pooled")
                })
                .count()
        };
        assert_eq!(rows("negatives"), sets::SPEECH_VOICES, "{lines:#?}");
        assert_eq!(rows("positives"), sets::SPEECH_VOICES, "{lines:#?}");
        assert!(
            lines
                .iter()
                .any(|line| line.contains("non-speech: 1/17 (5.9 %) in a stream of its own")),
            "{lines:#?}"
        );
        // A complete run states what its figures are and are not, beside the summary.
        for limit in record::LIMITS {
            assert!(
                lines
                    .iter()
                    .any(|line| line == &format!("[wake-word] limit: {limit}")),
                "the complete run does not state `{limit}`: {lines:#?}"
            );
        }
    }

    /// A run that stopped before it finished says nothing about limits: its numbers
    /// are not the benchmark's, and the console does not claim they are read under
    /// the same properties.
    #[test]
    fn a_stopped_run_prints_no_limits() {
        let report = report_json(&eleven_voice_progress(), "aborted", 12.0, Some("recall"));
        assert!(
            !record::lines(&report)
                .iter()
                .any(|line| line.contains("limit:")),
            "a stopped run claimed limits"
        );
    }

    /// The same writer over a measured report states every figure: the
    /// unavailable words appear only where the report has no number.
    #[test]
    fn a_measured_report_states_every_figure() {
        let progress = eleven_voice_progress();
        let report = report_json(&progress, "complete", 287.9, None);
        let body = record::block(&report);
        assert!(!body.contains(record::UNAVAILABLE), "{body}");
        assert!(body.contains("| corpus | 1956 clips |"), "{body}");
        assert!(
            body.contains("| negatives | 1161 clips · 1144 speech · 11 voices · 17 non-speech |"),
            "{body}"
        );
        assert!(
            body.contains("| negative overall (pooled speech) | 33/1144 (2.9 %) |"),
            "{body}"
        );
        assert!(body.contains("| non-speech | 1/17 (5.9 %) |"), "{body}");
        assert!(
            body.contains("| positives (pooled) | 440/550 (80.0 %) |"),
            "{body}"
        );
        // One row per voice on each side, with its own denominators, and the
        // pooled row below them. The pooled row's label states the pooling and the
        // per-voice count; no sentence follows the table.
        assert!(
            !body.contains("Negatives by voice") && !body.contains("Positives by voice"),
            "{body}"
        );
        // Each table is set off by a blank line: without one, GFM swallows the voice
        // table's header and rule into the metric table above and truncates every row.
        assert!(
            body.contains("\n\n| voice | phonetic near-misses"),
            "the voice table is not set off from the metric table:\n{body}"
        );
        assert!(
            body.contains("\n\n| voice | detected"),
            "the positive table is not set off from the negative one:\n{body}"
        );
        assert!(
            body.contains(
                "| enrolled | 2/56 (3.6 %) | 1/40 (2.5 %) | 0/8 (0.0 %) | 3/104 (2.9 %) |"
            ),
            "{body}"
        );
        // Each voice's recording and span is stated once, in the provenance block.
        let inputs = record::record_inputs(&test_config(), &report);
        assert!(
            inputs.contains(
                "- voice01: `speech/librivox/speech-librivox-0002.wav` · 11.40 s + 15.00 s · \
                 sha256 f907f96e69eb8e680c86964f63ff570d2c24458beacd7d94520c44b2a5c10868"
            ),
            "{inputs}"
        );
        assert!(
            body.contains("| pooled over 11 voices · 104 clips each | 22/616 (3.6 %)"),
            "{body}"
        );
        assert!(
            body.contains("| pooled over 11 voices · 50 clips each | 440 | 550 | 80.0 % |"),
            "{body}"
        );
        assert!(
            body.contains(&format!(
                "| false accepts | 2 events · {:.4}/h over VAD-active speech (0.807 h)",
                2.0 / 0.807
            )),
            "{body}"
        );
        assert!(
            body.contains("| peak resident | ") && body.contains("| wall clock | 287.9 s |"),
            "{body}"
        );
        // The GPU half of the memory pair is not measured: the cell is the status
        // token, not a zero, not the system figure and not a sentence.
        assert!(
            body.contains(&format!(
                "| peak resident (GPU) | {} |",
                crate::report::NOT_MEASURED
            )),
            "{body}"
        );
        // The record is tables and the provenance block: the method prose, the
        // definitions, the witness sentence and the corpus's own cost stay on the
        // console.
        for prose in [
            "**What these numbers are.**",
            "**The voices.**",
            "**The set.**",
            "**The check.**",
            "The witness that the clone voices did not collapse",
            "The voices were selected by walking",
            "| corpus build",
            "| corpus cache",
            "clip reads reused",
            "Peak resident is the resident set",
            "One complete run",
            "in a stream of their own",
            "silence and noise, measured apart",
            "not 1144 independent",
            "not 550 independent",
        ] {
            assert!(
                !body.contains(prose),
                "the record carries `{prose}`:\n{body}"
            );
        }
        assert!(!body.contains("| recall |"), "{body}");
    }

    fn assert_no_null_rates(value: &Value, path: &str) {
        match value {
            Value::Object(map) => {
                for (key, child) in map {
                    let here = format!("{path}.{key}");
                    if key.contains("rate") || key.starts_with("fa_per_hour") {
                        assert!(!child.is_null(), "{here} is null");
                        assert!(
                            child.as_f64().is_some_and(f64::is_finite),
                            "{here} is not a finite number"
                        );
                    }
                    assert_no_null_rates(child, &here);
                }
            }
            Value::Array(items) => {
                for (index, child) in items.iter().enumerate() {
                    assert_no_null_rates(child, &format!("{path}[{index}]"));
                }
            }
            _ => {}
        }
    }

    #[test]
    fn a_report_is_written_atomically_and_parses_back() {
        let dir = temp_dir("report");
        let path = dir.join("wake_word_report.json");
        let report = json!({"benchmark": "wake_word", "rate": 0.5});

        write_report(&path, &report).expect("write");
        let text = std::fs::read_to_string(&path).expect("read");
        assert_eq!(serde_json::from_str::<Value>(&text).expect("parse"), report);

        let entries: Vec<String> = std::fs::read_dir(&dir)
            .expect("dir")
            .map(|entry| {
                entry
                    .expect("an entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        assert_eq!(
            entries,
            ["wake_word_report.json"],
            "the write left something besides the report"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A measured real-audio phase with the given denominators.
    fn measured_real(audio_hours: f64, vad_active_hours: f64) -> real_audio::RealAudio {
        real_audio::RealAudio {
            files_fed: 33,
            audio_hours,
            speech_hours: audio_hours,
            vad_active_hours,
            wall_secs: 1.0,
            events: 2,
            cut: None,
            failures: Vec::new(),
        }
    }

    /// A write that fails must leave the claim free: the stop keeps watching and
    /// the report can still be written later. A path whose parent is a file is
    /// the cheapest way to make the write fail.
    #[test]
    fn a_failed_write_does_not_spend_the_claim() {
        let dir = temp_dir("report-retry");
        let mut cfg = test_config();
        let progress = Mutex::new(Progress::default());
        let report = Report::default();
        let started = Instant::now();

        let blocker = dir.join("blocker");
        std::fs::write(&blocker, b"x").expect("write the blocker");
        cfg.report = Some(blocker.join("wake_word_report.json"));
        assert!(
            report
                .write(&cfg, &progress, started, "aborted", Some("recall"))
                .is_err(),
            "the write must fail"
        );
        assert!(
            !*state(&report.written),
            "a failed write must not spend the claim"
        );

        cfg.report = Some(dir.join("wake_word_report.json"));
        report
            .write(&cfg, &progress, started, "aborted", Some("recall"))
            .expect("the retry writes");
        assert!(cfg.report_path().exists());
        let text = std::fs::read_to_string(cfg.report_path()).expect("read");
        assert_eq!(
            serde_json::from_str::<Value>(&text).expect("parse")["status"],
            "aborted"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A real-audio phase the guard stopped still carries what the stream
    /// measured, and says it was cut and why.
    #[test]
    fn a_cut_real_audio_phase_reports_partial_with_its_reason() {
        let mut real = measured_real(1.0, 0.5);
        real.cut = Some("the `real audio` phase exceeded the 60 s stop".into());
        let json = real.json();
        assert_eq!(json["status"], "partial");
        assert_eq!(
            json["feed"]["cut"],
            "the `real audio` phase exceeded the 60 s stop"
        );
        assert_eq!(json["feed"]["files_fed"], 33);
        assert_eq!(json["fa"]["fa_per_hour_vad_active"], 4.0);

        let ran = measured_real(1.0, 0.5).json();
        assert_eq!(ran["status"], "ran");
        assert!(ran["feed"]["cut"].is_null());
    }

    #[test]
    fn a_run_that_measured_no_speech_is_refused() {
        assert!(require_measured(&Progress::default(), config::Phases::ALL).is_err());
        let no_speech = Progress {
            real: Some(measured_real(1.0, 0.0)),
            ..Progress::default()
        };
        assert!(require_measured(&no_speech, config::Phases::ALL).is_err());
        let measured = Progress {
            real: Some(measured_real(1.0, 0.5)),
            ..Progress::default()
        };
        assert!(require_measured(&measured, config::Phases::ALL).is_ok());
    }

    /// A rate whose denominator measured no time is absent, never null.
    #[test]
    fn a_degenerate_false_accept_rate_is_omitted() {
        let fa = measured_real(0.0, 0.0).json();
        let fa = &fa["fa"];
        assert!(fa.get("fa_per_hour_audio").is_none(), "{fa}");
        assert!(fa.get("fa_per_hour_vad_active").is_none(), "{fa}");
        assert_eq!(fa["events"], 2);
        let note = fa["omitted"].as_str().expect("a reason is stated");
        assert!(note.contains("fa_per_hour_vad_active"), "{note}");
        assert_no_null_rates(fa, "$.false_reactions.real_audio.fa");

        let fa = measured_real(1.0, 0.5).json();
        assert_eq!(fa["fa"]["fa_per_hour_audio"], 2.0);
        assert_eq!(fa["fa"]["fa_per_hour_vad_active"], 4.0);
    }

    #[test]
    fn an_intolerable_enrolment_is_refused() {
        assert!(consistency(&[]).is_err());
        assert!(consistency(&vec![vec![1.0f32, 0.0]; 4]).is_err());
    }
}
