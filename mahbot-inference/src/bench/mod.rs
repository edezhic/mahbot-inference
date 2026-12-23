// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod audio;
pub mod build;
pub(crate) mod config;
mod detect;
mod real_audio;
mod record;
mod sets;
mod voices;

pub(crate) use detect::DetectionStream;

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

pub fn exit_code(error: &anyhow::Error) -> i32 {
    if error.is::<config::Refused>() { 2 } else { 1 }
}

pub fn run() -> Result<()> {
    let started = Instant::now();
    let file = crate::measurements::Record::WakeWordBench;
    let asked = resolve_device("[wake-word] ")?;
    if asked == crate::device::Asked::Cpu {
        file.reclaim();
    } else {
        file.prepare()?;
    }
    let cfg = BenchConfig::from_env(config::Mode::Measure)?;
    measurements::sweep_beside(cfg.report_path());
    let _lock = RunLock::acquire(&cfg.lock)?;
    let deadline = Deadline::new(cfg.timeout_secs);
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
    let mut screened = cfg.screened_reasons();
    if asked == crate::device::Asked::Cpu {
        screened.push(crate::run::NO_PROCESSOR_RECORD);
    }
    for reason in &screened {
        eprintln!("[wake-word] screened: {reason}");
    }
    let said = screened.len();

    let measured = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        measure(&cfg, &deadline, ceiling, &progress)
    }))
    .unwrap_or_else(|payload| Err(crate::device::stopped(payload.as_ref())));
    let unmeasured = match &measured {
        Ok(()) => require_measured(&state(&progress), cfg.phases).err(),
        Err(_) => None,
    };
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
        if error.downcast_ref::<Abort>().is_some() {
            std::process::exit(EXIT_STOPPED);
        }
        return Err(error);
    }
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
    let Some(written) = written else {
        eprintln!(
            "[wake-word] the guard thread wrote the report {} before the measurement returned",
            cfg.report_path().display()
        );
        std::process::exit(EXIT_STOPPED);
    };
    record::console(&written);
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
        for reason in &screened[said..] {
            eprintln!("[wake-word] screened: {reason}");
        }
        eprintln!("[wake-word] screened run — no record is written");
    }
    Ok(())
}

const COMPLETE: &str = "complete";

const GPU_UNMEASURED: &str = "the resident set cannot see pages allocated for the GPU";

fn resolve_device(prefix: &str) -> Result<crate::device::Asked> {
    crate::device::resolve(prefix)
        .map_err(|message| config::Refused::new(anyhow!("{message}")).into())
}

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

fn rate(numerator: usize, denominator: usize) -> f64 {
    numerator as f64 / denominator as f64
}

pub(crate) struct Progress {
    current: &'static str,
    inputs: Option<config::Inputs>,
    calibration: Option<wake::Calibration>,
    voices: Option<voices::Selection>,
    recall: Option<Recall>,
    non_phrase: Option<NonPhrase>,
    real: Option<real_audio::RealAudio>,
    synthesis: audio::SynthStats,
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

struct Recall {
    voices: Vec<VoicePositives>,
}

impl Recall {
    fn pooled(&self) -> (usize, usize) {
        self.voices.iter().fold((0, 0), |(detected, of), row| {
            (detected + row.detected, of + row.of)
        })
    }

    fn clips_per_voice(&self) -> Option<usize> {
        self.voices.first().map(|row| row.of)
    }
}

struct VoicePositives {
    voice: String,
    detected: usize,
    of: usize,
    missed: Vec<Miss>,
}

struct Miss {
    label: String,
    kind: PositiveKind,
    turn: detect::Turn,
}

#[derive(Debug, PartialEq, Eq)]
enum PositiveKind {
    Bare,
    PhrasePlusCommand,
}

impl PositiveKind {
    fn of(label: &str) -> Option<Self> {
        if label.contains(sets::HELD_OUT_WAKE_TAG) {
            Some(Self::Bare)
        } else if label.contains(sets::COMMAND_PLUS_SPEECH_TAG) {
            Some(Self::PhrasePlusCommand)
        } else {
            None
        }
    }

    const fn key(&self) -> &'static str {
        match self {
            Self::Bare => "bare",
            Self::PhrasePlusCommand => "phrase+command",
        }
    }
}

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

struct VoiceNegatives {
    voice: String,
    fired: [usize; 3],
    of: [usize; 3],
    fired_labels: Vec<String>,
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

struct NonSpeech {
    fired: usize,
    of: usize,
    fired_labels: Vec<String>,
    untested: usize,
}

fn phase<T>(
    progress: &Arc<Mutex<Progress>>,
    name: &'static str,
    work: impl FnOnce() -> Result<T>,
) -> Result<T> {
    state(progress).current = name;
    work()
}

fn open_pairs(cfg: &BenchConfig) -> Result<(Arc<Pair>, Arc<Pair>)> {
    let asr = Arc::new(
        Pair::open(&cfg.asr_body, &cfg.asr_sound).context("cannot open the recognition pair")?,
    );
    let tts = Arc::new(
        Pair::open(&cfg.tts_body, &cfg.tts_sound).context("cannot open the synthesis pair")?,
    );
    Ok((asr, tts))
}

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

fn measure(
    cfg: &BenchConfig,
    deadline: &Deadline,
    ceiling: MemoryCeiling,
    progress: &Arc<Mutex<Progress>>,
) -> Result<()> {
    prepare_cache()?;
    let inputs = phase(progress, "inputs", || {
        deadline.check("inputs")?;
        let inputs = config::pin_inputs(cfg)?;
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
    let generation = inputs.synthesis_hash();
    audio::read_build_manifest(&cfg.cache, &generation)?;
    state(progress).inputs = Some(inputs);

    let synthetic = cfg.phases.recall || cfg.phases.non_phrase;
    state(progress).current = "corpus pre-flight";
    synth.require_corpus(
        &audio::enrolment_requests(),
        "the enrolment and its calibration pool",
    )?;
    if synthetic {
        synth.require_corpus(
            &audio::probe_requests(&Speaker::Enrolled),
            "the enrolled voice's intelligibility probes",
        )?;
        let records = audio::read_build_keys(&cfg.cache)?;
        voices::require_spans(&cfg.cache, records.get(&generation))?;
    }

    let (enrollment, stats) = phase(progress, "enrolment", || {
        deadline.check("enrolment")?;
        ceiling.check("enrolment")?;
        enroll(&mut synth, &mut listener)
    })?;
    let calibration = enrollment.calibration.clone();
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
    if synthetic {
        state(progress).current = "corpus pre-flight";
        let plan = audio::plan(&speakers, cfg.phases);
        synth.require_corpus(&plan, "the measured set")?;
        state(progress).corpus_clips = Some(plan.len());
    }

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

    drop(listener);
    drop(synth);

    if !cfg.phases.real_audio {
        return Ok(());
    }
    phase(progress, "real audio", || {
        deadline.check("real audio")?;
        ceiling.check("real audio")?;
        let cut = real_audio::run(cfg, &asr, &enrollment, deadline, ceiling);
        if !cut.audio.failures.is_empty() {
            eprintln!("[wake-word] real audio: {}", cut.audio.failures.join("; "));
        }
        state(progress).real = Some(cut.audio);
        match cut.error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    })?;
    Ok(())
}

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
    report.insert("peak_gpu_unmeasured".into(), json!(GPU_UNMEASURED));
    Value::Object(report)
}

struct EnrollStats {
    configured: usize,
    utterances: usize,
    skipped: Vec<String>,
}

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

fn warm_stream(enrollment: &Enrollment) -> DetectionStream {
    DetectionStream::warm(enrollment.clone())
}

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
    let flushed = stream.take_fires();
    Ok(ClipOutcome {
        hit: hit || flushed > 0,
        turn: stream.take_turn(),
    })
}

struct ClipOutcome {
    hit: bool,
    turn: detect::Turn,
}

impl ClipOutcome {
    fn heard(&self) -> bool {
        self.turn.applied > 0
    }

    fn require_heard(&self, label: &str) -> Result<()> {
        if !self.heard() {
            bail!(
                "positive {label} produced no scored window — the measurement is deaf, not a miss"
            );
        }
        Ok(())
    }
}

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

fn write_report(path: &Path, report: &Value) -> Result<()> {
    let text = serde_json::to_string_pretty(report).context("cannot serialise the report")?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("cannot create {}", parent.display()))?;
    }
    crate::measurements::write_atomic(path, |tmp| Ok(std::fs::write(tmp, text.as_bytes())?))
}

pub(crate) fn state<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[derive(Default)]
struct Report {
    written: Mutex<bool>,
}

impl Report {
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

#[cfg(test)]
pub(crate) fn temp_dir(prefix: &str, tag: &str) -> std::path::PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("{prefix}-{tag}-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

#[cfg(test)]
mod tests {
    use super::*;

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
            arms: Vec::new(),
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

    #[test]
    fn the_plan_is_the_whole_corpus_and_its_labels_are_unique() {
        let speakers = test_selection(sets::NUM_VERIFICATION_VOICES).speakers();
        let plan = audio::plan(&speakers, config::Phases::ALL);
        assert_eq!(
            plan.len(),
            1_956,
            "240 enrolment requests + 11 voices × 156 requests"
        );
        let mut labels: Vec<String> = plan.iter().map(audio::Request::label).collect();
        let planned = labels.len();
        labels.sort();
        labels.dedup();
        assert_eq!(labels.len(), planned, "two requests share a label");
        let probes: Vec<&str> = audio::probe_requests(&Speaker::Enrolled)
            .iter()
            .map(|request| request.text)
            .collect();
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

    #[test]
    fn a_failed_write_does_not_spend_the_claim() {
        let dir = temp_dir("mahbot-wake", "report-retry");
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

    #[test]
    fn an_intolerable_enrolment_is_refused() {
        assert!(consistency(&[]).is_err());
        assert!(consistency(&vec![vec![1.0f32, 0.0]; 4]).is_err());
    }
}
