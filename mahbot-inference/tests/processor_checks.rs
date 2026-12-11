// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The product's own checks on the processor, the device it falls back to: what its tagger says,
//! what its recognition returns, what its synthesis renders. One target of its own, because
//! `MAHBOT_DEVICE=cpu` is process-global and read once at the product's first compile, and each
//! check takes the process alone for its whole body (`support::solo`).

use mahbot_inference::ced::{CED_MODEL, Tagger};
use mahbot_inference::loader::Role;
use mahbot_inference::synth::{SAMPLE_RATE, Synthesis};
use mahbot_inference::transcribe::Transcriber;
use mahbot_inference::{host, listen, reference, report, stand};

mod support;

/// The stand's `recognition.typical` row: the pinned recording's first thirty seconds.
const ROW_SECONDS: usize = 30;

/// A handful is what a sigmoid head does at the top of a clear class; a half weight read as f32
/// lanes put hundreds there. The pinned window reads 0 of 527 here.
const MAX_SATURATED: usize = 8;

/// On the stand's thirty seconds: `Speech` is among the middle window's five best columns, and no
/// more than a handful of the 527 are saturated. Which class leads is the reference model's
/// arithmetic and is not asserted — CED's AudioSet columns overlap heavily.
#[test]
#[ignore = "needs the installed model tree and the pinned corpus; run by hand"]
fn the_processor_tagger_reads_the_recording_as_speech() {
    let _alone = support::force_processor("the processor's three checks");
    support::assert_tail_group_shipped();
    let Some((dir, ..)) = support::pair_paths(Role::Recognition, &[CED_MODEL]) else {
        return;
    };
    let Some(recording) = support::recording(stand::RECOGNITION_RECORDING) else {
        return;
    };
    let audio = host::wav_mono_16k(
        &recording.display().to_string(),
        0,
        ROW_SECONDS * listen::SAMPLE_RATE as usize,
    )
    .unwrap_or_else(|error| panic!("{}: {error:#}", recording.display()));
    let mut tagger = Tagger::open(&dir.join(CED_MODEL))
        .unwrap_or_else(|error| panic!("{}: {error:#}", dir.join(CED_MODEL).display()));

    let mel = tagger
        .log_mel(&audio)
        .unwrap_or_else(|error| panic!("the tagger's front end: {error:#}"));
    let window = tagger.window_frames();
    assert!(
        mel.frames >= window,
        "{} mel frames is shorter than one {window}-frame window",
        mel.frames
    );
    tagger
        .tags(&mel)
        .unwrap_or_else(|error| panic!("the tagger's windows: {error:#}"));
    support::assert_settled_on_the_processor();

    // A sigmoid gives a few columns at 1.0, and hundreds when the weight is read at the wrong
    // width.
    let start = (mel.frames - window) / 2;
    let probabilities = tagger
        .probabilities(&mel, start)
        .unwrap_or_else(|error| panic!("the tagger's head: {error:#}"));
    assert_eq!(
        probabilities.len(),
        527,
        "the pinned head's width, one column a label"
    );
    let saturated = probabilities.iter().filter(|p| **p >= 0.9999).count();
    // `Speech` among the five best columns, not leading: which speech class wins is the reference
    // model's arithmetic.
    let speech = tagger
        .labels()
        .iter()
        .position(|label| label == "Speech")
        .expect("the pinned head's 527 columns include `Speech`");
    let score = probabilities[speech];
    let rank = probabilities.iter().filter(|p| **p > score).count();
    assert!(
        rank < 5,
        "`Speech` is only the {rank}th best column of the middle window at {score:.4}: the \
         527-way head is not reading the recording as the speech it is"
    );
    assert!(
        saturated <= MAX_SATURATED,
        "{saturated} of 527 classes are at 0.9999 or above; the head is saturated, not reading \
         its weight as the halves it holds"
    );
}

/// The product's own transcription call on the same thirty seconds: the regions tile the input
/// and some of them carry words.
#[test]
#[ignore = "needs the installed model tree and the pinned corpus; run by hand"]
fn the_processor_reads_the_recording() {
    let _alone = support::force_processor("the processor's three checks");
    support::assert_tail_group_shipped();
    let Some((dir, body, sound)) = support::pair_paths(Role::Recognition, &[CED_MODEL]) else {
        return;
    };
    let Some(recording) = support::recording(stand::RECOGNITION_RECORDING) else {
        return;
    };
    let audio = host::wav_mono_16k(
        &recording.display().to_string(),
        0,
        ROW_SECONDS * listen::SAMPLE_RATE as usize,
    )
    .unwrap_or_else(|error| panic!("{}: {error:#}", recording.display()));
    let pair = support::open_pair(&dir, body, sound);
    let tagger = Tagger::open(&dir.join(CED_MODEL))
        .unwrap_or_else(|error| panic!("{}: {error:#}", dir.join(CED_MODEL).display()));
    let mut transcriber = Transcriber::open(pair, tagger, support::ceiling_mib())
        .expect("the transcriber opens on the processor");
    let out = transcriber
        .transcribe(&audio, listen::SAMPLE_RATE)
        .unwrap_or_else(|error| panic!("the processor's reading: {error:#}"));
    support::assert_settled_on_the_processor();
    out.check()
        .unwrap_or_else(|error| panic!("the regions do not tile the input: {error:#}"));
    let read: String = out
        .regions
        .iter()
        .filter_map(|region| region.text.as_deref())
        .collect::<Vec<_>>()
        .join(" ");
    assert!(
        !reference::words(&read).is_empty(),
        "the processor read nothing at all of {}",
        stand::RECOGNITION_RECORDING
    );
}

/// The checks a render must pass whatever its text: finite, inside the PCM range, whole frames
/// and at least a second of speech. Returns the digest for a caller that compares it.
fn rendered(label: &str, wave: &[f32]) -> u64 {
    assert_eq!(
        report::non_finite(wave),
        0,
        "the {label} waveform is finite"
    );
    assert!(
        report::max_abs(wave) <= 1.0,
        "the {label} waveform leaves the PCM range"
    );
    let frame = mahbot_inference::graphs::samples_per_frame();
    assert!(
        wave.len() >= SAMPLE_RATE as usize && wave.len().is_multiple_of(frame),
        "the {label} render is {} samples, not whole {frame}-sample frames and at least a \
         second of speech",
        wave.len()
    );
    report::digest(wave)
}

/// The stand's short request at the stand's seed, rendered twice — the two calls must agree in
/// length and waveform digest, because the first call of a process once answered differently from
/// every later one — and heard back through the recognition call, as is the 129-character request.
///
/// Two ambient switches are masked for the whole check, process-wide rather than thread-scoped:
/// the schedule runs on a pool worker, so a thread-local override would not be visible where the
/// route reads it.
#[test]
#[ignore = "needs the installed model tree and the pinned corpus; run by hand"]
fn the_processor_renders_the_request_and_hears_it_back() {
    let _alone = support::force_processor("the processor's three checks");
    support::assert_tail_group_shipped();
    support::with_env("RLX_REPRODUCIBLE", "0", || {
        support::with_env("RLX_Q8_0_EXACT_GEMV", "0", || {
            let Some((dir, body, sound)) = support::pair_paths(Role::Synthesis, &[]) else {
                return;
            };
            let mut engine =
                Synthesis::new(support::open_pair(&dir, body, sound)).expect("the synthesis path");
            let wave = engine
                .synthesize(stand::SHORT_TEXT, stand::SYNTH_SEED)
                .expect("the processor's synthesis call");
            support::assert_settled_on_the_processor();
            let digest = rendered("render", &wave);
            // The same text and the same seed must give the same waveform, bit for bit.
            let again = engine
                .synthesize(stand::SHORT_TEXT, stand::SYNTH_SEED)
                .expect("the processor's second synthesis call");
            assert_eq!(
                (again.len(), report::digest(&again)),
                (wave.len(), digest),
                "the second call of the process rendered a different waveform from the first"
            );

            // The stand's other synthesis row: it is the row the eight-bit route moved most.
            let long = engine
                .synthesize(stand::TYPICAL_TEXT, stand::SYNTH_SEED)
                .expect("the processor's long synthesis call");
            rendered("long render", &long);

            // The render's weights go back before the recogniser's are asked for, as the round trip
            // does in the other direction.
            drop(engine);
            mahbot_inference::release_process_memory();
            let Some((dir, body, sound)) = support::pair_paths(Role::Recognition, &[CED_MODEL])
            else {
                return;
            };
            let pair = support::open_pair(&dir, body, sound);
            let tagger = Tagger::open(&dir.join(CED_MODEL))
                .unwrap_or_else(|error| panic!("{}: {error:#}", dir.join(CED_MODEL).display()));
            let mut transcriber = Transcriber::open(pair, tagger, support::ceiling_mib())
                .expect("the transcriber reopens on the processor");
            let hearing = support::heard(&mut transcriber, "processor render", &wave, SAMPLE_RATE);
            assert!(
                reference::check_speak_roundtrip(&hearing, stand::SHORT_TEXT),
                "the processor's render does not pass the round trip"
            );
            let long_hearing = support::heard(
                &mut transcriber,
                "processor long render",
                &long,
                SAMPLE_RATE,
            );
            assert!(
                reference::check_speak_roundtrip(&long_hearing, stand::TYPICAL_TEXT),
                "the processor's long render does not pass the round trip"
            );
        });
    });
}
