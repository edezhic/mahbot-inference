// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The product checks that are not measurements: run by hand when needed, never
//! by the main stand run, never by the corpus run, never by the routine test
//! command, and with no place in any record file.
//!
//! Each is `#[ignore]`d:
//!
//! * instrumental music yields no transcribed text;
//! * a paste onset at a seam lands within one detector hop;
//! * the pinned corpus clip's transcript and digest, reported as a witness;
//! * the long recordings read through both paths, and neither invents a repetition;
//! * the synthesis round trip — that the hearing reaches the text's closing words and
//!   does not run away, with a control for each way it can fail.
//!
//! Needs the installed static tree — the models, the pinned corpus and the music pool.
//! Run with `cargo test --release -p mahbot-inference --features hand-run --test
//! product_checks -- --ignored`, which is deliberately in neither gate. A
//! test whose input is absent prints why and returns.

use std::sync::Arc;

use mahbot_inference::ced::{CED_MODEL, Tagger};
use mahbot_inference::loader::{Pair, Role};
use mahbot_inference::synth::{SAMPLE_RATE, Synthesis};
use mahbot_inference::transcribe::{self, Transcriber};
use mahbot_inference::{host, listen, music, reference, report, stand, tokenizer::Decoder, vad};

mod support;

/// The seed the round trip renders `support::TTS_TEXT` with.
const SYNTH_SEED: u64 = 12_345;

/// The recognition pair and the tagger the transcription checks need.
fn open() -> Option<(Arc<Pair>, Tagger)> {
    let (dir, body, sound) = support::graphics_pair_paths(Role::Recognition, &[CED_MODEL])?;
    let pair = support::open_pair(&dir, body, sound);
    let tagger = Tagger::open(&dir.join(CED_MODEL))
        .unwrap_or_else(|error| panic!("{}: {error:#}", dir.join(CED_MODEL).display()));
    Some((pair, tagger))
}

/// **Instrumental music yields no transcribed text.** The music pool's split is
/// the truth: a transcript over any `instrumental/` clip is words invented over
/// music, and the guards never return a reading they refused.
#[test]
#[ignore = "needs the models and the pinned music pool; run by hand"]
fn instrumental_music_yields_no_transcribed_text() {
    let Some(paths) = support::pool() else {
        return;
    };
    let Some((pair, tagger)) = open() else {
        return;
    };
    let mut transcriber =
        Transcriber::open(pair, tagger, support::ceiling_mib()).expect("the transcriber opens");
    for (clip, path) in music::CLIPS.iter().zip(&paths) {
        if !clip.path.starts_with("instrumental/") {
            continue;
        }
        let out = transcriber
            .transcribe_file(path)
            .unwrap_or_else(|error| panic!("{}: {error:#}", clip.path));
        let text: String = out
            .regions
            .iter()
            .filter_map(|region| region.text.as_deref())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            text.is_empty(),
            "{} is instrumental and came back with a transcript: {text:?}",
            clip.path
        );
        println!(
            "music {} — {} · regions={} text=\"\"",
            clip.path,
            clip.source,
            out.regions.len()
        );
    }
}

/// **A paste onset lands within one detector hop.** The excerpt is the pinned corpus recording
/// as it is read, trimmed to its own edges and cut to the detector's hop; four pastes into
/// digital silence, separated by gaps past the merge gap, are the construction, and their offsets
/// are the truth.
#[test]
#[ignore = "needs the models and the pinned corpus; run by hand"]
fn a_paste_onset_lands_within_one_detector_hop() {
    const TRIM_WINDOW: usize = 160;
    const TRIM_RMS: f32 = 3e-3;
    const PASTE_START: usize = 16_384;
    const PASTE_GAPS_S: [f64; 4] = [1.024, 2.048, 1.536, 3.072];

    let Some((pair, tagger)) = open() else {
        return;
    };
    let Some(recording) = support::recording(stand::RECOGNITION_RECORDING) else {
        return;
    };
    let raw = match host::wav_mono_16k(&recording.display().to_string(), 0, listen::PASS_SAMPLES) {
        Ok(audio) => audio,
        Err(error) => {
            println!("skip: {error:#}");
            return;
        }
    };
    let mut transcriber =
        Transcriber::open(pair, tagger, support::ceiling_mib()).expect("the transcriber opens");

    let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
    let edges: Vec<usize> = raw
        .chunks_exact(TRIM_WINDOW)
        .enumerate()
        .filter(|(_, window)| rms(window) > TRIM_RMS)
        .map(|(i, _)| i)
        .collect();
    let (first, last) = match (edges.first(), edges.last()) {
        (Some(first), Some(last)) => (*first, *last),
        _ => panic!(
            "the pinned corpus recording has no 10 ms window above {TRIM_RMS}: nothing to paste"
        ),
    };
    let mut excerpt = raw[first * TRIM_WINDOW..(last + 1) * TRIM_WINDOW].to_vec();
    excerpt.truncate(excerpt.len() / vad::HOP_LENGTH * vad::HOP_LENGTH);
    let gaps: Vec<usize> = PASTE_GAPS_S
        .iter()
        .map(|seconds| (seconds * f64::from(transcribe::RATE)).round() as usize)
        .collect();
    let mut signal = vec![0f32; PASTE_START + 4 * excerpt.len() + gaps.iter().sum::<usize>()];
    let mut truth: Vec<usize> = Vec::with_capacity(4);
    let mut at = PASTE_START;
    for gap in &gaps {
        truth.push(at);
        signal[at..at + excerpt.len()].copy_from_slice(&excerpt);
        at += excerpt.len() + gap;
    }
    let pasted = transcriber
        .transcribe(&signal, transcribe::RATE)
        .expect("the constructed material");

    let hop_ms = 1000.0 * vad::HOP_LENGTH as f64 / f64::from(transcribe::RATE);
    let ms_per_sample = 1000.0 / f64::from(transcribe::RATE);
    let errors: Vec<f64> = truth
        .iter()
        .map(|&onset| {
            let nearest = pasted
                .regions
                .iter()
                .map(|region| region.start as i64)
                .min_by_key(|start| (start - onset as i64).abs())
                .unwrap_or(0);
            (nearest - onset as i64) as f64 * ms_per_sample
        })
        .collect();
    let max_abs = errors
        .iter()
        .fold(0f64, |most, error| most.max(error.abs()));
    println!(
        "boundary pastes={} regions={} err_ms={} max_abs_ms={max_abs:.1}",
        truth.len(),
        pasted.regions.len(),
        errors
            .iter()
            .map(|error| format!("{error:+.1}"))
            .collect::<Vec<_>>()
            .join(","),
    );
    assert!(
        max_abs <= hop_ms,
        "a paste onset is {max_abs:.1} ms from its own offset, past the detector's one {hop_ms:.0} ms hop"
    );
    let read = pasted
        .regions
        .iter()
        .filter(|region| region.text.is_some())
        .count();
    assert!(
        read >= truth.len(),
        "{read} of the {} pasted excerpts came back with a transcript",
        truth.len()
    );
}

/// **The pinned corpus clip's transcript and digest, reported as a witness.** The
/// rule is the sentence, not the hash: a moved digest is printed and the check
/// carries on, as long as the words still read as the pin. The witness pins one
/// clip; a check that cannot read it says why it did not run rather than walking a
/// different input.
#[test]
#[ignore = "needs the models and the pinned corpus; run by hand"]
fn the_pinned_clip_reads_as_its_witness() {
    support::assert_tail_group_shipped();
    let Some(asr) = support::pair_of(Role::Recognition) else {
        return;
    };
    let Some(clip) = support::recording(reference::LISTEN_CLIP) else {
        return;
    };
    let answer = support::listen_answer(&asr, &clip);
    assert!(
        support::witness_listen(&answer),
        "the pinned clip no longer reads as its witness: {:?}",
        answer.text
    );
}

/// What the engine says about long real audio, and the audio it says it about: a corpus
/// recording, the first `seconds` of it, and the text the one-shot path returned at the
/// shipped aim, so a regression fails here because the words changed. Both are the
/// recogniser's own reading, pinned as it said them — neither is checked against the
/// recording, so neither is a transcript and neither is known to be closer than the other.
/// The one-shot path conditions its input as the product path does, so both read at one level;
/// the pause rule and the recogniser's gain moved both of these. The Portuguese now reads
/// "librivox.org" for "librivox.com" and "Amor de Predição" for the second "Amor de Perdição";
/// the English now reads "let me just hold the" for "they just hold the", "my floor. Right" for
/// "my far right", "response is yes, you would" for "response. Yes, you would", "Want to accord
/// and jump to relief" for "Walk to a cord and jump over a leap", and "to that. I don't know" for
/// "than I do". Which is closer is not known here: this pin witnesses the output, and
/// `tests/transcript_accuracy.rs` counts the recordings the accuracy material actually carries.
const LONG_READINGS: &[(&str, usize, &str)] = &[
    (
        stand::RECOGNITION_RECORDING,
        30,
        "Dedicatória e introdução de Amor de Perdição. esta é uma gravação livrevox, todas as \
         gravações livrevox estão em domínio público. Para mais informações ou para ser voluntário \
         Por favor, visite librivox.org. gravado por Sandra Luna, Amor de Predição de Camilo \
         Castelo Branco dedicatória e introdução ao ilustreíssimo",
    ),
    (
        "speech/us-gov/speech-us-gov-0130.wav",
        35,
        "District court judge, confined by the law, to order changes. To to violations that are \
         recurring, let me just hold the. Panel, we'll start at my floor. Right, my assumption is \
         here. This is the minute your response is yes, you would. Want to accord and jump to \
         relief? Is that correct? Yes, sir. Okay, and ma'am. No, I. No, of course, yes. I'd have \
         to consult with our counsel to give you a better answer to that. I don't know. Yes, \
         ma'am. Quickly, yes, sir. Is because when people have errors on their report.",
    ),
];

/// **The long recordings read through both paths, and neither invents a repetition.** The
/// stand's typical thirty seconds and the thirty-five seconds of a second real recording, each
/// through the one-shot path and through the product's, on the same audio: the one-shot reading
/// is the pinned text, the product's is not empty, and neither says a phrase more often than the
/// pin does.
///
/// The defect this holds against is one pass over the whole input: thirty seconds in one
/// prompt came back as `vitória, emoção, emoção, …`, one phrase twenty-five times and none
/// of the recording's words. So the one-shot reading is the pinned text — the recogniser's
/// own, not a transcript — and neither path says a phrase more often than that text does:
/// repetition past the pinned reading's own is the invented words this check exists for.
#[test]
#[ignore = "needs the models, the tagger and the pinned corpus; run by hand"]
fn long_recordings_read_through_both_paths() {
    support::assert_tail_group_shipped();
    let Some((pair, tagger)) = open() else {
        return;
    };
    let decoder = Decoder::from_model(&pair.body)
        .unwrap_or_else(|error| panic!("the recognition decoder: {error:#}"));
    let mut transcriber = Transcriber::open(Arc::clone(&pair), tagger, support::ceiling_mib())
        .expect("the transcriber opens");
    for &(name, seconds, expected) in LONG_READINGS {
        // Absent corpus: skip. A recording missing from a present corpus, or a copy
        // that is not the pinned one, fails in the pin's own words rather than later
        // as a diff in the expected text.
        let Some(path) = support::recording(name) else {
            return;
        };
        let audio = host::wav_mono_16k(
            &path.display().to_string(),
            0,
            seconds * listen::SAMPLE_RATE as usize,
        )
        .unwrap_or_else(|error| panic!("{}: {error:#}", path.display()));
        let read = listen::recognise(&pair, &decoder, audio.clone().into())
            .unwrap_or_else(|error| panic!("the one-shot reading of {name}: {error:#}"));
        println!(
            "one-shot {name} seconds={:.2} frames={} prompt={} generated={} truncated={} \
             text={:?}",
            audio.len() as f64 / f64::from(listen::SAMPLE_RATE),
            read.frames,
            read.prompt_rows,
            read.generated.len(),
            read.truncated,
            read.text
        );
        let product = transcriber
            .transcribe(&audio, listen::SAMPLE_RATE)
            .unwrap_or_else(|error| panic!("the product's reading of {name}: {error:#}"));
        let heard: String = product
            .regions
            .iter()
            .filter_map(|region| region.text.as_deref())
            .collect::<Vec<_>>()
            .join(" ");
        println!(
            "product {name} regions={} text={heard:?}",
            product.regions.len()
        );
        assert!(
            !read.truncated,
            "the one-shot reading of {name} ran out of its budget"
        );
        assert!(
            !reference::words(&heard).is_empty(),
            "the product path read nothing at all of {name}"
        );
        assert_eq!(
            reference::words(&read.text),
            reference::words(expected),
            "the one-shot reading of {name} is no longer the reading the tree pins"
        );
        // A phrase a reading says more often than the pinned reading does is invented,
        // whichever path produced it: the pin is the count every reading is held to.
        for (path, text) in [
            ("one-shot", read.text.as_str()),
            ("product", heard.as_str()),
        ] {
            let Some((phrase, said, recorded)) = worst_repeat(text, expected) else {
                println!("repeat {name} {path}: no phrase said twice");
                continue;
            };
            println!("repeat {name} {path} {phrase:?} ×{said}, the pinned reading ×{recorded}");
            assert!(
                said <= recorded,
                "the {path} path on {name} says {phrase:?} ×{said}; the pinned reading says it \
                 ×{recorded}"
            );
        }
    }
}

/// The phrase `text` repeats most often beyond `pinned`'s own count of it, with both counts:
/// the invented repetition, whichever path produced it. Only a phrase the reading says more than
/// once is a repeat — one it says once is a word the pinned reading spells differently, not a
/// repetition — so a reading with none of those is `None`. Words are compared the way the pin
/// compares them, over the guards' own [`transcribe::REPEAT_GRAM`].
fn worst_repeat(text: &str, pinned: &str) -> Option<(String, usize, usize)> {
    let words = reference::words(text);
    let said = reference::words(pinned);
    let count = |haystack: &[String], phrase: &[String]| {
        haystack
            .windows(transcribe::REPEAT_GRAM)
            .filter(|other| *other == phrase)
            .count()
    };
    words
        .windows(transcribe::REPEAT_GRAM)
        .map(|phrase| {
            (
                phrase.join(" "),
                count(&words, phrase),
                count(&said, phrase),
            )
        })
        .filter(|&(_, heard, _)| heard > 1)
        .max_by_key(|&(_, heard, spoken)| heard.saturating_sub(spoken))
}

/// The render cut at a third: a render that stopped early, the text's ending never
/// reached.
fn cut_at_a_third(wave: &[f32]) -> Vec<f32> {
    wave[..wave.len() / 3].to_vec()
}

/// That third said three times over: a render that loops, as long as the render it was
/// cut from, and the text's ending never reached.
fn looped(wave: &[f32]) -> Vec<f32> {
    let third = &wave[..wave.len() / 3];
    (0..3).flat_map(|_| third.iter().copied()).collect()
}

/// A phrase from the middle said five times, with the text's own ending left intact and
/// the render's length unchanged. Each copy is followed by a second of silence, so the
/// detector makes each one a region of its own: the guards refuse a chunk that says a
/// phrase past their limit, so a repeat the round trip has to catch is one no single
/// chunk holds.
fn spliced(wave: &[f32]) -> Vec<f32> {
    const SECONDS: usize = 4;
    const GAP_SECONDS: usize = 1;
    const COPIES: usize = 5;
    let (slice, gap) = (
        SECONDS * SAMPLE_RATE as usize,
        GAP_SECONDS * SAMPLE_RATE as usize,
    );
    let span = COPIES * (slice + gap);
    let start = wave.len() / 3;
    assert!(
        wave.len() >= start + span,
        "the render is {} s, too short to splice {span} samples into",
        wave.len() / SAMPLE_RATE as usize
    );
    let mut out = wave[..start].to_vec();
    for _ in 0..COPIES {
        out.extend_from_slice(&wave[start..start + slice]);
        out.extend(std::iter::repeat_n(0.0, gap));
    }
    out.extend_from_slice(&wave[start + span..]);
    out
}

/// The whole render said twice: every phrase at ×2, the text's ending reached, and twice
/// the words — the runaway only the length rule catches.
fn doubled(wave: &[f32]) -> Vec<f32> {
    [wave, wave].concat()
}

/// **The synthesis round trip:** the render — read back through the product's own
/// transcription call, which resamples it to 16 kHz and conditions it as the application
/// does — is heard through to the text's closing words, and does not run away: no more
/// words than the text has by a quarter, and no phrase past the product's own repetition
/// limit. The main stand run neither performs this nor fails on it.
///
/// The recogniser is not accurate enough for a word-by-word comparison and repeats a
/// clause on a correct render, so neither accuracy nor any repetition at all is the bar.
/// The ending is: a render cut short never reaches it, and one that loops spends its
/// length on the loop and never gets there either. Four controls, each made from the good
/// render at run time, fail the rule they were built to break, so the check's ability to
/// fail is itself tested: the render cut at a third and that third said three times both
/// miss the ending; a phrase from the middle said five times, one copy to a region, is a
/// repeat the guards let through a chunk at a time and is the repetition rule's; and the
/// whole render said twice reaches the ending with every phrase at ×2 and only the length
/// rule catches it.
#[test]
#[ignore = "needs both model pairs; run by hand"]
fn the_render_is_heard_through_to_the_texts_end() {
    let Some(synthesis) = support::pair_of(Role::Synthesis) else {
        return;
    };
    let mut engine = Synthesis::new(synthesis).expect("the synthesis path");
    let wave = engine
        .synthesize(support::TTS_TEXT, SYNTH_SEED)
        .expect("the synthesis call");
    assert_eq!(report::non_finite(&wave), 0, "the waveform is finite");
    assert!(
        report::max_abs(&wave) <= 1.0,
        "the waveform leaves the PCM range"
    );
    println!(
        "render samples={} seconds={:.2} words={}",
        wave.len(),
        wave.len() as f64 / f64::from(SAMPLE_RATE),
        support::TTS_TEXT.split_whitespace().count(),
    );
    // The read-back is a second pair: give the synthesis half's weights back before the
    // recogniser's are asked for.
    drop(engine);
    mahbot_inference::release_process_memory();
    let Some((asr, tagger)) = open() else {
        return;
    };
    let mut transcriber =
        Transcriber::open(asr, tagger, support::ceiling_mib()).expect("the transcriber opens");
    let hearing = support::heard(&mut transcriber, "render", &wave, SAMPLE_RATE);
    assert!(
        reference::check_speak_roundtrip(&hearing, support::TTS_TEXT),
        "the render does not pass the round trip"
    );
    for (name, control) in [
        ("cut at a third", cut_at_a_third(&wave)),
        ("that third three times", looped(&wave)),
        ("a phrase five times", spliced(&wave)),
        ("the render twice", doubled(&wave)),
    ] {
        let hearing = support::heard(&mut transcriber, name, &control, SAMPLE_RATE);
        let verdict = reference::round_trip(&hearing, support::TTS_TEXT);
        println!("control {name}: {verdict}");
        println!("  heard: {hearing:?}");
        // A hearing of nothing would miss the ending too, and prove nothing.
        assert!(
            !reference::words(&hearing).is_empty(),
            "the control {name:?} was not heard at all"
        );
        let broke = match name {
            "a phrase five times" => {
                matches!(verdict, reference::RoundTrip::Looped { said } if said >= 4)
            }
            "the render twice" => matches!(verdict, reference::RoundTrip::RanLong { .. }),
            _ => verdict == reference::RoundTrip::MissedEnding,
        };
        assert!(
            broke,
            "the control {name:?} did not fail the rule it was made to break: {verdict}"
        );
    }
}
