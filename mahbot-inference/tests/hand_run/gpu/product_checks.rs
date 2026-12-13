// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The product checks that are not measurements: instrumental music yields no
//! text, a paste onset lands within one detector hop, the pinned clip reads as its witness, the
//! long recordings read through both paths without inventing a repetition, and the synthesis
//! round trip reaches the text's ending with a control for each way it can fail.

use std::sync::Arc;

use mahbot_inference::ced::{CED_MODEL, Tagger};
use mahbot_inference::loader::{Pair, Role};
use mahbot_inference::synth::{SAMPLE_RATE, Synthesis};
use mahbot_inference::transcribe::{self, Transcriber};
use mahbot_inference::{host, listen, music, reference, report, stand, tokenizer::Decoder, vad};

use crate::support;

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

/// A transcript over any `instrumental/` clip is words invented over music.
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
    }
}

/// Four pastes of the pinned recording into digital silence, each beginning where the product's own
/// planner puts speech: the paste offsets are the truth a region start must land on.
#[test]
#[ignore = "needs the models and the pinned corpus; run by hand"]
fn a_paste_onset_lands_within_one_detector_hop() {
    support::assert_tail_group_shipped();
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

    // The excerpt begins where the planner puts the first speech span and is cut to whole hops, so
    // a paste offset is the detector's own hop, not a padded edge.
    let spans = transcribe::plan(&raw, transcribe::Cut::SHIPPED).spans;
    let (Some(first), Some(last)) = (spans.first(), spans.last()) else {
        panic!("the pinned corpus recording has no speech span: nothing to paste");
    };
    let end = last.1 / vad::HOP_LENGTH * vad::HOP_LENGTH;
    let excerpt = &raw[first.0..end];
    let gaps: Vec<usize> = PASTE_GAPS_S
        .iter()
        .map(|seconds| (seconds * f64::from(transcribe::RATE)).round() as usize)
        .collect();
    let mut signal = vec![0f32; PASTE_START + 4 * excerpt.len() + gaps.iter().sum::<usize>()];
    let mut truth: Vec<usize> = Vec::with_capacity(4);
    let mut at = PASTE_START;
    for gap in &gaps {
        truth.push(at);
        signal[at..at + excerpt.len()].copy_from_slice(excerpt);
        at += excerpt.len() + gap;
    }
    // Every paste must begin a span of the pasted material's own plan, or the offsets above are not
    // the detector's hops.
    let spans = transcribe::plan(&signal, transcribe::Cut::SHIPPED).spans;
    for (index, onset) in truth.iter().enumerate() {
        let nearest = spans
            .iter()
            .map(|span| span.0.abs_diff(*onset))
            .min()
            .expect("the pasted material has no speech span");
        assert!(
            nearest == 0,
            "paste {index} at {onset} is not a span start in the pasted material: the nearest \
             span start is {nearest} samples away"
        );
    }
    let pasted = transcriber
        .transcribe(&signal, transcribe::RATE)
        .expect("the constructed material");

    let ms_per_sample = 1000.0 / f64::from(transcribe::RATE);
    let hop_ms = ms_per_sample * vad::HOP_LENGTH as f64;
    for (index, &onset) in truth.iter().enumerate() {
        let nearest = pasted
            .regions
            .iter()
            .map(|region| region.start as i64)
            .min_by_key(|start| (start - onset as i64).abs())
            .expect("the pasted material came back without a region");
        let error = (nearest - onset as i64) as f64 * ms_per_sample;
        let direction = if error > 0.0 { "after" } else { "before" };
        assert!(
            error.abs() <= hop_ms,
            "paste {index} at {onset}: the nearest region start is {:.1} ms {direction} its \
             offset, past the detector's one {hop_ms:.0} ms hop",
            error.abs()
        );
    }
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

/// The rule is the sentence, not the hash: a moved digest is printed and the check carries on as
/// long as the words still read as the pin.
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

/// A corpus recording, the first `seconds` of it, and the text the one-shot path returned at the
/// shipped aim: the recogniser's own reading, pinned as it said it.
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

/// Both paths on the same audio: the one-shot reading is the pinned text, the product's is not
/// empty, and neither says a phrase more often than the pin does — repetition past the pinned
/// reading's own is the invented words this check exists for.
#[test]
#[ignore = "needs the models, the tagger and the pinned corpus; run by hand"]
fn long_recordings_read_through_both_paths() {
    support::assert_tail_group_shipped();
    let Some((pair, tagger)) = open() else {
        return;
    };
    let decoder = Decoder::from_file(&pair.body.file)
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
        let product = transcriber
            .transcribe(&audio, listen::SAMPLE_RATE)
            .unwrap_or_else(|error| panic!("the product's reading of {name}: {error:#}"));
        let heard: String = product
            .regions
            .iter()
            .filter_map(|region| region.text.as_deref())
            .collect::<Vec<_>>()
            .join(" ");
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
                continue;
            };
            assert!(
                said <= recorded,
                "the {path} path on {name} says {phrase:?} ×{said}; the pinned reading says it \
                 ×{recorded}"
            );
        }
    }
}

/// The phrase `text` repeats most often beyond `pinned`'s own count of it: only a phrase said
/// more than once is a repeat, so a reading with none is `None`.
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

/// A phrase from the middle said five times, one copy to a region: the guards refuse a chunk that
/// says a phrase past their limit, so this repeat is one no single chunk holds.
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

/// The render, read back through the product's own transcription call, is heard through to the
/// text's closing words and does not run away. Four controls, each made from the good render at
/// run time, fail the rule they were built to break, so the check's ability to fail is tested.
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
