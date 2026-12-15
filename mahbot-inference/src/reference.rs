// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The pinned witnesses the product's readings are checked against.

use std::fmt;

use sha2::{Digest, Sha256};

pub const LISTEN_CLIP: &str = "speech/us-gov/speech-us-gov-0109.wav";
pub const LISTEN_FRAMES: usize = 1_967;
pub const LISTEN_PROMPT_ROWS: usize = 332;
pub const LISTEN_GENERATED: usize = 77;
pub const LISTEN_PIECE_PROMPT_ROWS: usize = 95;

pub const LISTEN_ANSWER_DIGEST: u64 = 0xc96f_71de_f004_4376;
pub const LISTEN_TRANSCRIPT_SHA256: &str =
    "ecc73c2c98faa50042b507a0584a08acff5951b7c79bec2ed56bfb50f6b4fdfa";
pub const LISTEN_TRANSCRIPT: &str = "There were emails discovered by the Department of Energy, \
     which we made public, that indicated that. At least there is a perception that some of the \
     scientists who are working and developing these. Mathematical models on water infiltration \
     were fudging the data. Quote unquote. So there was, but you then read the science.";
pub const LISTEN_MOVED_WORDS: usize = 2;
pub const STAND_RECOGNITION_SHORT_SHA256: &str =
    "92de7ad2eb33813720f1a23e5a9a5b26189ab4f14e5b8f10189a995a318fcca9";
pub const STAND_RECOGNITION_TYPICAL_SHA256: &str =
    "0a376bbaeb6ec00a74e4a732014abbb1e85bc93ee99ee82dc538efb46fe47284";
pub const STAND_RECOGNITION_LONG_SHA256: &str =
    "5d08b99d06a4c7684a3c81ed851510544c99292a669aca1d966fc2b1c7804809";

pub const STAND_SYNTH_SHORT_DIGEST: u64 = 0x8d7c_9665_b717_18d7;
pub const STAND_SYNTH_SHORT_SAMPLES: usize = 44_160;
pub const STAND_SYNTH_TYPICAL_DIGEST: u64 = 0x5a54_f2e4_ee60_8966;
pub const STAND_SYNTH_TYPICAL_SAMPLES: usize = 172_800;

pub(crate) const SCORE_DIGEST_SEED: u64 = 0xcbf2_9ce4_8422_2325;

pub(crate) fn score_digest(state: u64, score: f32) -> u64 {
    (state ^ u64::from(score.to_bits())).wrapping_mul(0x0100_0000_01b3)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WakeWitness {
    pub hops: u64,
    pub vad: u64,
    pub windows: usize,
    pub passes: usize,
    pub fires: usize,
    pub scores: u64,
}

impl fmt::Display for WakeWitness {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "hops={} vad={} windows={} passes={} fires={} scores={:016x}",
            self.hops, self.vad, self.windows, self.passes, self.fires, self.scores
        )
    }
}

pub const STAND_WAKE_BACKGROUND: WakeWitness = WakeWitness {
    hops: 58,
    vad: 0,
    windows: 0,
    passes: 0,
    fires: 0,
    scores: SCORE_DIGEST_SEED,
};

pub const STAND_WAKE_ACTIVE: WakeWitness = WakeWitness {
    hops: 61,
    vad: 57,
    windows: 6,
    passes: 3,
    fires: 0,
    scores: 0xd6e1_199d_5652_a159,
};

/// The generation row's witness: the token ids the graphics path answers for the row's fixed prompt,
/// and the text they decode to. The ids are pinned whole so a divergence can be reported where it
/// is; the text is pinned by its digest, because it carries the model's own narrow spaces.
///
/// The pin is the shipped packed cache's answer. It differs from the half-width cache's at one step
/// of the row's 128 — step 73, where the largest logit led the next by 0.0009 and eight bits an
/// element were enough to reorder them — and the half-width and 32-bit caches are compared against
/// it as divergences, never as equality.
pub const STAND_GENERATION_TEXT_SHA256: &str =
    "ee26a4cb75637dfec16fdacc72d6e5d273043f74bd0d44371ec468ff6028c63e";

pub const STAND_GENERATION_TOKENS: &[usize] = &[
    597, 4695, 20589, 34, 496, 2992, 355, 229, 26, 1510, 229, 26, 8022, 969, 355, 267, 3547, 46917,
    3451, 22, 440, 5141, 355, 229, 28, 22, 1978, 589, 794, 5291, 29976, 22, 1672, 1303, 5141, 34,
    229, 28, 63908, 2083, 1252, 6119, 94557, 22, 124902, 26, 19546, 19, 19546, 26, 19546, 37,
    19546, 28, 22, 124900, 124895, 2083, 1094, 310, 5141, 278, 3451, 34, 496, 2992, 355, 229, 26,
    1510, 229, 26, 8022, 810, 589, 267, 3547, 46917, 22, 1672, 5141, 34, 229, 28, 22, 124902, 26,
    19546, 19, 19546, 26, 19546, 37, 19546, 28, 22, 124900, 124895, 597, 9632, 302, 229, 26, 309,
    229, 26, 355, 7575, 28, 88050, 124900, 124895, 2083, 1094, 310, 5141, 278, 3451, 34, 496, 2992,
    355, 229, 26, 1510, 229, 26, 8022,
];

/// The half-width cache's answer — the pin before the cache went to eight bits, kept so a take under
/// `MAHBOT_KV_WIDTH=narrow` is reported where it first differs from the shipped answer rather than
/// failing on it.
pub const HALF_GENERATION_TOKENS: &[usize] = &[
    597, 4695, 20589, 34, 496, 2992, 355, 229, 26, 1510, 229, 26, 8022, 969, 355, 267, 3547, 46917,
    3451, 22, 440, 5141, 355, 229, 28, 22, 1978, 589, 794, 5291, 29976, 22, 1672, 1303, 5141, 34,
    229, 28, 63908, 2083, 1252, 6119, 94557, 22, 124902, 26, 19546, 19, 19546, 26, 19546, 37,
    19546, 28, 22, 124900, 124895, 2083, 1094, 310, 5141, 278, 3451, 34, 496, 2992, 355, 229, 26,
    1510, 229, 26, 8022, 440, 5141, 355, 229, 28, 22, 1978, 589, 794, 1094, 374, 1022, 4666, 3639,
    22, 5446, 3118, 278, 5141, 22, 124902, 26, 19546, 19, 19546, 26, 19546, 37, 19546, 28, 22,
    124900, 124895, 597, 9632, 302, 229, 26, 309, 229, 26, 355, 7575, 28, 88050, 124900, 124895,
    2083, 1094, 310, 5141, 278, 3451, 34, 496,
];

/// The long-call witness: a prompt past the generation family's 256-key window — 551 rows — repeated
/// from one paragraph so the call's text is one constant and a count, and the fixed short generation
/// that follows it. The cache holds the prompt plus the steps, so the windowed layers' planes are
/// rings here and their decode steps read the keys the window still shows in the plane's slot order
/// rather than the prompt's; the row below the window never wraps and reads the position's order.
/// The graphics answer is the pin — the ringed decode steps' own answer — and the processor is
/// compared, not failed, as everywhere else.
pub const LONG_CALL_PARAGRAPH: &str = "A decoder layer of this family either attends or convolves. \
     The layers that attend are of two kinds: one kind reads the whole context, the other reads a \
     window of its last keys and nothing older. A call writes its prompt once and then appends one \
     key a step, so the cache grows with the call while the window stays where the file put it. A \
     layer that walks every key in that cache pays for keys its own window hides, and the longer \
     the call runs the larger the share of the walk those keys take. The bound is the window the \
     file declares, one entry per layer beside the width, and it includes the key being appended. ";
pub const LONG_CALL_REPEATS: usize = 4;
pub const LONG_CALL_STEPS: usize = 8;
pub const LONG_CALL_TEXT_SHA256: &str =
    "09e07d77d12cfce286a931ccfc52928bdee7d2f5094b6073cf75f2c1cc69c79d";
pub const LONG_CALL_TOKENS: &[usize] = &[2083, 1094, 310, 22415, 278, 4695, 589, 5635];

pub(crate) fn token_digest(tokens: &[usize]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &token in tokens {
        h = (h ^ token as u64).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Where two token lists first differ, or the shorter length when one is a prefix of the other.
pub fn first_divergence(got: &[usize], pinned: &[usize]) -> Option<usize> {
    got.iter()
        .zip(pinned)
        .position(|(a, b)| a != b)
        .or((got.len() != pinned.len()).then(|| got.len().min(pinned.len())))
}

pub const SPEAK_TAIL_WORDS: usize = 4;
pub const SPEAK_LONGER_BY_PERCENT: usize = 25;

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    crate::measurements::hex(&h.finalize())
}

struct Words<'a> {
    moved: Vec<(usize, &'a str, &'static str)>,
    produced: usize,
    pinned: usize,
    reads_as_pinned: bool,
}

impl<'a> Words<'a> {
    fn against_pin(transcript: &'a str) -> Self {
        let got: Vec<&'a str> = transcript.split_whitespace().collect();
        let want: Vec<&'static str> = LISTEN_TRANSCRIPT.split_whitespace().collect();
        let moved = got
            .iter()
            .zip(&want)
            .enumerate()
            .filter(|(_, (g, w))| g != w)
            .map(|(i, (g, w))| (i, *g, *w))
            .collect::<Vec<_>>();
        let reads_as_pinned = got.len() == want.len() && moved.len() <= LISTEN_MOVED_WORDS;
        Self {
            moved,
            produced: got.len(),
            pinned: want.len(),
            reads_as_pinned,
        }
    }
}

fn moved_fields(
    frames: usize,
    prompt_rows: usize,
    generated: usize,
    answer_digest: u64,
    words: &Words,
) -> Vec<String> {
    let mut moved = Vec::new();
    if frames != LISTEN_FRAMES {
        moved.push(format!("frames {frames} (pinned {LISTEN_FRAMES})"));
    }
    if prompt_rows != LISTEN_PROMPT_ROWS {
        moved.push(format!(
            "prompt {prompt_rows} (pinned {LISTEN_PROMPT_ROWS})"
        ));
    }
    if generated != LISTEN_GENERATED {
        moved.push(format!("generated {generated} (pinned {LISTEN_GENERATED})"));
    }
    if answer_digest != LISTEN_ANSWER_DIGEST {
        moved.push(format!(
            "answer_digest {answer_digest:016x} (pinned {LISTEN_ANSWER_DIGEST:016x})"
        ));
    }
    if words.produced != words.pinned {
        moved.push(format!(
            "words {} (pinned {})",
            words.produced, words.pinned
        ));
    }
    moved
}

fn moved_headline(moved: &[String], words: &Words) -> String {
    if !moved.is_empty() {
        moved.join(", ")
    } else if !words.moved.is_empty() {
        format!(
            "{} of {} words (listed below)",
            words.moved.len(),
            words.produced
        )
    } else {
        "the transcript's bytes only (every word at its pin)".to_string()
    }
}

pub fn check_listen(
    frames: usize,
    prompt_rows: usize,
    generated: usize,
    answer_digest: u64,
    transcript: &str,
) -> bool {
    let hash = sha256_hex(transcript.as_bytes());
    let words = Words::against_pin(transcript);
    let moved = moved_fields(frames, prompt_rows, generated, answer_digest, &words);
    let input_is_pinned = frames == LISTEN_FRAMES && prompt_rows == LISTEN_PROMPT_ROWS;
    let all_pinned = moved.is_empty() && hash == LISTEN_TRANSCRIPT_SHA256;
    println!(
        "witness listen frames={frames}/{LISTEN_FRAMES} prompt={prompt_rows}/{LISTEN_PROMPT_ROWS} \
         generated={generated}/{LISTEN_GENERATED} answer_digest={answer_digest:016x}/\
         {LISTEN_ANSWER_DIGEST:016x} transcript_sha256={hash}/{} all_pinned={all_pinned} \
         reads_as_pinned={}",
        LISTEN_TRANSCRIPT_SHA256, words.reads_as_pinned
    );
    if !all_pinned {
        println!("witness listen — moved: {}", moved_headline(&moved, &words));
        for (i, got, want) in &words.moved {
            println!("  word {i}: produced {got:?}, pinned {want:?}");
        }
    }
    if !words.reads_as_pinned {
        println!("  produced: {transcript:?}");
        println!("  pinned:   {LISTEN_TRANSCRIPT:?}");
    }
    words.reads_as_pinned && input_is_pinned
}

pub fn words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|word| {
            word.chars()
                .filter(|c| c.is_alphanumeric())
                .flat_map(char::to_lowercase)
                .collect::<String>()
        })
        .filter(|word| !word.is_empty())
        .collect()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RoundTrip {
    Holds,
    MissedEnding,
    RanLong { heard: usize, text: usize },
    Looped { said: usize },
}

impl RoundTrip {
    pub fn holds(&self) -> bool {
        *self == Self::Holds
    }
}

impl fmt::Display for RoundTrip {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use crate::transcribe::{REPEAT_GRAM, REPEAT_LIMIT};
        match self {
            Self::Holds => write!(
                f,
                "reaches the text's closing {SPEAK_TAIL_WORDS} words within \
                 {SPEAK_LONGER_BY_PERCENT}% of its length, no phrase past ×{REPEAT_LIMIT}"
            ),
            Self::MissedEnding => write!(
                f,
                "does not end with the text's closing {SPEAK_TAIL_WORDS} words, in order"
            ),
            Self::RanLong { heard, text } => write!(
                f,
                "says {heard} words where the text says {text}: more than \
                 {SPEAK_LONGER_BY_PERCENT}% longer"
            ),
            Self::Looped { said } => write!(
                f,
                "says one {REPEAT_GRAM}-word phrase {said} times over, past the \
                 ×{REPEAT_LIMIT} the guards allow a chunk"
            ),
        }
    }
}

pub fn round_trip(heard: &str, spoken: &str) -> RoundTrip {
    use crate::transcribe::{REPEAT_LIMIT, repeat_count};
    let (heard, spoken) = (words(heard), words(spoken));
    let tail = SPEAK_TAIL_WORDS.min(spoken.len());
    if tail == 0
        || heard.len() < tail
        || heard[heard.len() - tail..] != spoken[spoken.len() - tail..]
    {
        return RoundTrip::MissedEnding;
    }
    let allowed = spoken.len() + spoken.len() * SPEAK_LONGER_BY_PERCENT / 100;
    if heard.len() > allowed {
        return RoundTrip::RanLong {
            heard: heard.len(),
            text: spoken.len(),
        };
    }
    match repeat_count(&heard) {
        Some(said) if said > REPEAT_LIMIT => RoundTrip::Looped { said },
        _ => RoundTrip::Holds,
    }
}

pub fn check_speak_roundtrip(heard: &str, spoken: &str) -> bool {
    use crate::transcribe::{REPEAT_GRAM, REPEAT_LIMIT, repeat_count};
    let verdict = round_trip(heard, spoken);
    let heard_words = words(heard);
    println!(
        "witness speak-roundtrip holds={} heard_words={} spoken_words={} \
         worst_{REPEAT_GRAM}-gram=×{} limit=×{REPEAT_LIMIT} tail_words={SPEAK_TAIL_WORDS} \
         longer_by={SPEAK_LONGER_BY_PERCENT}% — {verdict}",
        verdict.holds(),
        heard_words.len(),
        words(spoken).len(),
        repeat_count(&heard_words).unwrap_or(0),
    );
    println!("  heard: {heard:?}");
    if !verdict.holds() {
        println!("  spoken: {spoken:?}");
    }
    verdict.holds()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reads_as_pinned(transcript: &str) -> bool {
        Words::against_pin(transcript).reads_as_pinned
    }

    #[test]
    fn a_sentence_off_its_words_is_not_the_pinned_one() {
        assert!(reads_as_pinned(LISTEN_TRANSCRIPT));
        assert!(!reads_as_pinned(""));
        assert!(!reads_as_pinned(
            &LISTEN_TRANSCRIPT.replace("the scientists who", "some people that")
        ));
    }

    #[test]
    fn the_witness_verdict_says_which_pins_held() {
        assert!(check_listen(
            LISTEN_FRAMES,
            LISTEN_PROMPT_ROWS,
            LISTEN_GENERATED,
            LISTEN_ANSWER_DIGEST,
            LISTEN_TRANSCRIPT
        ));
        assert!(check_listen(
            LISTEN_FRAMES,
            LISTEN_PROMPT_ROWS,
            LISTEN_GENERATED,
            LISTEN_ANSWER_DIGEST ^ 1,
            LISTEN_TRANSCRIPT
        ));
        assert!(check_listen(
            LISTEN_FRAMES,
            LISTEN_PROMPT_ROWS,
            LISTEN_GENERATED + 1,
            LISTEN_ANSWER_DIGEST,
            LISTEN_TRANSCRIPT
        ));
        assert!(check_listen(
            LISTEN_FRAMES,
            LISTEN_PROMPT_ROWS,
            LISTEN_GENERATED,
            LISTEN_ANSWER_DIGEST,
            &LISTEN_TRANSCRIPT.replace("emails", "letters")
        ));
        assert!(check_listen(
            LISTEN_FRAMES,
            LISTEN_PROMPT_ROWS,
            LISTEN_GENERATED,
            LISTEN_ANSWER_DIGEST,
            &LISTEN_TRANSCRIPT.replacen(", ", ",  ", 1)
        ));
        assert!(!check_listen(
            LISTEN_FRAMES + 1,
            LISTEN_PROMPT_ROWS,
            LISTEN_GENERATED,
            LISTEN_ANSWER_DIGEST,
            LISTEN_TRANSCRIPT
        ));
        assert!(!check_listen(
            LISTEN_FRAMES,
            LISTEN_PROMPT_ROWS + 1,
            LISTEN_GENERATED,
            LISTEN_ANSWER_DIGEST,
            LISTEN_TRANSCRIPT
        ));
        assert!(!check_listen(
            LISTEN_FRAMES,
            LISTEN_PROMPT_ROWS,
            LISTEN_GENERATED,
            LISTEN_ANSWER_DIGEST,
            "There were emails discovered"
        ));
    }

    #[test]
    fn the_round_trip_is_judged_on_the_texts_ending() {
        let spoken = (1..=64)
            .map(|i| format!("word{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let tail = "word61 word62 word63 word64";
        assert_eq!(
            round_trip(&format!("something else entirely {tail}"), &spoken),
            RoundTrip::Holds
        );
        assert_eq!(round_trip("", &spoken), RoundTrip::MissedEnding);
        assert_eq!(
            round_trip("word61 word62 word63", &spoken),
            RoundTrip::MissedEnding
        );
        assert_eq!(
            round_trip(&format!("some other opening {tail}"), &spoken),
            RoundTrip::Holds
        );
        assert_eq!(
            round_trip(&format!("{tail} {tail} {tail} {tail} {spoken}"), &spoken),
            RoundTrip::Looped { said: 5 }
        );
        assert_eq!(
            round_trip(&format!("{tail} {tail} {spoken}"), &spoken),
            RoundTrip::Holds
        );
        assert_eq!(
            round_trip(&format!("{spoken} {spoken}"), &spoken),
            RoundTrip::RanLong {
                heard: 128,
                text: 64
            }
        );
        let long_and_short = format!("{spoken} {spoken}");
        assert_eq!(
            round_trip(long_and_short.trim_end_matches(" word64"), &spoken),
            RoundTrip::MissedEnding
        );
    }
}
