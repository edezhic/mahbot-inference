// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A recording's language is decided once and held for the whole recording.
//!
//! Every piece of a recording is read on its own prompt, and a short or quiet piece can name a
//! different language than the rest — and then comes back wholly in that language, inside
//! otherwise Russian audio: without the rule, one region of `ru-a1` came back in Latin script
//! where its neighbours were Russian. The product decides the recording's language
//! from the pieces' own verdicts and reads the pieces that disagree again with it declared
//! ([`mahbot_inference::transcribe`]); this is the bar it is held to: the recording's own
//! speech carries no text in another script.
//!
//! The window read here starts past the LibriVox disclaimer that opens `ru-a1`, whose only Latin
//! content is a site name, so the bar judges speech and never an address; what a piece length
//! costs is in [`mahbot_inference::transcribe::CUT_SECONDS`]' table.
//!
//! [`a_russian_recording_comes_back_in_cyrillic`] reads one recording —
//! [`SINGLE_RECORDING`]'s [`WINDOW_SECONDS`]-long window, the one the rule's case was first
//! seen on — and the whole pinned set is
//! [`every_pinned_recording_comes_back_in_cyrillic`] at [`FULL_WINDOW_SECONDS`]. Both are
//! hand-run: `cargo test --release -p mahbot-inference --features hand-run --test
//! recording_language -- --include-ignored --nocapture` runs the file, and the routine round
//! does not build this target.
//!
//! Either way a window ([`WINDOW_START_SECONDS`] in) is read twice in one process: with its
//! language held over the pieces, and on the arm that reads every piece on its own verdict
//! (`MAHBOT_LANGUAGE=0`). The recordings are pinned whole by byte size and SHA-256; the
//! window is read in memory ([`Transcriber::transcribe`]), and the file entry point belongs
//! to the corpus run and the hand-run checks. The rule's own case — a region in another
//! script on the arm without it — is no longer in this material: the recogniser's own level
//! reads every pinned window in its own script before the declaration, so on these recordings
//! the check cannot tell a wired rule from an unwired one. What it does assert is the outcome
//! — every region comes back in the recording's script, and no span the arm without the rule
//! read is lost — and, whenever the case returns, that the rule repairs every stray the arm
//! without it produced. The rule's logic itself is unit-tested in `transcribe` (the vote, the
//! strays and the hold).
//!
//! Both recordings are required: one that is missing fails the check rather than shrinking it.
//!
//! Nothing is compared against an expected text: the bar is the script of what came back, so
//! it holds for any recording in any language the model supports and is not tuned to what
//! any recording says.
mod support;

use std::collections::BTreeMap;
use std::path::Path;

use mahbot_inference::ced::CED_MODEL;
use mahbot_inference::loader::Role;
use mahbot_inference::paths;
use mahbot_inference::transcribe::{RATE, Transcriber};

/// The recordings, in the order they are read: name, byte size and SHA-256. Each is mono
/// 16 kHz PCM s16le — `ru-a1` reads literary prose (from LibriVox, whose Russian disclaimer
/// opens the recording), `ru-a3` is one voice reading a modern Russian essay aloud.
const RECORDINGS: [(&str, u64, &str); 2] = [
    (
        "ru-a1.wav",
        6_400_296,
        "57675594c05d17e10ef9cf76b378f2faa6b4cfd269bab7ef14231a133c6ea15b",
    ),
    (
        "ru-a3.wav",
        4_637_780,
        "245a18f2320d086d85287e1eb2031c47867b394a9cdf3bdaa3bc065d3b7e5c6c",
    ),
];

/// The window start both arms read: 100 s in — past the LibriVox disclaimer of `ru-a1` and over
/// the stretch the rule's case was first seen on.
const WINDOW_START_SECONDS: usize = 100;

/// The shorter arm's window length: 30 s. The whole recording would spend most of a hand-run
/// round on one check.
const WINDOW_SECONDS: usize = 30;

/// The whole pinned set's window length: 40 s — the span the bar was pinned at, kept so the
/// shorter arm did not shorten the set.
const FULL_WINDOW_SECONDS: usize = 40;

/// The recording the shorter arm reads: `ru-a1`, the one whose window the rule's case was
/// first seen on. The other is read by [`every_pinned_recording_comes_back_in_cyrillic`].
const SINGLE_RECORDING: usize = 0;

/// The scripts the bar distinguishes. The bar is "the largest share of a region's letters is
/// Cyrillic and no two scripts tie", so two buckets beside Cyrillic are enough to see a tie
/// Cyrillic is not part of, and every letter of any other script lands in the third.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Script {
    Cyrillic,
    Latin,
    Other,
}

/// The script one letter is written in.
fn script(c: char) -> Script {
    match c as u32 {
        0x0400..=0x052F | 0x1C80..=0x1C8F | 0x2DE0..=0x2DFF | 0xA640..=0xA69F => Script::Cyrillic,
        0x0041..=0x005A
        | 0x0061..=0x007A
        | 0x00C0..=0x024F
        | 0x1E00..=0x1EFF
        | 0x2C60..=0x2C7F
        | 0xA720..=0xA7FF => Script::Latin,
        _ => Script::Other,
    }
}

/// The bar, for one region's text: the largest share of its letters is Cyrillic, and no two
/// scripts tie. Text with no letters is not judged — digits and punctuation are written in no
/// script, and a region of them says nothing about the language.
fn cyrillic_dominates(text: &str) -> Result<(), String> {
    let mut letters: BTreeMap<Script, usize> = BTreeMap::new();
    for c in text.chars().filter(|c| c.is_alphabetic()) {
        *letters.entry(script(c)).or_default() += 1;
    }
    let Some((&most, &count)) = letters.iter().max_by_key(|(_, count)| **count) else {
        return Ok(());
    };
    let counts = || {
        letters
            .iter()
            .map(|(script, count)| format!("{script:?} {count}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    if letters.values().filter(|held| **held == count).count() > 1 {
        return Err(format!("the scripts tie: {}", counts()));
    }
    if most != Script::Cyrillic {
        return Err(format!("the most letters are not Cyrillic: {}", counts()));
    }
    Ok(())
}

/// The bar itself, where no model is needed — so it is pinned on a host with no recordings
/// too: Cyrillic dominates a Russian reading, another script does not, a tie is not a
/// dominant script, and a region with no letters is not judged.
#[test]
fn the_bar_is_the_script_of_the_text() {
    let _alone = alone();
    for russian in [
        "Уехали, брат, встречай.",
        "и никуда эвакуироваться.",
        "Привет, мир! 1941 — 1945.",
    ] {
        assert_eq!(cyrillic_dominates(russian), Ok(()), "{russian:?}");
    }
    for other in [
        "We left, brother.",
        "And nowhere to evacuate.",
        // The largest share is Cyrillic's neighbour, not Cyrillic.
        "Привет Windows",
        // A tie, between Cyrillic and a script it is not tied to by name.
        "абαβ",
    ] {
        assert!(
            cyrillic_dominates(other).is_err(),
            "{other:?} must not pass the bar"
        );
    }
    for no_letters in ["", "   ", "1941 — 1945…", "♪ ♪"] {
        assert_eq!(
            cyrillic_dominates(no_letters),
            Ok(()),
            "{no_letters:?} is written in no script"
        );
    }
}

/// What one recording's two arms said, for the bar to judge.
struct Reading {
    name: &'static str,
    loose_read: usize,
    strays: Vec<(usize, usize, String)>,
    lost: Vec<String>,
}

/// Read one recording's window through the product twice — with the recording's language held
/// over its pieces, and on the arm that reads every piece on its own verdict — and return what
/// each arm said.
fn read_recording(
    transcriber: &mut Transcriber,
    (name, bytes, sha256): (&'static str, u64, &str),
    window_seconds: usize,
) -> Reading {
    let path = paths::asr_samples().join(name);
    verify(&path, bytes, sha256);
    // The window, through the product's own entry point; the file is pinned whole above, so a
    // window is a window of the pinned recording and not of whatever is there.
    let audio = mahbot_inference::host::wav_mono_16k(
        &path.to_string_lossy(),
        WINDOW_START_SECONDS * RATE as usize,
        window_seconds * RATE as usize,
    )
    .unwrap_or_else(|error| panic!("{name}: {error:#}"));
    let held = transcriber
        .transcribe(&audio, RATE)
        .unwrap_or_else(|error| panic!("{name}: {error:#}"));
    let loose = support::with_switch("MAHBOT_LANGUAGE", "0", || {
        transcriber.transcribe(&audio, RATE)
    })
    .unwrap_or_else(|error| panic!("{name}, without the rule: {error:#}"));
    // What each arm said in another script, with its text: the count is the bar and the text is
    // what a failure has to name.
    let strays_of = |out: &mahbot_inference::transcribe::Transcription| {
        let mut strays = Vec::new();
        for region in out.regions.iter().filter(|region| region.read) {
            let text = region.text.as_deref().unwrap_or_default();
            let at = format!(
                "{:.3}–{:.3} s",
                out.seconds(region.start),
                out.seconds(region.end)
            );
            if let Err(why) = cyrillic_dominates(text) {
                strays.push((region.start, region.end, format!("{at}: {why} — {text:?}")));
            }
        }
        strays
    };
    // Never lose a reading: no span the arm without the rule read may come back unread with it —
    // a disagreeing region turned unread would pass the bar by saying nothing. Spans, not region
    // indexes: a re-read that gains a reading can split or join neighbouring regions, and that
    // is the rule working, not a loss.
    let covering = |start: usize, end: usize| {
        held.regions
            .iter()
            .find(|region| region.read && region.start <= start && end <= region.end)
    };
    let lost: Vec<String> = loose
        .regions
        .iter()
        .filter(|region| region.read)
        .filter(|region| covering(region.start, region.end).is_none())
        .map(|region| {
            format!(
                "{:.3}–{:.3} s",
                loose.seconds(region.start),
                loose.seconds(region.end)
            )
        })
        .collect();
    let strays_without = strays_of(&loose);
    // The rule's own case: a span the arm without it read in another script comes back in the
    // recording's script with it. No pinned window carries the case today, so this loop is
    // dormant — it is what fails when one returns and the rule does not repair it.
    for (start, end, why) in &strays_without {
        let fixed = covering(*start, *end).is_some_and(|region| {
            cyrillic_dominates(region.text.as_deref().unwrap_or_default()).is_ok()
        });
        assert!(
            fixed,
            "{name}: the rule left {why} as it read it without the rule"
        );
    }
    let duration_s = held.duration_s();
    let regions = held.regions.len();
    let read = held.regions.iter().filter(|region| region.read).count();
    let loose_read = loose.regions.iter().filter(|region| region.read).count();
    let strays = strays_of(&held);
    println!(
        "{name}: {duration_s:.1} s, {regions} regions, {read} read, {loose_read} without the \
         rule, {} in another script without it, {} with it",
        strays_without.len(),
        strays.len()
    );
    Reading {
        name,
        loose_read,
        strays,
        lost,
    }
}

/// The assertions every recording carries: the arm without the rule read something, no span it
/// read came back unread, and nothing came back in another script.
fn judge(reading: &Reading, failures: &mut Vec<String>) {
    let Reading {
        name,
        loose_read,
        lost,
        strays,
    } = reading;
    assert!(
        *loose_read > 0,
        "{name}: the product without the rule read nothing"
    );
    assert!(
        lost.is_empty(),
        "{name}: {} span(s) the arm without the rule read came back unread: {}",
        lost.len(),
        lost.join(", ")
    );
    for (_, _, why) in strays {
        failures.push(format!("{name} {why}"));
    }
}

/// A recording's own speech must come back in its own script.
///
/// Reads one recording — [`SINGLE_RECORDING`]'s window — through the product twice, with the
/// recording's language held over its pieces and on the arm that reads every piece on its own
/// verdict. The whole pinned set is [`every_pinned_recording_comes_back_in_cyrillic`].
#[test]
fn a_russian_recording_comes_back_in_cyrillic() {
    let _alone = alone();
    // A tree without the recognition pair or the tagger is not a machine this check can run on:
    // the shared reader names what is absent and the check skips.
    if support::pair_paths(Role::Recognition, &[CED_MODEL]).is_none() {
        return;
    }
    let mut transcriber = Transcriber::open_product(support::ceiling_mib())
        .unwrap_or_else(|error| panic!("the product's open: {error:#}"));
    let reading = read_recording(
        &mut transcriber,
        RECORDINGS[SINGLE_RECORDING],
        WINDOW_SECONDS,
    );
    let mut failures = Vec::new();
    judge(&reading, &mut failures);
    assert!(
        failures.is_empty(),
        "a recording came back with text in another script:\n{}",
        failures.join("\n")
    );
}

/// The whole pinned set, at [`FULL_WINDOW_SECONDS`]: every recording's own speech must come back
/// in its own script. Not paid on every round — the hand-run command runs it.
#[test]
#[ignore = "the whole pinned set; the hand-run command runs it"]
fn every_pinned_recording_comes_back_in_cyrillic() {
    let _alone = alone();
    if support::pair_paths(Role::Recognition, &[CED_MODEL]).is_none() {
        return;
    }
    let mut transcriber = Transcriber::open_product(support::ceiling_mib())
        .unwrap_or_else(|error| panic!("the product's open: {error:#}"));
    let mut failures = Vec::new();
    for recording in RECORDINGS {
        let reading = read_recording(&mut transcriber, recording, FULL_WINDOW_SECONDS);
        judge(&reading, &mut failures);
    }
    assert!(
        failures.is_empty(),
        "a recording came back with text in another script:\n{}",
        failures.join("\n")
    );
}

/// The switch the check flips is process-global, and `std::env::set_var` is unsafe while
/// another thread may read the environment: this binary's two subjects take this lock, so only
/// one of them is ever inside a test while the key is set.
fn alone() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// A recording is pinned by its size and its bytes before it is read, and it is required: the
/// check runs on this machine's installed material, so a file that is absent fails rather than
/// shrinking the check, and a file that is not the pinned one fails naming both figures.
fn verify(path: &Path, bytes: u64, sha256: &str) {
    use sha2::{Digest as _, Sha256};
    let data = std::fs::read(path).unwrap_or_else(|error| {
        panic!(
            "the pinned recording {} is required: {error}",
            path.display()
        )
    });
    assert_eq!(
        data.len() as u64,
        bytes,
        "{} is {} bytes, not the pinned {bytes}",
        path.display(),
        data.len()
    );
    let actual = format!("{:x}", Sha256::digest(&data));
    assert_eq!(
        actual,
        sha256,
        "{} hashes {actual}, the pin says {sha256}",
        path.display()
    );
}
