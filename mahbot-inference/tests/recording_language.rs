// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A recording's language is decided once and held for the whole recording: every region comes
//! back in the recording's own script, and no span the arm without the rule read is lost. Both
//! arms are read in one process, the loose one under `MAHBOT_LANGUAGE=0`.

mod support;

use std::collections::BTreeMap;
use std::path::Path;

use mahbot_inference::ced::CED_MODEL;
use mahbot_inference::loader::Role;
use mahbot_inference::paths;
use mahbot_inference::transcribe::{RATE, Transcriber};

/// The recordings, in the order they are read: name, byte size and SHA-256.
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

/// 100 s in: past the LibriVox disclaimer that opens `ru-a1`.
const WINDOW_START_SECONDS: usize = 100;

/// The shorter arm's window length.
const WINDOW_SECONDS: usize = 30;

/// The whole pinned set's window length: the span the bar was pinned at.
const FULL_WINDOW_SECONDS: usize = 40;

/// The recording the shorter arm reads.
const SINGLE_RECORDING: usize = 0;

/// The scripts the bar distinguishes: a tie Cyrillic is not part of needs two other buckets.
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

/// The largest share of a region's letters is Cyrillic, and no two scripts tie. Text with no
/// letters is not judged.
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

/// Read one recording's window through the product twice, the loose arm under `MAHBOT_LANGUAGE=0`.
fn read_recording(
    transcriber: &mut Transcriber,
    (name, bytes, sha256): (&'static str, u64, &str),
    window_seconds: usize,
) -> Reading {
    let path = paths::asr_samples().join(name);
    verify(&path, bytes, sha256);
    // The file is pinned whole above, so a window is a window of the pinned recording.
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
    // What each arm said in another script, with its text: the text is what a failure names.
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
    // No span the arm without the rule read may come back unread with it: a disagreeing region
    // turned unread would pass the bar by saying nothing. Spans, not indexes, because a re-read
    // can split or join neighbouring regions.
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
    // A span the loose arm read in another script comes back in the recording's script. No pinned
    // window carries the case today: this is what fails when one returns and the rule misses it.
    for (start, end, why) in &strays_without {
        let fixed = covering(*start, *end).is_some_and(|region| {
            cyrillic_dominates(region.text.as_deref().unwrap_or_default()).is_ok()
        });
        assert!(
            fixed,
            "{name}: the rule left {why} as it read it without the rule"
        );
    }
    let loose_read = loose.regions.iter().filter(|region| region.read).count();
    let strays = strays_of(&held);
    Reading {
        name,
        loose_read,
        strays,
        lost,
    }
}

/// The arm without the rule read something, no span it read came back unread, and nothing came
/// back in another script.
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

/// One recording's own speech must come back in its own script.
#[test]
fn a_russian_recording_comes_back_in_cyrillic() {
    let _alone = alone();
    // The shared reader names what is absent and the check skips.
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

/// The whole pinned set, at [`FULL_WINDOW_SECONDS`].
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

/// The switch is process-global, so this binary's two subjects take one lock.
fn alone() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// A recording is pinned by its size and its bytes before it is read, and it is required: an
/// absent file fails rather than shrinking the check.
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
