// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The one measurement of transcription accuracy: word-level edit distance between a
//! recording's reading and a reference span of its text, per source and per piece aim.
//!
//! Every other pin in this crate holds the model's output to itself, or to a reading the tree
//! pins as the recogniser said it (`product_checks::LONG_READINGS`). This one compares a
//! reading with what was said, at word level, across a set of sources. Its number is what
//! chooses [`transcribe::CUT_SECONDS`], the cut's window shape and the level the recogniser
//! reads at (`transcribe::RECOGNISER_GAIN`), and its cut-quality count is what the rule that
//! places a cut rests on; it is a measurement, not a gate.
//!
//! # The count
//!
//! Word-level edit distance — substitutions plus deletions plus insertions — between the
//! reference span and the transcript, after normalising case, punctuation and `ё`/`е`.
//! Digits and abbreviations are not expanded: the reading speaks numbers as words while a
//! published text writes them as digits, so the absolute counts carry that much; the
//! comparison across aims does not. Hyphens split a word, in the reference and the reading
//! alike.
//!
//! # The material
//!
//! Audio and reference texts live beside this crate's models, never in the repository, and
//! are pinned by byte size and SHA-256 in `<models>/asr-samples/accuracy/manifest.json`.
//! The manifest is pinned here by its own size and hash, and it pins the recognition model
//! as well: a wrong-word count taken on an unpinned model is not reproducible. Each source
//! states its terms in the manifest. The sources:
//!
//! * `common-voice` — Mozilla Common Voice Russian validated clips (CC0), recorded by many
//!   speakers on their own devices. The "voice message" reality: short, noisy, varied.
//! * `farfield` — SberDevices Golos, farfield domain (CC BY 4.0): spontaneous speech
//!   recorded 3–5 m from a smart speaker in a real room, human-annotated.
//! * `podcast` — the monologue in `asr-samples/ru-a3.wav`, one voice reading a modern
//!   Russian essay aloud. It has no published text, and a reference made from the
//!   product's own readings would measure the product against itself, so it is pinned and
//!   printed as not measured.
//! * `tedx` — multilingual TEDx Russian talks with human sentence-level transcripts. Its
//!   licence forbids redistribution and derivatives, so audio and text would be pinned by
//!   hash and measured, never shipped; the corpus is not installed on this machine, so the
//!   manifest lists it as unavailable.
//!
//! A source that cannot be measured prints why and is left out; the others still run. The
//! count is reported per source and never pooled: a change that helps one kind of clip and
//! hurts another is the answer, and it is visible only this way. Every measured recording is a
//! short utterance — the longest is under fifteen seconds — so the count speaks for
//! short-utterance recognition and says nothing about a long reading.
//!
//! # The sweep
//!
//! Every arm runs with the filler guard already scaled to its own aim
//! ([`transcribe::FILLER_WORDS`] over a piece as long as that arm's aim), so a refused short
//! reading cannot penalise a short arm.
//! `MAHBOT_ACCURACY_AIMS` (`7,6,5,4,3,2,1`) and `MAHBOT_ACCURACY_SHAPES` (`back,both`) select
//! the arms and `MAHBOT_ACCURACY_SOURCES` the sources; the shipped cut is always the first
//! arm, and [`arms`] says which aims it leaves out and why. Run with
//! `cargo test --release -p mahbot-inference --features hand-run --test
//! transcript_accuracy -- --ignored --test-threads=1`.
//!
//! # The account
//!
//! The far field's wrong words, one clip at a time: each clip's reference, what the product
//! heard, the alignment between them, the clip's own peak, gain, spans and pieces, and every
//! wrong word's bucket — ours, material or reference — from the listening judgement [`NOT_OURS`]
//! records. The same audio is read once more with no detector spans, so a word the span path
//! dropped can be shown to be in it. It transcribes and re-reads all 63 clips, so it is taken only
//! when `MAHBOT_ACCOUNT` is set; `MAHBOT_ACCURACY_SOURCES` filters it like the sweep, and
//! `MAHBOT_ACCOUNT_CLIPS` limits it to named clips.
//!
//! # The cut
//!
//! Every arm also reports the cut-quality count beside its words: how many pieces its division
//! makes and how many of those cuts land on speech, under the definition
//! [`transcribe::Plan::quality`] states. The `previous` arm — the rule the tree
//! shipped before a cut looked for a pause, the quietest hop in the half second
//! ([`Cut::quietest_at`]) — runs beside the shipped one, so both are counted on one tree and
//! the same audio. The seam column below counts a different defect: a word duplicated across a
//! boundary, which the material barely shows, not a word torn in half by one.
//!
//! # The seam
//!
//! A region can open with the word the region before it ended on, which a de-duplication at
//! the seam would remove. The `seams` column counts them, and at the shipped aim it is zero on
//! every source. A helper that would remove those, and could also delete a repetition the
//! speaker made, does not earn its place; the one the crate carried was removed. What the cut
//! does about seams is place them where the speech pauses — `transcribe::nearest_pause`'s
//! business, reached either side of a share by [`transcribe::CUT_TWO_SIDED`] and priced in
//! [`transcribe::CUT_SECONDS`].

use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use mahbot_inference::graphs;
use mahbot_inference::host;
use mahbot_inference::paths;
use mahbot_inference::transcribe::{self, Cut, Transcriber};

mod support;

/// The manifest, pinned by size and SHA-256. Every audio file and reference text it names
/// is pinned the same way inside it.
const MANIFEST_BYTES: u64 = 54_881;
const MANIFEST_SHA256: &str = "f7611b1eec7032095b86efb0e84f07615cbe0c8475a7574af529c24218b57c52";

/// The aims the sweep reads, in seconds, and the window shapes it reads them with: one
/// second at a time down from the aim the tree shipped, so no length is skipped.
const AIMS: [usize; 7] = [7, 6, 5, 4, 3, 2, 1];
const SHAPES: [(&str, bool); 2] = [("back", false), ("both", true)];

fn manifest_path() -> PathBuf {
    paths::asr_samples().join("accuracy").join("manifest.json")
}

/// One pinned file: what it is, where it is, and what it must be.
struct Pinned {
    path: PathBuf,
    bytes: u64,
    sha256: String,
}

impl Pinned {
    /// The file, or `None` when it is absent — a source that is not installed is not a
    /// failure. A file that is there and does not match its pin is: the material moved.
    fn verify(&self) -> Option<()> {
        let Ok(meta) = std::fs::metadata(&self.path) else {
            return None;
        };
        assert_eq!(
            meta.len(),
            self.bytes,
            "{} is {} bytes, the pin says {}",
            self.path.display(),
            meta.len(),
            self.bytes
        );
        let digest = sha256(&self.path);
        assert_eq!(
            digest,
            self.sha256,
            "{} hashes to {digest}, the pin says {}",
            self.path.display(),
            self.sha256
        );
        Some(())
    }
}

/// One recording of a source and the reference span of its text.
struct Entry {
    audio: Pinned,
    /// Seconds of the recording before the reference span begins, cut off by time rather than
    /// matched word by word.
    skip_seconds: f64,
    /// The reference words: the whole text, or the span `[start, end)` of it.
    reference: Vec<String>,
}

/// One kind of material: what it is, under what terms, and its recordings.
struct Source {
    name: String,
    terms: String,
    entries: Vec<Entry>,
}

/// A word of normalised text: lowercased, `ё` folded to `е`, punctuation and hyphens split
/// away. Digits stay — the reading speaks them as words and the reference writes them as
/// digits, which the manifest's terms own.
fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .replace('ё', "е")
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_string)
        .collect()
}

/// Everything a transcription's regions said, as words.
fn heard_words(out: &transcribe::Transcription) -> Vec<String> {
    words(
        &out.regions
            .iter()
            .filter_map(|region| region.text.as_deref())
            .collect::<Vec<_>>()
            .join(" "),
    )
}

fn sha256(path: &Path) -> String {
    let mut file = std::fs::File::open(path).expect("the pinned file opens");
    let mut hasher = Sha256::new();
    std::io::copy(&mut file, &mut hasher).expect("the pinned file reads");
    format!("{:x}", hasher.finalize())
}

/// The manifest's JSON, read from the models root and held to its own pin.
fn manifest() -> Option<serde_json::Value> {
    let path = manifest_path();
    if !path.is_file() {
        eprintln!(
            "skip: {} is not installed, so the accuracy material was not measured",
            path.display()
        );
        return None;
    }
    let bytes = std::fs::metadata(&path)
        .expect("the manifest's metadata")
        .len();
    assert_eq!(bytes, MANIFEST_BYTES, "{} moved", path.display());
    assert_eq!(sha256(&path), MANIFEST_SHA256, "{} moved", path.display());
    let text = std::fs::read_to_string(&path).expect("the manifest reads");
    Some(serde_json::from_str(&text).expect("the manifest parses"))
}

fn pinned(root: &Path, value: &serde_json::Value) -> Pinned {
    Pinned {
        path: root.join(value["file"].as_str().expect("a file")),
        bytes: value["bytes"].as_u64().expect("a byte count"),
        sha256: value["sha256"].as_str().expect("a hash").to_string(),
    }
}

/// The recognition model the counts are taken on, or `None` with the reason printed: a count
/// taken on an unpinned model is not reproducible, and a machine without the file skips rather
/// than failing.
fn model_installed(root: &Path, value: &serde_json::Value) -> Option<()> {
    let model = pinned(root, &value["model"]);
    if model.verify().is_some() {
        return Some(());
    }
    eprintln!(
        "skip: the recognition model {} is not installed",
        model.path.display()
    );
    None
}

/// The sources whose material is installed, in manifest order. A source with any recording or
/// reference text absent is printed and left out — one missing clip leaves the whole source
/// unmeasured rather than silently shrinking it. The sources the set names but cannot measure
/// at all are printed with their reasons first, so an unmeasured source is never mistaken for
/// one that was measured.
fn sources(root: &Path, value: &serde_json::Value) -> Vec<Source> {
    for missing in value["unavailable"].as_array().into_iter().flatten() {
        eprintln!(
            "skip source `{}`: {}",
            missing["name"].as_str().expect("a name"),
            missing["reason"].as_str().expect("a reason")
        );
    }
    let mut out = Vec::new();
    for source in value["sources"].as_array().expect("sources") {
        let name = source["name"].as_str().expect("a name").to_string();
        let mut entries = Vec::new();
        let mut absent: Option<String> = None;
        for entry in source["entries"].as_array().expect("entries") {
            let audio = pinned(root, &entry["audio"]);
            if audio.verify().is_none() {
                absent = Some(format!("{} is not installed", audio.path.display()));
                break;
            }
            let text = match entry.get("text") {
                Some(text) if text.is_object() => {
                    let pinned = pinned(root, text);
                    if pinned.verify().is_none() {
                        absent = Some(format!("{} is not installed", pinned.path.display()));
                        break;
                    }
                    std::fs::read_to_string(&pinned.path).expect("the reference text reads")
                }
                // A source whose reference text is not installed — or does not exist — is
                // skipped with its own reason, not measured empty.
                Some(_) => {
                    absent = Some(match entry.get("note").and_then(|note| note.as_str()) {
                        Some(note) => format!("`{name}` is not measured — {note}"),
                        None => format!("the reference text for `{name}` is not installed"),
                    });
                    break;
                }
                None => entry["text_inline"]
                    .as_str()
                    .expect("a reference text")
                    .to_string(),
            };
            let mut reference = words(&text);
            if let Some(span) = entry.get("span") {
                let start = span[0].as_u64().expect("a start word") as usize;
                let end = span[1].as_u64().expect("an end word") as usize;
                reference = reference[start..end].to_vec();
                // The span's own first and last words, so the indices are named and a
                // re-cut of the text cannot move them silently.
                if let Some(named) = entry.get("span_words") {
                    assert_eq!(
                        named["first"].as_str(),
                        reference.first().map(String::as_str),
                        "the span's first word is not the one the manifest names"
                    );
                    assert_eq!(
                        named["last"].as_str(),
                        reference.last().map(String::as_str),
                        "the span's last word is not the one the manifest names"
                    );
                }
            }
            entries.push(Entry {
                audio,
                skip_seconds: entry["skip_seconds"].as_f64().unwrap_or(0.0),
                reference,
            });
        }
        if let Some(missing) = absent {
            eprintln!("skip source `{name}`: {missing}");
            continue;
        }
        out.push(Source {
            name,
            terms: source["terms"].as_str().unwrap_or("").to_string(),
            entries,
        });
    }
    out
}

/// The installed sources `MAHBOT_ACCURACY_SOURCES` names, and every one when it does not. A name
/// that is not among them fails: a filter that matched nothing would run the measurement over no
/// material and report success.
fn selected(installed: Vec<Source>) -> Vec<Source> {
    let Ok(only) = std::env::var("MAHBOT_ACCURACY_SOURCES") else {
        return installed;
    };
    let named: Vec<&str> = only
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .collect();
    let known: Vec<&str> = installed
        .iter()
        .map(|source| source.name.as_str())
        .collect();
    for name in &named {
        assert!(
            known.contains(name),
            "`{name}` is not an installed accuracy source; this machine has: {}",
            known.join(", ")
        );
    }
    installed
        .into_iter()
        .filter(|source| named.contains(&source.name.as_str()))
        .collect()
}

/// One entry read at one arm: its reading, the regions it returned, how many were read,
/// the wrong-word count against its reference span, the seams where a region opens with the
/// word the one before it ended on — what a seam de-duplication would have to remove — the
/// seconds each piece it read actually held, and the plan's own cut-quality count.
struct Count {
    wrong: usize,
    words: usize,
    regions: usize,
    read: usize,
    heard: usize,
    seams: usize,
    pieces: Vec<f64>,
    cuts: usize,
    on_speech: usize,
    plan_longest: usize,
}

/// An entry's audio as every reading reads it: its file from [`Entry::skip_seconds`] on, at
/// [`transcribe::RATE`].
fn load(entry: &Entry) -> Vec<f32> {
    let offset = (entry.skip_seconds * f64::from(transcribe::RATE)).round() as usize;
    host::wav_mono_16k(&entry.audio.path.display().to_string(), offset, usize::MAX)
        .unwrap_or_else(|error| panic!("{}: {error:#}", entry.audio.path.display()))
}

fn read_entry(transcriber: &mut Transcriber, entry: &Entry, cut: Cut) -> Count {
    let audio = load(entry);
    let quality = transcribe::plan(&audio, cut).quality;
    let out = transcriber
        .transcribe_with_cut(&audio, transcribe::RATE, cut)
        .unwrap_or_else(|error| panic!("{}: {error:#}", entry.audio.path.display()));
    let heard = heard_words(&out);
    let mut seams = 0;
    let mut pieces = Vec::new();
    let mut previous: Option<String> = None;
    for region in out.regions.iter().filter(|region| region.read) {
        pieces.push(out.seconds(region.end - region.start));
        let region_words = words(region.text.as_deref().unwrap_or_default());
        if previous.is_some() && previous.as_ref() == region_words.first() {
            seams += 1;
        }
        previous = region_words.last().cloned();
    }
    Count {
        wrong: wrongs(&entry.reference, &heard).len(),
        words: entry.reference.len(),
        regions: out.regions.len(),
        read: out.regions.iter().filter(|region| region.read).count(),
        heard: heard.len(),
        seams,
        pieces,
        cuts: quality.cuts,
        on_speech: quality.on_speech,
        plan_longest: quality.longest_samples,
    }
}

/// The arms the run measures: the shipped cut first, the rule it replaced beside it, then the
/// requested sweep.
///
/// The `previous` arm is [`Cut::quietest_at`] at the shipped aim and shape — the quietest hop in
/// the half second, whether it is a pause or a dip inside a word — so the cut-quality count and
/// the wrong words are compared on one tree and the same audio rather than against a figure from
/// an older take.
///
/// An aim longer than the ladder's top rung is named and left out rather than run: the cut
/// caps every piece at the ladder, so the arm would measure a shorter aim than it names, and
/// a length the ladder cannot serve is evidence about the trend, not a candidate.
/// `MAHBOT_ACCURACY_AIMS` (`7,6,5,4,3,2,1`) and `MAHBOT_ACCURACY_SHAPES` (`back,both`) select
/// the sweep; an arm that is the shipped cut is not measured twice.
fn arms() -> Vec<(String, Cut)> {
    let mut cuts = vec![
        ("shipped".to_string(), Cut::SHIPPED),
        (
            "previous".to_string(),
            Cut::quietest_at(transcribe::CUT_SECONDS, transcribe::CUT_TWO_SIDED),
        ),
    ];
    let aims: Vec<usize> = match std::env::var("MAHBOT_ACCURACY_AIMS") {
        Ok(value) => value
            .split(',')
            .map(|aim| {
                let aim = aim.trim();
                aim.parse()
                    .unwrap_or_else(|_| panic!("`{aim}` is not an aim in whole seconds"))
            })
            .collect(),
        Err(_) => AIMS.to_vec(),
    };
    let shapes: Vec<(&str, bool)> = match std::env::var("MAHBOT_ACCURACY_SHAPES") {
        Ok(value) => value
            .split(',')
            .map(|shape| match shape.trim() {
                "back" => SHAPES[0],
                "both" => SHAPES[1],
                other => panic!("`{other}` is not `back` or `both`"),
            })
            .collect(),
        Err(_) => SHAPES.to_vec(),
    };
    let top = transcribe::FRAME_RUNGS[transcribe::FRAME_RUNGS.len() - 1];
    let top_seconds = top * graphs::MEL_HOP / transcribe::RATE as usize;
    for aim in aims {
        for (name, two_sided) in &shapes {
            let cut = Cut::at(aim, *two_sided);
            if aim > top_seconds {
                eprintln!(
                    "arm {aim}s/{name} is not measured: its aim is past the ladder's top rung \
                     ({top} frames), so the cut would cap its pieces below the aim"
                );
            } else if cut != Cut::SHIPPED {
                cuts.push((format!("{aim}s/{name}"), cut));
            }
        }
    }
    cuts
}

/// **The wrong-word count per source and per aim.** The number that decides the piece
/// length. Each source is reported on its own; the arms run in one process over one model.
#[test]
#[ignore = "measures the installed accuracy material; run by hand"]
fn the_wrong_word_count_per_source_and_aim() {
    let _solo = support::solo("transcript accuracy");
    let Some(value) = manifest() else {
        return;
    };
    let root = paths::root();
    if model_installed(&root, &value).is_none() {
        return;
    }
    let installed = selected(sources(&root, &value));
    if installed.is_empty() {
        eprintln!("skip: no accuracy source is installed");
        return;
    }
    let mut transcriber =
        Transcriber::open_product(support::ceiling_mib()).expect("the product's transcriber opens");
    let cuts = arms();
    for source in &installed {
        println!("source {} — {}", source.name, source.terms);
        for (name, cut) in &cuts {
            let mut total = Count {
                wrong: 0,
                words: 0,
                regions: 0,
                read: 0,
                heard: 0,
                seams: 0,
                pieces: Vec::new(),
                cuts: 0,
                on_speech: 0,
                plan_longest: 0,
            };
            for entry in &source.entries {
                let count = read_entry(&mut transcriber, entry, *cut);
                total.wrong += count.wrong;
                total.words += count.words;
                total.regions += count.regions;
                total.read += count.read;
                total.heard += count.heard;
                total.seams += count.seams;
                total.pieces.extend_from_slice(&count.pieces);
                total.cuts += count.cuts;
                total.on_speech += count.on_speech;
                total.plan_longest = total.plan_longest.max(count.plan_longest);
            }
            // The piece length the arm actually produced, beside the aim it is labelled with: a
            // piece's even share is at most the aim and a cut may move it by the search reach, so
            // a piece can run past the aim and the two must be read together or the label hides
            // what was measured. The median is over the pieces the call read: a refused piece
            // leaves no boundary in the output — it merges with the background beside it when the
            // two labels agree — so its length cannot be recovered from the regions.
            total.pieces.sort_by(f64::total_cmp);
            let median = match total.pieces.len() {
                0 => 0.0,
                n if n % 2 == 1 => total.pieces[n / 2],
                n => (total.pieces[n / 2 - 1] + total.pieces[n / 2]) / 2.0,
            };
            println!(
                "  arm {name:<9} wrong={:<5} words={:<6} heard={:<6} regions={:<4} read={:<4} \
                 seams={:<3} pieces={:<4} median={median:.1}s longest={:.1}s",
                total.wrong,
                total.words,
                total.heard,
                total.regions,
                total.read,
                total.seams,
                total.pieces.len(),
                total.pieces.last().copied().unwrap_or(0.0),
            );
            // The cut-quality count beside the words. The rule does not change how many cuts a
            // division makes — only the aim does — so between two rules at one aim this line moves
            // because the cuts landed elsewhere, not because there are more or fewer of them.
            println!(
                "  cut-quality   cuts={:<4} on-speech={:<4} plan-longest={:.3}s",
                total.cuts,
                total.on_speech,
                total.plan_longest as f64 / f64::from(transcribe::RATE),
            );
        }
    }
}

/// Whether the read regions `intervals` — ordered and non-overlapping, as the tiling returns
/// them — cover `start..end` between them. A re-read that splits a stretch in two still covers
/// it; one that drops part of it does not.
fn covered(intervals: &[(usize, usize)], start: usize, end: usize) -> bool {
    let mut at = start;
    for &(s, e) in intervals {
        if s <= at && at < e {
            at = e;
        }
        if at >= end {
            return true;
        }
    }
    at >= end
}

/// **Every pinned recording keeps being transcribed.** The two `asr-samples` recordings
/// through the product at the aim the tree shipped (7 s, one-sided) and at [`Cut::SHIPPED`]: the
/// recording still comes back with words, the read-region count does not fall, and no stretch of
/// it that the 7 s arm read comes back unread — a piece that used to be answered with text is not
/// answered with nothing.
///
/// The 7 s arm reproduces the previous record's division — shares at most the aim, each cut on
/// the quietest hop of the half second before it ([`Cut::quietest_at`]) — so the comparison is
/// the aim's, and the two arms differ in the guard as well: each runs its own cut's threshold.
///
/// The region count is the acceptance surface; the second reading is the property behind it,
/// because the aim moves the tiling and a merge is a region count that falls without a word
/// lost. Both arms run their own cut's guard, so the guard's change is part of what is
/// compared — and a region the guard refused was not read, so it cannot make either count.
#[test]
#[ignore = "needs the installed accuracy material; run by hand"]
fn pinned_recordings_keep_their_readings() {
    let _solo = support::solo("transcript accuracy");
    let Some(value) = manifest() else {
        return;
    };
    let root = paths::root();
    if model_installed(&root, &value).is_none() {
        return;
    }
    let readings: Vec<Pinned> = value["readings"]
        .as_array()
        .expect("readings")
        .iter()
        .map(|value| pinned(&root, value))
        .collect();
    let mut transcriber =
        Transcriber::open_product(support::ceiling_mib()).expect("the product's transcriber opens");
    let before = Cut::quietest_at(7, false);
    let mut measured = 0;
    for recording in &readings {
        if recording.verify().is_none() {
            eprintln!("skip: {} is not installed", recording.path.display());
            continue;
        }
        let audio = host::wav_mono_16k(&recording.path.display().to_string(), 0, usize::MAX)
            .unwrap_or_else(|error| panic!("{}: {error:#}", recording.path.display()));
        let old = transcriber
            .transcribe_with_cut(&audio, transcribe::RATE, before)
            .expect("the 7 s reading");
        let new = transcriber
            .transcribe(&audio, transcribe::RATE)
            .expect("the shipped reading");
        let read = |out: &transcribe::Transcription| -> Vec<(usize, usize)> {
            out.regions
                .iter()
                .filter(|region| region.read)
                .map(|region| (region.start, region.end))
                .collect()
        };
        let seconds = |out: &transcribe::Transcription| -> f64 {
            out.seconds(read(out).iter().map(|(start, end)| end - start).sum())
        };
        let word_count = |out: &transcribe::Transcription| heard_words(out).len();
        println!(
            "{}: 7 s {} regions ({} read) · {:.1} s read · {} words — shipped {} regions ({} \
             read) · {:.1} s read · {} words",
            recording.path.file_name().unwrap().to_string_lossy(),
            old.regions.len(),
            read(&old).len(),
            seconds(&old),
            word_count(&old),
            new.regions.len(),
            read(&new).len(),
            seconds(&new),
            word_count(&new),
        );
        assert!(
            word_count(&new) > 0,
            "{} came back with no words at the shipped aim",
            recording.path.display()
        );
        let (was, is) = (read(&old), read(&new));
        assert!(
            is.len() >= was.len(),
            "{} reads {} regions where the 7 s aim read {}",
            recording.path.display(),
            is.len(),
            was.len()
        );
        for (start, end) in was {
            assert!(
                covered(&is, start, end),
                "{}: {:.1}–{:.1} s was read at the 7 s aim and is not covered at the shipped one",
                recording.path.display(),
                start as f64 / f64::from(transcribe::RATE),
                end as f64 / f64::from(transcribe::RATE)
            );
        }
        measured += 1;
    }
    assert!(measured > 0, "no pinned recording is installed");
}

/// **An input shorter than the aim still returns its text.** The acceptance surface for a short
/// input: the installed clip with the least audio is read whole — `MAHBOT_ACCURACY_SOURCES` does
/// not narrow it, that filter is the sweep's and the account's — and every piece of it is shorter
/// than the aim, so the placeholder rule does not judge it ([`transcribe::FILLER_WORDS`]) and it
/// must come back with words. The rule's threshold is covered where it is cheap — `transcribe`'s
/// `a_generic_word_over_seconds_of_audio_is_refused` reads a full piece and the longest one a
/// cut can leave.
#[test]
#[ignore = "needs the installed accuracy material; run by hand"]
fn a_short_input_is_still_read() {
    let _solo = support::solo("transcript accuracy");
    let Some(value) = manifest() else {
        return;
    };
    let root = paths::root();
    if model_installed(&root, &value).is_none() {
        return;
    }
    let installed = sources(&root, &value);
    let aim = transcribe::CUT_SECONDS * transcribe::RATE as usize;
    // The least audio to read: the pinned byte count is the file's — two bytes to a sample of
    // this material — less the lead-in `load` starts at.
    let Some(entry) = installed
        .iter()
        .flat_map(|source| &source.entries)
        .min_by_key(|entry| {
            let lead_in = (entry.skip_seconds * f64::from(transcribe::RATE)).round() as u64;
            entry.audio.bytes.saturating_sub(2 * lead_in)
        })
    else {
        panic!("no accuracy source is installed, so no short input was read");
    };
    let clip = entry.audio.path.display();
    let audio = load(entry);
    assert!(
        audio.len() < aim,
        "{clip}: the shortest installed clip is {:.1} s, not shorter than the {}-second aim",
        audio.len() as f64 / f64::from(transcribe::RATE),
        transcribe::CUT_SECONDS
    );
    let mut transcriber =
        Transcriber::open_product(support::ceiling_mib()).expect("the product's transcriber opens");
    let out = transcriber
        .transcribe(&audio, transcribe::RATE)
        .expect("a short input is transcribed");
    let heard = heard_words(&out);
    println!(
        "short input {clip} {:.1} s: {} regions, {} read, text={:?}",
        out.duration_s(),
        out.regions.len(),
        out.regions.iter().filter(|region| region.read).count(),
        heard.join(" "),
    );
    assert!(
        !heard.is_empty(),
        "{clip}: a {:.1} s input shorter than the {}-second aim came back with no text",
        out.duration_s(),
        transcribe::CUT_SECONDS
    );
}

/// One wrong word, as the alignment paired it: a substitution when it holds both words, a
/// deletion when only the reference's, an insertion when only the heard one.
struct Wrong {
    /// The reference word; `None` for an insertion, which has none.
    reference: Option<String>,
    /// The word heard; `None` for a deletion.
    heard: Option<String>,
}

impl Wrong {
    /// What the pairing makes it, for the account's print.
    fn kind(&self) -> &'static str {
        match (&self.reference, &self.heard) {
            (Some(_), Some(_)) => "sub",
            (Some(_), None) => "del",
            (None, Some(_)) => "ins",
            (None, None) => unreachable!("an alignment step pairs at least one word"),
        }
    }
}

/// The wrong words between the reference and a reading, in reading order — this *is* the
/// alignment, and a matched word is not a wrong word.
///
/// Substitutions, deletions and insertions each cost one; ties resolve toward the diagonal and
/// then the deletion.
fn wrongs(reference: &[String], heard: &[String]) -> Vec<Wrong> {
    let (n, m) = (reference.len(), heard.len());
    let mut d = vec![vec![0usize; m + 1]; n + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = i;
    }
    for j in 0..=m {
        d[0][j] = j;
    }
    for i in 1..=n {
        for j in 1..=m {
            let cost = usize::from(reference[i - 1] != heard[j - 1]);
            d[i][j] = (d[i - 1][j - 1] + cost)
                .min(d[i - 1][j] + 1)
                .min(d[i][j - 1] + 1);
        }
    }
    let (mut i, mut j) = (n, m);
    let mut steps = Vec::with_capacity(n.max(m));
    while i > 0 || j > 0 {
        let diagonal = (i > 0 && j > 0).then(|| {
            let cost = usize::from(reference[i - 1] != heard[j - 1]);
            d[i - 1][j - 1] + cost
        });
        if diagonal == Some(d[i][j]) {
            if reference[i - 1] != heard[j - 1] {
                steps.push(Wrong {
                    reference: Some(reference[i - 1].clone()),
                    heard: Some(heard[j - 1].clone()),
                });
            }
            i -= 1;
            j -= 1;
        } else if i > 0 && d[i - 1][j] + 1 == d[i][j] {
            steps.push(Wrong {
                reference: Some(reference[i - 1].clone()),
                heard: None,
            });
            i -= 1;
        } else {
            steps.push(Wrong {
                reference: None,
                heard: Some(heard[j - 1].clone()),
            });
            j -= 1;
        }
    }
    steps.reverse();
    steps
}

/// What a wrong word is: the account's buckets. "Cannot tell" is not one of them — no far-field
/// word needed it, and a word the audio does not settle stays [`Bucket::Ours`], which is the
/// account's default.
#[derive(Clone, Copy)]
enum Bucket {
    /// The word is in the audio and we got it wrong.
    Ours,
    /// The word's audio is not in the clip: cropped away at the onset, or buried.
    Material,
    /// The annotation contradicts the audio: a misspelling, an omission, a truncation.
    Reference,
}

impl Bucket {
    fn name(self) -> &'static str {
        match self {
            Bucket::Ours => "ours",
            Bucket::Material => "material",
            Bucket::Reference => "reference",
        }
    }
}

/// A tally by bucket: one clip's, or the whole source's.
#[derive(Clone, Copy, Default)]
struct Tally {
    ours: usize,
    material: usize,
    reference: usize,
}

impl Tally {
    fn add(&mut self, bucket: Bucket) {
        match bucket {
            Bucket::Ours => self.ours += 1,
            Bucket::Material => self.material += 1,
            Bucket::Reference => self.reference += 1,
        }
    }

    fn merge(&mut self, other: Tally) {
        self.ours += other.ours;
        self.material += other.material;
        self.reference += other.reference;
    }
}

/// One word the account files as not ours: the clip it is in, the reference word, which
/// occurrence of that word among the clip's wrong words, and the bucket. The occurrence is what
/// keeps a word said twice in one clip from taking the bucket at both places.
struct Filing {
    clip: usize,
    word: &'static str,
    occurrence: usize,
    bucket: Bucket,
}

/// The far field's wrong words that are not ours: the annotation contradicts the audio
/// (`Reference`) or the word's audio is not in the clip (`Material`). Every other wrong word is
/// ours.
///
/// This is the listening judgement behind the account, recorded against the tree it was made on —
/// not a pin: the account reports an entry that is no longer wrong rather than failing on it.
/// A word the audio carries is ours even where the alignment paired it into a neighbouring slot
/// (clip 12's «включи», heard as «ключи», is one misread word rather than a deletion beside a
/// substitution), and a word the account cannot justify as absent from the audio is ours too — the
/// whole-clip reading corroborates a judgement, it does not make one, because it drops words it
/// can hear (clip 0's «афина»).
const NOT_OURS: &[Filing] = &[
    Filing {
        clip: 2,
        word: "какое",
        occurrence: 0,
        bucket: Bucket::Material,
    },
    Filing {
        clip: 18,
        word: "плпниуется",
        occurrence: 0,
        bucket: Bucket::Reference,
    },
    Filing {
        clip: 19,
        word: "сбер",
        occurrence: 0,
        bucket: Bucket::Material,
    },
    Filing {
        clip: 34,
        word: "в",
        occurrence: 0,
        bucket: Bucket::Material,
    },
    Filing {
        clip: 34,
        word: "чем",
        occurrence: 0,
        bucket: Bucket::Material,
    },
    Filing {
        clip: 50,
        word: "сбер",
        occurrence: 0,
        bucket: Bucket::Material,
    },
];

/// The bucket of each of a clip's wrong words, in reading order, marking in `seen` the
/// [`NOT_OURS`] entries the clip's words matched. A word is not ours only where an entry names it
/// by clip, word and occurrence; an insertion has no reference word and is ours.
fn buckets(clip: usize, wrong: &[Wrong], seen: &mut [bool]) -> Vec<Bucket> {
    let mut said: Vec<&str> = Vec::new();
    wrong
        .iter()
        .map(|wrong| {
            let Some(word) = wrong.reference.as_deref() else {
                return Bucket::Ours;
            };
            let occurrence = said.iter().filter(|said| **said == word).count();
            said.push(word);
            let slot = NOT_OURS.iter().position(|filed| {
                filed.clip == clip && filed.word == word && filed.occurrence == occurrence
            });
            slot.map_or(Bucket::Ours, |slot| {
                seen[slot] = true;
                NOT_OURS[slot].bucket
            })
        })
        .collect()
}

/// **The far field's wrong words, one clip at a time.** What each clip's reference says, what the
/// product heard, the alignment between them, and the clip's own peak, the lift applied to it, and
/// the spans and pieces its plan produced. Each wrong word is printed with its bucket — ours,
/// material or reference — and each clip and the source are tallied by bucket. The buckets come
/// from [`NOT_OURS`], the listening judgement the account rests on: a word there is not ours for a
/// stated reason, and every other wrong word is ours. Beside each clip the same audio is read once
/// more with no detector spans ([`Transcriber::reading_without_spans`]), so a word the span path
/// dropped can be shown to be in the audio.
///
/// `MAHBOT_ACCOUNT` asks for it, `MAHBOT_ACCURACY_SOURCES` filters the source like the sweep, and
/// `MAHBOT_ACCOUNT_CLIPS` limits it to named clips — the whole account transcribes and re-reads
/// all 63, so it is not paid for by a sweep that did not ask.
#[test]
#[ignore = "measures the installed accuracy material; run by hand"]
fn the_far_field_account() {
    let _solo = support::solo("transcript accuracy");
    if std::env::var_os("MAHBOT_ACCOUNT").is_none() {
        eprintln!("skip: the per-clip account runs when MAHBOT_ACCOUNT is set");
        return;
    }
    let Some(value) = manifest() else {
        return;
    };
    let root = paths::root();
    if model_installed(&root, &value).is_none() {
        return;
    }
    let source = selected(sources(&root, &value))
        .into_iter()
        .find(|source| source.name == "farfield");
    let Some(source) = source else {
        eprintln!("skip: the far field source is not installed or not selected");
        return;
    };
    let only: Vec<usize> = std::env::var("MAHBOT_ACCOUNT_CLIPS")
        .unwrap_or_default()
        .split(',')
        .filter(|clip| !clip.trim().is_empty())
        .map(|clip| {
            clip.trim()
                .parse()
                .unwrap_or_else(|_| panic!("`{}` is not a clip index", clip.trim()))
        })
        .collect();
    assert!(
        only.iter().all(|clip| *clip < source.entries.len()),
        "a clip index is past the source's {} clips",
        source.entries.len()
    );
    let mut transcriber =
        Transcriber::open_product(support::ceiling_mib()).expect("the product's transcriber opens");
    let mut total = 0usize;
    let mut words_total = 0usize;
    let mut totals = Tally::default();
    let mut seen = vec![false; NOT_OURS.len()];
    for (index, entry) in source.entries.iter().enumerate() {
        if !only.is_empty() && !only.contains(&index) {
            continue;
        }
        let audio = load(entry);
        let peak = audio.iter().fold(0f32, |m, v| m.max(v.abs()));
        let plan = transcribe::plan(&audio, Cut::SHIPPED);
        let out = transcriber
            .transcribe(&audio, transcribe::RATE)
            .unwrap_or_else(|error| panic!("{}: {error:#}", entry.audio.path.display()));
        let heard = heard_words(&out);
        let whole = transcriber
            .reading_without_spans(&audio, transcribe::RATE)
            .unwrap_or_else(|error| panic!("{}: {error:#}", entry.audio.path.display()));
        let whole_words = words(&whole);
        let wrong = wrongs(&entry.reference, &heard);
        let seconds =
            |(start, end): (usize, usize)| (end - start) as f64 / f64::from(transcribe::RATE);
        let spans: Vec<String> = plan
            .spans
            .iter()
            .map(|span| format!("{:.2}", seconds(*span)))
            .collect();
        let pieces: Vec<String> = plan
            .pieces
            .iter()
            .map(|piece| format!("{:.2}", seconds(*piece)))
            .collect();
        let unread: Vec<String> = out
            .regions
            .iter()
            .filter(|region| !region.read)
            .map(|region| {
                format!(
                    "{:.2}-{:.2}s {:?}",
                    out.seconds(region.start),
                    out.seconds(region.end),
                    region.label
                )
            })
            .collect();
        let buckets = buckets(index, &wrong, &mut seen);
        let mut tally = Tally::default();
        for bucket in &buckets {
            tally.add(*bucket);
        }
        totals.merge(tally);
        println!(
            "clip {index:02} {:.2}s peak={peak:.5} gain={:.1} spans={} [{}] pieces={} [{}] \
             wrong={}/{} ours={} material={} reference={} heard={}",
            out.duration_s(),
            out.gain,
            plan.spans.len(),
            spans.join(" "),
            plan.pieces.len(),
            pieces.join(" "),
            wrong.len(),
            entry.reference.len(),
            tally.ours,
            tally.material,
            tally.reference,
            heard.len(),
        );
        println!("  ref   : {}", entry.reference.join(" "));
        println!("  heard : {}", heard.join(" "));
        for (wrong, bucket) in wrong.iter().zip(&buckets) {
            println!(
                "  {:<3} [{}] : {} -> {}",
                wrong.kind(),
                bucket.name(),
                wrong.reference.as_deref().unwrap_or("-"),
                wrong.heard.as_deref().unwrap_or("-")
            );
        }
        if !whole_words.is_empty() {
            println!("  whole : {}", whole_words.join(" "));
        }
        if !unread.is_empty() {
            println!("  unread: {}", unread.join(" · "));
        }
        total += wrong.len();
        words_total += entry.reference.len();
    }
    println!(
        "far field: {total} wrong of {words_total} words — ours {}, material {}, reference {}",
        totals.ours, totals.material, totals.reference
    );
    // The bucket table is a judgement recorded against this tree, not a pin: a word it files as
    // not ours that is now read correctly is reported here rather than failing the account, so
    // an improvement shows up as the improvement it is.
    let cleared: Vec<String> = NOT_OURS
        .iter()
        .zip(&seen)
        .filter(|(entry, seen)| !**seen && (only.is_empty() || only.contains(&entry.clip)))
        .map(|(entry, _)| format!("clip {:02} `{}`", entry.clip, entry.word))
        .collect();
    if !cleared.is_empty() {
        println!(
            "filed as not ours, and no longer wrong: {} — re-read the judgement",
            cleared.join(", ")
        );
    }
}
