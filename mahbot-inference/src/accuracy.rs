// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The transcription accuracy record: word-level edit distance between a recording's reading
//! and a pinned reference span of its text, per source and never pooled, with the configuration
//! the figures were taken under.
//!
//! The mode writes the file whole — one row per recording per source, the provenance line and
//! the memory line the other records carry — and only a complete run inside the default bounds
//! writes it: a raised bound, a forced processor take or a route arm selected from outside
//! writes nothing. The arms screen because the record's configuration line states the shipped
//! arrangement, so figures taken under another could not carry it. It is a results file, not a
//! gate: a worse figure is reported, never refused.
//!
//! The material is pinned in `<models>/asr-samples/accuracy/manifest.json`, which pins the
//! recognition model as well. A pinned input that is missing is an error naming its full path,
//! and the run writes nothing. A source whose manifest entry carries no reference text is not
//! part of the record's fixed source list, and is named on the console with the manifest's own
//! reason. A corpus the manifest lists as unavailable is not the record's to report: it is a
//! declaration about the machine, not a measurement of it.
//!
//! The normalisation, the alignment, the pins and the manifest walk are the tree's one reader:
//! the hand-run measurement (`tests/transcript_accuracy.rs`) reads them from here, so the record's
//! figure and that check's figure cannot drift apart.
//!
//! # The count
//!
//! Word-level edit distance — substitutions plus deletions plus insertions — after normalising
//! case, punctuation and `ё`/`е`. Digits and abbreviations are not expanded: the reading speaks
//! numbers as words while a published text writes them as digits. Hyphens split a word, in the
//! reference and the reading alike. A word torn across two pieces costs two — a deletion and an
//! insertion — because the pieces are scored as one reading of their concatenation; the piece
//! count is what tells a seam from a mishearing. Every figure is per source; nothing is pooled
//! across sources.
//!
//! # What the file states
//!
//! Each recording's wrong words, reference words and the three kinds counted separately, the
//! regions the call returned, the pieces it read, and the pieces whose reading a guard refused —
//! so a mishearing can be told from a refused reading. The inputs state the cut aim, the
//! recogniser's input level, the detector's threshold and input level, and the conditioning, so
//! the run is reproducible. The record carries no arm sweep and no attribution: those are
//! measurements, taken beside this file rather than by it.

use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, bail};
use serde_json::Value;

use crate::guard::Deadline;
use crate::measurements::{self, Record};
use crate::run::{self, Heavy};
use crate::transcribe::{self, Cut, Detector, Measure, PieceReading, Transcriber};

/// The manifest, pinned by size and SHA-256. Every audio file and reference text it names is
/// pinned the same way inside it, and so is the recognition model the counts are taken on.
const MANIFEST_BYTES: u64 = 54_881;
const MANIFEST_SHA256: &str = "f7611b1eec7032095b86efb0e84f07615cbe0c8475a7574af529c24218b57c52";

/// The run's name on its console lines and in its errors.
const LABEL: &str = "transcription-accuracy";

/// The accuracy mode's entry point: take the record, settle the device, read every recording of
/// every measurable source, and write the file only when the run is complete and unscreened.
pub fn main_entry() {
    // A killed predecessor's temporary goes first, so no refusal below — a bad argument, a
    // mistyped bound, a raised one, a route arm — leaves it behind.
    Record::TranscriptionAccuracy.reclaim();
    // The switch is read once, before any work, as the row-walking modes read it: a value that is
    // not understood stops the run here. A processor take of this mode is screened, because it
    // has no processor record.
    let forced_cpu = run::asked_or_exit(LABEL) == crate::device::Asked::Cpu;
    // The mode's material is the manifest's fixed source list. It has no subset selection, so a
    // named row is refused before anything is measured.
    if std::env::args_os().nth(1).is_some() {
        eprintln!("{LABEL}: this mode takes no arguments — its sources are the manifest's");
        std::process::exit(2);
    }
    let bounds = run::bounds(LABEL);
    // A raised bound or a route arm screens the take; `take_record` says which, and proves the
    // file writable when nothing does.
    let screened = run::screening(LABEL, bounds);
    let writes = take_record(&screened, forced_cpu);
    // Which tree this run reads, on stderr as the stand's own first line says it: stdout carries
    // the rows.
    eprintln!("{LABEL}: models {}", crate::paths::root().display());
    // The lock is taken whatever the run will be allowed to write: screening decides whether a
    // record is written, never whether the device is shared.
    let heavy = Heavy::parent(LABEL, bounds);
    run::settle_device(LABEL);
    let (material, sources) = run::resolved_or_exit(LABEL, Material::load());
    let mut transcriber =
        run::resolved_or_exit(LABEL, Transcriber::open_product(bounds.max_rss_mib));
    let reads = run::resolved_or_exit(LABEL, measure(sources, &mut transcriber, &heavy.deadline()));
    print(&reads);
    if !writes {
        return;
    }
    if !crate::device::on_gpu() {
        run::refuse_record(LABEL, &[run::NO_PROCESSOR_RECORD]);
        return;
    }
    // The memory basis every record's line carries — what this platform reports at rest, on the
    // stand's basis. The accuracy table states no memory figure of its own.
    let basis = crate::report::Basis::of([crate::report::Memory::take().footprint]);
    let (body, inputs) = compose(&material, &reads, basis);
    run::resolved_or_exit(
        LABEL,
        measurements::write(
            Record::TranscriptionAccuracy,
            mahbot_rlx_runtime::Device::Gpu,
            crate::device::arrival(),
            &body,
            &inputs,
        ),
    );
}

// ── the material, and the count taken over it ─────────────────────────
//
// The items below are the tree's one scorer: the accuracy mode and the hand-run measurement
// (`tests/transcript_accuracy.rs`) both read them, so the two figures cannot drift apart.

/// The accuracy manifest's own path, below the models root.
#[doc(hidden)]
pub fn manifest_path() -> PathBuf {
    crate::paths::asr_samples()
        .join("accuracy")
        .join("manifest.json")
}

/// The manifest's JSON, held to its own pin. `Ok(None)` when the manifest is not installed: a
/// machine without the material has nothing to measure, and the caller decides what that means.
#[doc(hidden)]
pub fn manifest() -> Result<Option<Value>> {
    let path = manifest_path();
    if !path.is_file() {
        return Ok(None);
    }
    measurements::check_pin(&path, "the manifest", MANIFEST_BYTES, MANIFEST_SHA256)?;
    let text =
        std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    Ok(Some(
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?,
    ))
}

/// One pinned file: what it is, where it is, and what it must be.
#[doc(hidden)]
pub struct Pinned {
    pub path: PathBuf,
    pub bytes: u64,
    pub sha256: String,
}

impl Pinned {
    /// Hold the file to its pin. A missing file is an error naming its full path, not a source
    /// quietly left out: the record's source list is fixed by construction.
    #[doc(hidden)]
    pub fn verify(&self) -> Result<()> {
        measurements::check_pin(&self.path, "the pinned input", self.bytes, &self.sha256)
    }
}

/// One pinned file the manifest names: its path under `root`, its size and its hash.
#[doc(hidden)]
pub fn pinned(root: &Path, value: &Value) -> Result<Pinned> {
    let file = value["file"]
        .as_str()
        .with_context(|| format!("a pinned file's path in {value}"))?;
    Ok(Pinned {
        path: root.join(file),
        bytes: value["bytes"]
            .as_u64()
            .with_context(|| format!("`{file}`: a byte count"))?,
        sha256: value["sha256"]
            .as_str()
            .with_context(|| format!("`{file}`: a hash"))?
            .to_string(),
    })
}

/// One recording of a source: its audio, where the reference span starts in it, and the
/// reference words.
#[doc(hidden)]
pub struct Entry {
    /// The manifest's own path for the audio, relative to the models root.
    pub name: String,
    pub audio: Pinned,
    /// Seconds of the recording before the reference span begins.
    pub skip_seconds: f64,
    /// The reference words: the whole text, or the span `[start, end)` of it.
    pub reference: Vec<String>,
}

/// What the manifest's entry for one recording is on this machine.
enum EntryState {
    /// Scoreable here: the entry, held to its pins.
    Present(Entry),
    /// The manifest cannot score it, and why: it carries no reference text, so the product's own
    /// reading would measure it against itself. No machine could.
    Unscoreable(String),
    /// A pinned input it names is not installed here.
    Absent(String),
}

/// The manifest's own reason an entry is not scoreable.
fn note(value: &Value) -> String {
    value
        .get("note")
        .and_then(Value::as_str)
        .unwrap_or("no published reference text")
        .to_string()
}

/// One manifest entry, held to its own pins. The manifest's verdict comes first — an entry with
/// no reference text is unscoreable on any machine, so the audio is not asked for — and a file
/// the entry needs that is not here is reported as absent, naming it, rather than as a defect.
fn entry(root: &Path, value: &Value) -> Result<EntryState> {
    let name = value["audio"]["file"]
        .as_str()
        .context("an audio path")?
        .to_string();
    let reference = match value.get("text") {
        Some(Value::Object(_)) => {
            let pinned = pinned(root, &value["text"])?;
            pinned.verify()?;
            std::fs::read_to_string(&pinned.path)
                .with_context(|| format!("reading {}", pinned.path.display()))?
        }
        Some(Value::Null) => return Ok(EntryState::Unscoreable(note(value))),
        None => value
            .get("text_inline")
            .and_then(Value::as_str)
            .with_context(|| format!("`{name}` carries no reference text"))?
            .to_string(),
        Some(_) => bail!("`{name}` carries a reference text this build cannot read"),
    };
    let audio = pinned(root, &value["audio"])?;
    if !audio.path.is_file() {
        return Ok(EntryState::Absent(format!(
            "the pinned input {} is not installed",
            audio.path.display()
        )));
    }
    audio.verify()?;
    let mut reference = words(&reference);
    if let Some(span) = value.get("span") {
        let start = span[0]
            .as_u64()
            .with_context(|| format!("`{name}`: a span start"))? as usize;
        let end = span[1]
            .as_u64()
            .with_context(|| format!("`{name}`: a span end"))? as usize;
        reference = reference
            .get(start..end)
            .with_context(|| {
                format!(
                    "`{name}`: the span [{start}, {end}) is outside its {}-word text",
                    reference.len()
                )
            })?
            .to_vec();
        if let Some(named) = value.get("span_words") {
            let first = named["first"].as_str();
            let last = named["last"].as_str();
            if first != reference.first().map(String::as_str) {
                bail!("`{name}`: the span's first word is not the one the manifest names");
            }
            if last != reference.last().map(String::as_str) {
                bail!("`{name}`: the span's last word is not the one the manifest names");
            }
        }
    }
    Ok(EntryState::Present(Entry {
        name,
        audio,
        skip_seconds: value["skip_seconds"].as_f64().unwrap_or(0.0),
        reference,
    }))
}

/// One source the manifest names: what it is, under what terms, and its recordings.
#[doc(hidden)]
pub struct Source {
    pub name: String,
    /// The source's terms, as the manifest states them. The record does not carry them; the
    /// hand-run check prints them beside the counts.
    pub terms: String,
    pub entries: Vec<Entry>,
}

/// What a caller does about a source whose audio is not installed on this machine.
#[doc(hidden)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Absence {
    /// Stop the caller, naming the file: the record's source list is fixed by construction, so a
    /// source quietly left out would narrow it.
    Fatal,
    /// Leave the source out and measure the rest: a hand-run check on a partly provisioned tree.
    Skip,
}

/// Why a source is not scored, and whose limit that is.
enum LeftOut {
    /// The manifest cannot score it: an entry carries no reference text, or it names no
    /// recording. No machine could.
    Manifest(String),
    /// A pinned input it names is not installed here.
    Absent(String),
}

/// Every source the manifest names, in its order, with the recordings this machine can score. A
/// source the manifest cannot score is left out with the manifest's own reason; so is one whose
/// audio is not installed, unless `absence` makes that fatal. Either way the source is named on
/// the console, so a source that was not measured is never mistaken for one that was. A pinned
/// reference text that is not installed is an error in every case: the record's source list is
/// fixed by construction, so a source it names is either scored or the run stops saying which
/// file is missing.
#[doc(hidden)]
pub fn sources(root: &Path, value: &Value, absence: Absence) -> Result<Vec<Source>> {
    let mut out = Vec::new();
    for (index, source) in value["sources"]
        .as_array()
        .with_context(|| format!("{} has no sources array", manifest_path().display()))?
        .iter()
        .enumerate()
    {
        let name = source["name"]
            .as_str()
            .with_context(|| format!("a source name at index {index}"))?;
        let mut entries = Vec::new();
        let mut left_out = None;
        for (position, value) in source["entries"]
            .as_array()
            .with_context(|| format!("`{name}`: an entries array"))?
            .iter()
            .enumerate()
        {
            let state =
                entry(root, value).with_context(|| format!("`{name}`: entry {position}"))?;
            match state {
                EntryState::Present(parsed) => entries.push(parsed),
                EntryState::Unscoreable(why) => {
                    left_out = Some(LeftOut::Manifest(why));
                    break;
                }
                EntryState::Absent(why) => {
                    left_out = Some(LeftOut::Absent(why));
                    break;
                }
            }
        }
        if left_out.is_none() && entries.is_empty() {
            left_out = Some(LeftOut::Manifest(
                "the manifest names no recording".to_string(),
            ));
        }
        let Some(left_out) = left_out else {
            out.push(Source {
                name: name.to_string(),
                terms: source["terms"].as_str().unwrap_or_default().to_string(),
                entries,
            });
            continue;
        };
        match left_out {
            LeftOut::Absent(why) if absence == Absence::Fatal => bail!("{why}"),
            LeftOut::Manifest(why) | LeftOut::Absent(why) => {
                eprintln!("skip source `{name}`: {why}");
            }
        }
    }
    Ok(out)
}

/// A word of normalised text: lowercased, `ё` folded to `е`, punctuation and hyphens split
/// away. Digits stay — the reading speaks them as words and the reference writes them as digits.
#[doc(hidden)]
pub fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .replace('ё', "е")
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_string)
        .collect()
}

/// One wrong word between the reference and a reading: a substitution carries both words, a
/// deletion the reference word alone and an insertion the heard one alone. A step that paired
/// neither would be no wrong word at all, so the type has no state for it.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Wrong {
    /// A reference word and the word the reading put in its place.
    Substitution { reference: String, heard: String },
    /// A reference word the reading did not have.
    Deletion { reference: String },
    /// A word the reading had and the reference did not.
    Insertion { heard: String },
}

impl Wrong {
    /// The record's column for it.
    #[doc(hidden)]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Substitution { .. } => "sub",
            Self::Deletion { .. } => "del",
            Self::Insertion { .. } => "ins",
        }
    }

    /// The reference word, for the two kinds that have one.
    #[doc(hidden)]
    pub fn reference(&self) -> Option<&str> {
        match self {
            Self::Substitution { reference, .. } | Self::Deletion { reference } => Some(reference),
            Self::Insertion { .. } => None,
        }
    }

    /// The heard word, for the two kinds that have one.
    #[doc(hidden)]
    pub fn heard(&self) -> Option<&str> {
        match self {
            Self::Substitution { heard, .. } | Self::Insertion { heard } => Some(heard),
            Self::Deletion { .. } => None,
        }
    }
}

/// The wrong words between the reference and a reading, in reading order. Substitutions,
/// deletions and insertions each cost one; ties resolve toward the diagonal and then the
/// deletion, the tree's one alignment.
#[doc(hidden)]
pub fn wrongs(reference: &[String], heard: &[String]) -> Vec<Wrong> {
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
                steps.push(Wrong::Substitution {
                    reference: reference[i - 1].clone(),
                    heard: heard[j - 1].clone(),
                });
            }
            i -= 1;
            j -= 1;
        } else if i > 0 && d[i - 1][j] + 1 == d[i][j] {
            steps.push(Wrong::Deletion {
                reference: reference[i - 1].clone(),
            });
            i -= 1;
        } else {
            steps.push(Wrong::Insertion {
                heard: heard[j - 1].clone(),
            });
            j -= 1;
        }
    }
    steps.reverse();
    steps
}

/// The three kinds of wrong word, counted separately.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Kinds {
    sub: usize,
    del: usize,
    ins: usize,
}

impl Kinds {
    fn of(wrong: &[Wrong]) -> Self {
        let mut kinds = Self::default();
        for step in wrong {
            match step {
                Wrong::Substitution { .. } => kinds.sub += 1,
                Wrong::Deletion { .. } => kinds.del += 1,
                Wrong::Insertion { .. } => kinds.ins += 1,
            }
        }
        kinds
    }

    fn wrong(self) -> usize {
        self.sub + self.del + self.ins
    }
}

// ── the mode ─────────────────────────────────────────────────────────

/// Prepare the record, or say why this take writes none — returning whether it may write. Only a
/// take that may write proves its file writable, so a file it will not touch cannot stop it.
fn take_record(screened: &[&str], forced_unrecorded: bool) -> bool {
    if screened.is_empty() && !forced_unrecorded {
        run::resolved_or_exit(LABEL, Record::TranscriptionAccuracy.prepare());
        return true;
    }
    if forced_unrecorded {
        run::refuse_record(LABEL, &[run::NO_PROCESSOR_RECORD]);
    }
    if !screened.is_empty() {
        run::refuse_record(LABEL, screened);
    }
    false
}

/// One source's recordings, read: the record's rows for that source.
struct Read {
    name: String,
    /// One take per entry of the source, in the same order.
    takes: Vec<Take>,
}

/// The pinned material, resolved against the machine's copy.
struct Material {
    /// The accuracy material's own directory.
    dir: PathBuf,
    /// The recognition model the counts are taken on.
    model: Pinned,
}

impl Material {
    /// Read the manifest, hold it to its own pin, verify every file it names, and keep the
    /// sources that carry a reference text. Returns the material the record states beside the
    /// sources [`measure`] reads.
    fn load() -> Result<(Self, Vec<Source>)> {
        let root = crate::paths::root();
        let path = manifest_path();
        let value = manifest()?.with_context(|| {
            format!("the accuracy manifest {} is not installed", path.display())
        })?;
        let model = pinned(&root, &value["model"])?;
        model.verify()?;
        let sources = sources(&root, &value, Absence::Fatal)?;
        if sources.is_empty() {
            bail!("{} names no measurable source", path.display());
        }
        let material = Self {
            dir: path.parent().unwrap_or(&root).to_path_buf(),
            model,
        };
        Ok((material, sources))
    }
}

/// One recording read under the shipped configuration.
struct Measured {
    kinds: Kinds,
    /// The reference words the reading was counted against.
    reference: usize,
    /// The conditioning gain the call applied to the whole recording.
    gain: f32,
    regions: usize,
    pieces: usize,
    read: usize,
    refused: usize,
}

/// One recording and its reading.
struct Take {
    entry: Entry,
    reading: Measured,
}

/// Read every recording of every source, beating the stall deadline at each reading.
fn measure(
    sources: Vec<Source>,
    transcriber: &mut Transcriber,
    deadline: &Deadline,
) -> Result<Vec<Read>> {
    let mut reads = Vec::with_capacity(sources.len());
    for source in sources {
        let mut takes = Vec::with_capacity(source.entries.len());
        for entry in source.entries {
            let audio = load(&entry)?;
            let reading = read(transcriber, &audio, &entry.reference)
                .with_context(|| format!("reading {}", entry.name))?;
            deadline.beat();
            takes.push(Take { entry, reading });
        }
        reads.push(Read {
            name: source.name,
            takes,
        });
    }
    Ok(reads)
}

/// An entry's audio as every reading reads it: its file from [`Entry::skip_seconds`] on, at
/// [`transcribe::RATE`].
#[doc(hidden)]
pub fn load(entry: &Entry) -> Result<Vec<f32>> {
    let offset = (entry.skip_seconds * f64::from(transcribe::RATE)).round() as usize;
    crate::host::wav_mono_16k(&entry.audio.path.display().to_string(), offset, usize::MAX)
        .with_context(|| format!("reading {}", entry.audio.path.display()))
}

/// One recording under the shipped cut and detector: the reading, the alignment against the
/// reference, and the measurement's own view of every piece. [`inputs`] states those two from the
/// same constants, so the record's configuration line cannot describe another arrangement.
fn read(transcriber: &mut Transcriber, audio: &[f32], reference: &[String]) -> Result<Measured> {
    let mut measure = Measure::default();
    let out = transcriber.transcribe_measured(
        audio,
        transcribe::RATE,
        Cut::SHIPPED,
        Detector::SHIPPED,
        Some(&mut measure),
    )?;
    let (mut read, mut refused) = (0, 0);
    let mut heard: Vec<String> = Vec::new();
    for piece in &measure.pieces {
        match piece {
            PieceReading::Read(text) => {
                read += 1;
                heard.extend(words(text));
            }
            PieceReading::Refused { .. } => refused += 1,
            PieceReading::Silent => {}
        }
    }
    Ok(Measured {
        kinds: Kinds::of(&wrongs(reference, &heard)),
        reference: reference.len(),
        gain: out.gain,
        regions: out.regions.len(),
        pieces: measure.pieces.len(),
        read,
        refused,
    })
}

/// Print a header per source and one line per recording, so the console says what the record
/// will say.
fn print(reads: &[Read]) {
    for read in reads {
        println!("source {} — {} recordings", read.name, read.takes.len());
        for take in &read.takes {
            let reading = &take.reading;
            println!(
                "  {} wrong={} reference={} sub={} del={} ins={} regions={} pieces={} read={} \
                 refused={}",
                take.entry.name,
                reading.kinds.wrong(),
                reading.reference,
                reading.kinds.sub,
                reading.kinds.del,
                reading.kinds.ins,
                reading.regions,
                reading.pieces,
                reading.read,
                reading.refused,
            );
        }
    }
}

/// The record's body — one row per recording per source — and its input bullets.
fn compose(material: &Material, reads: &[Read], basis: crate::report::Basis) -> (String, String) {
    let mut body = String::from(
        "| source | recording | gain | wrong | reference | sub | del | ins | regions | pieces | \
         read | refused |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n",
    );
    for read in reads {
        for take in &read.takes {
            let reading = &take.reading;
            body.push_str(&format!(
                "| {} | `{}` | {:.2} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                read.name,
                take.entry.name,
                reading.gain,
                reading.kinds.wrong(),
                reading.reference,
                reading.kinds.sub,
                reading.kinds.del,
                reading.kinds.ins,
                reading.regions,
                reading.pieces,
                reading.read,
                reading.refused,
            ));
        }
    }
    (body, inputs(material, reads, basis))
}

/// The record's input bullets: the material and the configuration the figures were taken under.
fn inputs(material: &Material, reads: &[Read], basis: crate::report::Basis) -> String {
    let mut inputs = format!("- memory: {}\n", basis.field());
    inputs.push_str(&format!("- material: `{}`\n", material.dir.display()));
    inputs.push_str(&format!(
        "- model: `{}` · sha256 `{}`\n",
        material
            .model
            .path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy(),
        material.model.sha256
    ));
    let sources: Vec<String> = reads
        .iter()
        .map(|read| {
            let words: usize = read
                .takes
                .iter()
                .map(|take| take.entry.reference.len())
                .sum();
            format!(
                "{} ({} recordings · {words} words)",
                read.name,
                read.takes.len()
            )
        })
        .collect();
    inputs.push_str(&format!("- sources: {}\n", sources.join(" · ")));
    let shape = if transcribe::CUT_TWO_SIDED {
        "both"
    } else {
        "back"
    };
    inputs.push_str(&format!("- cut: {} s · {shape}\n", transcribe::CUT_SECONDS));
    inputs.push_str(&format!(
        "- recogniser: gain {:.2}\n",
        transcribe::RECOGNISER_GAIN
    ));
    inputs.push_str(&format!(
        "- detector: threshold {:.2} · gain {:.2}\n",
        Detector::SHIPPED.threshold,
        Detector::SHIPPED.gain
    ));
    inputs.push_str("- conditioning: per-recording peak\n");
    inputs
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The normalisation the counts are taken through: case, `ё`, punctuation and hyphens.
    #[test]
    fn a_word_is_lowercased_and_split_at_punctuation() {
        assert_eq!(
            words("Как же за ней ухаживать, если она рычит?"),
            [
                "как",
                "же",
                "за",
                "ней",
                "ухаживать",
                "если",
                "она",
                "рычит"
            ]
        );
        assert_eq!(words("Ёлка-палка"), ["елка", "палка"]);
        assert_eq!(words("  ...  "), Vec::<String>::new());
    }

    /// The alignment counts the three kinds separately and resolves ties toward the diagonal,
    /// then the deletion.
    #[test]
    fn the_alignment_counts_substitutions_deletions_and_insertions() {
        let kinds = Kinds::of(&wrongs(&words("a b c d"), &words("a x c")));
        assert_eq!(
            (kinds.sub, kinds.del, kinds.ins),
            (1, 1, 0),
            "b→x is a substitution and d is deleted"
        );
        assert_eq!(kinds.wrong(), 2);
        let kinds = Kinds::of(&wrongs(&words("a b c"), &words("a b c d")));
        assert_eq!((kinds.sub, kinds.del, kinds.ins), (0, 0, 1));
    }

    /// A source the manifest cannot score is left out before this machine is asked for its audio:
    /// a file no reading would have used is not a missing input.
    #[test]
    fn an_unscoreable_source_is_read_before_its_audio_is() {
        let value = serde_json::json!({"sources": [{
            "name": "podcast",
            "terms": "one voice, no published text",
            "entries": [{
                "audio": {"file": "asr-samples/not-installed.wav", "bytes": 1, "sha256": "abc"},
                "text": null,
                "note": "no published text exists",
            }],
        }]});
        let sources = sources(Path::new("/models"), &value, Absence::Fatal)
            .expect("a source the manifest cannot score is left out, not an error");
        assert!(sources.is_empty());
    }

    /// A source the manifest can score is held to its audio: a file that is not there stops a
    /// caller whose source list is fixed, and is left out for one that may run on a partial tree.
    #[test]
    fn a_scoreable_source_is_held_to_its_audio() {
        let value = serde_json::json!({"sources": [{
            "name": "farfield",
            "terms": "",
            "entries": [{
                "audio": {"file": "asr-samples/not-installed.wav", "bytes": 1, "sha256": "abc"},
                "text_inline": "два слова",
            }],
        }]});
        let root = Path::new("/models");
        assert!(
            sources(root, &value, Absence::Fatal).is_err(),
            "the record's source list is fixed, so a missing recording is an error"
        );
        assert!(
            sources(root, &value, Absence::Skip)
                .expect("a hand-run check on a partial tree skips")
                .is_empty()
        );
    }

    /// The record's body is table rows only, with no sentence terminator and no prose, as the
    /// format gate requires; the inputs carry the configuration the figures were taken under.
    #[test]
    fn the_record_is_a_table_and_its_configuration() {
        let material = Material {
            dir: PathBuf::from("/models/asr-samples/accuracy"),
            model: Pinned {
                path: PathBuf::from("/models/Qwen3-ASR-1.7B-Q4_K_M.gguf"),
                bytes: 1,
                sha256: "abc".to_string(),
            },
        };
        let reads = vec![Read {
            name: "farfield".to_string(),
            takes: vec![Take {
                entry: Entry {
                    name: "asr-samples/accuracy/farfield/b.wav".to_string(),
                    audio: Pinned {
                        path: PathBuf::from("/models/b.wav"),
                        bytes: 1,
                        sha256: "abc".to_string(),
                    },
                    skip_seconds: 0.0,
                    reference: words("a b c d"),
                },
                reading: Measured {
                    kinds: Kinds {
                        sub: 1,
                        del: 1,
                        ins: 0,
                    },
                    reference: 4,
                    gain: 1.25,
                    regions: 2,
                    pieces: 1,
                    read: 1,
                    refused: 0,
                },
            }],
        }];
        let (body, inputs) = compose(&material, &reads, crate::report::Basis::Footprint);
        for line in body.lines() {
            let line = line.trim();
            assert!(
                line.is_empty() || line.starts_with('|') || line.starts_with('#'),
                "prose: `{line}`"
            );
            assert!(
                !line.contains(". ") && !line.contains("; "),
                "sentence: `{line}`"
            );
        }
        assert_eq!(body.lines().filter(|line| line.starts_with('|')).count(), 3);
        assert!(inputs.contains("- memory: footprint"), "{inputs}");
        // Stated from the constants the readings are taken under, so the test cannot pass on a
        // shipped configuration that has moved.
        let shape = if transcribe::CUT_TWO_SIDED {
            "both"
        } else {
            "back"
        };
        assert!(
            inputs.contains(&format!("- cut: {} s · {shape}", transcribe::CUT_SECONDS)),
            "{inputs}"
        );
        assert!(
            inputs.contains(&format!(
                "- recogniser: gain {:.2}",
                transcribe::RECOGNISER_GAIN
            )),
            "{inputs}"
        );
        assert!(
            inputs.contains(&format!(
                "- detector: threshold {:.2} · gain {:.2}",
                Detector::SHIPPED.threshold,
                Detector::SHIPPED.gain
            )),
            "{inputs}"
        );
        for line in inputs.lines() {
            assert!(line.starts_with("- "), "prose: `{line}`");
            assert!(
                !line.contains(". ") && !line.contains("; "),
                "sentence: `{line}`"
            );
        }
    }
}
