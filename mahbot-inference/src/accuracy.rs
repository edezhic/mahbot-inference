// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, bail};
use serde_json::Value;

use crate::guard::Deadline;
use crate::measurements::{self, Record};
use crate::run::{self, Heavy};
use crate::transcribe::{self, Cut, Detector, Measure, PieceReading, Transcriber};

const MANIFEST_BYTES: u64 = 54_881;
const MANIFEST_SHA256: &str = "f7611b1eec7032095b86efb0e84f07615cbe0c8475a7574af529c24218b57c52";

const LABEL: &str = "transcription-accuracy";

pub fn main_entry() {
    Record::TranscriptionAccuracy.reclaim();
    let forced_cpu =
        run::resolved_or_exit(LABEL, crate::device::asked()) == crate::device::Asked::Cpu;
    if std::env::args_os().nth(1).is_some() {
        eprintln!("{LABEL}: this mode takes no arguments — its sources are the manifest's");
        std::process::exit(2);
    }
    let bounds = run::bounds(LABEL);
    let screened = run::screening(LABEL, bounds);
    let writes = take_record(&screened, forced_cpu);
    eprintln!("{LABEL}: models {}", crate::paths::root().display());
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
    let basis = crate::report::Basis::of([crate::report::Memory::take().basis]);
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

#[doc(hidden)]
pub fn manifest_path() -> PathBuf {
    crate::paths::asr_samples()
        .join("accuracy")
        .join("manifest.json")
}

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

#[doc(hidden)]
pub struct Pinned {
    pub path: PathBuf,
    pub bytes: u64,
    pub sha256: String,
}

impl Pinned {
    #[doc(hidden)]
    pub fn verify(&self) -> Result<()> {
        measurements::check_pin(&self.path, "the pinned input", self.bytes, &self.sha256)
    }
}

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

#[doc(hidden)]
pub struct Entry {
    pub name: String,
    pub audio: Pinned,
    pub skip_seconds: f64,
    pub reference: Vec<String>,
}

enum EntryState {
    Present(Entry),
    Unscoreable(String),
    Absent(String),
}

fn note(value: &Value) -> String {
    value
        .get("note")
        .and_then(Value::as_str)
        .unwrap_or("no published reference text")
        .to_string()
}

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

#[doc(hidden)]
pub struct Source {
    pub name: String,
    pub terms: String,
    pub entries: Vec<Entry>,
}

#[doc(hidden)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Absence {
    Fatal,
    Skip,
}

enum LeftOut {
    Manifest(String),
    Absent(String),
}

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

#[doc(hidden)]
pub fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .replace('ё', "е")
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_string)
        .collect()
}

#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Wrong {
    Substitution { reference: String, heard: String },
    Deletion { reference: String },
    Insertion { heard: String },
}

impl Wrong {
    #[doc(hidden)]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Substitution { .. } => "sub",
            Self::Deletion { .. } => "del",
            Self::Insertion { .. } => "ins",
        }
    }

    #[doc(hidden)]
    pub fn reference(&self) -> Option<&str> {
        match self {
            Self::Substitution { reference, .. } | Self::Deletion { reference } => Some(reference),
            Self::Insertion { .. } => None,
        }
    }

    #[doc(hidden)]
    pub fn heard(&self) -> Option<&str> {
        match self {
            Self::Substitution { heard, .. } | Self::Insertion { heard } => Some(heard),
            Self::Deletion { .. } => None,
        }
    }
}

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

struct Read {
    name: String,
    takes: Vec<Take>,
}

struct Material {
    dir: PathBuf,
    model: Pinned,
}

impl Material {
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

struct Measured {
    kinds: Kinds,
    reference: usize,
    gain: f32,
    regions: usize,
    pieces: usize,
    read: usize,
    refused: usize,
}

struct Take {
    entry: Entry,
    reading: Measured,
}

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

#[doc(hidden)]
pub fn load(entry: &Entry) -> Result<Vec<f32>> {
    let offset = (entry.skip_seconds * f64::from(transcribe::RATE)).round() as usize;
    crate::host::wav_mono_16k(&entry.audio.path.display().to_string(), offset, usize::MAX)
        .with_context(|| format!("reading {}", entry.audio.path.display()))
}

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
}
