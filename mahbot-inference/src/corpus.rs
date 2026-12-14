// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The pinned transcription corpus: entries verified against their SHA-256 before reading.

use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, bail};
use serde_json::json;

use crate::guard::{Bounds, Deadline};
use crate::measurements;
use crate::report::{self, Stopwatch};
use crate::run::{self, Reading};
use crate::transcribe::Transcriber;

const ROW_CHILD: &str = "MAHBOT_CORPUS_ROW";

pub(crate) fn files() -> &'static [(&'static str, &'static str, u64)] {
    crate::bench::REAL_AUDIO_FILES
}

pub fn dir() -> Result<PathBuf> {
    crate::paths::require_dir(crate::paths::corpus(), "pinned corpus")
}

fn entry(name: &str) -> Result<&'static (&'static str, &'static str, u64)> {
    files()
        .iter()
        .find(|(path, _, _)| *path == name)
        .with_context(|| format!("`{name}` is not one of the pinned corpus recordings"))
}

pub fn pinned(name: &str) -> Result<PathBuf> {
    let path = dir()?.join(name);
    verify_file(&path, name)?;
    Ok(path)
}

pub fn verify_file(path: &Path, name: &str) -> Result<()> {
    let (_, sha256, bytes) = *entry(name)?;
    let len = std::fs::metadata(path)
        .with_context(|| format!("cannot read the pinned corpus file {}", path.display()))?
        .len();
    if len != bytes {
        bail!(
            "the pinned corpus file {} is {len} bytes, not the pinned {bytes}",
            path.display()
        );
    }
    let actual = crate::measurements::sha256_file(path)?;
    if actual != sha256 {
        bail!(
            "the pinned corpus file {} hashes {actual}, the pin says {sha256}",
            path.display()
        );
    }
    Ok(())
}

pub fn main_entry() {
    run::record_run(run::Mode {
        label: "transcription-corpus",
        record: measurements::Record::TranscriptionCorpus,
        processor_record: None,
        marker: ROW_CHILD,
        total: files().len(),
        name: |index| files()[index].0,
        measure,
        print: print_rows,
        compose,
    });
}

fn print_rows(rows: &[Reading]) {
    if let Err(error) = print_table(rows) {
        eprintln!("transcription-corpus: {error:#}");
        std::process::exit(1);
    }
}

fn measure(index: usize, bounds: Bounds, deadline: &Deadline) -> Result<Reading> {
    let (name, _, _) = files()[index];
    let path = pinned(name)?;

    let t = Stopwatch::start();
    let mut transcriber = Transcriber::open_product(bounds.max_rss_mib)?;
    deadline.beat();
    let cold = transcriber.transcribe_file(&path)?;
    let cold_ms = t.ms();
    deadline.beat();
    let memory = report::Memory::take();

    let t = Stopwatch::start();
    let warm = transcriber.transcribe_file(&path)?;
    let warm_ms = t.ms();
    deadline.beat();
    if cold.regions != warm.regions {
        eprintln!("transcription-corpus: {name}: the cold and warm calls differ (regions)");
    }
    Ok(Reading::new(
        name,
        cold_ms,
        warm_ms,
        memory.finish(),
        run::detail([("audio_s", json!(warm.duration_s()))]),
    ))
}

fn figures(row: &Reading) -> Result<(f64, f64)> {
    let seconds = row
        .detail
        .get("audio_s")
        .and_then(serde_json::Value::as_f64)
        .filter(|seconds| *seconds > 0.0)
        .with_context(|| format!("`{}` carries no audio length", row.row))?;
    Ok((seconds, row.warm_ms / 1000.0 / seconds))
}

fn print_table(rows: &[Reading]) -> Result<()> {
    for row in rows {
        let (seconds, per_second) = figures(row)?;
        println!(
            "{} audio_s={seconds:.3} s_per_audio_s={per_second:.3} cold={} warm={} \
             resting_system={} resting_gpu={} peak_system={} peak_gpu={}",
            row.row,
            report::fmt_ms(row.cold_ms),
            report::fmt_ms(row.warm_ms),
            row.memory.system_now_text(),
            row.memory.gpu_now_text(),
            row.memory.system_peak_text(),
            row.memory.gpu_peak_text(),
        );
    }
    Ok(())
}

fn table(rows: &[Reading]) -> Result<String> {
    let mut table = String::from(
        "| recording | audio s | s per audio s | resting system | resting GPU | peak system | peak \
         GPU |\n|---|---|---|---|---|---|---|\n",
    );
    for row in rows {
        let (seconds, per_second) = figures(row)?;
        table.push_str(&format!(
            "| `{}` | {seconds:.1} | {per_second:.3} | {} | {} | {} | {} |\n",
            row.row,
            row.memory.system_now_text(),
            row.memory.gpu_now_text(),
            row.memory.system_peak_text(),
            row.memory.gpu_peak_text(),
        ));
    }
    Ok(table)
}

fn compose(rows: &[Reading]) -> Result<(String, String)> {
    let table = table(rows)?;
    let basis = report::Basis::of(rows.iter().map(|row| row.memory.basis));
    let inputs = format!(
        "- memory: {}\n- corpus: `{}`\n",
        basis.field(),
        crate::paths::corpus().display()
    );
    Ok((table, inputs))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reading(audio_s: f64, memory: report::Memory) -> Reading {
        Reading::new(
            files()[0].0,
            20_000.0,
            12_720.0,
            memory,
            run::detail([("audio_s", json!(audio_s))]),
        )
    }

    #[test]
    fn the_table_states_the_rate_and_both_memory_figures() {
        let rows = [
            reading(
                318.0,
                report::Memory {
                    now: Some(2 << 30),
                    peak: Some(3 << 30),
                    gpu_now: Some(512 << 20),
                    gpu_peak: Some(1 << 30),
                    basis: report::Basis::Footprint,
                },
            ),
            reading(
                318.0,
                report::Memory {
                    now: None,
                    peak: None,
                    gpu_now: None,
                    gpu_peak: None,
                    basis: report::Basis::Resident,
                },
            ),
        ];
        let table = table(&rows).expect("a table");
        let mut lines = table.lines();
        assert_eq!(
            lines.next(),
            Some(
                "| recording | audio s | s per audio s | resting system | resting GPU | peak \
                 system | peak GPU |"
            )
        );
        assert_eq!(lines.next(), Some("|---|---|---|---|---|---|---|"));
        let body: Vec<&str> = lines.collect();
        assert!(
            body[0].contains("`speech/librivox/speech-librivox-0027.wav`"),
            "{}",
            body[0]
        );
        assert!(body[0].contains("| 318.0 | 0.040 |"), "{}", body[0]);
        assert!(
            body[0].contains("| 1.50GiB | 512.0MiB | 2.00GiB | 1.00GiB |"),
            "{}",
            body[0]
        );
        assert!(
            body[1].ends_with("| - | not measured | - | not measured |"),
            "{}",
            body[1]
        );
    }
}
