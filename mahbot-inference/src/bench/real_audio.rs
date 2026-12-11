// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use serde_json::{Value, json};

use crate::listen::Embedder;
use crate::loader::Pair;
use crate::wake::Enrollment;
use crate::{host, listen};

use super::config::{BenchConfig, Refused};
use super::detect::{self, DetectionStream};
use super::sets;
use crate::guard::{Deadline, MemoryCeiling};

#[derive(Default)]
struct Totals {
    files_fed: usize,
    audio_secs: f64,
    speech_secs: f64,
    vad_secs: f64,
    events: usize,
}

impl Totals {
    fn credit(&mut self, path: &str, secs: f64) {
        if secs <= 0.0 {
            return;
        }
        self.files_fed += 1;
        self.audio_secs += secs;
        if is_speech(path) {
            self.speech_secs += secs;
        }
    }
}

fn is_speech(path: &str) -> bool {
    path.starts_with("speech/")
}

pub(crate) struct RealAudio {
    pub files_fed: usize,
    pub audio_hours: f64,
    pub speech_hours: f64,
    pub vad_active_hours: f64,
    pub wall_secs: f64,
    pub events: usize,
    pub cut: Option<String>,
    pub failures: Vec<String>,
}

impl RealAudio {
    pub(crate) fn json(&self) -> Value {
        let status = if self.cut.is_some() || !self.failures.is_empty() {
            "partial"
        } else {
            "ran"
        };
        let mut fa = serde_json::Map::new();
        fa.insert("events".into(), json!(self.events));
        let mut omitted = Vec::new();
        for (key, hours) in [
            ("fa_per_hour_audio", self.audio_hours),
            ("fa_per_hour_vad_active", self.vad_active_hours),
        ] {
            if hours > 0.0 {
                fa.insert(key.into(), json!(self.events as f64 / hours));
            } else {
                omitted.push(key);
            }
        }
        if !omitted.is_empty() {
            fa.insert(
                "omitted".into(),
                json!(format!(
                    "{} — the denominator measured no time, so no rate is reported",
                    omitted.join(", ")
                )),
            );
        }
        json!({
            "status": status,
            "feed": {
                "files_fed": self.files_fed,
                "audio_hours_fed": self.audio_hours,
                "vad_active_hours_fed": self.vad_active_hours,
                "cut": self.cut,
            },
            "fa": Value::Object(fa),
        })
    }
}

pub(crate) struct Cut {
    pub audio: RealAudio,
    pub error: Option<anyhow::Error>,
}

pub(crate) fn run(
    cfg: &BenchConfig,
    pair: &Arc<Pair>,
    enrollment: &Enrollment,
    deadline: &Deadline,
    ceiling: MemoryCeiling,
) -> Cut {
    let started = std::time::Instant::now();
    let subset = sets::REAL_AUDIO_FILES;
    let mut totals = Totals::default();
    let mut failures = Vec::new();
    let mut cut: Option<anyhow::Error> = None;

    let mut stream = DetectionStream::grouped(enrollment.clone());
    let listener = match listen::GroupFront::build(pair, listen::MEL_FRAMES, &[listen::GROUP]) {
        Ok(listener) => Some(listener),
        Err(error) => {
            cut = Some(error.context("the real-audio listener did not compile"));
            None
        }
    };

    if let Some(mut listener) = listener {
        let gap = vec![0f32; sets::FILE_GAP_SAMPLES];
        let fed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            feed_files(
                subset,
                &cfg.corpus,
                &mut listener,
                &mut stream,
                &gap,
                deadline,
                ceiling,
                &mut totals,
            )
        }));
        match fed {
            Ok(Ok(())) => {}
            Ok(Err(error)) => cut = Some(error),
            Err(_) => {
                failures.push("the listening stream panicked".to_string());
                cut = Some(anyhow!("the real-audio stream panicked"));
            }
        }
    }

    if cut.is_none() && totals.files_fed == 0 {
        let detail = if failures.is_empty() {
            String::new()
        } else {
            format!(": {}", failures.join("; "))
        };
        cut = Some(anyhow!(
            "the real-audio phase fed no files — nothing was measured{detail}"
        ));
    }

    let audio = RealAudio {
        files_fed: totals.files_fed,
        audio_hours: totals.audio_secs / 3600.0,
        speech_hours: totals.speech_secs / 3600.0,
        vad_active_hours: totals.vad_secs / 3600.0,
        wall_secs: started.elapsed().as_secs_f64(),
        events: totals.events,
        cut: cut.as_ref().map(|error| format!("{error:#}")),
        failures,
    };
    Cut { audio, error: cut }
}

pub(crate) fn verify(corpus: &Path, subset: &[(&str, &str, u64)]) -> Result<(), Refused> {
    for (path, sha256, pinned) in subset {
        let file = corpus.join(path);
        let bytes = std::fs::metadata(&file)
            .with_context(|| format!("cannot stat the pinned corpus file {}", file.display()))
            .map_err(Refused::new)?
            .len();
        if bytes != *pinned {
            return Err(Refused::new(anyhow!(
                "the pinned corpus file {} is {bytes} bytes, not the pinned {pinned} bytes",
                file.display()
            )));
        }
        let actual = crate::measurements::sha256_file(&file).map_err(Refused::new)?;
        if actual != *sha256 {
            return Err(Refused::new(anyhow!(
                "the pinned corpus file {} does not match its SHA-256 pin ({actual}, expected \
                 {sha256})",
                file.display()
            )));
        }
    }
    Ok(())
}

fn feed_files(
    files: &[(&str, &str, u64)],
    corpus: &Path,
    listener: &mut impl Embedder,
    stream: &mut DetectionStream,
    gap: &[f32],
    deadline: &Deadline,
    ceiling: MemoryCeiling,
    totals: &mut Totals,
) -> Result<()> {
    for (path, _, _) in files {
        deadline.check("real audio")?;
        ceiling.check("real audio")?;
        let file = corpus.join(path);
        let name = file
            .to_str()
            .ok_or_else(|| anyhow!("the corpus path {} is not UTF-8", file.display()))?;
        let samples = host::wav_mono(name, listen::SAMPLE_RATE, 0, usize::MAX)
            .with_context(|| format!("cannot decode {}", file.display()))?;
        let before = stream.samples_fed();
        let fed = stream.feed(&samples, listener, deadline, "real audio");
        let secs = (stream.samples_fed() - before) as f64 / f64::from(listen::SAMPLE_RATE);
        totals.credit(path, secs);
        flush_and_take(stream, listener, deadline, totals, fed.is_ok())?;
        fed?;
        let gap_fed = stream.feed(gap, listener, deadline, "real audio");
        flush_and_take(stream, listener, deadline, totals, gap_fed.is_ok())?;
        gap_fed?;
    }

    Ok(())
}

fn flush_and_take(
    stream: &mut DetectionStream,
    listener: &mut impl Embedder,
    deadline: &Deadline,
    totals: &mut Totals,
    fed: bool,
) -> Result<()> {
    let flushed = if fed {
        stream.flush(listener, deadline, "real audio")
    } else {
        Ok(())
    };
    take_measured(stream, totals);
    flushed
}

fn take_measured(stream: &mut DetectionStream, totals: &mut Totals) {
    totals.events += stream.take_fires();
    totals.vad_secs +=
        stream.take_vad_hops() as f64 * detect::HOP_LENGTH as f64 / f64::from(listen::SAMPLE_RATE);
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use anyhow::{Context, Result};

    use super::{Totals, feed_files, verify};
    use crate::bench::detect::DetectionStream;
    use crate::bench::sets;
    use crate::guard::{Deadline, MemoryCeiling};
    use crate::listen::Embedder;
    use crate::{listen, wake};

    fn wav(path: &Path, secs: f64) {
        let frames = (secs * f64::from(listen::SAMPLE_RATE)) as usize;
        let samples: Vec<f32> = (0..frames)
            .map(|i| (i as f32 * 440.0 / listen::SAMPLE_RATE as f32 % 1.0) - 0.5)
            .collect();
        write_wav(path, &samples, 16_000.0);
    }

    fn write_wav(path: &Path, samples: &[f32], gain: f32) {
        let data = samples.len() as u32 * 2;
        let mut bytes = Vec::with_capacity(44 + data as usize);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&listen::SAMPLE_RATE.to_le_bytes());
        bytes.extend_from_slice(&(listen::SAMPLE_RATE * 2).to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data.to_le_bytes());
        for v in samples {
            bytes.extend_from_slice(&((v.clamp(-1.0, 1.0) * gain) as i16).to_le_bytes());
        }
        std::fs::write(path, bytes).expect("write the synthetic clip");
    }

    struct Fixed;

    impl Embedder for Fixed {
        fn embed_group(&mut self, windows: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
            Ok(vec![vec![1.0, 0.0]; windows.len()])
        }
    }

    fn enrollment() -> wake::Enrollment {
        let utterances = vec![vec![1.0f32, 0.0]; wake::MIN_ENROLLMENT_UTTERANCES];
        wake::Enrollment::build(
            "wake".into(),
            &utterances,
            wake::Calibration::default(),
            &[],
        )
        .expect("an enrolment of identical utterances")
    }

    fn stream() -> DetectionStream {
        DetectionStream::warm(enrollment())
    }

    #[test]
    fn a_stop_at_the_first_file_credits_nothing() {
        let dir =
            std::env::temp_dir().join(format!("mahbot-real-audio-stop-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("speech")).expect("temp corpus");
        wav(&dir.join("speech/a.wav"), 0.10);
        let subset = [("speech/a.wav", "", 0u64)];
        let mut totals = Totals::default();
        let stopped = feed_files(
            &subset,
            &dir,
            &mut Fixed,
            &mut stream(),
            &vec![0f32; sets::FILE_GAP_SAMPLES],
            &Deadline::new(0),
            MemoryCeiling::process_only(4096),
            &mut totals,
        );
        assert!(stopped.is_err(), "a stop at the first file is an error");
        assert_eq!(totals.files_fed, 0);
        assert_eq!(totals.audio_secs, 0.0);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_corpus_file_that_does_not_match_its_pin_is_refused() {
        let dir =
            std::env::temp_dir().join(format!("mahbot-real-audio-pin-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp corpus");
        wav(&dir.join("a.wav"), 0.05);
        let bytes = std::fs::metadata(dir.join("a.wav"))
            .expect("the clip")
            .len();
        let error = verify(&dir, &[("a.wav", "not-the-digest", bytes)])
            .context("the pinned real-audio corpus")
            .expect_err("a stale pin");
        assert!(format!("{error:#}").contains("SHA-256"), "{error:#}");
        assert_eq!(crate::bench::exit_code(&error), 2, "{error:#}");
        let missing = verify(&dir, &[("b.wav", "", 0)]).expect_err("no file");
        assert!(missing.to_string().contains("cannot stat"), "{missing}");
        std::fs::remove_dir_all(&dir).ok();
    }
}
