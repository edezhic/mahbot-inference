// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};

use crate::graphs;
use crate::host;
use crate::listen;
use crate::loader::Pair;
use crate::measurements::sha256_file;
use crate::tokenizer::Decoder;
use crate::{reference, synth, wake};

use super::audio::Synth;
use super::config::{BenchConfig, Refused};
use super::sets;
use crate::guard::{Deadline, MemoryCeiling};

pub(crate) const ENROLLED: &str = "enrolled";

pub(crate) struct Voice {
    pub name: String,
    pub recording: &'static str,
    pub sha256: &'static str,
    pub offset_secs: f64,
    pub secs: f64,
    pub wav: PathBuf,
}

impl Voice {
    pub(crate) fn cache_id(&self) -> String {
        format!("{}:{:.2}:{:.2}", self.sha256, self.offset_secs, self.secs)
    }
}

#[derive(Clone)]
pub(crate) enum Speaker {
    Enrolled,
    Voice(Arc<Voice>),
}

impl Speaker {
    pub(crate) fn name(&self) -> &str {
        match self {
            Self::Enrolled => ENROLLED,
            Self::Voice(voice) => &voice.name,
        }
    }

    pub(crate) fn voice(&self) -> Option<&Voice> {
        match self {
            Self::Enrolled => None,
            Self::Voice(voice) => Some(voice),
        }
    }

    pub(crate) fn cache_id(&self) -> Option<String> {
        self.voice().map(Voice::cache_id)
    }
}

pub(crate) struct SentenceCheck {
    pub text: &'static str,
    pub heard: String,
    pub passed: bool,
    pub truncated: bool,
    pub refusal: Option<String>,
}

fn enrolled_passed(checks: &[SentenceCheck]) -> bool {
    checks.iter().all(|check| check.passed)
}

pub(crate) struct Replacement {
    pub recording: &'static str,
    pub sha256: &'static str,
    pub offset_secs: f64,
    pub secs: f64,
    pub reason: String,
}

pub(crate) struct Selection {
    pub voices: Vec<Arc<Voice>>,
    pub replacements: Vec<Replacement>,
    pub similarity: Vec<(usize, usize, f32)>,
    pub spans: Vec<PathBuf>,
}

impl Selection {
    pub(crate) fn speakers(&self) -> Vec<Speaker> {
        let mut speakers = Vec::with_capacity(self.voices.len() + 1);
        speakers.push(Speaker::Enrolled);
        speakers.extend(
            self.voices
                .iter()
                .map(|voice| Speaker::Voice(Arc::clone(voice))),
        );
        speakers
    }

    pub(crate) fn json(&self) -> Value {
        let voices: Vec<Value> = self
            .voices
            .iter()
            .map(|voice| {
                json!({
                    "name": voice.name,
                    "recording": voice.recording,
                    "sha256": voice.sha256,
                    "span": {
                        "offset_secs": voice.offset_secs,
                        "secs": voice.secs,
                    },
                })
            })
            .collect();
        let mut similarity = serde_json::Map::new();
        if let Some(summary) = similarity_summary(&self.similarity) {
            similarity.insert("min".into(), json!(summary.min));
            similarity.insert("median".into(), json!(summary.median));
            similarity.insert("max".into(), json!(summary.max));
            let (a, b, cosine) = summary.closest;
            similarity.insert(
                "closest".into(),
                json!({"a": self.voices[a].name, "b": self.voices[b].name, "cosine": cosine}),
            );
        }
        json!({
            "selected": self.voices.len(),
            "voices": voices,
            "replacements": self.replacements.iter().map(|replacement| json!({
                "recording": replacement.recording,
                "sha256": replacement.sha256,
                "span": {"offset_secs": replacement.offset_secs, "secs": replacement.secs},
                "reason": replacement.reason,
            })).collect::<Vec<_>>(),
            "reference_similarity": Value::Object(similarity),
        })
    }
}

const PROBE_SECS: usize = 6;
const PROBE_FRAMES: usize = PROBE_SECS * crate::listen::SAMPLE_RATE as usize / graphs::MEL_HOP;

fn probe_audio(mut samples: Vec<f32>) -> (Vec<f32>, bool) {
    let len = PROBE_FRAMES * graphs::MEL_HOP;
    let truncated = samples.len() > len;
    samples.resize(len, 0.0);
    (samples, truncated)
}

pub(crate) fn select(
    tts: &Arc<Pair>,
    asr: &Arc<Pair>,
    synth: &mut Synth,
    cfg: &BenchConfig,
    deadline: &Deadline,
    ceiling: MemoryCeiling,
) -> Result<Selection> {
    let decoder =
        Decoder::from_file(&asr.body.file).context("a decoder for the intelligibility check")?;
    let mut clip = listen::Clip::build(asr, &decoder, PROBE_FRAMES)
        .context("the intelligibility check's recognition path")?;
    deadline.check("voices")?;
    ceiling.check("voices")?;
    let label = cfg.mode.label();
    let enrolled = check(synth, &mut clip, &Speaker::Enrolled, deadline)?;
    eprintln!(
        "[{label}] enrolled voice: two-sentence check {}",
        if enrolled_passed(&enrolled) {
            "passed"
        } else {
            "failed (reported, never replaced)"
        }
    );

    let mut voices: Vec<Arc<Voice>> = Vec::with_capacity(cfg.voices);
    let mut replacements = Vec::new();
    let mut spans = Vec::new();
    for candidate in sets::VERIFICATION_POOL {
        if voices.len() == cfg.voices {
            break;
        }
        ceiling.check("voices")?;
        deadline.check("voices")?;
        let wav = span_path(&cfg.corpus, &cfg.cache, candidate)?;
        spans.push(wav.clone());
        let voice = Arc::new(Voice {
            name: format!("voice{:02}", voices.len() + 1),
            recording: candidate.recording,
            sha256: candidate.sha256,
            offset_secs: candidate.offset_secs,
            secs: candidate.secs,
            wav,
        });
        let speaker = Speaker::Voice(Arc::clone(&voice));
        if synth.renders() {
            cut_span(&cfg.corpus, &voice.wav, candidate)?;
        } else {
            synth.require_corpus(
                &super::audio::probe_requests(&speaker),
                &format!(
                    "the intelligibility probes for {} ({})",
                    voice.name, voice.recording
                ),
            )?;
        }
        let sentences = check(synth, &mut clip, &speaker, deadline)?;
        match sentences.iter().find(|check| !check.passed) {
            None => {
                eprintln!(
                    "[{label}] {}: {} ({}) renders both sentences intelligibly",
                    voice.name,
                    voice.recording,
                    span_label(voice.offset_secs, voice.secs)
                );
                voices.push(voice);
            }
            Some(failed) => {
                let reason = rejection_reason(failed);
                eprintln!(
                    "[{label}] {} ({}) rejected: {reason}; the next pinned candidate is tried",
                    candidate.recording,
                    span_label(candidate.offset_secs, candidate.secs)
                );
                replacements.push(Replacement {
                    recording: candidate.recording,
                    sha256: candidate.sha256,
                    offset_secs: candidate.offset_secs,
                    secs: candidate.secs,
                    reason,
                });
            }
        }
    }
    if voices.len() < cfg.voices {
        bail!(
            "{}",
            shortfall(
                sets::VERIFICATION_POOL.len(),
                voices.len(),
                cfg.voices,
                &replacements
            )
        );
    }
    let embeddings: Vec<Vec<f32>> = voices
        .iter()
        .map(|voice| crate::speaker::embed(tts, &voice.wav))
        .collect::<Result<_>>()?;
    let similarity = pairwise(&embeddings);
    Ok(Selection {
        voices,
        replacements,
        similarity,
        spans,
    })
}

fn shortfall(pool: usize, filled: usize, asked: usize, failed: &[Replacement]) -> String {
    let named: Vec<String> = failed
        .iter()
        .map(|replacement| format!("{} ({})", replacement.recording, replacement.reason))
        .collect();
    format!(
        "the pinned pool of {pool} candidates filled {filled} of the {asked} verification voices \
         asked for — {} short — and has no candidate left; {} failed the check: {}",
        asked - filled,
        named.len(),
        named.join("; ")
    )
}

fn check(
    synth: &mut Synth,
    clip: &mut listen::Clip<'_>,
    speaker: &Speaker,
    deadline: &Deadline,
) -> Result<Vec<SentenceCheck>> {
    let requests = super::audio::probe_requests(speaker);
    let mut checks = Vec::with_capacity(requests.len());
    for request in &requests {
        deadline.check("voices")?;
        let samples = match synth.clip(&request.speaker, request.text, request.seed) {
            Ok(samples) => samples,
            Err(error) => match error.downcast_ref::<synth::Unspoken>() {
                Some(refusal) => {
                    checks.push(SentenceCheck {
                        text: request.text,
                        heard: String::new(),
                        passed: false,
                        truncated: false,
                        refusal: Some(refusal.to_string()),
                    });
                    break;
                }
                None => return Err(error),
            },
        };
        let (probe, truncated) = probe_audio(samples);
        let heard = clip
            .run(probe)
            .with_context(|| {
                format!(
                    "the intelligibility probe `{}` for {}",
                    request.text,
                    speaker.name()
                )
            })?
            .text;
        checks.push(SentenceCheck {
            text: request.text,
            passed: same_words(request.text, &heard),
            heard,
            truncated,
            refusal: None,
        });
    }
    Ok(checks)
}

fn rejection_reason(failed: &SentenceCheck) -> String {
    if let Some(refusal) = &failed.refusal {
        format!("the render of `{}` stopped short: {refusal}", failed.text)
    } else if failed.truncated {
        format!(
            "`{}` rendered longer than the {PROBE_SECS} s probe window, so the check heard only \
             its first words: `{}`",
            failed.text, failed.heard
        )
    } else {
        format!("`{}` came back as `{}`", failed.text, failed.heard)
    }
}

fn same_words(expected: &str, heard: &str) -> bool {
    reference::words(expected) == reference::words(heard)
}

fn span_path(
    corpus: &Path,
    cache: &Path,
    candidate: &sets::VoiceCandidate,
) -> Result<PathBuf, Refused> {
    let source = corpus.join(candidate.recording);
    let digest = sha256_file(&source)
        .with_context(|| format!("cannot hash the voice recording {}", source.display()))?;
    if digest != candidate.sha256 {
        return Err(Refused::new(anyhow!(
            "the pinned voice recording {} hashes {digest}, not {} — the pool names a recording \
             this corpus does not carry",
            source.display(),
            candidate.sha256
        )));
    }
    if candidate.secs < sets::MIN_VOICE_SPAN_SECS {
        return Err(Refused::new(anyhow!(
            "{} spans {} s, shorter than the {} s a voice needs",
            candidate.recording,
            candidate.secs,
            sets::MIN_VOICE_SPAN_SECS
        )));
    }
    Ok(cache.join(span_name(candidate)))
}

fn span_name(candidate: &sets::VoiceCandidate) -> String {
    format!(
        "voice-{}-{:.2}-{:.2}-{}.wav",
        &candidate.sha256[..16],
        candidate.offset_secs,
        candidate.secs,
        listen::SAMPLE_RATE
    )
}

fn span_samples(candidate: &sets::VoiceCandidate) -> usize {
    (candidate.secs * f64::from(listen::SAMPLE_RATE)).round() as usize
}

fn cut_span(corpus: &Path, path: &Path, candidate: &sets::VoiceCandidate) -> Result<()> {
    let samples = span_samples(candidate);
    if is_whole_span(path, samples) {
        return Ok(());
    }
    let source = corpus.join(candidate.recording);
    let offset = (candidate.offset_secs * f64::from(listen::SAMPLE_RATE)).round() as usize;
    let pcm = host::wav_mono_16k(&source.display().to_string(), offset, samples)
        .with_context(|| format!("cannot read the span of {}", source.display()))?;
    if pcm.len() != samples {
        bail!(
            "{} carries {} of the {} samples {} s + {} s asks for",
            source.display(),
            pcm.len(),
            samples,
            candidate.offset_secs,
            candidate.secs
        );
    }
    crate::measurements::write_atomic(path, |tmp| {
        host::write_wav16(&tmp.display().to_string(), &pcm, listen::SAMPLE_RATE)
    })
}

pub(crate) fn require_spans(cache: &Path, claims: Option<&HashSet<String>>) -> Result<()> {
    let Some(claims) = claims else {
        return Ok(());
    };
    for candidate in sets::VERIFICATION_POOL {
        let name = span_name(candidate);
        if claims.contains(&name) {
            require_span(&cache.join(&name), candidate)?;
        }
    }
    Ok(())
}

fn require_span(path: &Path, candidate: &sets::VoiceCandidate) -> Result<()> {
    if is_whole_span(path, span_samples(candidate)) {
        return Ok(());
    }
    bail!(
        "the corpus cache carries no whole span cut of {} ({}) at {} — {}",
        candidate.recording,
        span_label(candidate.offset_secs, candidate.secs),
        path.display(),
        super::audio::BUILD_FIRST
    )
}

fn is_whole_span(path: &Path, samples: usize) -> bool {
    use std::io::Read;
    const HEADER: usize = 44;
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let Ok(meta) = file.metadata() else {
        return false;
    };
    let mut header = [0u8; HEADER];
    if file.read_exact(&mut header).is_err() {
        return false;
    }
    let data = u64::from(u32::from_le_bytes([
        header[40], header[41], header[42], header[43],
    ]));
    header.starts_with(b"RIFF")
        && &header[8..12] == b"WAVE"
        && data == samples as u64 * 2
        && meta.len() == HEADER as u64 + data
}

fn pairwise(embeddings: &[Vec<f32>]) -> Vec<(usize, usize, f32)> {
    let mut pairs = Vec::new();
    for a in 0..embeddings.len() {
        for b in a + 1..embeddings.len() {
            pairs.push((a, b, wake::cosine(&embeddings[a], &embeddings[b])));
        }
    }
    pairs
}

pub(crate) struct Similarity {
    pub min: f32,
    pub median: f32,
    pub max: f32,
    pub closest: (usize, usize, f32),
}

pub(crate) fn similarity_summary(similarity: &[(usize, usize, f32)]) -> Option<Similarity> {
    if similarity.is_empty() {
        return None;
    }
    let mut values: Vec<f32> = similarity.iter().map(|(_, _, cosine)| *cosine).collect();
    values.sort_by(f32::total_cmp);
    let closest = *similarity
        .iter()
        .max_by(|a, b| a.2.total_cmp(&b.2))
        .expect("a non-empty slice");
    Some(Similarity {
        min: values[0],
        median: values[values.len() / 2],
        max: values[values.len() - 1],
        closest,
    })
}

pub(crate) fn span_label(offset_secs: f64, secs: f64) -> String {
    format!("{offset_secs:.2} s + {secs:.2} s")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir =
            std::env::temp_dir().join(format!("mahbot-voice-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    #[test]
    fn an_unfilled_pool_names_the_failures_and_the_shortfall() {
        let failed = vec![
            Replacement {
                recording: "speech/librivox/speech-librivox-0020.wav",
                sha256: "0",
                offset_secs: 1.0,
                secs: 15.0,
                reason: "`please open the window` came back as `please open the`".into(),
            },
            Replacement {
                recording: "speech/librivox/speech-librivox-0021.wav",
                sha256: "1",
                offset_secs: 2.0,
                secs: 15.0,
                reason: "`the weather is sunny today` came back as ``".into(),
            },
        ];
        let text = shortfall(20, 8, 10, &failed);
        assert!(text.contains("filled 8 of the 10"), "{text}");
        assert!(text.contains("2 short"), "{text}");
        assert!(text.contains("2 failed the check"), "{text}");
        assert!(text.contains("speech-librivox-0020.wav"), "{text}");
        assert!(text.contains("speech-librivox-0021.wav"), "{text}");
    }

    #[test]
    fn a_recording_that_no_longer_matches_its_pin_is_refused() {
        let dir = temp_dir("pin");
        let candidate = &sets::VERIFICATION_POOL[0];
        let source = dir.join(candidate.recording);
        std::fs::create_dir_all(source.parent().expect("a parent")).expect("temp dir");
        std::fs::write(&source, b"not the pinned recording").expect("a stale recording");
        let refused = span_path(&dir, &dir, candidate).expect_err("a stale recording is refused");
        let error: anyhow::Error = refused.into();
        assert!(format!("{error:#}").contains("hashes"), "{error:#}");
        assert_eq!(crate::bench::exit_code(&error), 2, "{error:#}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_pre_flight_requires_the_span_cuts_the_record_claims() {
        let dir = temp_dir("claims");
        let candidate = &sets::VERIFICATION_POOL[0];
        let name = span_name(candidate);
        require_spans(&dir, None).expect("a cache without a record claims nothing");
        require_spans(&dir, Some(&HashSet::new()))
            .expect("a section with no entries claims nothing");

        let claims = HashSet::from([name.clone()]);
        let error =
            require_spans(&dir, Some(&claims)).expect_err("a claimed cut is required whole");
        assert!(error.to_string().contains(candidate.recording), "{error}");

        let pcm = vec![0.0f32; span_samples(candidate)];
        host::write_wav16(
            &dir.join(&name).display().to_string(),
            &pcm,
            listen::SAMPLE_RATE,
        )
        .expect("a cut");
        require_spans(&dir, Some(&claims)).expect("the whole cut the build writes");
        let cut = std::fs::read(dir.join(&name)).expect("the cut");
        std::fs::write(dir.join(&name), &cut[..cut.len() - 8]).expect("a torn cut");
        require_spans(&dir, Some(&claims)).expect_err("a torn cut the record claims is a miss");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
