// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use sha2::{Digest, Sha256};

use crate::loader::{self, Role};
use crate::measurements::{hex, sha256_file};

use super::sets;
use crate::guard::{DEFAULT_MAX_RSS_MIB, DEFAULT_TIMEOUT_SECS};

#[derive(Debug, Clone)]
pub(crate) struct Refused(String);

impl Refused {
    pub(crate) fn new(error: anyhow::Error) -> Self {
        Self(format!("{error:#}"))
    }
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refused {}

impl From<anyhow::Error> for Refused {
    fn from(error: anyhow::Error) -> Self {
        Self::new(error)
    }
}

#[derive(Clone, Copy)]
struct Spec {
    flag: &'static str,
    env: &'static str,
}

const REPORT: Spec = Spec {
    flag: "report",
    env: "MAHBOT_REPORT",
};
const LOCK: Spec = Spec {
    flag: "lock",
    env: "MAHBOT_LOCK",
};
const TIMEOUT: Spec = Spec {
    flag: "timeout",
    env: "MAHBOT_TIMEOUT_SECS",
};
const MAX_RSS: Spec = Spec {
    flag: "max-rss",
    env: "MAHBOT_MAX_RSS_MIB",
};
const PHASES: Spec = Spec {
    flag: "phases",
    env: "MAHBOT_BENCH_PHASES",
};
const VOICES: Spec = Spec {
    flag: "voices",
    env: "MAHBOT_BENCH_VOICES",
};

const SPECS: &[Spec] = &[REPORT, LOCK, TIMEOUT, MAX_RSS, PHASES, VOICES];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Measure,
    Build,
}

impl Mode {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Measure => "wake-word",
            Self::Build => "wake-word build",
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct BenchConfig {
    pub mode: Mode,
    pub models: PathBuf,
    pub corpus: PathBuf,
    pub report: Option<PathBuf>,
    pub cache: PathBuf,
    pub lock: PathBuf,
    pub timeout_secs: u64,
    pub max_rss_mib: u64,
    pub asr_body: PathBuf,
    pub asr_sound: PathBuf,
    pub tts_body: PathBuf,
    pub tts_sound: PathBuf,
    pub phases: Phases,
    pub voices: usize,
    pub swap_growth_mib: u64,
    pub arms: Vec<&'static str>,
}

impl BenchConfig {
    pub(crate) fn screened_reasons(&self) -> Vec<&'static str> {
        let mut reasons = self.arms.clone();
        if !self.phases.is_full() {
            reasons.push("a subset of the phases is measured");
        }
        if self.voices != sets::NUM_VERIFICATION_VOICES {
            reasons.push("a subset of the verification voices is measured");
        }
        reasons.extend(crate::run::bound_reasons(
            self.timeout_secs,
            self.max_rss_mib,
            self.swap_growth_mib,
        ));
        reasons
    }

    pub(crate) fn from_env(mode: Mode) -> Result<Self, Refused> {
        Self::resolve(
            std::env::args_os()
                .skip(1)
                .map(|arg| arg.to_string_lossy().into_owned()),
            |name| std::env::var_os(name),
            mode,
        )
        .map_err(Refused::new)
    }

    pub(crate) fn report_path(&self) -> &Path {
        self.report
            .as_deref()
            .expect("a measurement names the report it writes")
    }

    pub(crate) fn resolve(
        argv: impl IntoIterator<Item = String>,
        env: impl Fn(&str) -> Option<OsString>,
        mode: Mode,
    ) -> Result<Self> {
        let flags = parse_flags(argv)?;
        if mode == Mode::Build {
            let given_aids: Vec<String> = [REPORT, PHASES, VOICES, TIMEOUT]
                .into_iter()
                .filter(|spec| given(&flags, &env, *spec).is_some())
                .map(|spec| format!("--{} / {}", spec.flag, spec.env))
                .collect();
            if !given_aids.is_empty() {
                bail!(
                    "the corpus build is not a measurement — it renders every clip of every \
                     voice, writes no report and has no stall bound — so it takes no {}",
                    given_aids.join(", ")
                );
            }
        }
        let get = |spec: Spec| {
            given(&flags, &env, spec)
                .and_then(|value| value.into_string().ok())
                .filter(|value| !value.is_empty())
        };

        let models = crate::paths::root();
        let role = |role: Role, sound: bool| -> Result<PathBuf> {
            let (body, sound_name) = loader::pair_files(role)
                .ok_or_else(|| anyhow!("the loader has no `{}` pair", role.name()))?;
            Ok(models.join(if sound { sound_name } else { body }))
        };
        let corpus = crate::paths::corpus();

        let report = match mode {
            Mode::Measure => Some(absolute(&required(
                get(REPORT),
                REPORT,
                "the report file",
            )?)?),
            Mode::Build => None,
        };
        let cache = crate::paths::wake_corpus();
        let lock = match get(LOCK) {
            Some(value) => absolute(&value)?,
            None => crate::guard::lock_path(&env)?,
        };

        let timeout_secs = bound(TIMEOUT, given(&flags, &env, TIMEOUT), DEFAULT_TIMEOUT_SECS)?;
        let max_rss_mib = bound(MAX_RSS, given(&flags, &env, MAX_RSS), DEFAULT_MAX_RSS_MIB)?;
        let phases = match given(&flags, &env, PHASES) {
            Some(value) => Phases::parse(&aid(value, PHASES)?)?,
            None => Phases::ALL,
        };
        let voices = match given(&flags, &env, VOICES) {
            Some(value) => voice_count(&aid(value, VOICES)?)?,
            None => sets::NUM_VERIFICATION_VOICES,
        };
        let swap_growth_mib = crate::guard::swap_growth_ceiling(&env).map_err(Refused::new)?;
        crate::device::boolean_of("MAHBOT_HOST_F16", env("MAHBOT_HOST_F16"))
            .map_err(Refused::new)?;
        let raw_env = |key: &str| match env(key) {
            Some(value) => value
                .into_string()
                .map(Some)
                .map_err(std::env::VarError::NotUnicode),
            None => Ok(None),
        };
        mahbot_rlx_ir::cpu_features::requested_level_with(raw_env)
            .map_err(|error| Refused::new(anyhow!(error)))?;
        crate::device::vector_level_of(env("MAHBOT_VECTOR_LEVEL")).map_err(Refused::new)?;
        crate::device::kv_width_of(env("MAHBOT_KV_WIDTH")).map_err(Refused::new)?;
        crate::generate::kv_bound_of(env("MAHBOT_KV_BOUND")).map_err(Refused::new)?;
        crate::generate::prompt_tokens_of(env("MAHBOT_PROMPT_TOKENS")).map_err(Refused::new)?;
        crate::generate::prompt_part_of(env("MAHBOT_PROMPT_PART")).map_err(Refused::new)?;
        crate::prefix::reuse_of(env("MAHBOT_PREFIX_REUSE"), true).map_err(Refused::new)?;
        let mut arms = crate::run::arm_reasons(|name| env(name).is_some());
        arms.extend(crate::run::engine_arm_reasons(|name| {
            !matches!(mahbot_rlx_ir::env::resolved_with(name, raw_env), Ok(None))
        }));

        Ok(Self {
            mode,
            asr_body: role(Role::Recognition, false)?,
            asr_sound: role(Role::Recognition, true)?,
            tts_body: role(Role::Synthesis, false)?,
            tts_sound: role(Role::Synthesis, true)?,
            models,
            corpus,
            report,
            cache,
            lock,
            timeout_secs,
            max_rss_mib,
            phases,
            voices,
            swap_growth_mib,
            arms,
        })
    }
}

fn voice_count(text: &str) -> Result<usize> {
    let parsed: usize = text.trim().parse().with_context(|| {
        format!(
            "--{} / {} `{text}` is not a whole number",
            VOICES.flag, VOICES.env
        )
    })?;
    if parsed == 0 || parsed > sets::NUM_VERIFICATION_VOICES {
        bail!(
            "--{} / {} must be between 1 and {}",
            VOICES.flag,
            VOICES.env,
            sets::NUM_VERIFICATION_VOICES
        );
    }
    Ok(parsed)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Phases {
    pub recall: bool,
    pub non_phrase: bool,
    pub real_audio: bool,
}

impl Phases {
    pub(crate) const ALL: Self = Self {
        recall: true,
        non_phrase: true,
        real_audio: true,
    };

    pub(crate) fn is_full(&self) -> bool {
        *self == Self::ALL
    }

    fn parse(text: &str) -> Result<Self> {
        let mut phases = Self {
            recall: false,
            non_phrase: false,
            real_audio: false,
        };
        let mut all = false;
        for name in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            match name {
                "all" => all = true,
                "recall" => phases.recall = true,
                "non-phrase" => phases.non_phrase = true,
                "real-audio" => phases.real_audio = true,
                other => bail!(
                    "--{} / {} names no phase `{other}` (all, recall, non-phrase, real-audio)",
                    PHASES.flag,
                    PHASES.env
                ),
            }
        }
        if all {
            return Ok(Self::ALL);
        }
        if !phases.recall && !phases.non_phrase && !phases.real_audio {
            bail!("--{} / {} names no phase", PHASES.flag, PHASES.env);
        }
        Ok(phases)
    }
}

fn bound(spec: Spec, value: Option<OsString>, default: u64) -> Result<u64> {
    let source = format!("--{} / {}", spec.flag, spec.env);
    crate::guard::whole_number(value, default, &source)
}

#[derive(Debug, Clone)]
pub(crate) struct Pin {
    pub path: PathBuf,
    pub bytes: u64,
    pub sha256: String,
}

impl Pin {
    pub(crate) fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "file": self
                .path
                .file_name()
                .map_or_else(String::new, |name| name.to_string_lossy().into_owned()),
            "bytes": self.bytes,
            "sha256": self.sha256,
        })
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Inputs {
    pub asr_body: Pin,
    pub asr_sound: Pin,
    pub tts_body: Pin,
    pub tts_sound: Pin,
}

impl Inputs {
    pub(crate) fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "recognition": {
                "body": self.asr_body.json(),
                "sound": self.asr_sound.json(),
            },
            "synthesis": {
                "body": self.tts_body.json(),
                "sound": self.tts_sound.json(),
            },
        })
    }

    pub(crate) fn synthesis_hash(&self) -> String {
        let mut hasher = Sha256::new();
        for digest in [&self.tts_body.sha256, &self.tts_sound.sha256] {
            hasher.update(digest.as_bytes());
            hasher.update([0u8]);
        }
        for source in SYNTHESIS_SOURCES {
            hasher.update(crate::source::rust_code(source));
            hasher.update([0u8]);
        }
        hex(&hasher.finalize())
    }
}

const SYNTHESIS_SOURCES: &[&[u8]] = &[
    include_bytes!("../synth.rs"),
    include_bytes!("../graphs.rs"),
    include_bytes!("../emit.rs"),
    include_bytes!("../tokenizer.rs"),
    include_bytes!("../host.rs"),
    include_bytes!("../loader.rs"),
    include_bytes!("../speaker.rs"),
];

pub(crate) fn pin_inputs(cfg: &BenchConfig) -> Result<Inputs, Refused> {
    Ok(Inputs {
        asr_body: pin(&cfg.asr_body)?,
        asr_sound: pin(&cfg.asr_sound)?,
        tts_body: pin(&cfg.tts_body)?,
        tts_sound: pin(&cfg.tts_sound)?,
    })
}

pub(crate) fn pin(path: &Path) -> Result<Pin> {
    let bytes = std::fs::metadata(path)
        .with_context(|| format!("cannot stat {}", path.display()))?
        .len();
    Ok(Pin {
        path: path.to_path_buf(),
        bytes,
        sha256: sha256_file(path)?,
    })
}

fn parse_flags(argv: impl IntoIterator<Item = String>) -> Result<HashMap<String, String>> {
    let mut flags = HashMap::new();
    let mut it = argv.into_iter();
    while let Some(arg) = it.next() {
        if arg == "--bench" || arg == "--test" {
            continue;
        }
        let Some(body) = arg.strip_prefix("--") else {
            bail!(
                "unexpected argument `{arg}` — every argument is `--flag value` or `--flag=value`"
            );
        };
        let (name, value) = match body.split_once('=') {
            Some((name, value)) => (name.to_string(), value.to_string()),
            None => (
                body.to_string(),
                it.next()
                    .ok_or_else(|| anyhow!("`--{body}` needs a value"))?,
            ),
        };
        if !SPECS.iter().any(|spec| spec.flag == name) {
            bail!("unknown flag `--{name}`");
        }
        flags.insert(name, value);
    }
    Ok(flags)
}

fn given(
    flags: &HashMap<String, String>,
    env: &impl Fn(&str) -> Option<OsString>,
    spec: Spec,
) -> Option<OsString> {
    flags
        .get(spec.flag)
        .map(OsString::from)
        .or_else(|| env(spec.env))
}

fn aid(value: OsString, spec: Spec) -> Result<String> {
    value
        .into_string()
        .map_err(|_| anyhow!("--{} / {} is not UTF-8 text", spec.flag, spec.env))
}

fn required(value: Option<String>, spec: Spec, what: &str) -> Result<String> {
    value.ok_or_else(|| {
        anyhow!(
            "--{} / {} is required — it names {what}",
            spec.flag,
            spec.env
        )
    })
}

fn absolute(path: impl AsRef<Path>) -> Result<PathBuf> {
    let path = path.as_ref();
    std::path::absolute(path).with_context(|| format!("cannot resolve the path {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_malformed_or_non_utf8_vector_level_refuses_the_bench_config() {
        let lock = std::env::temp_dir().join("mahbot-bench-config-test.lock");
        let mut bad = vec![
            ("MAHBOT_VECTOR_LEVEL", OsString::from("avx2")),
            ("RLX_CPU_VECTOR_LEVEL", OsString::from("avx2")),
        ];
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            bad.push(("MAHBOT_VECTOR_LEVEL", OsString::from_vec(vec![b'b', 0xff])));
            bad.push(("RLX_CPU_VECTOR_LEVEL", OsString::from_vec(vec![b'b', 0xff])));
        }
        for (name, value) in bad {
            let env = |key: &str| -> Option<OsString> {
                match key {
                    "MAHBOT_LOCK" => Some(lock.clone().into_os_string()),
                    _ if key == name => Some(value.clone()),
                    _ => None,
                }
            };
            let err = BenchConfig::resolve(std::iter::empty(), env, Mode::Build)
                .expect_err("a bad vector level must refuse the take");
            assert!(err.to_string().contains(name), "{err}");
        }
    }

    struct TempConfig(std::path::PathBuf);

    impl TempConfig {
        fn write(name: &str, body: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "mahbot-bench-config-{name}-{}.conf",
                std::process::id()
            ));
            std::fs::write(&path, body).expect("write config");
            Self(path)
        }
    }

    impl Drop for TempConfig {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn a_malformed_or_arm_setting_in_rlx_config_reaches_the_bench_config() {
        let lock = std::env::temp_dir().join("mahbot-bench-config-test.lock");
        let bad = TempConfig::write("bad", "RLX_CPU_VECTOR_LEVEL = avx2\n");
        let env = |key: &str| -> Option<OsString> {
            match key {
                "MAHBOT_LOCK" => Some(lock.clone().into_os_string()),
                "RLX_CONFIG" => Some(bad.0.clone().into_os_string()),
                _ => None,
            }
        };
        let err = BenchConfig::resolve(std::iter::empty(), env, Mode::Build)
            .expect_err("a bad level in RLX_CONFIG must refuse the take");
        assert!(err.to_string().contains("RLX_CPU_VECTOR_LEVEL"), "{err}");

        let arm = TempConfig::write("arm", "RLX_GGUF_MR = 1\n");
        let env = |key: &str| -> Option<OsString> {
            match key {
                "MAHBOT_LOCK" => Some(lock.clone().into_os_string()),
                "RLX_CONFIG" => Some(arm.0.clone().into_os_string()),
                _ => None,
            }
        };
        let cfg = BenchConfig::resolve(std::iter::empty(), env, Mode::Build).unwrap();
        assert!(
            cfg.screened_reasons()
                .contains(&"RLX_GGUF_MR selects the processor multi-row A/B arm")
        );
    }

    #[test]
    fn both_vector_level_arms_screen_the_take() {
        let lock = std::env::temp_dir().join("mahbot-bench-config-test.lock");
        let env = |name: &str| -> Option<OsString> {
            match name {
                "MAHBOT_LOCK" => Some(lock.clone().into_os_string()),
                "MAHBOT_VECTOR_LEVEL" | "RLX_CPU_VECTOR_LEVEL" => Some(OsString::from("baseline")),
                _ => None,
            }
        };
        let cfg = BenchConfig::resolve(std::iter::empty(), env, Mode::Build).unwrap();
        let reasons = cfg.screened_reasons();
        assert!(
            reasons.contains(&"MAHBOT_VECTOR_LEVEL selects the processor vector-level A/B arm")
        );
        assert!(
            reasons.contains(&"RLX_CPU_VECTOR_LEVEL selects the processor vector-level A/B arm")
        );
    }

    #[test]
    fn the_synthesis_key_covers_the_code_and_both_tts_files() {
        let inputs = |body: &str, sound: &str| {
            let pin = |digest: &str| Pin {
                path: PathBuf::from("x"),
                bytes: 0,
                sha256: digest.to_string(),
            };
            Inputs {
                asr_body: pin("asr-body"),
                asr_sound: pin("asr-sound"),
                tts_body: pin(body),
                tts_sound: pin(sound),
            }
        };
        let base = inputs("body", "sound").synthesis_hash();
        assert_eq!(base, inputs("body", "sound").synthesis_hash(), "stable");
        assert_ne!(
            base,
            inputs("other", "sound").synthesis_hash(),
            "the body moves the key"
        );
        assert_ne!(
            base,
            inputs("body", "other").synthesis_hash(),
            "the sound moves the key"
        );
        let mut files = Sha256::new();
        for digest in ["body", "sound"] {
            files.update(digest.as_bytes());
            files.update([0u8]);
        }
        assert_ne!(base, hex(&files.finalize()), "the code sources contribute");
    }
}
