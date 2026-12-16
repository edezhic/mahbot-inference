// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! x86-64 vector instructions this process may use: what the processor reports, capped at the old
//! baseline (`RLX_CPU_VECTOR_LEVEL=baseline`: SSE4.1/AVX1, no AVX2/FMA/VNNI) and latched for the process.

use std::sync::OnceLock;

/// The vector level this process is capped at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Baseline,
    Full,
}

impl Level {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Full => "full",
        }
    }
}

/// Which VNNI form the process may run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VnniForm {
    None,
    Avx,
    Avx512,
}

/// The x86-64 vector instructions the process may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VectorCaps {
    /// SSE4.1 (and SSSE3).
    pub sse41: bool,
    pub avx: bool,
    pub avx2: bool,
    pub fma: bool,
    pub vnni: VnniForm,
}

impl VectorCaps {
    pub const NONE: VectorCaps = VectorCaps {
        sse41: false,
        avx: false,
        avx2: false,
        fma: false,
        vnni: VnniForm::None,
    };

    /// What this processor reports, before any cap.
    pub fn detected() -> VectorCaps {
        #[cfg(target_arch = "x86_64")]
        {
            let sse41 = std::arch::is_x86_feature_detected!("sse4.1")
                && std::arch::is_x86_feature_detected!("ssse3");
            let avx = std::arch::is_x86_feature_detected!("avx");
            let avx2 = std::arch::is_x86_feature_detected!("avx2");
            let fma = std::arch::is_x86_feature_detected!("fma");
            let vnni = if std::arch::is_x86_feature_detected!("avx512vnni")
                && std::arch::is_x86_feature_detected!("avx512vl")
            {
                VnniForm::Avx512
            } else if std::arch::is_x86_feature_detected!("avxvnni") && avx2 {
                VnniForm::Avx
            } else {
                VnniForm::None
            };
            VectorCaps {
                sse41,
                avx,
                avx2,
                fma,
                vnni,
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            VectorCaps::NONE
        }
    }

    /// Cap the detected caps at `level`.
    pub fn capped(self, level: Level) -> VectorCaps {
        match level {
            Level::Full => self,
            Level::Baseline => VectorCaps {
                avx2: false,
                fma: false,
                vnni: VnniForm::None,
                ..self
            },
        }
    }
}

/// Parse an `RLX_CPU_VECTOR_LEVEL` value ("baseline" | "full", trimmed, case-insensitive). None if unknown.
pub fn parse_level(value: &str) -> Option<Level> {
    match value.trim().to_ascii_lowercase().as_str() {
        "baseline" => Some(Level::Baseline),
        "full" => Some(Level::Full),
        _ => None,
    }
}

static LATCH: OnceLock<(VectorCaps, bool)> = OnceLock::new();

const LEVEL_KNOB: &str = "RLX_CPU_VECTOR_LEVEL";

fn parse_level_for(knob: &str, raw: &str) -> Result<Level, String> {
    parse_level(raw).ok_or_else(|| format!("{knob} `{}` is not `baseline` or `full`", raw.trim()))
}

/// Parse a level knob value; unset is `None`, while a malformed or non-UTF-8 value is refused.
pub fn level_of_knob(
    knob: &str,
    value: Option<std::ffi::OsString>,
) -> Result<Option<Level>, String> {
    match value {
        None => Ok(None),
        Some(raw) => parse_level_for(knob, &raw.to_string_lossy()).map(Some),
    }
}

fn level_from_result(
    value: Result<Option<String>, crate::env_registry::ResolveError>,
) -> Result<Level, String> {
    match value {
        Ok(Some(raw)) => parse_level_for(LEVEL_KNOB, &raw),
        Ok(None) => Ok(Level::Full),
        Err(crate::env_registry::ResolveError { key, error }) => match error {
            std::env::VarError::NotPresent => Ok(Level::Full),
            std::env::VarError::NotUnicode(raw) if key == LEVEL_KNOB => {
                parse_level_for(LEVEL_KNOB, &raw.to_string_lossy())
            }
            std::env::VarError::NotUnicode(raw) => Err(format!(
                "{key} `{}` is not valid UTF-8",
                raw.to_string_lossy()
            )),
        },
    }
}

/// The level `RLX_CPU_VECTOR_LEVEL` asks for, resolved through the env registry and refusing a
/// malformed or non-UTF-8 value.
pub fn requested_level() -> Result<Level, String> {
    level_from_result(crate::env::resolved_detail(LEVEL_KNOB))
}

/// [`requested_level`], resolving process-environment lookups through `raw` instead of the
/// process environment (layers and code overrides still apply).
pub fn requested_level_with(
    raw: impl Fn(&str) -> Result<Option<String>, std::env::VarError>,
) -> Result<Level, String> {
    level_from_result(crate::env::resolved_detail_with(LEVEL_KNOB, raw))
}

fn latch() -> (VectorCaps, bool) {
    *LATCH.get_or_init(|| {
        let level = match requested_level() {
            Ok(level) => level,
            Err(error) => panic!("rlx: {error}"),
        };
        let capped = cfg!(target_arch = "x86_64") && level == Level::Baseline;
        (VectorCaps::detected().capped(level), capped)
    })
}

/// The caps latched for this process (detected, then capped at the env level).
pub fn caps() -> VectorCaps {
    latch().0
}

/// True when the process was explicitly capped at `baseline` (`RLX_CPU_VECTOR_LEVEL=baseline`) on
/// x86-64 — a caller that would delegate to a vendor library (which may use a wider vector level of
/// its own) keeps to RLX's own capped route instead.
pub fn capped_baseline() -> bool {
    latch().1
}

pub fn sse41() -> bool {
    caps().sse41
}

pub fn avx() -> bool {
    caps().avx
}

pub fn avx2() -> bool {
    caps().avx2
}

pub fn fma() -> bool {
    caps().fma
}

/// AVX2 and FMA together — existing kernels require both.
pub fn avx2_fma() -> bool {
    let caps = caps();
    caps.avx2 && caps.fma
}

pub fn vnni_form() -> VnniForm {
    caps().vnni
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capping_at_baseline_clears_avx2_fma_and_vnni_but_keeps_sse41_and_avx() {
        let full = VectorCaps {
            sse41: true,
            avx: true,
            avx2: true,
            fma: true,
            vnni: VnniForm::Avx512,
        };
        assert_eq!(full.capped(Level::Full), full);
        assert_eq!(
            full.capped(Level::Baseline),
            VectorCaps {
                sse41: true,
                avx: true,
                avx2: false,
                fma: false,
                vnni: VnniForm::None,
            }
        );
    }

    #[test]
    fn a_level_parses_trimmed_and_case_insensitively() {
        assert_eq!(parse_level("baseline"), Some(Level::Baseline));
        assert_eq!(parse_level("  BASEline \t"), Some(Level::Baseline));
        assert_eq!(parse_level("full"), Some(Level::Full));
        assert_eq!(parse_level(" Full "), Some(Level::Full));
        assert_eq!(parse_level("avx2"), None);
        assert_eq!(parse_level(""), None);
    }

    #[test]
    fn a_malformed_level_is_refused_rather_than_read_as_full() {
        assert_eq!(level_from_result(Ok(None)), Ok(Level::Full));
        assert_eq!(
            level_from_result(Ok(Some(" baseline ".into()))),
            Ok(Level::Baseline)
        );
        assert!(level_from_result(Ok(Some("avx2".into()))).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn a_non_utf8_level_is_refused() {
        use std::os::unix::ffi::OsStringExt;
        let raw = std::ffi::OsString::from_vec(vec![b'b', 0xff]);
        let err = |key: &str, raw| {
            Err(crate::env_registry::ResolveError {
                key: key.to_string(),
                error: std::env::VarError::NotUnicode(raw),
            })
        };
        assert!(level_from_result(err(LEVEL_KNOB, raw.clone())).is_err());
        let layer = level_from_result(err("RLX_CONFIG", raw)).unwrap_err();
        assert!(layer.contains("RLX_CONFIG"), "{layer}");
        assert!(!layer.contains(LEVEL_KNOB), "{layer}");
    }

    #[test]
    fn requested_level_resolves_through_the_registry_and_refuses_malformed() {
        let ok = crate::env::scoped("RLX_CPU_VECTOR_LEVEL", "baseline");
        assert_eq!(requested_level(), Ok(Level::Baseline));
        drop(ok);
        let bad = crate::env::scoped("RLX_CPU_VECTOR_LEVEL", "avx2");
        assert!(requested_level().is_err());
        drop(bad);
    }
}
