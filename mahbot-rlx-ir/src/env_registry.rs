// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single source of truth for `RLX_*` environment variables.

use crate::env;
use std::sync::OnceLock;

/// Value kind for documentation and typed loaders.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EnvKind {
    Bool,
    /// Unset → `default`; explicit `0`/`false` disables.
    BoolOr {
        default: bool,
    },
    U64,
    String,
    Enum(&'static [&'static str]),
    Path,
}

/// How stable / user-facing a variable is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnvStability {
    /// Safe for scripts and docs.
    Public,
    /// Escape hatch / parity bisect; documented in the full inventory.
    Bisect,
    /// Bench / tooling / example-only.
    Internal,
    /// Still accepted; prefer `replace_with`.
    Deprecated { replace_with: &'static str },
}

/// Which subsystem owns the option.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnvLayer {
    Compile,
    Device,
    Runtime,
    Backend(&'static str),
    Tooling,
}

/// One registered `RLX_*` variable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnvVarEntry {
    pub name: &'static str,
    pub group: &'static str,
    pub summary: &'static str,
    pub kind: EnvKind,
    pub stability: EnvStability,
    pub aliases: &'static [&'static str],
    pub layer: EnvLayer,
}

/// Full registry (Public + Bisect + Internal + Deprecated).
pub const REGISTRY: &[EnvVarEntry] = &include!("env_registry_data.inc.rs");

/// Look up by canonical name or alias.
pub fn lookup(name: &str) -> Option<&'static EnvVarEntry> {
    REGISTRY
        .iter()
        .find(|e| e.name == name || e.aliases.contains(&name))
        .or_else(|| {
            // Deprecated rows are looked up by their own `name`.
            REGISTRY
                .iter()
                .find(|e| matches!(e.stability, EnvStability::Deprecated { .. }) && e.name == name)
        })
}

/// True when `name` is a registered canonical name or alias.
pub fn is_registered(name: &str) -> bool {
    lookup(name).is_some()
}

pub fn suggest(name: &str) -> Option<&'static str> {
    let budget = (name.len() / 4).max(1);
    REGISTRY
        .iter()
        .flat_map(|e| std::iter::once(e.name).chain(e.aliases.iter().copied()))
        .map(|cand| (levenshtein(name, cand), cand))
        .filter(|(d, _)| *d <= budget)
        .min_by_key(|(d, c)| (*d, c.len()))
        .map(|(_, c)| c)
}

fn levenshtein(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, ca) in a.chars().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let sub = prev[j] + usize::from(ca != *cb);
            cur[j + 1] = sub.min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// `RLX_*` variables set in `vars` that the registry does not know — read by
/// nothing, so most likely typos — each with [`suggest`]'s nearest name.
pub fn unknown_vars(vars: impl IntoIterator<Item = String>) -> Vec<(String, Option<&'static str>)> {
    let mut out: Vec<(String, Option<&'static str>)> = vars
        .into_iter()
        .filter(|k| k.starts_with("RLX_") && !is_registered(k))
        .map(|k| {
            let s = suggest(&k);
            (k, s)
        })
        .collect();
    out.sort();
    out
}

/// Canonical name for `name` (identity if already canonical / unknown).
pub fn canonical_name(name: &str) -> &str {
    match lookup(name) {
        Some(e) => e.name,
        None => name,
    }
}

fn maybe_warn_deprecated(used: &str, entry: &EnvVarEntry) {
    if used == entry.name {
        return;
    }
    if !matches!(entry.stability, EnvStability::Deprecated { .. }) && !entry.aliases.contains(&used)
    {
        return;
    }
    // Alias used, or deprecated entry itself.
    if !env::flag("RLX_ENV_DEPRECATIONS") && !env::flag("RLX_VERBOSE") {
        return;
    }
    static WARNED: OnceLock<std::sync::Mutex<std::collections::HashSet<String>>> = OnceLock::new();
    let set = WARNED.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));
    if let Ok(mut g) = set.lock() {
        if !g.insert(used.to_string()) {
            return;
        }
    }
    let replace = match entry.stability {
        EnvStability::Deprecated { replace_with } => replace_with,
        _ => entry.name,
    };
    eprintln!("rlx: `{used}` is deprecated; use `{replace}`");
}

/// A process-environment lookup failed for `key`, naming the variable that actually held the bad
/// value.
pub(crate) struct ResolveError {
    pub(crate) key: String,
    pub(crate) error: std::env::VarError,
}

/// Resolve a variable through the registry, keeping a process-environment error (a non-UTF-8
/// value) instead of reading it as unset.
pub(crate) fn resolve_result(
    name: &str,
    raw: impl Fn(&str) -> Result<Option<String>, std::env::VarError>,
) -> Result<Option<String>, ResolveError> {
    let read = |key: &str| {
        raw(key).map_err(|error| ResolveError {
            key: key.to_string(),
            error,
        })
    };
    let fallback = |key: &str| layered_result(key, &read).map(|v| v.map(|(v, _)| v));
    let Some(e) = lookup(name) else {
        return read(name);
    };
    if let Some(v) = read(e.name)? {
        if name != e.name {
            maybe_warn_deprecated(name, e);
        }
        return Ok(Some(v));
    }
    for a in e.aliases {
        if let Some(v) = read(a)? {
            maybe_warn_deprecated(a, e);
            return Ok(Some(v));
        }
    }
    if let EnvStability::Deprecated { replace_with } = e.stability {
        maybe_warn_deprecated(name, e);
        return Ok(match read(replace_with)? {
            Some(v) => Some(v),
            None => fallback(replace_with)?,
        });
    }
    fallback(e.name)
}

#[cfg(test)]
pub(crate) fn resolve(name: &str, raw: impl Fn(&str) -> Option<String>) -> Option<String> {
    resolve_result(name, |key| Ok(raw(key))).ok().flatten()
}

pub const FAMILIES: &[(&str, &str, &str)] = &[
    ("RLX_DISABLE", "RLX_DISABLE_", ""), // env-lint: ignore
    ("RLX_TRACE", "RLX_", "_TRACE"),
    ("RLX_DEBUG", "RLX_", "_DEBUG"),
];

pub const PROFILES: &[(&str, &str, &[(&str, &str)])] = &[
    (
        "debug",
        "runtime logging, the dispatch report, static NaN lint, deprecation notices",
        &[
            ("RLX_VERBOSE", "1"),
            ("RLX_DISPATCH_REPORT", "1"),
            ("RLX_LINT_NUMERICS", "1"),
            ("RLX_ENV_DEPRECATIONS", "1"),
        ],
    ),
    (
        "nans",
        "localize the first NaN/Inf at runtime (slow), plus the static lint",
        &[("RLX_DEBUG_NANS", "1"), ("RLX_LINT_NUMERICS", "1")],
    ),
    (
        "deterministic",
        "reproducible reductions: fixed device and kernel choices",
        &[("RLX_REPRODUCIBLE", "1")],
    ),
    (
        "ci",
        "a missing GPU fails tests instead of skipping; memory-plan self-check",
        &[("RLX_REQUIRE_DEVICE", "1"), ("RLX_MEM_VERIFY", "1")],
    ),
];

/// Where a value that was not set explicitly came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Layer {
    /// A list variable (`RLX_DISABLE`, `RLX_TRACE`, `RLX_DEBUG`).
    Family(&'static str),
    /// The top level of the `RLX_CONFIG` file.
    Config(String),
    /// A profile named in `RLX_PROFILE` (built-in or from the config file).
    Profile(String),
}

impl std::fmt::Display for Layer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Layer::Family(list) => write!(f, "{list}"),
            Layer::Config(path) => write!(f, "RLX_CONFIG {path}"),
            Layer::Profile(p) => write!(f, "RLX_PROFILE {p}"),
        }
    }
}

fn layered_result<E>(
    name: &str,
    raw: &impl Fn(&str) -> Result<Option<String>, E>,
) -> Result<Option<(String, Layer)>, E> {
    for &(list, prefix, suffix) in FAMILIES {
        let Some(token) = name
            .strip_prefix(prefix)
            .and_then(|r| r.strip_suffix(suffix))
            .filter(|t| !t.is_empty() && name != list)
        else {
            continue;
        };
        if raw(list)?.is_some_and(|l| l.split(',').any(|t| t.trim().eq_ignore_ascii_case(token))) {
            return Ok(Some(("1".into(), Layer::Family(list))));
        }
    }
    let config = raw("RLX_CONFIG")?.map(|p| (load_config(&p), p));
    if let Some((cfg, path)) = &config
        && let Some(v) = cfg.top.iter().find(|(k, _)| k == name).map(|(_, v)| v)
    {
        return Ok(Some((v.clone(), Layer::Config(path.clone()))));
    }
    let Some(profiles) = raw("RLX_PROFILE")? else {
        return Ok(None);
    };
    for p in profiles
        .split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .rev()
    {
        let from_file = config
            .as_ref()
            .and_then(|(cfg, _)| cfg.profiles.iter().find(|(n, _)| n == p))
            .and_then(|(_, kv)| kv.iter().find(|(k, _)| k == name))
            .map(|(_, v)| v.clone());
        let builtin = || {
            PROFILES
                .iter()
                .find(|(n, _, _)| *n == p)
                .and_then(|(_, _, kv)| kv.iter().find(|(k, _)| *k == name))
                .map(|(_, v)| v.to_string())
        };
        if let Some(v) = from_file.or_else(builtin) {
            return Ok(Some((v, Layer::Profile(p.to_string()))));
        }
    }
    Ok(None)
}

pub fn layered(name: &str, raw: &impl Fn(&str) -> Option<String>) -> Option<(String, Layer)> {
    layered_result(name, &|k| Ok::<Option<String>, ()>(raw(k)))
        .ok()
        .flatten()
}

/// Every registered variable the layers set, with its value and source.
/// Explicit settings are not included.
pub fn layered_values(raw: &impl Fn(&str) -> Option<String>) -> Vec<(&'static str, String, Layer)> {
    REGISTRY
        .iter()
        .filter(|e| raw(e.name).is_none())
        .filter_map(|e| layered(e.name, raw).map(|(v, l)| (e.name, v, l)))
        .collect()
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ConfigFile {
    pub top: Vec<(String, String)>,
    pub profiles: Vec<(String, Vec<(String, String)>)>,
    /// One message per skipped line.
    pub problems: Vec<String>,
}

pub fn parse_config(text: &str) -> ConfigFile {
    let mut cfg = ConfigFile::default();
    let mut section: Option<usize> = None;
    for (i, line) in text.lines().enumerate() {
        let line = strip_comment(line).trim();
        if line.is_empty() {
            continue;
        }
        if let Some(head) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            match head.trim().strip_prefix("profile.") {
                Some(name) if !name.is_empty() => {
                    cfg.profiles.push((name.to_string(), Vec::new()));
                    section = Some(cfg.profiles.len() - 1);
                }
                _ => cfg.problems.push(format!(
                    "line {}: unknown section [{head}] (only [profile.NAME])",
                    i + 1
                )),
            }
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            cfg.problems
                .push(format!("line {}: expected KEY = value", i + 1));
            continue;
        };
        let key = env::normalize_key(k.trim());
        if !is_registered(&key) {
            let hint = suggest(&key)
                .map(|s| format!("; did you mean {s}?"))
                .unwrap_or_default();
            cfg.problems.push(format!(
                "line {}: {key} is not a variable rlx reads{hint}",
                i + 1
            ));
            continue;
        }
        let v = v.trim();
        let v = v
            .strip_prefix('"')
            .and_then(|v| v.strip_suffix('"'))
            .unwrap_or(v);
        let v = match v {
            "true" => "1",
            "false" => "0",
            v => v,
        };
        let target = match section {
            Some(s) => &mut cfg.profiles[s].1,
            None => &mut cfg.top,
        };
        target.push((canonical_name(&key).to_string(), v.to_string()));
    }
    cfg
}

/// `#` starts a comment outside double quotes.
fn strip_comment(line: &str) -> &str {
    let mut quoted = false;
    for (i, c) in line.char_indices() {
        match c {
            '"' => quoted = !quoted,
            '#' if !quoted => return &line[..i],
            _ => {}
        }
    }
    line
}

/// Parse `path` once per process; problems (and an unreadable file) are
/// reported on stderr the first time.
fn load_config(path: &str) -> std::sync::Arc<ConfigFile> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};
    static FILES: OnceLock<Mutex<HashMap<String, Arc<ConfigFile>>>> = OnceLock::new();
    let files = FILES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut g = files.lock().unwrap_or_else(|e| e.into_inner());
    g.entry(path.to_string())
        .or_insert_with(|| {
            let cfg = match std::fs::read_to_string(path) {
                Ok(text) => parse_config(&text),
                Err(e) => ConfigFile {
                    problems: vec![format!("cannot read: {e}")],
                    ..ConfigFile::default()
                },
            };
            for p in &cfg.problems {
                eprintln!("rlx: RLX_CONFIG {path}: {p}");
            }
            Arc::new(cfg)
        })
        .clone()
}

/// [`env::var`]: it resolves aliases and deprecations itself.
pub fn var(name: &str) -> Option<String> {
    env::var(name)
}

/// [`env::flag`].
pub fn flag(name: &str) -> bool {
    env::flag(name)
}

/// [`env::flag`], else the registry's declared default (`BoolOr`), else
/// `default`, when the key is unset.
pub fn flag_or(name: &str, default: bool) -> bool {
    if !env::is_unset(name) {
        return env::flag(name);
    }
    match lookup(name).map(|e| e.kind) {
        Some(EnvKind::BoolOr { default: d }) => d,
        _ => default,
    }
}

/// [`env::parse_or`].
pub fn parse_or<T: std::str::FromStr>(name: &str, default: T) -> T {
    env::parse_or(name, default)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    fn reader(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let m: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |k: &str| m.get(k).cloned()
    }

    #[test]
    fn family_lists_switch_on_their_members() {
        let raw = reader(&[("RLX_DISABLE", "cse, sccp"), ("RLX_TRACE", "gguf")]);
        assert_eq!(
            super::resolve("RLX_DISABLE_CSE", &raw).as_deref(),
            Some("1")
        );
        assert_eq!(
            super::resolve("RLX_DISABLE_SCCP", &raw).as_deref(),
            Some("1")
        );
        assert_eq!(super::resolve("RLX_GGUF_TRACE", &raw).as_deref(), Some("1"));
        assert_eq!(super::resolve("RLX_WGPU_ONE_OP_PER_PASS", &raw), None);
        let raw = reader(&[("RLX_DISABLE", "cse"), ("RLX_DISABLE_CSE", "0")]);
        assert_eq!(
            super::resolve("RLX_DISABLE_CSE", &raw).as_deref(),
            Some("0")
        );
    }

    #[test]
    fn profiles_layer_below_explicit_values_and_later_ones_win() {
        let raw = reader(&[("RLX_PROFILE", "debug")]);
        assert_eq!(
            super::resolve("RLX_DISPATCH_REPORT", &raw).as_deref(),
            Some("1")
        );
        let raw = reader(&[("RLX_PROFILE", "debug"), ("RLX_DISPATCH_REPORT", "0")]);
        assert_eq!(
            super::resolve("RLX_DISPATCH_REPORT", &raw).as_deref(),
            Some("0")
        );
        let raw = reader(&[("RLX_PROFILE", "debug,nans")]);
        assert_eq!(super::resolve("RLX_DEBUG_NANS", &raw).as_deref(), Some("1"));
        assert_eq!(super::resolve("RLX_VERBOSE", &raw).as_deref(), Some("1"));
        let layered = super::layered_values(&raw);
        assert!(layered.iter().any(
            |(n, _, l)| *n == "RLX_LINT_NUMERICS" && *l == super::Layer::Profile("nans".into())
        ));
    }

    #[test]
    fn every_profile_setting_is_registered() {
        for (p, _, kv) in super::PROFILES {
            for (k, _) in *kv {
                assert!(
                    super::is_registered(k),
                    "profile {p}: {k} is not registered"
                );
            }
        }
        for (list, _, _) in super::FAMILIES {
            assert!(super::is_registered(list), "{list} is not registered");
        }
    }
}
