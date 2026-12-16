// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Unified `RLX_*` configuration — readable from **code overrides** or process env.

use std::collections::HashMap;
use std::ffi::OsString;
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{OnceLock, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

static OVERRIDES: OnceLock<RwLock<HashMap<String, Override>>> = OnceLock::new();

fn map() -> &'static RwLock<HashMap<String, Override>> {
    OVERRIDES.get_or_init(|| RwLock::new(HashMap::new()))
}

#[derive(Clone)]
struct Override {
    value: Option<String>,
    version: usize,
}

static CHANGE: AtomicUsize = AtomicUsize::new(0);

fn map_write() -> RwLockWriteGuard<'static, HashMap<String, Override>> {
    map().write().unwrap_or_else(PoisonError::into_inner)
}

fn map_read() -> RwLockReadGuard<'static, HashMap<String, Override>> {
    map().read().unwrap_or_else(PoisonError::into_inner)
}

thread_local! {
    /// Thread-scoped overrides ([`scoped`]), newest last. Checked before the
    /// global overrides and the resolved cache, and seen only by this thread.
    static SCOPED: std::cell::RefCell<Vec<(String, Option<String>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The thread-scoped value of `key`, if this thread has one: `Some(None)` is
/// a scoped removal.
fn scoped_value(key: &str) -> Option<Option<String>> {
    SCOPED
        .try_with(|s| {
            let s = s.borrow();
            if s.is_empty() {
                return None;
            }
            s.iter()
                .rev()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.clone())
        })
        .ok()
        .flatten()
}

#[must_use = "the override ends when the guard drops"]
pub fn scoped(key: impl AsRef<str>, value: impl Into<String>) -> ScopedVar {
    push_scoped(normalize_key(key.as_ref()), Some(value.into()))
}

/// [`scoped`], making `key` read as unset on this thread.
#[must_use = "the override ends when the guard drops"]
pub fn scoped_remove(key: impl AsRef<str>) -> ScopedVar {
    push_scoped(normalize_key(key.as_ref()), None)
}

fn push_scoped(key: String, value: Option<String>) -> ScopedVar {
    let depth = SCOPED.with(|s| {
        let mut s = s.borrow_mut();
        s.push((key, value));
        s.len() - 1
    });
    ScopedVar {
        depth,
        _not_send: std::marker::PhantomData,
    }
}

/// Guard from [`scoped`] / [`scoped_remove`]; restores on drop, and is not `Send` — it belongs to the thread whose reads it changes.
pub struct ScopedVar {
    depth: usize,
    _not_send: std::marker::PhantomData<*const ()>,
}

impl Drop for ScopedVar {
    fn drop(&mut self) {
        SCOPED.with(|s| s.borrow_mut().truncate(self.depth));
    }
}

static RESOLVED: OnceLock<RwLock<HashMap<String, Option<String>>>> = OnceLock::new();

fn resolved() -> &'static RwLock<HashMap<String, Option<String>>> {
    RESOLVED.get_or_init(|| RwLock::new(HashMap::new()))
}

fn memo_write() -> RwLockWriteGuard<'static, HashMap<String, Option<String>>> {
    resolved().write().unwrap_or_else(PoisonError::into_inner)
}

fn memo_read() -> RwLockReadGuard<'static, HashMap<String, Option<String>>> {
    resolved().read().unwrap_or_else(PoisonError::into_inner)
}

fn publish(key: String, value: Option<String>, started: usize) {
    let mut g = memo_write();
    if CHANGE.load(Ordering::SeqCst) == started {
        g.insert(key, value);
    }
}

fn change(key: String, value: Option<Option<String>>) {
    let mut memo = memo_write();
    let mut g = map_write();
    // Inside the map's write lock: a reader that sees the new counter knows the
    // map already holds the new value.
    let version = CHANGE.fetch_add(1, Ordering::SeqCst);
    match value {
        Some(v) => {
            g.insert(key, Override { value: v, version });
        }
        None => {
            g.remove(&key);
        }
    }
    drop(g);
    memo.clear();
}

pub fn reload() {
    let mut memo = memo_write();
    CHANGE.fetch_add(1, Ordering::SeqCst);
    memo.clear();
}

/// `f` of the value of `key` (an `RLX_*` name, or one without the prefix): from the resolved cache, else resolved now and kept.
fn with_value<R>(key: &str, f: impl FnOnce(Option<&str>) -> R) -> R {
    with_value_result(key, |value| match value {
        Ok(value) => f(value),
        Err(_) => f(None),
    })
}

fn process_env(key: &str) -> Result<Option<String>, std::env::VarError> {
    match std::env::var(key) {
        Ok(v) => Ok(Some(v)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(error),
    }
}

fn with_override(
    key: &str,
    raw: impl Fn(&str) -> Result<Option<String>, std::env::VarError>,
) -> Result<Option<String>, std::env::VarError> {
    // Bound before the match: the map's read guard must be released before
    // the `getenv`, or a writer would wait on it.
    let code = map_read().get(key).map(|e| e.value.clone());
    match code {
        Some(v) => Ok(v),
        None => raw(key),
    }
}

fn resolve_with_overrides(
    key: &str,
    raw: impl Fn(&str) -> Result<Option<String>, std::env::VarError>,
) -> Result<Option<String>, crate::env_registry::ResolveError> {
    warn_unknown_once();
    crate::env_registry::resolve_result(key, |k| with_override(k, &raw))
}

/// [`with_value`] over the registry's spelling of the key, keeping a process-environment error
/// (a non-UTF-8 value) instead of reading it as unset.
fn with_value_result<R>(
    key: &str,
    f: impl FnOnce(Result<Option<&str>, std::env::VarError>) -> R,
) -> R {
    let key: std::borrow::Cow<'_, str> = if key.starts_with("RLX_") {
        std::borrow::Cow::Borrowed(key)
    } else {
        std::borrow::Cow::Owned(format!("RLX_{key}"))
    };
    if let Some(v) = scoped_value(key.as_ref()) {
        return f(Ok(v.as_deref()));
    }
    if let Some(v) = memo_read().get(key.as_ref()) {
        return f(Ok(v.as_deref()));
    }
    // The counter this read starts from; `publish` refuses a fill a change outran.
    let started = CHANGE.load(Ordering::SeqCst);
    let value = resolve_with_overrides(key.as_ref(), process_env);
    match value {
        Ok(value) => {
            let out = f(Ok(value.as_deref()));
            publish(key.into_owned(), value, started);
            out
        }
        Err(error) => f(Err(error.error)),
    }
}

pub fn implied() -> Vec<(&'static str, String, crate::env_registry::Layer)> {
    let raw = |k: &str| {
        // Bound before the match, as in `with_value`: no lock across `getenv`.
        let code = map_read().get(k).map(|e| e.value.clone());
        match code {
            Some(v) => v,
            None => std::env::var(k).ok(),
        }
    };
    crate::env_registry::layered_values(&raw)
}

fn warn_unknown_once() {
    use std::sync::atomic::{AtomicBool, Ordering};
    static DONE: AtomicBool = AtomicBool::new(false);
    // Set before reading the opt-out: that read comes back through here.
    if DONE.swap(true, Ordering::Relaxed) || !flag_or("RLX_ENV_WARN_UNKNOWN", true) {
        return;
    }
    let names = std::env::vars_os().map(|(k, _)| k.to_string_lossy().into_owned());
    for (name, near) in crate::env_registry::unknown_vars(names) {
        match near {
            Some(near) => {
                eprintln!("rlx: {name} is not a variable rlx reads; did you mean {near}?")
            }
            None => eprintln!(
                "rlx: {name} is not a variable rlx reads (RLX_ENV_WARN_UNKNOWN=0 silences this)"
            ),
        }
    }
}

/// Normalize to `RLX_*` form.
pub fn normalize_key(key: &str) -> String {
    if key.starts_with("RLX_") {
        key.to_string()
    } else {
        format!("RLX_{key}")
    }
}

/// Set a code-side override. Pass `"0"` / `"false"` to force a flag off even
/// when the process environment has it enabled.
pub fn set(key: impl AsRef<str>, value: impl Into<String>) {
    change(normalize_key(key.as_ref()), Some(Some(value.into())));
}

pub fn remove(key: impl AsRef<str>) {
    change(normalize_key(key.as_ref()), Some(None));
}

/// Remove a code override for `key`; subsequent reads fall back to process env.
pub fn unset(key: impl AsRef<str>) {
    change(normalize_key(key.as_ref()), None);
}

/// Drop every code override.
pub fn clear_overrides() {
    let mut memo = memo_write();
    let mut g = map_write();
    CHANGE.fetch_add(1, Ordering::SeqCst);
    g.clear();
    drop(g);
    memo.clear();
}

/// Read configuration: code override first, then `std::env::var`.
pub fn var(key: &str) -> Option<String> {
    with_value(key, |v| v.map(String::from))
}

pub fn read(key: &str) -> Result<String, std::env::VarError> {
    if key.starts_with("RLX_") {
        var_result(key)
    } else {
        std::env::var(key)
    }
}

/// [`read`] returning an `OsString`, `std::env::var_os`-shaped.
pub fn read_os(key: &str) -> Option<OsString> {
    if key.starts_with("RLX_") {
        var_os(key)
    } else {
        std::env::var_os(key)
    }
}

pub fn var_result(key: &str) -> Result<String, std::env::VarError> {
    with_value_result(key, |value| match value? {
        Some(value) => Ok(value.to_owned()),
        None => Err(std::env::VarError::NotPresent),
    })
}

/// [`resolved_with`], keeping the name of the variable that held a non-UTF-8 value.
pub(crate) fn resolved_detail_with(
    key: &str,
    raw: impl Fn(&str) -> Result<Option<String>, std::env::VarError>,
) -> Result<Option<String>, crate::env_registry::ResolveError> {
    let key = normalize_key(key);
    if let Some(v) = scoped_value(&key) {
        return Ok(v);
    }
    // Not memoized: `raw` is caller-provided rather than the process environment.
    resolve_with_overrides(&key, raw)
}

/// [`resolved_detail_with`] over the process environment.
pub(crate) fn resolved_detail(
    key: &str,
) -> Result<Option<String>, crate::env_registry::ResolveError> {
    resolved_detail_with(key, process_env)
}

/// Resolve `key` through the env registry using `raw` for process-environment lookups, still
/// honouring code overrides.
pub fn resolved_with(
    key: &str,
    raw: impl Fn(&str) -> Result<Option<String>, std::env::VarError>,
) -> Result<Option<String>, std::env::VarError> {
    resolved_detail_with(key, raw).map_err(|error| error.error)
}

pub fn var_os(key: &str) -> Option<OsString> {
    var(key).map(Into::into)
}

/// True when the variable is set to a truthy value (`1`, `true`, `yes`, `on`, …).
/// False when unset or set to `0` / `false` / `off` / `no` / empty.
pub fn flag(key: &str) -> bool {
    with_value(key, |v| v.is_some_and(truthy))
}

/// Like [`flag`], but returns `default` when the key is unset. Use for
/// failsafe defaults that must stay on unless explicitly disabled (`=0`).
pub fn flag_or(key: &str, default: bool) -> bool {
    with_value(key, |v| v.map_or(default, truthy))
}

/// True when neither a code override nor process env provides the key.
pub fn is_unset(key: &str) -> bool {
    with_value(key, |v| v.is_none())
}

#[must_use = "the caller must actually return when this is true, or the test runs without a device"]
pub fn skip_unless_device(label: &str, compiled: bool, available: bool) -> bool {
    if available {
        return false;
    }
    assert!(
        !flag_or("RLX_REQUIRE_DEVICE", true) || !compiled,
        "the `{label}` backend is compiled in and could not be instantiated — this run \
         would have reported `ok` without executing anything on it (RLX_REQUIRE_DEVICE=0 \
         opts out on a host run without a device)"
    );
    if compiled {
        eprintln!("{label} unavailable on this host — skipping");
    }
    true
}

/// Parse an integer/bool/string knob, falling back to `default`.
pub fn parse_or<T: FromStr>(key: &str, default: T) -> T {
    with_value(key, |v| v.and_then(|s| s.parse().ok())).unwrap_or(default)
}

fn truthy(v: &str) -> bool {
    let s = v.trim();
    if s.is_empty() {
        return false;
    }
    let is = |w: &str| s.eq_ignore_ascii_case(w);
    if is("0") || is("false") || is("off") || is("no") {
        return false;
    }
    if is("1") || is("true") || is("yes") || is("on") {
        return true;
    }
    if s.chars().all(|c| c.is_ascii_digit()) {
        return s != "0";
    }
    true // any other non-empty value counts as enabled
}

/// Bulk builder for code-side `RLX_*` overrides.
#[derive(Debug, Clone, Default)]
pub struct RlxEnv {
    pairs: Vec<(String, String)>,
}

impl RlxEnv {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set(mut self, key: impl AsRef<str>, value: impl Into<String>) -> Self {
        self.pairs.push((normalize_key(key.as_ref()), value.into()));
        self
    }

    pub fn flag(mut self, key: impl AsRef<str>, on: bool) -> Self {
        self.pairs.push((
            normalize_key(key.as_ref()),
            if on { "1" } else { "0" }.into(),
        ));
        self
    }

    /// Apply all pairs to the global override map.
    pub fn apply(self) {
        for (k, v) in self.pairs {
            set(&k, v);
        }
    }
}

pub struct RuntimeOverrides {
    /// Per key: the previous override (`None` = there was none) and the version
    /// this guard installed, which tells the restore whether its key moved on.
    saved: Vec<(String, Option<Override>, usize)>,
}

impl RuntimeOverrides {
    pub fn install(pairs: impl IntoIterator<Item = (impl AsRef<str>, impl Into<String>)>) -> Self {
        let pairs: Vec<(String, String)> = pairs
            .into_iter()
            .map(|(k, v)| (normalize_key(k.as_ref()), v.into()))
            .collect();
        if pairs.is_empty() {
            return Self { saved: Vec::new() };
        }
        let mut memo = memo_write();
        let mut g = map_write();
        // One version for the whole install: it only has to be unique per change,
        // and one install is one change.
        let version = CHANGE.fetch_add(1, Ordering::SeqCst);
        let mut saved = Vec::with_capacity(pairs.len());
        for (key, value) in pairs {
            let prev = g.get(&key).cloned();
            g.insert(
                key.clone(),
                Override {
                    value: Some(value),
                    version,
                },
            );
            saved.push((key, prev, version));
        }
        drop(g);
        memo.clear();
        Self { saved }
    }
}

impl Drop for RuntimeOverrides {
    fn drop(&mut self) {
        if self.saved.is_empty() {
            return;
        }
        let mut memo = memo_write();
        let mut g = map_write();
        let mut restored = false;
        for (key, prev, version) in self.saved.drain(..) {
            if g.get(&key).map(|e| e.version) != Some(version) {
                continue; // another change to this key wins
            }
            restored = true;
            match prev {
                Some(e) => {
                    g.insert(key, e);
                }
                None => {
                    g.remove(&key);
                }
            }
        }
        if restored {
            CHANGE.fetch_add(1, Ordering::SeqCst);
            drop(g);
            memo.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_TEST_LOCK: Mutex<()> = Mutex::new(());

    const KEY: &str = "RLX_TEST_REMOVE_KEY"; // env-lint: ignore
    const OTHER: &str = "RLX_TEST_SCOPED_KEY"; // env-lint: ignore

    fn with_clean_overrides(f: impl FnOnce()) {
        let _guard = ENV_TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        clear_overrides();
        f();
        clear_overrides();
    }

    #[test]
    fn code_override_wins_over_process_env() {
        with_clean_overrides(|| {
            let _g = RuntimeOverrides::install([("VERBOSE", "2")]);
            assert_eq!(var("RLX_VERBOSE"), Some("2".into()));
            assert!(flag("RLX_VERBOSE"));
        });
    }

    #[test]
    fn flag_parses_falsy_override() {
        with_clean_overrides(|| {
            set("RLX_WGPU_ONE_OP_PER_PASS", "0");
            assert!(!flag("RLX_WGPU_ONE_OP_PER_PASS"));
        });
    }

    #[test]
    fn scoped_is_per_thread_and_nests() {
        with_clean_overrides(|| {
            set(OTHER, "global");
            {
                let _a = scoped("TEST_SCOPED_KEY", "0.25");
                assert_eq!(var(OTHER).as_deref(), Some("0.25"));
                let other = std::thread::spawn(|| var(OTHER)).join().unwrap();
                assert_eq!(other.as_deref(), Some("global"));
                {
                    let _b = scoped_remove(OTHER);
                    assert_eq!(var(OTHER), None);
                }
                assert_eq!(var(OTHER).as_deref(), Some("0.25"));
            }
            assert_eq!(var(OTHER).as_deref(), Some("global"));
        });
    }

    #[test]
    fn restore_does_not_resurrect_a_changed_value() {
        with_clean_overrides(|| {
            let guard = RuntimeOverrides::install([(KEY, "installed")]);
            set(KEY, "later");
            drop(guard);
            assert_eq!(
                var(KEY).as_deref(),
                Some("later"),
                "the guard's drop put back the pre-install value"
            );

            let guard = RuntimeOverrides::install([(KEY, "again")]);
            drop(guard);
            assert_eq!(
                var(KEY).as_deref(),
                Some("later"),
                "an untouched key must still restore"
            );

            let guard = RuntimeOverrides::install([(KEY, "scoped")]);
            set(OTHER, "unrelated");
            drop(guard);
            assert_eq!(
                var(KEY).as_deref(),
                Some("later"),
                "a change to another key must not suppress the restore"
            );

            let guard = RuntimeOverrides::install([(KEY, "a"), (OTHER, "b")]);
            set(KEY, "moved");
            drop(guard);
            assert_eq!(
                var(KEY).as_deref(),
                Some("moved"),
                "the restore put back a value the same key had already replaced"
            );
            assert_eq!(
                var(OTHER).as_deref(),
                Some("unrelated"),
                "an untouched key of the same install must still restore"
            );
        });
    }
}
