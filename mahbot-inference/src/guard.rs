// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The run's guards: stall deadline, memory ceiling, and the watch that exits 75 after stopping the row.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

use crate::report;

pub const DEFAULT_TIMEOUT_SECS: u64 = 3_600;

pub const DEFAULT_MAX_RSS_MIB: u64 = 6_144;

pub const MAX_SWAP_GROWTH_MIB: u64 = 1_024;

pub fn swap_growth_ceiling(env: &impl Fn(&str) -> Option<std::ffi::OsString>) -> Result<u64> {
    whole_number(
        env("MAHBOT_STAND_MAX_SWAP_MIB"),
        MAX_SWAP_GROWTH_MIB,
        "MAHBOT_STAND_MAX_SWAP_MIB",
    )
}

pub fn max_swap_growth_mib() -> Result<u64> {
    swap_growth_ceiling(&|name| std::env::var_os(name))
}

pub(crate) fn whole_number(
    value: Option<std::ffi::OsString>,
    default: u64,
    source: &str,
) -> Result<u64> {
    let Some(value) = value else {
        return Ok(default);
    };
    let text = value.to_string_lossy();
    let Ok(number) = text.trim().parse::<u64>() else {
        bail!("{source} `{text}` is not a whole number");
    };
    if number == 0 {
        bail!("{source} must be at least 1");
    }
    Ok(number)
}

fn whole_env(name: &str, default: u64) -> Result<u64> {
    whole_number(std::env::var_os(name), default, name)
}

pub fn max_rss_mib() -> Result<u64> {
    whole_env("MAHBOT_MAX_RSS_MIB", DEFAULT_MAX_RSS_MIB)
}

pub fn timeout_secs() -> Result<u64> {
    whole_env("MAHBOT_TIMEOUT_SECS", DEFAULT_TIMEOUT_SECS)
}

#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    pub timeout_secs: u64,
    pub max_rss_mib: u64,
    pub swap_growth_mib: u64,
}

impl Bounds {
    pub fn from_env() -> Result<Self> {
        Ok(Self {
            timeout_secs: timeout_secs()?,
            max_rss_mib: max_rss_mib()?,
            swap_growth_mib: max_swap_growth_mib()?,
        })
    }
}

pub const MIN_FREE_PERCENT: u64 = 8;

pub const EXIT_STOPPED: i32 = 75;

#[derive(Debug)]
pub enum Abort {
    Timeout {
        phase: &'static str,
        secs: u64,
    },
    Memory {
        phase: &'static str,
        detail: &'static str,
        reading: u64,
        ceiling: u64,
        unit: Unit,
    },
    Unreadable {
        phase: &'static str,
        detail: &'static str,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unit {
    Bytes,
    Percent,
}

impl Abort {
    #[must_use]
    pub fn phase(&self) -> &'static str {
        match self {
            Self::Timeout { phase, .. }
            | Self::Memory { phase, .. }
            | Self::Unreadable { phase, .. } => phase,
        }
    }
}

impl std::fmt::Display for Abort {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Timeout { phase, secs } => write!(
                f,
                "the `{phase}` phase made no progress for {secs} s — the run is stalled"
            ),
            Self::Unreadable { phase, detail } => write!(
                f,
                "the `{phase}` phase cannot read {detail}, so the bound it is held to cannot be \
                 applied"
            ),
            Self::Memory {
                phase,
                detail,
                reading,
                ceiling,
                unit,
            } => match unit {
                Unit::Bytes => write!(
                    f,
                    "the `{phase}` phase reached {} MiB of {detail}, over the {} MiB ceiling",
                    reading / (1024 * 1024),
                    ceiling / (1024 * 1024)
                ),
                Unit::Percent => write!(
                    f,
                    "the `{phase}` phase found {reading}% of {detail}, under the {ceiling}% floor — \
                     stopping before the machine swaps"
                ),
            },
        }
    }
}

impl std::error::Error for Abort {}

#[derive(Clone)]
pub struct Deadline {
    clock: Option<Arc<Clock>>,
    secs: u64,
}

struct Clock {
    start: Instant,
    last: AtomicU64,
}

impl Clock {
    fn new() -> Self {
        Self {
            start: Instant::now(),
            last: AtomicU64::new(0),
        }
    }

    fn elapsed_ms(&self) -> u64 {
        u64::try_from(self.start.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    fn beat(&self) {
        self.last.store(self.elapsed_ms(), Ordering::Relaxed);
    }

    fn stalled(&self, secs: u64) -> bool {
        self.elapsed_ms()
            .saturating_sub(self.last.load(Ordering::Relaxed))
            >= secs.saturating_mul(1_000)
    }
}

impl Deadline {
    #[must_use]
    pub fn new(secs: u64) -> Self {
        Self {
            clock: Some(Arc::new(Clock::new())),
            secs,
        }
    }

    #[must_use]
    pub fn unbounded() -> Self {
        Self {
            clock: None,
            secs: 0,
        }
    }

    #[must_use]
    pub fn secs(&self) -> u64 {
        self.secs
    }

    #[must_use]
    pub fn expired(&self) -> bool {
        self.clock
            .as_ref()
            .is_some_and(|clock| clock.stalled(self.secs))
    }

    pub fn beat(&self) {
        if let Some(clock) = &self.clock {
            clock.beat();
        }
    }

    pub fn check(&self, phase: &'static str) -> Result<()> {
        if self.expired() {
            return Err(anyhow::Error::new(Abort::Timeout {
                phase,
                secs: self.secs,
            }));
        }
        self.beat();
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub struct MemoryCeiling {
    rss_bytes: u64,
    swap_mib: u64,
    swap_start: Option<SwapReading>,
    system: bool,
}

impl MemoryCeiling {
    #[must_use]
    pub fn with_swap_growth(mib: u64, swap_mib: u64) -> Self {
        Self {
            rss_bytes: mib.saturating_mul(1024 * 1024),
            swap_mib,
            swap_start: swap_reading(),
            system: system_figures(),
        }
    }

    #[must_use]
    pub(crate) fn spent(&self) -> Option<(u64, SwapFigure)> {
        let start = self.swap_start?;
        Some((start.growth_to(swap_reading()?)?, start.figure))
    }

    #[must_use]
    pub fn unarmed(&self) -> Option<&'static str> {
        (!self.system).then_some(
            "this platform reports neither swap growth nor free memory — no system bound is \
             applied to this run",
        )
    }

    #[cfg(test)]
    pub(crate) fn process_only(mib: u64) -> Self {
        Self {
            rss_bytes: mib.saturating_mul(1024 * 1024),
            swap_mib: MAX_SWAP_GROWTH_MIB,
            swap_start: None,
            system: false,
        }
    }

    #[must_use]
    pub fn resident(&self) -> Option<u64> {
        report::resident_rss()
    }

    pub fn check(&self, phase: &'static str) -> Result<()> {
        self.check_process(phase)?;
        self.check_system(phase)
    }

    pub fn check_process(&self, phase: &'static str) -> Result<()> {
        let Some(rss) = self.resident() else {
            return Ok(());
        };
        if rss > self.rss_bytes {
            return Err(anyhow::Error::new(Abort::Memory {
                phase,
                detail: "resident memory",
                reading: rss,
                ceiling: self.rss_bytes,
                unit: Unit::Bytes,
            }));
        }
        Ok(())
    }

    pub fn check_system(&self, phase: &'static str) -> Result<()> {
        if !self.system {
            return Ok(());
        }
        let unreadable = || {
            anyhow::Error::new(Abort::Unreadable {
                phase,
                detail: "the swap figure",
            })
        };
        let start = self.swap_start.ok_or_else(unreadable)?;
        let now = swap_reading().ok_or_else(unreadable)?;
        self.check_swap(start, now, phase)?;
        if let Some(percent) = free_percent()
            && percent < MIN_FREE_PERCENT
        {
            return Err(anyhow::Error::new(Abort::Memory {
                phase,
                detail: "pressured system memory (free percentage below the floor)",
                reading: percent,
                ceiling: MIN_FREE_PERCENT,
                unit: Unit::Percent,
            }));
        }
        Ok(())
    }

    fn check_swap(&self, start: SwapReading, now: SwapReading, phase: &'static str) -> Result<()> {
        let Some(growth) = start.growth_to(now) else {
            return Err(anyhow::Error::new(Abort::Unreadable {
                phase,
                detail: "one swap figure (the host reported two)",
            }));
        };
        let ceiling = self.swap_mib.saturating_mul(1024 * 1024);
        if growth > ceiling {
            return Err(anyhow::Error::new(Abort::Memory {
                phase,
                detail: now.figure.name(),
                reading: growth,
                ceiling,
                unit: Unit::Bytes,
            }));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SwapFigure {
    Process,
    Machine,
}

impl SwapFigure {
    fn name(self) -> &'static str {
        match self {
            Self::Process => {
                "swap this process faulted back in since the run started \
                 (MAHBOT_STAND_MAX_SWAP_MIB)"
            }
            Self::Machine => {
                "the machine's used swap above where the run started \
                 (MAHBOT_STAND_MAX_SWAP_MIB)"
            }
        }
    }

    pub(crate) fn token(self) -> &'static str {
        match self {
            Self::Process => "process",
            Self::Machine => "machine",
        }
    }
}

#[derive(Clone, Copy)]
struct SwapReading {
    bytes: u64,
    figure: SwapFigure,
}

impl SwapReading {
    fn growth_to(self, now: Self) -> Option<u64> {
        (self.figure == now.figure).then(|| now.bytes.saturating_sub(self.bytes))
    }
}

fn swap_reading() -> Option<SwapReading> {
    report::swap_in_bytes()
        .map(|bytes| SwapReading {
            bytes,
            figure: SwapFigure::Process,
        })
        .or_else(|| {
            system_swap_used().map(|bytes| SwapReading {
                bytes,
                figure: SwapFigure::Machine,
            })
        })
}

fn system_figures() -> bool {
    cfg!(any(target_os = "macos", target_os = "linux"))
}

fn system_swap_used() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("sysctl")
            .args(["-n", "vm.swapusage"])
            .output()
            .ok()?;
        let text = String::from_utf8(out.stdout).ok()?;
        used_swap_bytes(&text)
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let field = |name: &str| -> Option<u64> {
            text.lines()
                .find(|line| line.starts_with(name))
                .and_then(|line| line.split_whitespace().nth(1))
                .and_then(|value| value.parse::<u64>().ok())
                .map(|kb| kb * 1024)
        };
        let total = field("SwapTotal:")?;
        let free = field("SwapFree:")?;
        Some(total.saturating_sub(free))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

#[cfg(target_os = "macos")]
fn used_swap_bytes(text: &str) -> Option<u64> {
    let rest = text.split("used").nth(1)?.trim_start().strip_prefix('=')?;
    let megabytes: f64 = rest
        .split_whitespace()
        .next()?
        .trim_end_matches('M')
        .parse()
        .ok()?;
    (megabytes >= 0.0).then_some((megabytes * 1024.0 * 1024.0) as u64)
}

/// Whether the machine has the free memory the guard requires of a run: a lane graph or a grouped
/// prompt pass is only started above [`MIN_FREE_PERCENT`], so it cannot be the thing that pushes the
/// run under the guard's abort line. An unreadable figure counts as room, as it does for the guard.
#[must_use]
pub fn has_room() -> bool {
    free_percent().is_none_or(|percent| percent >= MIN_FREE_PERCENT)
}

#[must_use]
pub fn free_percent() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("memory_pressure")
            .output()
            .ok()?;
        let text = String::from_utf8(out.stdout).ok()?;
        text.lines()
            .find(|line| line.contains("memory free percentage"))?
            .rsplit(':')
            .next()?
            .trim()
            .trim_end_matches('%')
            .parse::<u64>()
            .ok()
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let field = |name: &str| -> Option<u64> {
            text.lines()
                .find(|line| line.starts_with(name))
                .and_then(|line| line.split_whitespace().nth(1))
                .and_then(|value| value.parse::<u64>().ok())
        };
        let total = field("MemTotal:")?;
        let available = field("MemAvailable:")?;
        Some(available.saturating_mul(100) / total.max(1))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

pub fn lock_path(env: &impl Fn(&str) -> Option<std::ffi::OsString>) -> Result<std::path::PathBuf> {
    if let Some(path) = env("MAHBOT_LOCK").filter(|value| !value.is_empty()) {
        return Ok(std::path::PathBuf::from(path));
    }
    match ["TMPDIR", "TMP", "TEMP"]
        .into_iter()
        .find_map(|name| env(name).filter(|value| !value.is_empty()))
    {
        Some(dir) => Ok(std::path::PathBuf::from(dir).join("mahbot-heavy-run.lock")),
        None => bail!(
            "none of MAHBOT_LOCK, TMPDIR, TMP or TEMP is set — there is no shared lock path, \
             and two heavy runs on one device is what the lock exists to prevent"
        ),
    }
}

#[derive(Debug)]
pub struct RunLock {
    _file: std::fs::File,
}

impl RunLock {
    pub fn acquire(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("cannot create the lock's directory {}", parent.display())
            })?;
        }
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .with_context(|| format!("cannot open the run lock {}", path.display()))?;
        match file.try_lock() {
            Ok(()) => Ok(Self { _file: file }),
            Err(std::fs::TryLockError::WouldBlock) => bail!(
                "another heavy run is already running (lock: {}) — one at a time",
                path.display()
            ),
            Err(std::fs::TryLockError::Error(error)) => {
                Err(error).with_context(|| format!("cannot lock the run file {}", path.display()))
            }
        }
    }
}

pub(crate) struct Watch {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Watch {
    pub(crate) fn install(
        label: &'static str,
        deadline: Deadline,
        ceiling: MemoryCeiling,
        heartbeat: bool,
        phase: impl Fn() -> &'static str + Send + 'static,
        mut on_stop: impl FnMut(Abort) + Send + 'static,
    ) -> Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let handle = std::thread::Builder::new()
            .name(format!("{label}-guard"))
            .spawn(move || {
                let mut tick = 0u64;
                while !flag.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_secs(1));
                    tick += 1;
                    if heartbeat && tick.is_multiple_of(60) {
                        eprintln!(
                            "[heartbeat] {label} still running — elapsed {}m{:02}s",
                            tick / 60,
                            tick % 60
                        );
                    }
                    let phase = phase();
                    let abort = if deadline.expired() {
                        Some(Abort::Timeout {
                            phase,
                            secs: deadline.secs(),
                        })
                    } else if tick.is_multiple_of(5) {
                        ceiling
                            .check_process(phase)
                            .err()
                            .or_else(|| ceiling.check_system(phase).err())
                            .and_then(|error| error.downcast::<Abort>().ok())
                    } else {
                        None
                    };
                    if let Some(abort) = abort {
                        on_stop(abort);
                        return;
                    }
                }
            })
            .context("cannot start the guard thread")?;
        Ok(Self {
            stop,
            handle: Some(handle),
        })
    }

    pub(crate) fn finish(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mistyped_or_zero_bound_is_refused_rather_than_defaulted() {
        let name = "MAHBOT_MAX_RSS_MIB";
        let error = whole_number(Some("6 144".into()), 1, name).expect_err("refused");
        assert!(
            error.to_string().contains("is not a whole number"),
            "{error}"
        );

        let error = whole_number(Some("0".into()), 1, name).expect_err("refused");
        assert!(error.to_string().contains("must be at least 1"), "{error}");

        assert_eq!(whole_number(None, 1, name).expect("the default"), 1);
        assert_eq!(
            whole_number(Some(" 2048 ".into()), 1, name).expect("parsed"),
            2048
        );
    }

    #[test]
    fn a_beat_keeps_the_deadline_alive_and_silence_expires_it() {
        let deadline = Deadline {
            clock: Some(Arc::new(Clock {
                start: Instant::now() - Duration::from_secs(10),
                last: AtomicU64::new(0),
            })),
            secs: 5,
        };
        assert!(deadline.expired(), "ten seconds without a work item");
        deadline.beat();
        assert!(!deadline.expired(), "the beat restarted the bound");
        assert!(deadline.check("recall").is_ok(), "a boundary that beat");
    }

    #[test]
    fn a_tiny_ceiling_stops_on_the_resident_set() {
        let ceiling = MemoryCeiling::with_swap_growth(1, MAX_SWAP_GROWTH_MIB);
        let error = ceiling.check_process("real audio").expect_err("over");
        let abort = error.downcast::<Abort>().expect("an Abort");
        let text = abort.to_string();
        assert!(text.contains("resident memory"), "{text}");
        assert!(text.contains("MiB"), "{text}");
        assert_eq!(abort.phase(), "real audio");
    }

    #[test]
    fn the_lock_refuses_a_second_holder() {
        let dir = std::env::temp_dir().join(format!(
            "mahbot-wake-lock-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("run.lock");
        let first = RunLock::acquire(&path).expect("first lock");
        let error = RunLock::acquire(&path).expect_err("second lock refuses");
        assert!(
            format!("{error:#}").contains("already running"),
            "{error:#}"
        );
        drop(first);
        let mut relocked = false;
        for _ in 0..20 {
            if RunLock::acquire(&path).is_ok() {
                relocked = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(
            relocked,
            "the lock was not released when the holder dropped"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_lock_path_wins_in_order_and_refuses_an_empty_lookup() {
        let lookup = |name: &str| match name {
            "MAHBOT_LOCK" => Some("/tmp/explicit.lock".into()),
            "TMPDIR" => Some("/tmp/dir".into()),
            "TMP" => Some("/var/tmp".into()),
            _ => None,
        };
        assert_eq!(
            lock_path(&lookup).unwrap(),
            std::path::PathBuf::from("/tmp/explicit.lock")
        );
        let implicit = |name: &str| (name != "MAHBOT_LOCK").then(|| lookup(name)).flatten();
        assert_eq!(
            lock_path(&implicit).unwrap(),
            std::path::PathBuf::from("/tmp/dir/mahbot-heavy-run.lock")
        );
        let only_tmp = |name: &str| (name == "TMP").then(|| lookup(name)).flatten();
        assert_eq!(
            lock_path(&only_tmp).unwrap(),
            std::path::PathBuf::from("/var/tmp/mahbot-heavy-run.lock")
        );
        let empty = lock_path(&|_: &str| None).expect_err("no path named");
        assert!(empty.to_string().contains("TMPDIR"), "{empty}");
    }
}
