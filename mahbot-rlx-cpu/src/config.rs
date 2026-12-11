// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Runtime configuration — compile-time platform defaults + runtime hardware detection.

use std::sync::OnceLock;

// ── Compile-time platform defaults ──────────────────────────────────────

/// Cache line size — known at compile time per platform.
#[cfg(all(rlx_cpu_neon, target_vendor = "apple"))]
const PLATFORM_CACHE_LINE: usize = 128; // Apple Silicon: 128-byte L1 lines

#[cfg(all(rlx_cpu_neon, not(target_vendor = "apple")))]
const PLATFORM_CACHE_LINE: usize = 64; // ARM servers (Graviton, Ampere): typically 64

#[cfg(not(rlx_cpu_neon))]
const PLATFORM_CACHE_LINE: usize = 64; // x86_64: 64-byte cache lines

/// Default parallel threshold — tuned per platform.
#[cfg(all(rlx_cpu_neon, target_vendor = "apple"))]
const PLATFORM_PAR_THRESHOLD: usize = 16_384; // Apple Silicon: AMX does BLAS, parallelize rest earlier

#[cfg(not(all(rlx_cpu_neon, target_vendor = "apple")))]
const PLATFORM_PAR_THRESHOLD: usize = 30_000;

// ── Runtime hardware detection ──────────────────────────────────────────

/// Detect hardware properties at runtime.
struct HwInfo {
    total_cpus: usize,
    perf_cores: usize, // P-cores (0 = unknown, use total_cpus)
    l1d_cache: usize,  // L1 data cache bytes (0 = unknown)
    l2_cache: usize,   // L2 cache bytes (0 = unknown)
    cache_line: usize, // actual cache line from OS (0 = use compile-time default)
}

impl HwInfo {
    fn detect() -> Self {
        let total = machine_threads();

        // `info` is mutated only under per-OS cfg blocks below; on targets without one it stays as-detected.
        #[allow(unused_mut)]
        let mut info = HwInfo {
            total_cpus: total,
            perf_cores: 0,
            l1d_cache: 0,
            l2_cache: 0,
            cache_line: 0,
        };

        #[cfg(target_vendor = "apple")]
        {
            info.perf_cores = sysctl_usize("hw.perflevel0.physicalcpu").unwrap_or(0);
            info.l1d_cache = sysctl_usize("hw.l1dcachesize").unwrap_or(0);
            info.l2_cache = sysctl_usize("hw.l2cachesize").unwrap_or(0);
            info.cache_line = sysctl_usize("hw.cachelinesize").unwrap_or(0);
        }

        #[cfg(target_os = "linux")]
        {
            // /sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size
            if let Ok(v) = std::fs::read_to_string(
                "/sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size",
            ) {
                info.cache_line = v.trim().parse().unwrap_or(0);
            }
            if let Ok(v) = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cache/index0/size")
            {
                // Parse "32K" or "32768"
                let s = v.trim().to_uppercase();
                if s.ends_with('K') {
                    info.l1d_cache = s[..s.len() - 1].parse::<usize>().unwrap_or(0) * 1024;
                } else {
                    info.l1d_cache = s.parse().unwrap_or(0);
                }
            }
        }

        info
    }

    /// Worker width RLX asks the process-wide pool for.
    fn optimal_workers(&self) -> usize {
        let base = if self.perf_cores > 0 {
            self.perf_cores
        } else if cfg!(all(rlx_cpu_neon, target_vendor = "apple")) {
            self.total_cpus / 2
        } else {
            self.total_cpus.saturating_mul(3) / 4
        };
        base.clamp(1, 32)
    }

    /// Cache line: prefer runtime-detected, fall back to compile-time.
    fn cache_line(&self) -> usize {
        if self.cache_line > 0 {
            self.cache_line
        } else {
            PLATFORM_CACHE_LINE
        }
    }

    /// Fusion threshold: intermediates must fit in L1 for monolithic kernels.
    #[allow(dead_code)]
    fn fuse_attn_threshold(&self) -> usize {
        if self.l1d_cache > 0 {
            // L1 budget: ~60% for intermediates (rest for weights being streamed) Each fused layer needs:
            // qkv(m×3h) + attn(m×h) + res(m×h) + normed(m×h) + ffn(m×int) ≈ m × 7h floats for BERT.
            64
        } else {
            64
        }
    }
}

/// A worker width the caller asked for through `RLX_WORKERS` — the same key [`RuntimeConfig::install`]
/// and [`mahbot_rlx_ir::env::set`] write.
pub(crate) fn explicit_workers() -> Option<usize> {
    match mahbot_rlx_ir::env::var("RLX_WORKERS").and_then(|v| v.parse::<usize>().ok()) {
        Some(n) if n > 0 => Some(n),
        _ => None,
    }
}

/// `Some(raw)` when `RLX_WORKERS` is set to something that is neither a positive integer nor `0` (the
/// documented "auto") — i.e. a value that is not a width.
pub(crate) fn unusable_workers_request() -> Option<String> {
    let raw = mahbot_rlx_ir::env::var("RLX_WORKERS")?;
    raw.parse::<usize>().err().map(|_| raw)
}

/// Where the width RLX asks the pool for came from — the label the refusal report names, so it
/// identifies the request as well as the number.
pub(crate) fn requested_workers_source() -> &'static str {
    if explicit_workers().is_some() {
        "requested via RLX_WORKERS"
    } else {
        "the hardware-tuned default"
    }
}

/// Threads the OS makes available; the ceiling RLX asks the pool for, and the logical-CPU total
/// [`HwInfo`] reasons about.
pub(crate) fn machine_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// The width RLX asks the shared pool for.
pub(crate) fn requested_workers() -> usize {
    pool_width_for(&HwInfo::detect())
}

fn pool_width_for(hw: &HwInfo) -> usize {
    explicit_workers().unwrap_or_else(|| hw.optimal_workers())
}

#[cfg(target_vendor = "apple")]
fn sysctl_usize(name: &str) -> Option<usize> {
    use std::ffi::CString;
    let cname = CString::new(name).ok()?;
    let mut val: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    unsafe {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const i8,
                oldp: *mut u8,
                oldlenp: *mut usize,
                newp: *const u8,
                newlen: usize,
            ) -> i32;
        }
        let ret = sysctlbyname(
            cname.as_ptr(),
            &mut val as *mut u64 as *mut u8,
            &mut len,
            std::ptr::null(),
            0,
        );
        if ret == 0 { Some(val as usize) } else { None }
    }
}

/// Runtime configuration for the RLX CPU backend.
#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    // ── Thread pool ─────────────────────────────────────────
    /// Worker width this config asks for: `RLX_WORKERS` when set, else the hardware-tuned default.
    pub pool_workers: usize,

    // ── Parallelization ─────────────────────────────────────
    pub par_threshold: usize,
    pub min_rows_per_thread: usize,

    // ── SDPA dispatch ───────────────────────────────────────
    pub sdpa_seq_threshold: usize,

    // ── Memory planning ─────────────────────────────────────
    pub arena_alignment: usize,

    // ── Numerical constants ─────────────────────────────────
    pub ln_eps_default: f32,
    pub attn_mask_neg_inf: f32,
    pub score_skip_threshold: f32,
    pub mask_binary_threshold: f32,

    // ── Diagnostics ─────────────────────────────────────────
    pub verbose: u8,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self::auto_detect()
    }
}

impl RuntimeConfig {
    /// Auto-detect hardware and apply optimal defaults.
    pub fn auto_detect() -> Self {
        Self::from_hw(&HwInfo::detect())
    }

    fn from_hw(hw: &HwInfo) -> Self {
        Self {
            pool_workers: hw.optimal_workers(),
            par_threshold: PLATFORM_PAR_THRESHOLD,
            min_rows_per_thread: 4,
            sdpa_seq_threshold: 32,
            arena_alignment: hw.cache_line(),
            ln_eps_default: 1e-12,
            attn_mask_neg_inf: -1e9,
            score_skip_threshold: 1e-8,
            mask_binary_threshold: 0.5,
            verbose: 0,
        }
    }

    /// Auto-detect then override from `RLX_*` environment variables.
    pub fn from_env() -> Self {
        // One hardware detection for both the defaults and the width rule; the machine-threads cap and every
        // other width that cannot be applied is reported by `pool::ensure_pool` when the pool is created —
        // never dropped in silence.
        let hw = HwInfo::detect();
        let mut cfg = Self::from_hw(&hw);
        cfg.pool_workers = pool_width_for(&hw);
        if let Some(v) = mahbot_rlx_ir::env::var("RLX_PAR_THRESHOLD")
            && let Ok(n) = v.parse()
        {
            cfg.par_threshold = n;
        }
        if let Some(v) = mahbot_rlx_ir::env::var("RLX_SDPA_THRESHOLD")
            && let Ok(n) = v.parse()
        {
            cfg.sdpa_seq_threshold = n;
        }
        if let Some(v) = mahbot_rlx_ir::env::var("RLX_ARENA_ALIGN")
            && let Ok(n) = v.parse()
        {
            cfg.arena_alignment = n;
        }
        if let Some(v) = mahbot_rlx_ir::env::var("RLX_VERBOSE")
            && let Ok(n) = v.parse()
        {
            cfg.verbose = n;
        }

        if cfg.verbose >= 1 {
            eprintln!(
                "[rlx] hw: {} CPUs ({} P-cores), L1={}KB, L2={}KB, cacheline={}B",
                hw.total_cpus,
                hw.perf_cores,
                hw.l1d_cache / 1024,
                hw.l2_cache / 1024,
                hw.cache_line()
            );
            // The width in effect — not the requested one: a request can be refused when the process-wide pool
            // already exists.
            eprintln!(
                "[rlx] config: workers={}, par_thr={}, sdpa_thr={}, align={}",
                crate::pool::num_threads(),
                cfg.par_threshold,
                cfg.sdpa_seq_threshold,
                cfg.arena_alignment
            );
        }

        cfg
    }

    /// Push this config into the global [`mahbot_rlx_ir::env`] override map so all RLX backends see the
    /// same knobs without setting process env vars.
    pub fn install(&self) {
        // `RLX_WORKERS` is read when the pool is created, so capture the request this config supersedes before
        // overwriting it.
        let request = explicit_workers();
        mahbot_rlx_ir::env::set("RLX_WORKERS", self.pool_workers.to_string());
        mahbot_rlx_ir::env::set("RLX_PAR_THRESHOLD", self.par_threshold.to_string());
        mahbot_rlx_ir::env::set("RLX_SDPA_THRESHOLD", self.sdpa_seq_threshold.to_string());
        mahbot_rlx_ir::env::set("RLX_ARENA_ALIGN", self.arena_alignment.to_string());
        mahbot_rlx_ir::env::set("RLX_VERBOSE", self.verbose.to_string());
        // If the pool is already sized neither the installed width nor the request it replaced can take
        // effect, so say so rather than leaving the caller to believe either one did.
        if let Some(request) = request
            && request != self.pool_workers
        {
            crate::pool::report_replaced_request(request, self.pool_workers);
        }
        crate::pool::report_if_not_applied(self.pool_workers, "set by RuntimeConfig::install()");
    }

    /// Get or initialize the global singleton config.
    pub fn global() -> &'static RuntimeConfig {
        static CONFIG: OnceLock<RuntimeConfig> = OnceLock::new();
        CONFIG.get_or_init(RuntimeConfig::from_env)
    }
}

// ── Portable arithmetic ─────────────────────────────────────────────────

/// 0: not decided yet; 1: off; 2: on. Decided once — by [`set_portable`], or by the first [`portable`]
/// from `RLX_CPU_PORTABLE` — and fixed from then on: the cost model and every compiled graph keep the
/// kernels picked under the mode they saw, so a later change would mix the two arithmetics in one run.
static PORTABLE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether the CPU backend computes with the portable arithmetic — the AVX2-mirror / portable arms
/// instead of NEON and AVX, the in-order FMA GEMM instead of the vendor BLAS, glibc's libm
/// (mahbot-rlx-libm) instead of the host's — so a run rounds the same on macOS, Linux and x86-64.
#[inline]
pub fn portable() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match PORTABLE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let want = if mahbot_rlx_ir::env::flag("RLX_CPU_PORTABLE") {
                2
            } else {
                1
            };
            // first reader decides; a concurrent `set_portable` may win
            match PORTABLE.compare_exchange(0, want, Relaxed, Relaxed) {
                Ok(_) => want == 2,
                Err(v) => v == 2,
            }
        }
    }
}

/// [`set_portable`] after the mode was already fixed the other way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PortableFixed {
    /// The mode in force, which stays.
    pub portable: bool,
}

impl std::fmt::Display for PortableFixed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "mahbot-rlx-cpu portable arithmetic is already {} for this process; set it \
             before the first compile (or with RLX_CPU_PORTABLE)",
            if self.portable { "on" } else { "off" }
        )
    }
}

impl std::error::Error for PortableFixed {}

/// Choose the portable arithmetic for the process.
pub fn set_portable(on: bool) -> Result<(), PortableFixed> {
    use std::sync::atomic::Ordering::Relaxed;
    let want = if on { 2 } else { 1 };
    match PORTABLE.compare_exchange(0, want, Relaxed, Relaxed) {
        Ok(_) => Ok(()),
        Err(v) if v == want => Ok(()),
        Err(v) => Err(PortableFixed { portable: v == 2 }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_detect_sane_defaults() {
        let cfg = RuntimeConfig::auto_detect();
        assert!(cfg.pool_workers >= 1);
        assert!(cfg.pool_workers <= 32);
        assert!(cfg.arena_alignment >= 64);
        assert!(cfg.verbose == 0);
    }

    #[test]
    #[cfg(target_vendor = "apple")]
    fn apple_default_is_the_whole_performance_cluster() {
        let hw = HwInfo::detect();
        if hw.perf_cores == 0 {
            return; // no P/E split reported: nothing platform-specific to pin
        }
        assert_eq!(hw.optimal_workers(), hw.perf_cores.min(32));
    }

    #[test]
    fn workers_env_parsing() {
        mahbot_rlx_ir::env::set("RLX_WORKERS", "4");
        assert_eq!(explicit_workers(), Some(4));
        assert!(unusable_workers_request().is_none());

        mahbot_rlx_ir::env::set("RLX_WORKERS", "0");
        assert_eq!(explicit_workers(), None, "0 is the documented auto");
        assert!(unusable_workers_request().is_none());

        mahbot_rlx_ir::env::set("RLX_WORKERS", "-5");
        assert_eq!(explicit_workers(), None);
        assert_eq!(unusable_workers_request().as_deref(), Some("-5"));

        mahbot_rlx_ir::env::set("RLX_WORKERS", "0");
        assert_eq!(explicit_workers(), None);
    }

    #[test]
    fn the_global_config_is_the_same_one_every_time() {
        let a = RuntimeConfig::global();
        let b = RuntimeConfig::global();
        assert_eq!(a.pool_workers, b.pool_workers);
        let hw = HwInfo::detect();
        assert!(hw.total_cpus >= 1);
        #[cfg(target_vendor = "apple")]
        assert!(
            hw.cache_line > 0,
            "expected sysctl to return cache line size"
        );
    }
}
