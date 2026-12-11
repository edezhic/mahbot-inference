// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Rayon-backed parallel for: `par_for(total, grain, |off, cnt| …)`.
//!
//! The width is read once, when the pool is created: Rayon's pool is process-wide and can only be built
//! once, so a width that cannot be applied is reported on stderr rather than dropped in silence.

use rayon::prelude::*;
use std::sync::Mutex;
use std::sync::OnceLock;

/// The one-time pool resolution: the width in effect, and why an asked-for width is not it (`None` when
/// the ask was applied as asked).
struct PoolState {
    width: usize,
    refused: Option<Refused>,
}

static POOL: OnceLock<PoolState> = OnceLock::new();

/// Claim the process-wide pool for RLX: create it at RLX's requested width if nothing has yet, and
/// report a width that could not be applied.
pub fn ensure_pool() {
    let state = resolved();
    if let Some(n) = crate::config::explicit_workers() {
        report_if_not_applied(n, crate::config::requested_workers_source());
    }
    // A value that is not a width cannot be applied later either when it was set after the pool existed,
    // where [`resolved`]'s own check has already run.
    if let Some(raw) = crate::config::unusable_workers_request() {
        report_unusable(&raw, state.width);
    }
}

/// Rayon's worker count, without the panic message `current_num_threads` emits while Rayon's global
/// registry is unset.
fn current_num_threads_quietly() -> Result<usize, Box<dyn std::any::Any + Send>> {
    static HOOK: Mutex<()> = Mutex::new(());
    let _guard = HOOK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let probed = std::panic::catch_unwind(rayon::current_num_threads);
    std::panic::set_hook(hook);
    probed
}

/// The pool state, resolved on first call: ask for [`crate::config::requested_workers`], build the
/// pool, record the width and report whatever could not be applied.
fn resolved() -> &'static PoolState {
    POOL.get_or_init(|| {
        let want = crate::config::requested_workers();
        let source = crate::config::requested_workers_source();
        // A request wider than the threads the OS makes available cannot help, so the cap is applied and
        // reported rather than silently ignored.
        let machine = crate::config::machine_threads();
        let ask = want.min(machine);
        // `build_global` fails two ways, and `Error::source` is the only public difference (rayon 1.12): a
        // `source` means the build itself failed (e.g. thread spawn) and rayon leaves its global registry
        // unset, so `current_num_threads()` would panic forever after — RLX runs serially instead.
        let (width, refused) = match rayon::ThreadPoolBuilder::new()
            .num_threads(ask)
            .thread_name(|i| format!("rlx-rayon-{i}"))
            .build_global()
        {
            Ok(()) => (
                ask,
                (ask < want).then_some(Refused::Capped {
                    want,
                    source,
                    machine,
                    effective: ask,
                }),
            ),
            Err(err) if std::error::Error::source(&err).is_some() => {
                (1, Some(Refused::BuildFailed { want, source }))
            }
            Err(_) => match current_num_threads_quietly() {
                Ok(width) => (
                    width,
                    (width != want).then_some(Refused::PoolExists {
                        want,
                        source,
                        effective: width,
                    }),
                ),
                Err(_) => (1, Some(Refused::BuildFailed { want, source })),
            },
        };
        if let Some(why) = refused.as_ref() {
            report_refused(why);
        }
        if let Some(raw) = crate::config::unusable_workers_request() {
            report_unusable(&raw, width);
        }
        // Pin OpenBLAS/MKL/Accelerate to 1 thread — Rayon owns outer parallelism (par_sgemm splits).
        crate::blas::limit_inner_threads();
        PoolState { width, refused }
    })
}

/// Why a width could not be applied exactly as asked — the one channel a pool width is reported
/// through, so no request is dropped in silence.
enum Refused {
    /// The ask was wider than the machine's available threads.
    Capped {
        want: usize,
        source: &'static str,
        machine: usize,
        effective: usize,
    },
    /// Another Rayon user created the process-wide pool first.
    PoolExists {
        want: usize,
        source: &'static str,
        effective: usize,
    },
    /// Rayon could not build the pool at all.
    BuildFailed { want: usize, source: &'static str },
    /// `RLX_WORKERS` is not a width, so there is no want or source to name.
    Unusable { raw: String, effective: usize },
    /// `RuntimeConfig::install` superseded an `RLX_WORKERS` request while the pool was already sized, so
    /// neither width is the one in effect.
    Replaced {
        request: usize,
        installed: usize,
        effective: usize,
    },
}

impl Refused {
    /// One-line report naming the requested and the in-effect width, so a request that was not applied is
    /// audible rather than silently dropped.
    fn line(&self) -> String {
        match self {
            Refused::Capped {
                want,
                source,
                machine,
                effective,
            } => format!(
                "[rlx] cpu pool: {effective} workers in effect — {want} ({source}) is wider than the {machine} threads this machine makes available"
            ),
            Refused::PoolExists {
                want,
                source,
                effective,
            } => format!(
                "[rlx] cpu pool: {effective} workers in effect, but {want} ({source}) could not be applied — the process-wide Rayon pool was already created"
            ),
            Refused::BuildFailed { want, source } => format!(
                "[rlx] cpu pool: Rayon could not build a {want}-worker pool ({source}) — RLX has no worker pool in this process"
            ),
            Refused::Unusable { raw, effective } => format!(
                "[rlx] cpu pool: ignoring RLX_WORKERS={raw} (not a positive integer) — using {effective} workers"
            ),
            Refused::Replaced {
                request,
                installed,
                effective,
            } => format!(
                "[rlx] cpu pool: {effective} workers in effect — RuntimeConfig::install() set {installed}, replacing the RLX_WORKERS={request} request"
            ),
        }
    }
}

/// Print [`Refused::line`], unless that exact line was already printed.
fn report_refused(why: &Refused) {
    static LAST: Mutex<Option<String>> = Mutex::new(None);
    let line = why.line();
    let mut last = LAST.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if last.as_deref() == Some(line.as_str()) {
        return;
    }
    *last = Some(line.clone());
    eprintln!("{line}");
}

/// Report an `RLX_WORKERS` value that is not a width.
fn report_unusable(raw: &str, effective: usize) {
    report_refused(&Refused::Unusable {
        raw: raw.to_string(),
        effective,
    });
}

/// Report that `requested` cannot take effect because the pool is already sized.
pub(crate) fn report_if_not_applied(requested: usize, source: &'static str) {
    let Some(state) = POOL.get() else {
        return;
    };
    if requested == state.width {
        return;
    }
    // Name the reason the pool is not at `requested`, which need not be an earlier Rayon user: after a
    // build failure there is no pool at all, and a request wider than the machine was capped rather than
    // preceded.
    let why = match &state.refused {
        Some(Refused::BuildFailed { .. }) => Refused::BuildFailed {
            want: requested,
            source,
        },
        Some(Refused::Capped { machine, .. }) if requested > *machine => Refused::Capped {
            want: requested,
            source,
            machine: *machine,
            effective: state.width,
        },
        _ => Refused::PoolExists {
            want: requested,
            source,
            effective: state.width,
        },
    };
    report_refused(&why);
}

/// Report that an installed configuration superseded an `RLX_WORKERS` request.
pub(crate) fn report_replaced_request(request: usize, installed: usize) {
    let Some(state) = POOL.get() else {
        return;
    };
    report_refused(&Refused::Replaced {
        request,
        installed,
        effective: state.width,
    });
}

/// Worker width in effect in the process-wide pool RLX runs its CPU kernels on: the one number to
/// reason about parallelism with.
pub fn num_threads() -> usize {
    resolved().width
}

/// Parallel `for i in 0..n` over an index range, one task per index.
#[inline]
pub fn par_range<F: Fn(usize) + Sync + Send>(n: usize, f: F) {
    // Do not let Rayon's default width win, and stay off `into_par_iter` when there is no usable pool —
    // Rayon's unset global registry would panic.
    if num_threads() <= 1 {
        (0..n).for_each(&f);
        return;
    }
    (0..n).into_par_iter().for_each(f);
}

/// Minimum elements *per worker* that make threading an element-wise kernel worthwhile.
pub const ELEMENTWISE_PAR_FLOOR: usize = 65536;

/// Should an op over `work` elements run in parallel? True only with >1 worker and enough work to keep
/// them busy past the amortization floor.
#[inline]
pub fn should_parallelize(work: usize) -> bool {
    let workers = num_threads();
    workers > 1 && work >= ELEMENTWISE_PAR_FLOOR * workers
}

/// `par_for` chunk floor for a flat range of `total` elements: aim for one chunk per worker, never
/// below the amortization floor.
#[inline]
pub fn chunk_floor(total: usize) -> usize {
    (total / num_threads().max(1)).max(ELEMENTWISE_PAR_FLOOR)
}

/// Minimum work per parallel task, in multiply-adds (or comparable element operations).
pub const TASK_WORK_FLOOR: usize = 1 << 17;

/// `par_for` grain for `units` independent items of `work_per_unit` each: enough items per task to
/// reach [`TASK_WORK_FLOOR`].
#[inline]
pub fn grain_for(work_per_unit: usize) -> usize {
    TASK_WORK_FLOOR.div_ceil(work_per_unit.max(1)).max(1)
}

/// `par_for` chunk floor for an *outer* loop of `units` independent items (e.g. (n,c) planes): one
/// chunk per worker, at least one unit.
#[inline]
pub fn outer_chunk(units: usize) -> usize {
    (units / num_threads().max(1)).max(1)
}

/// Parallel for: split `total` items across threads.
#[inline]
pub fn par_for<F: Fn(usize, usize) + Sync>(total: usize, min_per_thread: usize, f: &F) {
    if total == 0 {
        return;
    }
    let grain = min_per_thread.max(1);
    let n_threads = (total / grain).max(1).min(num_threads());
    if n_threads <= 1 {
        f(0, total);
        return;
    }
    // Pin BLAS to 1 before Rayon fan-out so a preceding huge MT GEMM cannot oversubscribe with
    // worker-local sgemm / elementwise work.
    crate::blas::ensure_blas_threads(1);
    let chunk = total.div_ceil(n_threads);
    (0..n_threads).into_par_iter().for_each(|t| {
        let off = t * chunk;
        if off < total {
            f(off, (off + chunk).min(total) - off);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grain_reaches_the_work_floor() {
        assert_eq!(grain_for(TASK_WORK_FLOOR), 1);
        assert_eq!(grain_for(0), TASK_WORK_FLOOR);
        let g = grain_for(22 * 22 * 22);
        assert!(g * 22 * 22 * 22 >= TASK_WORK_FLOOR && (g - 1) * 22 * 22 * 22 < TASK_WORK_FLOOR);
    }

    #[test]
    fn par_for_partitions_the_range_exactly() {
        std::thread::scope(|s| {
            for t in 0..4usize {
                s.spawn(move || {
                    for n in [10usize, 256, 1024, 4096 + t * 17] {
                        let sum = std::sync::atomic::AtomicUsize::new(0);
                        par_for(n, 100, &|off, cnt| {
                            sum.fetch_add(cnt, std::sync::atomic::Ordering::Relaxed);
                            assert!(off + cnt <= n);
                        });
                        assert_eq!(sum.load(std::sync::atomic::Ordering::Relaxed), n, "n={n}");
                    }
                });
            }
        });
    }

    #[test]
    fn an_existing_pool_is_distinguishable_from_a_build_failure() {
        let _ = rayon::current_num_threads();
        let err = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build_global()
            .unwrap_err();
        assert!(std::error::Error::source(&err).is_none());
    }
}
