// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Persistence + arch key for the shared GPU dispatch table — wgpu side.
//!
//! The table and its
//! (de)serialization live in `mahbot_rlx_gpu_dispatch::dispatch`, which touches neither
//! the filesystem nor the environment; each backend owns where its cache lives
//! and when it is read.
//!
//! The tunable decision here is **which variant**, not which tile: the table's
//! job is to override the hand-written cascade in `backend::mod`'s matmul route
//! with a measured answer.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

/// This device's key in the shared dispatch table, with the persisted tuning
/// cache guaranteed loaded.
///
/// Keyed by **backend and adapter**, not just the chip: wgpu runs over Metal,
/// Vulkan, DX12 and GL, and which matmul path wins differs per backend at least
/// as much as per GPU — Metal's `simdgroup_float8x8` CoopF32 and the portable
/// 8×8 CoopF32 a discrete Vulkan adapter reaches are different kernels with
/// different eligibility, and a bf16 weight param keeps the packed path on
/// Metal. One key covering both would average two different answers.
pub fn gpu_arch() -> &'static mahbot_rlx_gpu_dispatch::dispatch::GpuArch {
    static ARCH: OnceLock<mahbot_rlx_gpu_dispatch::dispatch::GpuArch> = OnceLock::new();
    ARCH.get_or_init(|| {
        ensure_tuning_cache_loaded();
        match crate::device::wgpu_device() {
            Some(d) => mahbot_rlx_gpu_dispatch::dispatch::GpuArch::wgpu(
                &format!("{:?}", d.backend),
                &d.name,
            ),
            None => mahbot_rlx_gpu_dispatch::dispatch::GpuArch::unknown(),
        }
    })
}

/// Where the tuning cache lives. `RLX_GPU_TUNING_CACHE` overrides; otherwise
/// under `$XDG_CACHE_HOME` / `~/.cache`.
pub fn tuning_cache_path() -> Option<PathBuf> {
    if let Some(p) = mahbot_rlx_ir::env::var("RLX_GPU_TUNING_CACHE") {
        return Some(PathBuf::from(p));
    }
    let base = std::env::var("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .ok()
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| PathBuf::from(h).join(".cache"))
        })?;
    Some(base.join("mahbot-rlx-wgpu").join("dispatch-tuning.tsv"))
}

/// Overrides the persisted cache contributed, recorded by
/// [`ensure_tuning_cache_loaded`].
static OVERRIDES_APPLIED: AtomicUsize = AtomicUsize::new(0);

/// How many persisted overrides this process applied. Zero is the state a harness
/// that pins [`tuning_cache_path`] away wants to hold: the shipped rows and the
/// compile-time cascade, and nothing an operator stored.
///
/// Read it after [`ensure_tuning_cache_loaded`] rather than before: that call
/// performs the read if nothing has, and blocks while another thread is inside it,
/// so the figure it leaves behind is the final one.
pub fn tuning_overrides_applied() -> usize {
    OVERRIDES_APPLIED.load(Ordering::Relaxed)
}

/// Read the persisted overrides into the process table. Runs at most once.
///
/// Failures are silent by design: an unreadable or newer-format cache must
/// degrade to the compile-time defaults — here, `cost::pick_sgemm`'s existing
/// cascade — rather than take the process down. `RLX_VERBOSE` reports counts.
pub fn ensure_tuning_cache_loaded() {
    /// Set once the read below has run.
    static LOADED: OnceLock<()> = OnceLock::new();

    LOADED.get_or_init(|| {
        // Shipped per-arch rows first; the user cache below overrides them.
        if !mahbot_rlx_ir::env::flag("RLX_GPU_NO_SHIPPED_TUNING") {
            mahbot_rlx_gpu_dispatch::shipped::load();
        }
        let Some(path) = tuning_cache_path() else {
            return;
        };
        let Ok(text) = std::fs::read_to_string(&path) else {
            return;
        };
        let report = mahbot_rlx_gpu_dispatch::dispatch::load_overrides(&text);
        OVERRIDES_APPLIED.store(report.applied, Ordering::Relaxed);
        if mahbot_rlx_ir::env::flag("RLX_VERBOSE") {
            eprintln!(
                "mahbot-rlx-wgpu: dispatch tuning cache {}: {} applied, {} skipped",
                path.display(),
                report.applied,
                report.skipped
            );
        }
    });
}

/// Write the current override table to the tuning cache. `None` when
/// persistence is disabled or the write failed.
pub fn save_tuning_cache() -> Option<PathBuf> {
    let path = tuning_cache_path()?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).ok()?;
    }
    std::fs::write(&path, mahbot_rlx_gpu_dispatch::dispatch::save_overrides()).ok()?;
    Some(path)
}

#[cfg(test)]
mod tests {
    use mahbot_rlx_gpu_dispatch::dispatch::{Choice, WgpuMatmul};

    /// The two enums must map onto each other exactly. A variant added on one
    /// side without the other would silently become a *different* kernel.
    #[test]
    fn dispatch_variant_mapping_round_trips() {
        use crate::backend::{matmul_compute_from_dispatch, matmul_compute_to_dispatch};
        for d in mahbot_rlx_gpu_dispatch::dispatch::WGPU_MATMUL_VARIANTS {
            assert_eq!(
                matmul_compute_to_dispatch(matmul_compute_from_dispatch(*d)),
                *d,
                "round-trip {d:?}"
            );
        }
    }

    /// wgpu adapter names carry spaces and vendor punctuation, and the cache
    /// format is tab-separated — a tab in the arch key would split a record and
    /// silently drop the tuning it encodes.
    #[test]
    fn arch_key_survives_the_cache_format() {
        let arch = mahbot_rlx_gpu_dispatch::dispatch::GpuArch::wgpu("Metal", "Apple M4 Pro");
        let w = mahbot_rlx_gpu_dispatch::dispatch::Workload::Matmul {
            m: 1,
            k: 4096,
            n: 4096,
        };
        mahbot_rlx_gpu_dispatch::dispatch::clear_overrides();
        mahbot_rlx_gpu_dispatch::dispatch::set_override(
            w.key(&arch),
            Choice::WgpuMatmul(WgpuMatmul::CoopF32),
        )
        .expect("legal override");
        let text = mahbot_rlx_gpu_dispatch::dispatch::save_overrides();
        mahbot_rlx_gpu_dispatch::dispatch::clear_overrides();
        let report = mahbot_rlx_gpu_dispatch::dispatch::load_overrides(&text);
        assert_eq!(report.applied, 1, "arch key did not survive a round-trip");
        assert_eq!(
            mahbot_rlx_gpu_dispatch::dispatch::resolve(&arch, &w),
            Choice::WgpuMatmul(WgpuMatmul::CoopF32)
        );
        mahbot_rlx_gpu_dispatch::dispatch::clear_overrides();
    }

    /// Two adapters on different wgpu backends must not share tuning — Metal and
    /// Vulkan reach different matmul kernels with different eligibility.
    #[test]
    fn backend_is_part_of_the_key() {
        let metal = mahbot_rlx_gpu_dispatch::dispatch::GpuArch::wgpu("Metal", "Apple M4 Pro");
        let vulkan = mahbot_rlx_gpu_dispatch::dispatch::GpuArch::wgpu("Vulkan", "Apple M4 Pro");
        assert_ne!(metal, vulkan);
    }
}
