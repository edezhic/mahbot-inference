// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Cost model — estimates execution time for kernel dispatch decisions.

/// Hardware model — platform-calibrated constants, nothing probed at runtime.
pub struct HwModel {
    /// NEON throughput: FLOP/s for element-wise (FMA chains)
    pub neon_flops: f64,
    /// BLAS throughput: FLOP/s for sgemm (AMX or optimized NEON)
    pub blas_flops: f64,
    /// BLAS call overhead in nanoseconds (function call + AMX sync)
    pub blas_overhead_ns: f64,
}

impl HwModel {
    /// The constants for this target: chosen by `cfg`, nothing measured.
    pub fn platform() -> Self {
        #[cfg(all(rlx_cpu_neon, target_vendor = "apple"))]
        if !crate::config::portable() {
            return HwModel {
                neon_flops: 72e9,        // ~72 GFLOP/s NEON FMA throughput (M4 Pro P-core)
                blas_flops: 1000e9,      // ~1 TFLOP/s AMX peak (effective varies with tile fill)
                blas_overhead_ns: 500.0, // ~0.5µs per cblas_sgemm call
            };
        }
        HwModel {
            neon_flops: 32e9,
            blas_flops: 200e9,
            blas_overhead_ns: 300.0,
        }
    }

    // ── Dispatch decisions ──────────────────────────────────────────

    /// Should we use NEON sgemm instead of BLAS for this matrix multiply? Returns true when BLAS overhead
    /// dominates the compute.
    pub fn prefer_neon_sgemm(&self, m: usize, k: usize, n: usize) -> bool {
        if mahbot_rlx_ir::reproducible::reproducible() {
            return false;
        }
        let flops = 2.0 * m as f64 * k as f64 * n as f64;
        let blas_time = flops / self.blas_flops + self.blas_overhead_ns * 1e-9;
        let neon_time = flops / self.neon_flops;
        neon_time < blas_time
    }
}

/// Global hardware model singleton.
pub fn hw_model() -> &'static HwModel {
    use std::sync::OnceLock;
    static MODEL: OnceLock<HwModel> = OnceLock::new();
    MODEL.get_or_init(HwModel::platform)
}
