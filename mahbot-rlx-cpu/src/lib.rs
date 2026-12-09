// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! RLX CPU backend — executes optimized IR graphs on CPU.
//!
//! Takes a fused + memory-planned IR graph and executes it using:
//! - BLAS (Accelerate/MKL/OpenBLAS) for matmul
//! - NEON/AVX SIMD kernels for element-wise ops
//! - Persistent Rayon thread pool for parallelism
//! - Arena allocator for zero per-call allocation

/// `neon_or!({ native }, { portable })`: the NEON block on aarch64 unless
/// `config::portable()`, the portable block otherwise (and on every other
/// target, where the NEON block is not compiled at all).
macro_rules! neon_or {
    ($native:block, $portable:block) => {{
        #[cfg(rlx_cpu_neon)]
        {
            if !$crate::config::portable() $native else $portable
        }
        #[cfg(not(rlx_cpu_neon))]
        $portable
    }};
}

pub mod arena;
#[cfg(test)]
mod asm_check;
mod avx2_mirror;
pub mod blas;
pub mod shared_params;
/// Accurate vectorized f32 exp / log / tanh (the `mahbot-rlx-fastmath` crate).
pub use mahbot_rlx_fastmath as fastmath;
pub mod config;
pub mod conv_bwd;
pub mod conv_fwd;
pub mod cost;
pub mod dequant_cache;
pub mod expand;
// F64 RmsNorm/LayerNorm/Softmax/Rope/Attention for graphs promoted to F64
pub mod f64_kernels;
pub use expand::{NO_THUNK_ARM, expand_cpu_nop_fused, prepare_graph_for_thunks};
pub mod gdn;
mod gguf_activation;
mod gguf_m1;
pub mod gguf_matmul;
mod gguf_q6k;
mod gguf_q8_0;
pub mod gguf_scheme;
mod gguf_tiled;
pub mod routing;
pub use gguf_scheme::quant_scheme_for_ggml;
pub mod im2col;
pub mod int_storage;
pub mod intrinsics;
pub mod kernels;
pub mod moe_residency;
pub mod moe_topk_capture;
pub mod naive;
pub mod onnx_control_flow;
pub mod onnx_indexing;
pub mod onnx_ref;
pub mod op_registry;
pub mod supported_ops;
pub use supported_ops::SUPPORTED_OPS;
pub mod pool;
pub mod thunk;
pub mod vmath;
