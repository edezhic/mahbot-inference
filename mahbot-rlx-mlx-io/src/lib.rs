// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! MLX affine / mxfp quant math.
//!
//! This is a leaf crate: it may depend on [`mahbot_rlx_ir`] and host crates
//! (`anyhow`, …) but **must not** depend on runtime or backend crates
//! (`mahbot-rlx-runtime`, `mahbot-rlx-cpu`, …). Backend crates may depend on
//! this one for shared host dequant (same posture as `mahbot-rlx-gguf`).
//!
//! What it provides:
//! - The affine / mxfp4 / mxfp8 dequant kernels used by
//!   [`mahbot_rlx_ir::Op::DequantMatMul`] with
//!   [`mahbot_rlx_ir::QuantScheme::MlxAffine`] / `MlxMxfp4` / `MlxMxfp8`.
//!   mlx-lm `nvfp4` maps to `MlxMxfp4` (same pack layout; typical
//!   `group_size=16` with FP8 E4M3 scales) — not GGUF/NVIDIA `Nvfp4Block`.

mod dequant;

pub use dequant::{
    QuantizedLayer, dequant_affine_f32, dequant_matmul_affine, dequant_matmul_mxfp4,
    dequant_matvec_affine, dequant_matvec_mxfp4, dequant_mxfp4_f32, dequant_mxfp4_weights_f32,
    dequant_mxfp8_f32, grouped_matmul_mxfp4_bt, mxfp4_scale_e8m0_to_f32, pack_factor,
    validate_dequant_matmul_dims,
};
