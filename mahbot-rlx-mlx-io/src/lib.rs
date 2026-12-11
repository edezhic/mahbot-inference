// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! MLX affine / mxfp quant math.
//!
//! Leaf crate: it must not depend on runtime or backend crates, only on
//! [`mahbot_rlx_ir`] and host crates.

mod dequant;

pub use dequant::{
    QuantizedLayer, dequant_affine_f32, dequant_matmul_affine, dequant_matmul_mxfp4,
    dequant_matvec_affine, dequant_matvec_mxfp4, dequant_mxfp4_f32, dequant_mxfp4_weights_f32,
    dequant_mxfp8_f32, grouped_matmul_mxfp4_bt, mxfp4_scale_e8m0_to_f32, pack_factor,
    validate_dequant_matmul_dims,
};
