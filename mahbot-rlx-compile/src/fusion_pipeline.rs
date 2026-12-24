// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Centralized fusion pass pipeline.
//!
//! [`fusion_passes_for_supported`] selects passes from a backend's
//! [`mahbot_rlx_ir::OpKind`] claim set so fusion never emits fused ops the backend
//! cannot lower.

use mahbot_rlx_ir::OpKind;

use crate::DeadCodeElimination;
use mahbot_rlx_fusion::fusion::{
    FuseConvAffineAct, FuseConvBiasAct, FuseGatedResidual, FuseMatMulBiasAct, FuseResidualLN,
    FuseResidualRmsNorm, FuseRmsNormReshape, FuseSharedInputMatMul, FuseSwiGLU,
    FuseSwiGLUDualMatmul,
};
use mahbot_rlx_fusion::pass::Pass;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FusionOptions {
    pub skip_fusion: bool,
    pub disable_conv_bias_act_fusion: bool,
    pub no_weight_concat: bool,
}

impl FusionOptions {
    pub fn merge_env(mut self) -> Self {
        if mahbot_rlx_ir::env::flag("RLX_DISABLE_CONV_BIAS_ACT_FUSION") {
            self.disable_conv_bias_act_fusion = true;
        }
        self
    }
}

#[inline]
pub fn supports_op(supported: &[OpKind], kind: OpKind) -> bool {
    supported.is_empty() || supported.contains(&kind)
}

/// The ordered fusion passes allowed for `supported`.
pub fn fusion_passes_for_supported(
    supported: &[OpKind],
    opts: FusionOptions,
) -> Vec<&'static dyn Pass> {
    if opts.skip_fusion {
        return Vec::new();
    }

    let mut passes: Vec<&'static dyn Pass> = Vec::new();

    if supports_op(supported, OpKind::FusedMatMulBiasAct)
        && !mahbot_rlx_ir::env::flag("RLX_DISABLE_MATMUL_BIAS_FUSION")
    {
        passes.push(&FuseMatMulBiasAct);
    }
    if supports_op(supported, OpKind::FusedConvBiasAct) && !opts.disable_conv_bias_act_fusion {
        passes.push(&FuseConvBiasAct);
        passes.push(&FuseConvAffineAct);
    }
    if !mahbot_rlx_ir::env::flag("RLX_DISABLE_RESIDUAL_LN_FUSION")
        && supports_op(supported, OpKind::FusedResidualLN)
    {
        passes.push(&FuseResidualLN);
    }
    if supports_op(supported, OpKind::FusedResidualRmsNorm) {
        passes.push(&FuseResidualRmsNorm);
    }
    // `RLX_DISABLE_GATED_RESIDUAL_FUSION=1` keeps the gated residual decomposed.
    if supports_op(supported, OpKind::GatedResidual)
        && !mahbot_rlx_ir::env::flag("RLX_DISABLE_GATED_RESIDUAL_FUSION")
    {
        passes.push(&FuseGatedResidual);
    }
    passes.push(&FuseRmsNormReshape);

    let no_weight_concat =
        opts.no_weight_concat || mahbot_rlx_ir::env::flag("RLX_NO_WEIGHT_CONCAT_FUSION");
    if supports_op(supported, OpKind::FusedSwiGLU) && !no_weight_concat {
        passes.push(&FuseSwiGLUDualMatmul);
    }
    if supports_op(supported, OpKind::MatMul)
        && !mahbot_rlx_ir::env::flag("RLX_NO_SHARED_INPUT_MATMUL")
        && !no_weight_concat
    {
        passes.push(&FuseSharedInputMatMul);
    }
    if supports_op(supported, OpKind::FusedSwiGLU) {
        passes.push(&FuseSwiGLU);
    }

    finish_pipeline(passes)
}

pub(crate) const DEFAULT_SUPPORTED: &[OpKind] = {
    use OpKind::*;
    &[
        MatMul,
        FusedSwiGLU,
        FusedMatMulBiasAct,
        FusedConvBiasAct,
        FusedResidualLN,
        FusedResidualRmsNorm,
        GatedResidual,
    ]
};

fn finish_pipeline(mut passes: Vec<&'static dyn Pass>) -> Vec<&'static dyn Pass> {
    passes.push(&DeadCodeElimination);
    passes
}
