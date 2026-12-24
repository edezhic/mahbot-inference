// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Centralized fusion pass pipelines per backend target.
//!
//! [`fusion_passes_for_supported`] selects passes from a backend's
//! [`mahbot_rlx_ir::OpKind`] claim set so fusion never emits fused ops the target
//! cannot lower.

use mahbot_rlx_ir::OpKind;

use crate::DeadCodeElimination;
use mahbot_rlx_fusion::fk_fusion::{
    DecomposeFusionRegions, FuseBatchPreprocess, MarkBatchSliceRegions,
};
use mahbot_rlx_fusion::fusion::{
    FuseConvAffineAct, FuseConvBiasAct, FuseGatedResidual, FuseMatMulBiasAct, FuseResidualLN,
    FuseResidualRmsNorm, FuseRmsNormReshape, FuseSharedInputMatMul, FuseSwiGLU,
    FuseSwiGLUDualMatmul, MarkElementwiseRegions, UnfuseElementwiseRegions,
};
use mahbot_rlx_fusion::limits::{FusionLimits, with_fusion_limits};
use mahbot_rlx_fusion::pass::{Pass, run_passes};
use mahbot_rlx_ir::Graph;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusionTarget {
    Cpu,
    Wgpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FusionOptions {
    pub skip_fusion: bool,
    /// Only mark element-wise chains, no pattern fusions: for graphs whose matmuls
    /// must stay as built (packed GGUF `DequantMatMul`).
    pub elementwise_only: bool,
    pub unfuse_elementwise_regions: bool,
    pub keep_elementwise_regions: bool,
    pub decompose_fusion_regions: bool,
    pub fk_fusion: bool,
    pub fuse_batch_preprocess: bool,
    pub native_fk_regions: bool,
    /// Activation codes (`activation_sub` numbering) the region kernel accepts;
    /// filled from the device, never an env knob.
    pub region_kernel_activation_subs: Option<&'static [u32]>,
    pub fusion_limits: FusionLimits,
    pub disable_conv_bias_act_fusion: bool,
    pub no_weight_concat: bool,
}

impl Default for FusionOptions {
    fn default() -> Self {
        Self {
            skip_fusion: false,
            elementwise_only: false,
            unfuse_elementwise_regions: false,
            keep_elementwise_regions: false,
            decompose_fusion_regions: false,
            fk_fusion: true,
            fuse_batch_preprocess: true,
            native_fk_regions: false,
            region_kernel_activation_subs: None,
            fusion_limits: FusionLimits::default(),
            disable_conv_bias_act_fusion: false,
            no_weight_concat: false,
        }
    }
}

impl FusionOptions {
    pub fn merge_env(mut self) -> Self {
        if mahbot_rlx_ir::env::flag("RLX_KEEP_ELEMENTWISE_REGIONS") {
            self.keep_elementwise_regions = true;
        }
        if mahbot_rlx_ir::env::flag("RLX_DECOMPOSE_FUSION_REGIONS") {
            self.decompose_fusion_regions = true;
        }
        if mahbot_rlx_ir::env::flag("RLX_NO_FK_FUSION") {
            self.fk_fusion = false;
        }
        if !mahbot_rlx_ir::env::is_unset("RLX_FUSE_BATCH_PREPROCESS") {
            self.fuse_batch_preprocess = mahbot_rlx_ir::env::flag("RLX_FUSE_BATCH_PREPROCESS");
        }
        if mahbot_rlx_ir::env::flag("RLX_NATIVE_FK_REGIONS") {
            self.native_fk_regions = true;
        }
        if mahbot_rlx_ir::env::flag("RLX_NO_NATIVE_FK_REGIONS") {
            self.native_fk_regions = false;
        }
        if mahbot_rlx_ir::env::flag("RLX_DISABLE_CONV_BIAS_ACT_FUSION") {
            self.disable_conv_bias_act_fusion = true;
        }
        self
    }

    /// GPU-class targets keep native FKL regions unless opted out.
    pub fn apply_native_fk_defaults(mut self, target: FusionTarget) -> Self {
        if mahbot_rlx_ir::env::flag("RLX_NO_NATIVE_FK_REGIONS") {
            self.native_fk_regions = false;
            return self;
        }
        if self.native_fk_regions || mahbot_rlx_ir::env::flag("RLX_NATIVE_FK_REGIONS") {
            self.native_fk_regions = true;
            return self;
        }
        if matches!(target, FusionTarget::Wgpu) {
            self.native_fk_regions = true;
        }
        self
    }

    pub fn for_cpu() -> Self {
        Self {
            unfuse_elementwise_regions: true,
            fusion_limits: FusionLimits::UNBOUNDED,
            ..Self::default()
        }
    }

    pub fn for_wgpu() -> Self {
        let keep = mahbot_rlx_ir::env::flag("RLX_KEEP_ELEMENTWISE_REGIONS");
        Self {
            unfuse_elementwise_regions: !keep,
            keep_elementwise_regions: keep,
            ..Self::default()
        }
    }
}

/// The limits a compile should run with: the target's caps, clamped by what a
/// surviving region can express. The clamp is load-bearing — `UNBOUNDED` is only
/// safe while regions are unfused straight afterwards, and CPU's region
/// interpreter indexes a fixed `[0f32; 32]` scratch by chain step.
pub fn resolve_fusion_limits(target: FusionTarget, opts: &FusionOptions) -> FusionLimits {
    let mut limits = if opts.fusion_limits == FusionLimits::default() {
        fusion_limits_for_target(target)
    } else {
        opts.fusion_limits
    };
    if !opts.unfuse_elementwise_regions {
        let native = FusionLimits::GPU_NATIVE;
        limits.max_elementwise_steps = limits
            .max_elementwise_steps
            .min(native.max_elementwise_steps);
        limits.max_elementwise_inputs = limits
            .max_elementwise_inputs
            .min(native.max_elementwise_inputs);
    }
    limits
}

pub fn fusion_limits_for_target(target: FusionTarget) -> FusionLimits {
    match target {
        FusionTarget::Cpu => FusionLimits::UNBOUNDED,
        FusionTarget::Wgpu => FusionLimits::GPU_NATIVE,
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
    target: FusionTarget,
) -> Vec<&'static dyn Pass> {
    let opts = opts.apply_native_fk_defaults(target);
    if opts.skip_fusion {
        return Vec::new();
    }
    if opts.elementwise_only {
        let mut passes: Vec<&'static dyn Pass> = Vec::new();
        if supports_op(supported, OpKind::ElementwiseRegion) && !opts.unfuse_elementwise_regions {
            passes.push(&MarkElementwiseRegions);
        }
        return finish_pipeline(passes);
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

    let keep_regions =
        supports_op(supported, OpKind::ElementwiseRegion) && !opts.unfuse_elementwise_regions;
    if keep_regions {
        passes.push(&MarkElementwiseRegions);
    }
    if opts.fk_fusion {
        passes.push(&MarkBatchSliceRegions);
        if opts.fuse_batch_preprocess {
            passes.push(&FuseBatchPreprocess);
        }
    }
    let keep_native_fk =
        opts.native_fk_regions && supports_op(supported, OpKind::BatchElementwiseRegion);
    if opts.decompose_fusion_regions || !keep_native_fk {
        passes.push(&DecomposeFusionRegions);
    }
    if !keep_regions {
        let unfuse = if matches!(target, FusionTarget::Cpu) {
            &UnfuseElementwiseRegions::FOR_CPU
        } else {
            &UnfuseElementwiseRegions::FOR_GPU
        };
        passes.push(unfuse);
    }

    finish_pipeline(passes)
}

pub(crate) const DEFAULT_SUPPORTED: &[OpKind] = {
    use OpKind::*;
    &[
        MatMul,
        ElementwiseRegion,
        BatchElementwiseRegion,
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

/// Run the fusion pipeline for `target` on a MIR graph (IO-gated passes included).
pub fn run_fusion_pipeline(
    graph: Graph,
    target: FusionTarget,
    supported: &[OpKind],
    opts: FusionOptions,
) -> Graph {
    let mut opts = opts.apply_native_fk_defaults(target);
    opts.fusion_limits = resolve_fusion_limits(target, &opts);
    let limits = opts.fusion_limits;
    let region_kernel_activation_subs = opts.region_kernel_activation_subs;
    let passes = fusion_passes_for_supported(supported, opts, target);
    with_fusion_limits(limits, || {
        mahbot_rlx_fusion::with_region_kernel_activation_subs(region_kernel_activation_subs, || {
            run_passes(graph, &passes, false)
        })
    })
}

impl FusionOptions {
    pub fn for_target(target: FusionTarget) -> Self {
        match target {
            FusionTarget::Cpu => Self::for_cpu(),
            FusionTarget::Wgpu => Self::for_wgpu(),
        }
    }
}
