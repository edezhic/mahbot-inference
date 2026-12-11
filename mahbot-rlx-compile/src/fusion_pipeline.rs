// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Centralized fusion pass pipelines per backend target.
//!
//! [`fusion_passes_for_supported`] selects passes from a backend's
//! [`mahbot_rlx_ir::OpKind`] claim set so fusion never emits fused ops the target
//! cannot lower; [`fusion_passes`] is the legacy [`FusionTarget`] entry.

use mahbot_rlx_ir::OpKind;

use crate::DeadCodeElimination;
use crate::io_output_gate::SelectPeaksOnlyOutputs;
use mahbot_rlx_fusion::control_flow::{LowerControlFlow, LowerIf};
use mahbot_rlx_fusion::fk_fusion::{
    DecomposeFusionRegions, FuseBatchPreprocess, FuseRegionPrologue, MarkBatchSliceRegions,
    MarkTransformRegions,
};
use mahbot_rlx_fusion::fusion::{
    FuseAdaLayerNorm, FuseAttentionBlock, FuseConvAffineAct, FuseConvBiasAct, FuseGatedResidual,
    FuseMatMulBiasAct, FuseMatMulResidual, FuseResidualLN, FuseResidualRmsNorm, FuseRmsNormReshape,
    FuseSharedInputMatMul, FuseSwiGLU, FuseSwiGLUDualMatmul, FuseTransformerLayer,
    MarkElementwiseRegions, UnfuseElementwiseRegions,
};
use mahbot_rlx_fusion::limits::{FusionLimits, with_fusion_limits};
use mahbot_rlx_fusion::lower_dot_general::LowerDotGeneral;
use mahbot_rlx_fusion::pass::{Pass, run_passes};
use mahbot_rlx_ir::Graph;

use crate::fusion_target::with_fusion_target;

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
    pub fuse_region_prologue: bool,
    pub fuse_batch_preprocess: bool,
    pub native_fk_regions: bool,
    /// Activation codes (`activation_sub` numbering) the region kernel this
    /// device, never an env knob: it is keyed to a kernel, not a target.
    pub region_kernel_activation_subs: Option<&'static [u32]>,
    pub fusion_limits: FusionLimits,
    pub disable_conv_bias_act_fusion: bool,
    /// Disable IO-gated peaks-only output selection (`RLX_NO_IO_PEAKS_OUTPUT`).
    pub no_io_peaks_output: bool,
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
            fuse_region_prologue: true,
            fuse_batch_preprocess: true,
            native_fk_regions: false,
            region_kernel_activation_subs: None,
            fusion_limits: FusionLimits::default(),
            disable_conv_bias_act_fusion: false,
            no_io_peaks_output: false,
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
        if !mahbot_rlx_ir::env::is_unset("RLX_FUSE_REGION_PROLOGUE") {
            self.fuse_region_prologue = mahbot_rlx_ir::env::flag("RLX_FUSE_REGION_PROLOGUE");
        }
        if !mahbot_rlx_ir::env::is_unset("RLX_FUSE_BATCH_PREPROCESS") {
            self.fuse_batch_preprocess = mahbot_rlx_ir::env::flag("RLX_FUSE_BATCH_PREPROCESS");
        }
        if mahbot_rlx_ir::env::flag("RLX_NATIVE_FK_REGIONS") {
            self.native_fk_regions = true;
        }
        if mahbot_rlx_ir::env_registry::flag("RLX_NO_NATIVE_FK_REGIONS") {
            self.native_fk_regions = false;
        }
        if mahbot_rlx_ir::env_registry::flag("RLX_DISABLE_CONV_BIAS_ACT_FUSION") {
            self.disable_conv_bias_act_fusion = true;
        }
        if mahbot_rlx_ir::env_registry::flag("RLX_NO_IO_PEAKS_OUTPUT") {
            self.no_io_peaks_output = true;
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
    let control: &'static dyn Pass = if supports_op(supported, OpKind::While) {
        &LowerIf
    } else {
        &LowerControlFlow
    };
    if opts.skip_fusion {
        return vec![control, &LowerDotGeneral];
    }
    if opts.elementwise_only {
        let mut passes: Vec<&'static dyn Pass> = vec![control, &LowerDotGeneral];
        if supports_op(supported, OpKind::ElementwiseRegion) && !opts.unfuse_elementwise_regions {
            passes.push(&MarkElementwiseRegions);
        }
        return finish_pipeline(passes);
    }

    let mut passes: Vec<&'static dyn Pass> = vec![control, &LowerDotGeneral];

    if supports_op(supported, OpKind::FusedMatMulBiasAct)
        && mahbot_rlx_ir::env::var("RLX_DISABLE_MATMUL_BIAS_FUSION").as_deref() != Some("1")
    {
        passes.push(&FuseMatMulBiasAct);
    }
    if supports_op(supported, OpKind::FusedConvBiasAct) && !opts.disable_conv_bias_act_fusion {
        passes.push(&FuseConvBiasAct);
        passes.push(&FuseConvAffineAct);
    }
    if supports_op(supported, OpKind::FusedAttentionBlock) {
        passes.push(&FuseAttentionBlock);
    }
    if mahbot_rlx_ir::env::var("RLX_DISABLE_RESIDUAL_LN_FUSION").as_deref() != Some("1")
        && supports_op(supported, OpKind::FusedResidualLN)
    {
        passes.push(&FuseResidualLN);
    }
    if supports_op(supported, OpKind::FusedResidualRmsNorm) {
        passes.push(&FuseResidualRmsNorm);
    }
    // DiT adaLN-Zero — after residual-LN so the two do not compete for Add→LN.
    if supports_op(supported, OpKind::AdaLayerNorm) {
        passes.push(&FuseAdaLayerNorm);
    }
    // `RLX_DISABLE_GATED_RESIDUAL_FUSION=1` keeps the gated residual decomposed.
    if supports_op(supported, OpKind::GatedResidual)
        && mahbot_rlx_ir::env::var("RLX_DISABLE_GATED_RESIDUAL_FUSION").as_deref() != Some("1")
    {
        passes.push(&FuseGatedResidual);
    }
    passes.push(&FuseRmsNormReshape);

    if mahbot_rlx_ir::env::flag("RLX_ENABLE_FUSE_TRANSFORMER_LAYER")
        && supports_op(supported, OpKind::FusedTransformerLayer)
        && supports_op(supported, OpKind::FusedAttentionBlock)
    {
        passes.push(&FuseTransformerLayer);
    }

    let no_weight_concat =
        opts.no_weight_concat || mahbot_rlx_ir::env::flag("RLX_NO_WEIGHT_CONCAT_FUSION");
    if supports_op(supported, OpKind::FusedSwiGLU) && !no_weight_concat {
        passes.push(&FuseSwiGLUDualMatmul);
    }
    // No backend claims `FusedMatMulResidual` today, so this never runs.
    if supports_op(supported, OpKind::FusedMatMulResidual) {
        passes.push(&FuseMatMulResidual);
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
        passes.push(&MarkTransformRegions);
        if opts.fuse_region_prologue {
            passes.push(&FuseRegionPrologue);
        }
        if opts.fuse_batch_preprocess {
            passes.push(&FuseBatchPreprocess);
        }
    }
    let backend_native_fk = supports_op(supported, OpKind::TransformRegion)
        && supports_op(supported, OpKind::BatchElementwiseRegion);
    let keep_native_fk = opts.native_fk_regions && backend_native_fk;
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

    if supports_op(supported, OpKind::Fft) && supports_op(supported, OpKind::WelchPeaks) {
        passes.push(&SelectPeaksOnlyOutputs);
    }

    finish_pipeline(passes)
}

pub fn fk_passes_after_elementwise_regions(
    supported: &[OpKind],
    opts: FusionOptions,
) -> Vec<&'static dyn Pass> {
    let mut passes: Vec<&'static dyn Pass> = Vec::new();
    if !opts.fk_fusion {
        let backend_native_fk = supports_op(supported, OpKind::TransformRegion)
            && supports_op(supported, OpKind::BatchElementwiseRegion);
        let keep_native_fk = opts.native_fk_regions && backend_native_fk;
        if opts.decompose_fusion_regions || !keep_native_fk {
            passes.push(&DecomposeFusionRegions);
        }
        return finish_pipeline(passes);
    }
    passes.push(&MarkBatchSliceRegions);
    passes.push(&MarkTransformRegions);
    if opts.fuse_region_prologue {
        passes.push(&FuseRegionPrologue);
    }
    if opts.fuse_batch_preprocess {
        passes.push(&FuseBatchPreprocess);
    }
    let backend_native_fk = supports_op(supported, OpKind::TransformRegion)
        && supports_op(supported, OpKind::BatchElementwiseRegion);
    let keep_native_fk = opts.native_fk_regions && backend_native_fk;
    if opts.decompose_fusion_regions || !keep_native_fk {
        passes.push(&DecomposeFusionRegions);
    }
    finish_pipeline(passes)
}

pub fn should_fuse_with_target(
    target: FusionTarget,
    before: &crate::fusion_benefit::GraphIoProfile,
    after: &crate::fusion_benefit::GraphIoProfile,
) -> bool {
    io_fusion_gate_for_target(target).should_fuse(before, after)
}

pub fn io_fusion_gate_for_target(target: FusionTarget) -> crate::fusion_benefit::IoFusionGate {
    use crate::fusion_benefit::IoFusionGate;
    match target {
        FusionTarget::Wgpu => IoFusionGate {
            dispatch_ns: 3_000.0,
            roundtrip_ns: 30_000.0,
            memory_bw: 100.0,
            host_readback_bw: 40.0,
            unified_memory: false,
            host_thunk_penalty_ns: 25_000_000.0,
            min_gain_ns: 10_000.0,
        },
        FusionTarget::Cpu => IoFusionGate {
            dispatch_ns: 50.0,
            roundtrip_ns: 0.0,
            memory_bw: 50.0,
            host_readback_bw: 50.0,
            unified_memory: true,
            host_thunk_penalty_ns: 0.0,
            min_gain_ns: 0.0,
        },
    }
}

/// Return the ordered fusion passes for `target`.
pub fn fusion_passes(target: FusionTarget, opts: FusionOptions) -> Vec<&'static dyn Pass> {
    let mut opts = opts;
    if !opts.keep_elementwise_regions
        && matches!(target, FusionTarget::Cpu)
        && !opts.unfuse_elementwise_regions
    {
        opts.unfuse_elementwise_regions = true;
    }
    if opts.fusion_limits == FusionLimits::default() {
        opts.fusion_limits = fusion_limits_for_target(target);
    }
    opts = opts.apply_native_fk_defaults(target);
    fusion_passes_for_supported(supported_for_target(target), opts, target)
}

pub const FUSION_GATING_KINDS: &[OpKind] = &[
    OpKind::MatMul,
    OpKind::ElementwiseRegion,
    OpKind::TransformRegion,
    OpKind::BatchElementwiseRegion,
    OpKind::FusedSwiGLU,
    OpKind::FusedMatMulBiasAct,
    OpKind::FusedMatMulResidual,
    OpKind::FusedConvBiasAct,
    OpKind::FusedResidualLN,
    OpKind::FusedResidualRmsNorm,
    OpKind::FusedAttentionBlock,
    OpKind::FusedTransformerLayer,
    OpKind::AdaLayerNorm,
    OpKind::GatedResidual,
    OpKind::Fft,
    OpKind::WelchPeaks,
    OpKind::While,
];

pub fn supported_for_target(target: FusionTarget) -> &'static [OpKind] {
    use OpKind::*;
    // `FusedMatMulResidual` is deliberately absent: no backend claims it.
    macro_rules! common {
        ($($extra:ident),*) => {
            &[
                MatMul,
                DotGeneral,
                ElementwiseRegion,
                TransformRegion,
                BatchElementwiseRegion,
                FusedSwiGLU,
                FusedMatMulBiasAct,
                FusedConvBiasAct,
                FusedResidualLN,
                FusedResidualRmsNorm,
                FusedAttentionBlock,
                FusedTransformerLayer,
                AdaLayerNorm,
                GatedResidual,
                Fft,
                WelchPeaks,
                While,
                $($extra),*
            ]
        };
    }
    match target {
        FusionTarget::Cpu => common!(),
        FusionTarget::Wgpu => common!(),
    }
}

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
    with_fusion_target(target, || {
        with_fusion_limits(limits, || {
            mahbot_rlx_fusion::with_region_kernel_activation_subs(
                region_kernel_activation_subs,
                || run_passes(graph, &passes, false),
            )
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

pub fn fuse(graph: Graph, target: FusionTarget) -> Graph {
    Fuse::new(target).run(graph)
}

#[derive(Debug, Clone)]
pub struct Fuse {
    target: FusionTarget,
    options: FusionOptions,
}

impl Fuse {
    pub fn new(target: FusionTarget) -> Self {
        Self {
            target,
            options: FusionOptions::for_target(target),
        }
    }

    pub fn options(mut self, options: FusionOptions) -> Self {
        self.options = options;
        self
    }

    pub fn limits(mut self, limits: FusionLimits) -> Self {
        self.options.fusion_limits = limits;
        self
    }

    pub fn skip_fusion(mut self, skip: bool) -> Self {
        self.options.skip_fusion = skip;
        self
    }

    pub fn merge_env(mut self) -> Self {
        self.options = self.options.merge_env();
        self
    }

    pub fn run(self, graph: Graph) -> Graph {
        run_fusion_pipeline(
            graph,
            self.target,
            supported_for_target(self.target),
            self.options,
        )
    }

    pub fn run_with_report(
        self,
        graph: Graph,
    ) -> (Graph, mahbot_rlx_fusion::fusion_report::FusionReport) {
        let before = graph.clone();
        let after = self.run(graph);
        let report = mahbot_rlx_fusion::fusion_report::FusionReport::analyze(&before, &after);
        (after, report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_FK_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn env_fk_lock() -> std::sync::MutexGuard<'static, ()> {
        ENV_FK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn run_fusion_pipeline_honours_the_region_kernel_activation_set() {
        use mahbot_rlx_ir::Op;
        use mahbot_rlx_ir::op::{Activation, RegionPrologue};

        const RELU_SUB: u32 = 3;
        static RELU_ONLY: [u32; 1] = [RELU_SUB];
        assert_eq!(
            mahbot_rlx_ir::region_encode::activation_sub(Activation::Relu),
            RELU_SUB
        );

        let _lock = env_fk_lock();
        let has_prologue_region = |g: &Graph| {
            g.nodes().iter().any(|n| {
                matches!(
                    n.op,
                    Op::ElementwiseRegion {
                        prologue: RegionPrologue::ResizeNearest2x,
                        ..
                    }
                )
            })
        };
        let run = |subs| {
            run_fusion_pipeline(
                mahbot_rlx_fusion::fk_graphs::resize_activation_graph(
                    "resize_round",
                    Activation::Round,
                    1,
                    3,
                    8,
                    8,
                ),
                FusionTarget::Wgpu,
                supported_for_target(FusionTarget::Wgpu),
                FusionOptions {
                    region_kernel_activation_subs: subs,
                    ..FusionOptions::for_target(FusionTarget::Wgpu)
                },
            )
        };

        assert!(
            !has_prologue_region(&run(Some(&RELU_ONLY))),
            "the set a caller passes must reach the passes through this entry point"
        );
        assert!(
            has_prologue_region(&run(None)),
            "with no set the same chain is still fused, so the assertion above is \
             about the judgement and not the shape"
        );
    }
}
