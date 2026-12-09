// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Centralized fusion pass pipelines per backend target.
//!
//! [`fusion_passes_for_supported`] selects passes from a backend's
//! [`mahbot_rlx_ir::OpKind`] claim set so fusion never emits fused ops the
//! target cannot lower. [`fusion_passes`] keeps the legacy
//! [`FusionTarget`] entry point and delegates to the same selector.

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

/// Compile target that selects a fusion pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusionTarget {
    Cpu,
    Wgpu,
}

/// Per-target fusion toggles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FusionOptions {
    /// Skip all pattern fusions.
    pub skip_fusion: bool,
    /// Only fuse element-wise chains (`MarkElementwiseRegions`) — none of the
    /// pattern fusions that rewrite matmuls and norms. For graphs whose
    /// matmuls must stay as built (packed GGUF `DequantMatMul`), which used to
    /// get `skip_fusion` and with it hundreds of separate tiny dispatches.
    pub elementwise_only: bool,
    /// Break `ElementwiseRegion` back into primitives after marking.
    pub unfuse_elementwise_regions: bool,
    /// Keep fused `ElementwiseRegion` through lowering (env: `RLX_KEEP_ELEMENTWISE_REGIONS`).
    pub keep_elementwise_regions: bool,
    /// Decompose FKL-style transform / batch regions before backend lowering.
    pub decompose_fusion_regions: bool,
    /// Run FKL passes (`MarkTransformRegions`, prologue, batch). Env: `RLX_NO_FK_FUSION=1` disables.
    pub fk_fusion: bool,
    /// Fold `ResizeNearest2x` into `ElementwiseRegion` prologue. Env: `RLX_FUSE_REGION_PROLOGUE=0` disables.
    pub fuse_region_prologue: bool,
    /// Merge parallel region slices into `BatchElementwiseRegion`. Env: `RLX_FUSE_BATCH_PREPROCESS=0` disables.
    pub fuse_batch_preprocess: bool,
    /// Keep `TransformRegion` / `BatchElementwiseRegion` in MIR for native lowering. Env: `RLX_NATIVE_FK_REGIONS=1`.
    pub native_fk_regions: bool,
    /// Activation codes the region kernel that will run this compile's regions has an
    /// arm for (`activation_sub` numbering), or `None` for no kernel-keyed judgement.
    /// Not an environment knob: it is filled from the *device*
    /// (`mahbot_rlx_runtime::stages::region_kernel_activation_subs_for`), because it is keyed to
    /// a kernel and a `FusionTarget` cannot tell that kernel's labels from its
    /// bucket-mates.
    pub region_kernel_activation_subs: Option<&'static [u32]>,
    /// Caps for fused elementwise chains (encoder / scratch limits).
    pub fusion_limits: FusionLimits,
    /// Skip Conv+Bias+Act fusion (`RLX_DISABLE_CONV_BIAS_ACT_FUSION`).
    pub disable_conv_bias_act_fusion: bool,
    /// Disable IO-gated peaks-only output selection (`RLX_NO_IO_PEAKS_OUTPUT`).
    pub no_io_peaks_output: bool,
    /// Skip the fusions that build a combined weight by concatenating weight
    /// params (QKV, gate/up): the matmuls read their weights in place. The
    /// combined weight is a second resident copy of most of a transformer's
    /// weights, so a model short of memory goes without it. Env:
    /// `RLX_NO_WEIGHT_CONCAT_FUSION`.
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
    /// Merge session options with compile-time env overrides.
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

    /// CPU executes element-wise chains as per-op thunks — mark then unfuse.
    pub fn for_cpu() -> Self {
        Self {
            unfuse_elementwise_regions: true,
            fusion_limits: FusionLimits::UNBOUNDED,
            ..Self::default()
        }
    }

    /// wgpu unfuses `ElementwiseRegion` by default. Kept regions are correct
    /// (`MarkElementwiseRegions` only admits scalar / trailing broadcasts, the
    /// ones its `gid % len` reads express), but on a compact conv net they
    /// removed 5 of 185 dispatches and no measurable time, so the default stays
    /// unfused; `RLX_KEEP_ELEMENTWISE_REGIONS` keeps them.
    pub fn for_wgpu() -> Self {
        let keep = mahbot_rlx_ir::env::flag("RLX_KEEP_ELEMENTWISE_REGIONS");
        Self {
            unfuse_elementwise_regions: !keep,
            keep_elementwise_regions: keep,
            ..Self::default()
        }
    }
}

/// The limits a compile should actually run with: the target's caps, bounded by
/// what a region implementation can express whenever regions will survive.
///
/// Both this crate's `fuse` entry point and `mahbot_rlx_runtime::stages::pipeline_for`
/// need this, and they used to each carry their own copy of the target-default
/// line. They drifted the moment a clamp was added to one of them — which is
/// the same failure mode as every other duplicated platform list in this tree,
/// so there is one function now.
///
/// **Why the clamp.** `UNBOUNDED` is only safe while regions are unfused again
/// straight afterwards, which is why CPU asks for it. When a region instead
/// survives to execution it has to be expressible, and CPU's region interpreter
/// carries a fixed `[0f32; 32]` scratch that it indexes by chain step:
///
/// ```text
/// panicked at mahbot-rlx-cpu/src/thunk/ops/elementwise.rs:
/// index out of bounds: the len is 32 but the index is 32
/// ```
///
/// Reachable today via `RLX_KEEP_ELEMENTWISE_REGIONS=1`, which removes the
/// unfuse for CPU and wgpu at once without touching their limits.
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

/// Elementwise-region caps for `target` (matches GPU kernel encoders).
pub fn fusion_limits_for_target(target: FusionTarget) -> FusionLimits {
    match target {
        FusionTarget::Cpu => FusionLimits::UNBOUNDED,
        FusionTarget::Wgpu => FusionLimits::GPU_NATIVE,
    }
}

/// True when `supported` is empty (no claim) or contains `kind`.
#[inline]
pub fn supports_op(supported: &[OpKind], kind: OpKind) -> bool {
    supported.is_empty() || supported.contains(&kind)
}

/// Return the ordered fusion passes allowed for `supported`.
///
/// When `supported` is empty every fusion pass runs (legacy "accept
/// all" backends). When non-empty, each pattern fusion pass is
/// included only if the backend claims the fused [`OpKind`] it
/// emits. Lowering passes (`LowerControlFlow`, `LowerDotGeneral`) and
/// `FuseRmsNormReshape` (topology-only) always run unless
/// `skip_fusion` is set.
pub fn fusion_passes_for_supported(
    supported: &[OpKind],
    opts: FusionOptions,
    target: FusionTarget,
) -> Vec<&'static dyn Pass> {
    let opts = opts.apply_native_fk_defaults(target);
    // A backend that runs `Op::While` keeps it (a loop at run time, unbounded
    // or not); the others unroll it.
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

    // ORDER: FuseMatMulBiasAct first, then FuseAttentionBlock. The block-level
    // pass matches the post-fusion shape
    //   FusedMatMulBiasAct(qkv) → narrow×3 → Attention → FusedMatMulBiasAct(out)
    // which is the pattern BERT-family encoders actually present after the
    // per-layer matmul+bias fusion has collapsed Q, K, V, and out projections.
    // `RLX_DISABLE_MATMUL_BIAS_FUSION=1` keeps `matmul → add(bias)` decomposed.
    // Ablation knob: a port can diverge from CPU at the op immediately *after*
    // such a pair, and there was no way to take the fusion out of the picture to
    // confirm it.
    if supports_op(supported, OpKind::FusedMatMulBiasAct)
        && mahbot_rlx_ir::env::var("RLX_DISABLE_MATMUL_BIAS_FUSION").as_deref() != Some("1")
    {
        passes.push(&FuseMatMulBiasAct);
    }
    // Conv + bias + activation → one fused conv-bias-activation. Only a backend
    // that claims `FusedConvBiasAct` runs it; the rest keep it decomposed.
    // `RLX_DISABLE_CONV_BIAS_ACT_FUSION=1` skips it (ablation / A-B benchmarking
    // vs the unfused conv+bias+act path). `FuseConvAffineAct` folds a
    // host-pre-folded BatchNorm affine (`conv→Mul→Add→relu`) into the same op.
    if supports_op(supported, OpKind::FusedConvBiasAct) && !opts.disable_conv_bias_act_fusion {
        passes.push(&FuseConvBiasAct);
        passes.push(&FuseConvAffineAct);
    }
    // Block-level fusion: `Op::FusedAttentionBlock`, for a backend that claims
    // the op.
    if supports_op(supported, OpKind::FusedAttentionBlock) {
        passes.push(&FuseAttentionBlock);
    }
    // FuseResidualLN must run BEFORE FuseTransformerLayer: the layer-level
    // pass matches `FAB → FusedResidualLN → FMBA(GeLU) → FMBA → FusedResidualLN`
    // and needs the residual+LN ops already collapsed.
    // `RLX_DISABLE_RESIDUAL_LN_FUSION=1` keeps `residual + LayerNorm` apart.
    // The fused form *tees*: it writes both the normed output and the residual
    // sum, so it is the only op in these graphs that writes a slot it does not
    // own — worth being able to take out of the picture.
    if mahbot_rlx_ir::env::var("RLX_DISABLE_RESIDUAL_LN_FUSION").as_deref() != Some("1")
        && supports_op(supported, OpKind::FusedResidualLN)
    {
        passes.push(&FuseResidualLN);
    }
    if supports_op(supported, OpKind::FusedResidualRmsNorm) {
        passes.push(&FuseResidualRmsNorm);
    }
    // DiT adaLN-Zero / gated residual — after residual-LN so we don't
    // compete for Add→LN patterns; gated residual is independent.
    if supports_op(supported, OpKind::AdaLayerNorm) {
        passes.push(&FuseAdaLayerNorm);
    }
    // `RLX_DISABLE_GATED_RESIDUAL_FUSION=1` keeps the gated residual decomposed.
    // Ablation knob: it is one of the few fused ops with a distinct kernel per
    // backend, so it is a candidate whenever CPU disagrees with every
    // accelerator on an otherwise identical graph.
    if supports_op(supported, OpKind::GatedResidual)
        && mahbot_rlx_ir::env::var("RLX_DISABLE_GATED_RESIDUAL_FUSION").as_deref() != Some("1")
    {
        passes.push(&FuseGatedResidual);
    }
    passes.push(&FuseRmsNormReshape);

    // Layer-level fusion runs AFTER FuseResidualLN so it can match the
    // post-fusion shape `FAB → FusedResidualLN → FMBA(GeLU) → FMBA →
    // FusedResidualLN`. Opt-in via `RLX_ENABLE_FUSE_TRANSFORMER_LAYER`
    // because the perf win is uneven: wgpu un-fuses with no dispatch
    // reduction. The pass exists for a backend planning a monolithic
    // transformer-layer kernel.
    if mahbot_rlx_ir::env::flag("RLX_ENABLE_FUSE_TRANSFORMER_LAYER")
        && supports_op(supported, OpKind::FusedTransformerLayer)
        && supports_op(supported, OpKind::FusedAttentionBlock)
    {
        passes.push(&FuseTransformerLayer);
    }

    // Option B (`RLX_NO_WEIGHT_CONCAT_FUSION`): skip the two fusions that build a
    // combined weight via a runtime `concat` of the individual weight params
    // (gate/up here, QKV below). For batch-1 decode that concat re-copies ~1.18GB
    // of CONSTANT weights every token (≈2× the weight bandwidth) — reading the
    // weights in place (separate matmuls) is faster. The activation-only
    // `FuseSwiGLU` (silu·mul) still runs.
    let no_weight_concat =
        opts.no_weight_concat || mahbot_rlx_ir::env::flag("RLX_NO_WEIGHT_CONCAT_FUSION");
    if supports_op(supported, OpKind::FusedSwiGLU) && !no_weight_concat {
        passes.push(&FuseSwiGLUDualMatmul);
    }
    // Fold `add(skip, matmul)` residuals into the matmul store. No backend
    // claims the op today, so the pass never runs and the plain MatMul + Add
    // stays.
    if supports_op(supported, OpKind::FusedMatMulResidual) {
        passes.push(&FuseMatMulResidual);
    }
    // Opt out: `RLX_NO_SHARED_INPUT_MATMUL=1` (debug / parity vs unfused AdaLN)
    // or `RLX_NO_WEIGHT_CONCAT_FUSION=1` (Option B — read QKV weights in place).
    if supports_op(supported, OpKind::MatMul)
        && !mahbot_rlx_ir::env::flag("RLX_NO_SHARED_INPUT_MATMUL")
        && !no_weight_concat
    {
        passes.push(&FuseSharedInputMatMul);
    }
    if supports_op(supported, OpKind::FusedSwiGLU) {
        passes.push(&FuseSwiGLU);
    }

    // Mark eligible element-wise chains only when the backend keeps regions.
    // CPU unfuses immediately afterward — marking first duplicates the full
    // graph for no benefit.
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

/// FKL passes to run after [`MarkElementwiseRegions`].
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

/// IO gate decision for a rewrite on `target` (convenience for compile passes / model crates).
pub fn should_fuse_with_target(
    target: FusionTarget,
    before: &crate::fusion_benefit::GraphIoProfile,
    after: &crate::fusion_benefit::GraphIoProfile,
) -> bool {
    io_fusion_gate_for_target(target).should_fuse(before, after)
}

/// Phase 3 — IO-aware gate defaults for fusion rewrites on `target`.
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
    // CPU thunks execute element-wise chains per-op.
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

/// Every [`OpKind`] whose claim changes what [`fusion_passes_for_supported`]
/// builds. Two claim sets that agree on these kinds produce the same pass
/// list; `mahbot-rlx-runtime/tests/fusions_fire_on_model_blocks.rs` compares
/// [`supported_for_target`] with each registered backend's real claim on
/// exactly this set.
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

/// Per-target op claims used when a backend doesn't supply an explicit
/// `supported_ops` slice ([`fuse`], [`Fuse`], a bare [`CompilePipeline`]).
/// Must agree with each backend's `SUPPORTED_OPS` on [`FUSION_GATING_KINDS`];
/// `mahbot-rlx-runtime`'s `fusions_fire_on_model_blocks` checks it for every
/// backend compiled in. Only the gating kinds matter here — a claim on any
/// other kind changes nothing about fusion.
///
/// [`CompilePipeline`]: crate::CompilePipeline
pub fn supported_for_target(target: FusionTarget) -> &'static [OpKind] {
    use OpKind::*;
    // Claimed by every backend. `FusedMatMulResidual` is deliberately absent:
    // no backend claims it, so no pipeline runs that fusion.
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
///
/// The kernel-keyed region-activation judgement `opts` carries is installed here, not
/// merely carried: this is the second public entry point (`fuse` / `Fuse`), and without
/// the explicit install `with_fusion_target`'s default options would drop it.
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
    /// Canonical option set for a target, matching what each backend's
    /// compile path uses: CPU unfuses element-wise regions (it executes them
    /// as per-op thunks), wgpu unfuses them as `mahbot_rlx_runtime`'s
    /// `pipeline_for` does.
    /// This is the option set the one-call [`fuse`] / [`Fuse`] entries pick.
    pub fn for_target(target: FusionTarget) -> Self {
        match target {
            FusionTarget::Cpu => Self::for_cpu(),
            FusionTarget::Wgpu => Self::for_wgpu(),
        }
    }
}

/// One-call fusion: optimize `graph` for `target` with canonical defaults.
///
/// The ergonomic front door over [`run_fusion_pipeline`]. Callers no longer
/// assemble the supported-op table or pick a per-target [`FusionOptions`] —
/// both easy to get wrong. Exactly equivalent to:
///
/// ```ignore
/// run_fusion_pipeline(
///     graph, target,
///     supported_for_target(target),
///     FusionOptions::for_target(target),
/// )
/// ```
///
/// `Op::Input` / `Op::Param` leaves survive fusion, so recover handles into
/// the rewritten graph by name with [`mahbot_rlx_ir::Graph::node_id_by_name`];
/// outputs stay positionally stable in `graph.outputs`. For custom limits,
/// skip-fusion, or a change report, use the [`Fuse`] builder.
pub fn fuse(graph: Graph, target: FusionTarget) -> Graph {
    Fuse::new(target).run(graph)
}

/// Fluent fusion builder. `Fuse::new(target)` starts from the canonical
/// [`FusionOptions::for_target`] defaults; setters override individual toggles
/// before [`run`](Self::run) / [`run_with_report`](Self::run_with_report).
///
/// ```ignore
/// let (fused, report) = Fuse::new(FusionTarget::Cpu)
///     .limits(FusionLimits::UNBOUNDED)
///     .run_with_report(graph);
/// eprintln!("{}", report.summary_line());
/// ```
#[derive(Debug, Clone)]
pub struct Fuse {
    target: FusionTarget,
    options: FusionOptions,
}

impl Fuse {
    /// Start from the canonical defaults for `target`.
    pub fn new(target: FusionTarget) -> Self {
        Self {
            target,
            options: FusionOptions::for_target(target),
        }
    }

    /// Replace the whole option set.
    pub fn options(mut self, options: FusionOptions) -> Self {
        self.options = options;
        self
    }

    /// Override the element-wise fusion limits.
    pub fn limits(mut self, limits: FusionLimits) -> Self {
        self.options.fusion_limits = limits;
        self
    }

    /// Disable all pattern fusion (lowering legalization only).
    pub fn skip_fusion(mut self, skip: bool) -> Self {
        self.options.skip_fusion = skip;
        self
    }

    /// Layer compile-time env overrides (`RLX_*`) on top of the builder state.
    pub fn merge_env(mut self) -> Self {
        self.options = self.options.merge_env();
        self
    }

    /// Run the pipeline, returning the optimized graph.
    pub fn run(self, graph: Graph) -> Graph {
        run_fusion_pipeline(
            graph,
            self.target,
            supported_for_target(self.target),
            self.options,
        )
    }

    /// Run the pipeline and also return a [`FusionReport`] describing the
    /// before→after change (op/region deltas, fusions left on the table) for
    /// logging or assertions.
    ///
    /// [`FusionReport`]: mahbot_rlx_fusion::fusion_report::FusionReport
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

    /// Serializes every test that builds a pass list.
    ///
    /// `RLX_NO_NATIVE_FK_REGIONS` is a *process-global* env var that
    /// `apply_native_fk_defaults` reads for **every** target, and
    /// `wgpu_native_fk_region_pass_policy` sets it. Any test calling
    /// `fusion_passes` or `apply_native_fk_defaults` concurrently with that
    /// one sees `native_fk_regions = false` and fails on an assertion that
    /// has nothing to do with what it is testing. Hold this lock in any new
    /// test here that builds a pass list.
    static ENV_FK_TEST_LOCK: Mutex<()> = Mutex::new(());

    /// Take [`ENV_FK_TEST_LOCK`], ignoring poisoning.
    ///
    /// The mutex orders env-var access; it guards no invariant that a panicking
    /// test could leave broken. Unwrapping instead would turn one real failure
    /// into a cascade of `PoisonError` panics in every sibling test.
    fn env_fk_lock() -> std::sync::MutexGuard<'static, ()> {
        ENV_FK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The one-call `fuse` / `Fuse` API folds matmul+bias+act on CPU and keeps
    /// Input/Param leaves recoverable by name in the rewritten graph — the
    /// ergonomic contract callers rely on instead of threading a remap table.
    #[test]
    fn fuse_one_call_collapses_matmul_bias_act_and_keeps_handles() {
        use mahbot_rlx_ir::op::{Activation, BinaryOp};
        use mahbot_rlx_ir::{DType, Graph, Shape};

        let f = DType::F32;
        let mut g = Graph::new("mm_bias_act");
        let x = g.input("x", Shape::new(&[4, 8], f));
        let w = g.param("w", Shape::new(&[8, 16], f));
        let bias = g.param("bias", Shape::new(&[16], f));
        let mm = g.matmul(x, w, Shape::new(&[4, 16], f));
        let ba = g.binary(BinaryOp::Add, mm, bias, Shape::new(&[4, 16], f));
        let act = g.activation(Activation::Relu, ba, Shape::new(&[4, 16], f));
        g.set_outputs(vec![act]);
        let before = g.len();

        let (fused, report) = Fuse::new(FusionTarget::Cpu).run_with_report(g);

        assert!(
            fused.len() < before,
            "matmul+bias+relu should fuse on CPU: {before} -> {} ({})",
            fused.len(),
            report.summary_line()
        );
        // Leaves survive a fusion rewrite; handles recoverable by name.
        assert!(fused.input_id("x").is_some(), "input x lost after fusion");
        assert!(fused.param_id("w").is_some(), "param w lost after fusion");
        assert!(fused.param_id("bias").is_some(), "param bias lost");
        assert!(fused.node_id_by_name("w").is_some());
        // Outputs stay positionally stable.
        assert_eq!(fused.outputs.len(), 1);
    }

    #[test]
    fn cpu_pipeline_includes_attention_block() {
        let _lock = env_fk_lock();
        let passes = fusion_passes(FusionTarget::Cpu, FusionOptions::default());
        assert_eq!(
            passes.len(),
            22,
            "CPU claims While (LowerIf), conv-bias-act and Fft+WelchPeaks; no \
             mark_elementwise (unfuse-only backends skip mark)"
        );
        assert_eq!(passes[0].name(), "LowerIf");
        assert_eq!(passes[2].name(), "fuse_matmul_bias_act");
        assert_eq!(passes[5].name(), "fuse_attention_block");
        assert!(
            passes.iter().any(|p| p.name() == "fuse_region_prologue"),
            "default CPU pipeline should run FKL prologue fusion"
        );
        assert!(
            !passes
                .iter()
                .any(|p| p.name() == "mark_elementwise_regions"),
            "CPU unfuse backends should not mark elementwise regions before unfusing"
        );
        assert_eq!(passes.last().unwrap().name(), "dead_code_elimination");
    }

    #[test]
    fn wgpu_skip_fusion_only_lowers_dot() {
        let _lock = env_fk_lock();
        let passes = fusion_passes(
            FusionTarget::Wgpu,
            FusionOptions {
                skip_fusion: true,
                ..FusionOptions::default()
            },
        );
        assert_eq!(passes.len(), 2);
        // wgpu claims `Op::While` (a host loop), so it keeps loops: `LowerIf`.
        assert_eq!(passes[0].name(), "LowerIf");
        assert_eq!(passes[1].name(), "lower_dot_general");
    }

    #[test]
    fn elementwise_only_marks_regions_and_nothing_else() {
        let passes = fusion_passes_for_supported(
            supported_for_target(FusionTarget::Wgpu),
            FusionOptions {
                elementwise_only: true,
                ..FusionOptions::default()
            },
            FusionTarget::Wgpu,
        );
        let names: Vec<&str> = passes.iter().map(|p| p.name()).collect();
        assert!(
            names
                .iter()
                .any(|n| n.to_lowercase().contains("elementwise")),
            "{names:?}"
        );
        assert!(
            !names.iter().any(|n| n.to_lowercase().contains("matmul")
                || n.to_lowercase().contains("norm")
                || n.to_lowercase().contains("swiglu")),
            "{names:?}"
        );
    }

    #[test]
    fn wgpu_supported_ops_fuse_attention_block() {
        // `mahbot_rlx_wgpu::SUPPORTED_OPS` claims FusedAttentionBlock, and the
        // wgpu backend compiles with that claim set.
        let passes = fusion_passes_for_supported(
            supported_for_target(FusionTarget::Wgpu),
            FusionOptions::default(),
            FusionTarget::Wgpu,
        );
        assert!(
            passes.iter().any(|p| p.name() == "fuse_attention_block"),
            "wgpu should run FuseAttentionBlock"
        );
        assert!(
            passes.iter().any(|p| p.name() == "fuse_matmul_bias_act"),
            "wgpu should fuse matmul+bias+act"
        );
    }

    #[test]
    fn cpu_unfuses_elementwise_regions() {
        let passes = fusion_passes_for_supported(
            supported_for_target(FusionTarget::Cpu),
            FusionOptions::for_cpu(),
            FusionTarget::Cpu,
        );
        assert!(
            passes
                .iter()
                .any(|p| p.name() == "unfuse_elementwise_regions")
        );
    }

    #[test]
    fn fk_passes_after_elementwise_includes_batch_fusion() {
        let _lock = env_fk_lock();
        let opts = FusionOptions::default().apply_native_fk_defaults(FusionTarget::Wgpu);
        let passes =
            fk_passes_after_elementwise_regions(supported_for_target(FusionTarget::Wgpu), opts);
        let names: Vec<_> = passes.iter().map(|p| p.name()).collect();
        assert!(names.contains(&"mark_batch_slice_regions"));
        assert!(names.contains(&"fuse_batch_preprocess"));
        assert!(
            !names.contains(&"decompose_fusion_regions"),
            "wgpu native FK defaults should keep batch/transform regions"
        );
    }

    #[test]
    fn wgpu_native_fk_region_pass_policy() {
        let _lock = env_fk_lock();
        let default_passes = fusion_passes(FusionTarget::Wgpu, FusionOptions::default());
        assert!(
            !default_passes
                .iter()
                .any(|p| p.name() == "decompose_fusion_regions"),
            "default wgpu pipeline keeps batch/transform regions via native_fk_defaults"
        );

        mahbot_rlx_ir::env::set("RLX_NO_NATIVE_FK_REGIONS", "1");
        let opt_out = fusion_passes(FusionTarget::Wgpu, FusionOptions::default());
        mahbot_rlx_ir::env::unset("RLX_NO_NATIVE_FK_REGIONS");
        assert!(
            opt_out
                .iter()
                .any(|p| p.name() == "decompose_fusion_regions"),
            "RLX_NO_NATIVE_FK_REGIONS should force decompose on wgpu"
        );
    }

    #[test]
    fn native_fk_regions_skips_decompose_on_wgpu() {
        let _lock = env_fk_lock();
        let passes = fusion_passes(
            FusionTarget::Wgpu,
            FusionOptions {
                native_fk_regions: true,
                decompose_fusion_regions: false,
                unfuse_elementwise_regions: false,
                ..FusionOptions::default()
            },
        );
        assert!(
            !passes
                .iter()
                .any(|p| p.name() == "decompose_fusion_regions"),
            "native_fk_regions should skip decompose when backend claims batch/transform ops"
        );
    }

    #[test]
    fn wgpu_keeps_elementwise_regions_when_requested() {
        let _lock = env_fk_lock();
        let passes = fusion_passes(
            FusionTarget::Wgpu,
            FusionOptions {
                keep_elementwise_regions: true,
                unfuse_elementwise_regions: false,
                ..FusionOptions::default()
            },
        );
        assert!(
            !passes
                .iter()
                .any(|p| p.name() == "unfuse_elementwise_regions"),
            "keep_elementwise_regions should skip unfuse pass"
        );
        assert!(
            passes.iter().any(|p| p.name() == "fuse_region_prologue"),
            "FKL prologue fusion should still run"
        );
    }

    #[test]
    fn wgpu_audio_ops_pipeline_includes_peaks_output_gate() {
        let mut supported = supported_for_target(FusionTarget::Wgpu).to_vec();
        supported.push(OpKind::Fft);
        supported.push(OpKind::WelchPeaks);
        let passes =
            fusion_passes_for_supported(&supported, FusionOptions::default(), FusionTarget::Wgpu);
        assert!(
            passes
                .iter()
                .any(|p| p.name() == "select_peaks_only_outputs"),
            "wgpu + Fft/WelchPeaks should run IO peaks-only output gate"
        );
    }

    #[test]
    fn should_fuse_with_target_matches_gate() {
        use crate::fusion_benefit::GraphIoProfile;
        let dense = GraphIoProfile {
            kernel_launches: 3,
            sync_points: 0,
            host_output_bytes: 33_554_432,
            device_traffic_bytes: 184_549_376,
        };
        let fused = GraphIoProfile {
            kernel_launches: 4,
            sync_points: 1,
            host_output_bytes: 1_048_576,
            device_traffic_bytes: 219_152_384,
        };
        assert!(should_fuse_with_target(FusionTarget::Cpu, &dense, &fused));
        assert!(!should_fuse_with_target(FusionTarget::Wgpu, &dense, &fused));
    }

    /// The kernel-keyed judgement reaches the passes from *this* entry point too.
    ///
    /// `with_fusion_target` installs `FusionOptions::default()`, so without the explicit
    /// install in [`run_fusion_pipeline`] a caller's `region_kernel_activation_subs` is
    /// silently dropped — `fuse` / `Fuse` would show a prologue region the real
    /// compile declines.
    #[test]
    fn run_fusion_pipeline_honours_the_region_kernel_activation_set() {
        use mahbot_rlx_ir::Op;
        use mahbot_rlx_ir::op::{Activation, RegionPrologue};

        /// `Activation::Relu`'s code in `activation_sub` numbering, and the only code
        /// the set below declares — `Round` stays out of it, so a `resize → Round` chain
        /// is no longer prologue-eligible.
        const RELU_SUB: u32 = 3;
        static RELU_ONLY: [u32; 1] = [RELU_SUB];
        assert_eq!(
            mahbot_rlx_ir::region_encode::activation_sub(Activation::Relu),
            RELU_SUB,
            "the set below must be keyed to `Relu`'s real code"
        );

        let _lock = env_fk_lock();
        let resize_round = || {
            mahbot_rlx_fusion::fk_graphs::resize_activation_graph(
                "resize_round",
                Activation::Round,
                1,
                3,
                8,
                8,
            )
        };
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
        let supported = supported_for_target(FusionTarget::Wgpu);
        let run = |subs| {
            run_fusion_pipeline(
                resize_round(),
                FusionTarget::Wgpu,
                supported,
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
            "with no set the same chain is still fused, so the assertion above is about \
             the judgement and not about the shape"
        );
    }
}
