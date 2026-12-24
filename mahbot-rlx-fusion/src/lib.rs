// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! MIR fusion passes and fused-op decomposition.

pub mod analysis;
pub mod fk_fusion;
pub mod fk_graphs;
pub mod fusion;
pub mod fusion_report;
pub mod graph_rewrite;
pub mod limits;
pub mod lower_kv_append;
pub mod lower_pad;
pub mod lower_reduce_axes;
pub mod lower_softmax;
pub mod lower_structural;
pub mod pass;
pub mod region_kernel;
pub mod rewriter;
pub mod unfuse;

pub use fk_fusion::{DecomposeFusionRegions, FuseBatchPreprocess, MarkBatchSliceRegions};
pub use fk_graphs::nchw;
pub use fusion::{
    FuseConvAffineAct, FuseConvBiasAct, FuseGatedResidual, FuseMatMulBiasAct, FuseResidualLN,
    FuseResidualRmsNorm, FuseRmsNormReshape, FuseSharedInputMatMul, FuseSwiGLU,
    FuseSwiGLUDualMatmul, MarkElementwiseRegions, UnfuseElementwiseRegions,
    clip_elementwise_regions, fusible_conv_activation,
};
pub use fusion_report::{FusionReport, MissReason, MissedFusion};
pub use limits::{FusionLimits, active_fusion_limits, with_fusion_limits};
pub use lower_pad::{LowerPad, lower_pad};
pub use lower_reduce_axes::LowerNonLastAxisReduce;
pub use lower_softmax::{LowerSoftmaxAxis, lower_softmax};
pub use lower_structural::LowerStructural;
pub use pass::{
    Pass, register_ir_pass, registered_ir_passes, run_passes, run_registered_ir_passes,
};
pub use region_kernel::with_region_kernel_activation_subs;
pub use unfuse::{inline_unfused_op, unfuse_fused_ops};
