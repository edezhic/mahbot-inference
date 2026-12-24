// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! HIR → MIR → LIR compile pipeline: fusion orchestration, legalization,
//! memory planning, and diagnostics.

pub mod algebraic_simplify;
pub mod compiler;
pub mod const_fold;
pub mod cse;
pub mod dce;
pub mod decompose_f64;
pub mod emulate_format;
pub mod fusion_pipeline;
pub mod hardening;
pub mod inspect;
pub mod legalize;
pub mod legalize_broadcast;
pub mod lower_f64;
pub mod memory;
pub mod numeric_lint;
pub mod param_hoist;
pub mod param_specialize;
pub mod plan_check;
pub mod precision;
pub mod promote_f64;
pub mod refusal;
pub mod rewrite;
pub mod scaled_quant_insert;
pub mod simplify_transposes;

pub use algebraic_simplify::{AlgebraicSimplify, algebraic_simplify};
pub use compiler::{CompilePipeline, CompileResult};
pub use const_fold::ConstantFolding;
pub use cse::CommonSubexpressionElimination;
pub use dce::DeadCodeElimination;
pub use fusion_pipeline::{
    FusionOptions, FusionTarget, fusion_limits_for_target, fusion_passes_for_supported,
    run_fusion_pipeline, supports_op,
};
pub use inspect::{
    PipelineInspect, inspect_compiled, inspect_fusion, inspect_pipeline, maybe_dump_pipeline,
};
pub use legalize::{LegalizeResult, format_legalize_error, legalize_for_backend};
pub use legalize_broadcast::{LegalizeBroadcast, legalize_custom_attention_mask};
pub use mahbot_rlx_fusion::FusionLimits;
pub use memory::{
    ArenaWidthPolicy, MemoryPlanOptions, ReaderIndex, is_elidable_folded_transpose,
    is_elidable_matmul_transpose, is_elidable_matmul_transpose_indexed, is_pure_view,
    plan_memory_f32_uniform, plan_memory_native, plan_memory_native_in_order,
    plan_memory_native_in_order_params, plan_memory_with_options,
};
pub use numeric_lint::{NumericLint, lint_numerics};
pub use param_hoist::{HoistSplit, split_param_invariant};
pub use param_specialize::{SpecializeParams, specialize_params};
pub use precision::{AutoMixedPrecision, CastConfig, OpKind, Precision, PrecisionPolicy};
pub use refusal::CapacityRefusal;
pub use rewrite::{legalize_or_rewrite_for_backend, lower_custom_ops, rewrite_for_backend};
pub use simplify_transposes::SimplifyTransposes;
