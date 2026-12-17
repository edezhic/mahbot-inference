// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! RLX Tensor IR — the intermediate representation for the RLX ML compiler.

pub mod arena_range;
pub mod async_copy;
pub mod attention_layout;
pub mod audio;
pub mod bytes;
pub mod capability;
pub mod compose;
pub mod cpu_features;
pub mod double_single;
pub mod dtype;
pub mod dynamic;
pub mod env;
pub mod env_registry;
pub mod equivalence;
pub mod fft;
pub mod graph;
pub mod hir;
pub mod infer;
pub mod infer_shape;
pub mod inspect;
pub mod layout;
pub mod lir;
pub mod logical_kernel;
pub mod lowp_codec;
pub mod measure;
pub mod mir;
pub mod module;
pub mod number_format;
pub mod numeric_check;
pub mod nvfp4;
pub mod op;
pub mod op_registry;
pub mod opcodes;
pub mod ops;
pub mod perfetto;
pub mod phase;
pub mod pretty;
pub mod provenance;
pub mod quant;
pub mod region_encode;
pub mod reproducible;
pub mod residual;
/// Decode state inside the graph (`stateful_decode`).
pub mod retarget;
pub mod rng;
pub mod stateful;
pub use nvfp4::{FP4_E2M1_LUT, NVFP4_GROUP_SIZE, fp4_e2m1_to_f32, fp8_e4m3_scale_to_f32};
pub mod binding_manifest;
pub mod component;
pub mod hir_extension;
#[cfg(feature = "serialize")]
pub mod serialize;
pub mod shape;
pub mod span;
#[cfg(feature = "serialize")]
mod value;
pub mod variant;
pub mod verify;

pub use async_copy::{AsyncCopy, BarrierToken, DoubleBuffer, SyncCopy};
pub use attention_layout::{
    AttentionGeom, AttentionLaunchStrides, Rank4Layout, Rank4Undecided, attention_geom,
    attention_launch_strides, cpu_attention_bshd, cpu_attention_packed_bshd_qkv,
    detect_packed_bshd_qkv_attention, mask_strides_bhsd, mask_strides_for_shape,
    packed_bshd_narrow_elidable, packed_bshd_qkv_strides, rank4_layout, strides_bhsd, strides_bshd,
    strides_for_shape,
};
pub use capability::{N_KINDS, OpCaps, fused_kinds};
pub use compose::{ComposeError, Part, Partition, Splice, Spliced};
pub use dtype::{DType, Element, ElementSubtype, scalar_constant_bytes};
pub use dynamic::sym;
pub use dynamic::{
    DimEnv, bind_graph, collect_dynamic_symbols, has_dynamic_dims, infer_bindings_from_f32_inputs,
    infer_bindings_from_inputs, same_binding, sync_concat_shapes, sync_expand_ops,
    sync_graph_shapes, sync_narrow_ops, sync_reshape_ops,
};
pub use env::{RlxEnv, RuntimeOverrides, flag, is_unset, parse_or, set, unset, var, var_os};
pub use env_registry::{
    EnvKind, EnvLayer, EnvStability, EnvVarEntry, REGISTRY as ENV_REGISTRY, canonical_name,
    is_registered, lookup as env_lookup,
};

pub use equivalence::{
    IgnoreConfig, fingerprint, node_value_key, ops_deep_eq, structural_hash, structurally_eq,
};
pub use fft::{FftAlgo, FftContraction, FftMeta, FftNorm, FftPolicy, FftTwiddles, fft_meta};
pub use fft::{apply_fft_policy, fft_policy, resolve_fft_algo, set_fft_policy};
pub use graph::{Graph, Node, NodeId};
pub use hir::{
    FusionPolicy, HirGraphExt, HirModule, HirMut, HirNode, HirNodeId, HirOp,
    window_token_gather_bsn, window_token_scatter_bsn,
};
pub use infer::GraphExt;
pub use inspect::{
    inspect_buffer_plan, inspect_graph, inspect_graph_diff, inspect_hir, inspect_hir_stats,
    inspect_lir, inspect_mir, inspect_mir_diff, inspect_mir_stats,
};
pub use layout::{Coord2, Ragged, ShapeTuple, Strides2, Strides3, Tile2, Tile3};
pub use lir::{
    LirBufferPlan, LirBufferSlot, LirFingerprint, LirIoManifest, LirModule, LirViewAlias,
};
pub use logical_kernel::{
    KernelDispatchConfig, KernelDispatchPolicy, LogicalKernelEntry, logical_kinds_in_graph,
    registered_logical_kernels, should_lower_to_common,
};
pub use measure::{CacheBuster, Tick, time_ns};
pub use mir::{MirModule, MirNode, MirNodeId, MirOp};
pub use module::{GraphModule, GraphStage};
pub use number_format::{FloatFormat, FormatScaling, NumberFormat};
pub use numeric_check::{BadValue, DebugMode, DebugScanner, NanReport, check_node, first_bad};
pub use op::{
    AdaNormKind, ChainOperand, ChainStep, Op, OpKind, PadMode, RegionPrologue, RopeStyle,
    ScatterNdReduction, TransformStep,
};
pub use op_registry::{CustomOpError, LowerContext, OpExtension, is_op_registered, lookup_op};
pub use op_registry::{OpRegistry, global_registry, register_op, register_op_strict};
pub use ops::attention::attention_kind_op;
pub use phase::{Phase, PhaseSchedule, derive_phases};
pub use provenance::{NodeOrigin, node_label, stamp_pass_origins};
pub use quant::{QuantMap, QuantScheme, ScaleLayout, ScaledFormat};
pub use region_encode::{
    FK_BATCH_SINGLE_KERNEL_MAX, PrologueLaunchGrid, REGION_META_WORDS, REGION_PROLOGUE_NONE,
    REGION_PROLOGUE_RESIZE_NEAREST_2X_NCHW, RegionNchwDims, batch_region_slice_dst_off_f32,
    batch_region_slice_elems, batch_region_slice_shape, encode_chain_operand, encode_chain_steps,
    encode_elementwise_region_meta, encode_prologue_tail, fk_batch_single_kernel_enabled,
    fk_batch_use_single_launch,
};
pub use rng::{
    BNNS_AES_CTR_STATE_SIZE, BnnsAesCtr128, GUMBEL_UNIFORM_EPS, NativeBnnsGumbelMax, Philox4x32,
    RngBackend, RngOptions, argmax_f32, bnns_categorical_from_uniform, bnns_entropy_seed,
    bnns_generator_state_is_fresh, bnns_gumbel_from_uniform, bnns_gumbel01_from_bytes,
    bnns_seed_from_generator_state, bnns_uniform_f32_from_bytes, bnns_uniform_f32_from_u32,
    bnns_uniform_int_from_u32, combine_seed, fill_normal_like, fill_uniform_like,
    gumbel_max_argmax_with, gumbel01_from_uniform, ort_engine_seed,
};
#[cfg(feature = "serialize")]
pub use serialize::{
    LIR_BIN_VERSION, hir_from_json, hir_to_json, lir_from_bytes, lir_from_json, lir_to_bytes,
    lir_to_json,
};
pub use verify::{VerifyError, verify, verify_all, verify_shapes, verify_unique_leaf_names};

/// Lower a HIR module to MIR, then extract the legacy [`Graph`] API surface.
pub fn hir_to_graph(hir: HirModule) -> Result<Graph, hir::LowerError> {
    Ok(hir.lower_to_mir()?.into_graph())
}

pub use binding_manifest::{BindingManifest, IoBindingEntry, WeightBlock};
pub use component::{CompilationMode, ModelComponent};
pub use hir_extension::{
    HirExtensionFn, apply_hir_extensions, apply_hir_extensions_named, register_hir_extension,
    registered_hir_extensions,
};
pub use shape::{Dim, DimBinding, Shape, ada_modulation_launch, ada_modulation_lead_pack};
pub use variant::{ModelPhase, ModelVariant};
