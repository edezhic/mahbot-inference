// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! RLX Tensor IR — the intermediate representation for the RLX ML compiler.

pub mod arena_range;
pub mod attention_layout;
pub mod bytes;
pub mod capability;
pub mod cpu_features;
pub mod dtype;
pub mod env;
pub mod env_registry;
pub mod equivalence;
pub mod graph;
pub mod hir;
pub mod infer;
pub mod infer_shape;
pub mod lir;
pub mod lowp_codec;
pub mod measure;
pub mod mir;
pub mod module;
pub mod numeric_check;
pub mod nvfp4;
pub mod op;
pub mod op_registry;
pub mod opcodes;
pub mod ops;
pub mod perfetto;
pub mod phase;
pub mod provenance;
pub mod quant;
pub mod quiet_panic;
pub mod reproducible;
pub mod residual;
pub mod rng;
pub mod stateful;
pub use nvfp4::{FP4_E2M1_LUT, NVFP4_GROUP_SIZE, fp4_e2m1_to_f32, fp8_e4m3_scale_to_f32};
pub mod shape;
pub mod span;
pub mod verify;

pub use attention_layout::{
    AttentionGeom, Rank4Layout, attention_geom, cpu_attention_bshd, cpu_attention_packed_bshd_qkv,
    detect_packed_bshd_qkv_attention, mask_strides_bhsd, mask_strides_for_shape,
    packed_bshd_narrow_elidable, packed_bshd_qkv_strides, rank4_layout, strides_bhsd, strides_bshd,
    strides_for_shape,
};
pub use capability::{N_KINDS, OpCaps, fused_kinds};
pub use dtype::{DType, Element, ElementSubtype, scalar_constant_bytes};
pub use env::{RuntimeOverrides, flag, is_unset, parse_or, set, unset, var, var_os};
pub use env_registry::{
    EnvKind, EnvLayer, EnvStability, EnvVarEntry, REGISTRY as ENV_REGISTRY, is_registered,
    lookup as env_lookup,
};

pub use equivalence::{
    IgnoreConfig, fingerprint, node_value_key, ops_deep_eq, structural_hash, structurally_eq,
};
pub use graph::{Graph, Node, NodeId};
pub use hir::{FusionPolicy, HirGraphExt, HirModule, HirMut, HirNode, HirNodeId, HirOp};
pub use infer::GraphExt;
pub use lir::{LirBufferPlan, LirBufferSlot, LirIoManifest, LirModule, LirViewAlias};
pub use measure::Tick;
pub use mir::{MirModule, MirNode, MirNodeId, MirOp};
pub use module::{GraphModule, GraphStage};
pub use numeric_check::{BadValue, DebugMode, DebugScanner, NanReport, check_node, first_bad};
pub use op::{Op, OpKind, PadMode, RopeStyle, sample_is_greedy};
pub use op_registry::{CustomOpError, LowerContext, OpExtension, is_op_registered, lookup_op};
pub use op_registry::{OpRegistry, global_registry, register_op, register_op_strict};
pub use ops::attention::attention_kind_op;
pub use phase::{Phase, PhaseSchedule, derive_phases};
pub use provenance::{NodeOrigin, node_label, stamp_pass_origins};
pub use quant::{QuantMap, QuantScheme, ScaledFormat};
pub use quiet_panic::catch_quiet;
pub use rng::Philox4x32;
pub use verify::{VerifyError, verify, verify_all, verify_shapes, verify_unique_leaf_names};

/// Lower a HIR module to MIR, then extract the legacy [`Graph`] API surface.
pub fn hir_to_graph(hir: HirModule) -> Result<Graph, hir::LowerError> {
    Ok(hir.lower_to_mir()?.into_graph())
}

pub use shape::{Dim, Shape, ada_modulation_launch, ada_modulation_lead_pack};
