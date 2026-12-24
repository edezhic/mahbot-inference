// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! OpKinds this backend claims for legalization (`Backend::supported_ops`).
pub const SUPPORTED_OPS: &[mahbot_rlx_ir::OpKind] = {
    use mahbot_rlx_ir::OpKind::*;
    &[
        Input,
        Param,
        Constant,
        Activation,
        Cast,
        Binary,
        ElementwiseRegion,
        // Claimed for legalize / FK fusion; `expand::prepare_graph_for_thunks` runs `DecomposeFusionRegions`
        // before thunks (CPU has no native FKL region executor beyond plain ElementwiseRegion).
        BatchElementwiseRegion,
        MatMul,
        LayerNorm,
        LayerNorm2d,
        RmsNorm,
        Attention,
        Rope,
        Reshape,
        Transpose,
        Narrow,
        Concat,
        KvAppend,
        KvPack,
        KvUnpack,
        Expand,
        Gather,
        Reverse,
        Reduce,
        Softmax,
        ArgMax,
        Sample,
        Conv,
        ConvTranspose2d,
        DequantMatMul,
        ScaledMatMul,
        ScaledQuantize,
        ScaledQuantScale,
        Quantize,
        Dequantize,
        FusedSwiGLU,
        FusedMatMulBiasAct,
        FusedResidualLN,
        FusedResidualRmsNorm,
        // Claimed then expanded by `expand::expand_cpu_nop_fused` (CPU thunk catch-all would Nop these).
        FusedConvBiasAct,
        GatedResidual,
        RoundToFormat,
        DoubleSingle,
        // User-registered custom ops dispatched through `mahbot_rlx_cpu::op_registry`.
        Custom,
    ]
};
