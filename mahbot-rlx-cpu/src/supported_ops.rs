// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! OpKinds this backend claims for legalization (`Backend::supported_ops`).
//!
//! Source of truth for the backend's op coverage.
//! Kept in the backend crate so adding an op is a local edit, not a change
//! to `mahbot-rlx-runtime`'s `backend/` module.

pub const SUPPORTED_OPS: &[mahbot_rlx_ir::OpKind] = {
    use mahbot_rlx_ir::OpKind::*;
    &[
        Input,
        Param,
        Constant,
        Activation,
        Cast,
        Binary,
        Compare,
        Where,
        Fma,
        ElementwiseRegion,
        // Claimed for legalize / FK fusion; `expand::prepare_graph_for_thunks`
        // runs `DecomposeFusionRegions` before thunks (CPU has no native FKL
        // region executor beyond plain ElementwiseRegion).
        TransformRegion,
        BatchElementwiseRegion,
        MatMul,
        DotGeneral,
        Scan,
        LayerNorm,
        LayerNorm2d,
        GroupNorm,
        BatchNormInference,
        RmsNorm,
        ResizeNearest2x,
        AxialRope2d,
        Attention,
        Rope,
        Reshape,
        Transpose,
        Narrow,
        Concat,
        KvAppend,
        DynamicUpdateSlice,
        Expand,
        Gather,
        Reverse,
        Reduce,
        Histogram,
        Softmax,
        Cumsum,
        CumProd,
        CumMax,
        ArgMax,
        ArgMin,
        TopK,
        Sample,
        RngNormal,
        RngUniform,
        Conv,
        Im2Col,
        ConvTranspose2d,
        Conv3d,
        ConvTranspose3d,
        Pool,
        GroupedMatMul,
        DequantGroupedMatMul,
        DequantGroupedMatMulMlx,
        DequantMoEWeights,
        ScatterAdd,
        ScatterNd,
        ScatterElements,
        GatherNd,
        GatherElements,
        DequantMatMul,
        ScaledMatMul,
        ScaledQuantize,
        ScaledQuantScale,
        Quantize,
        Dequantize,
        SelectiveScan,
        GatedDeltaNet,
        Lstm,
        Gru,
        Rnn,
        Mamba2,
        FusedSwiGLU,
        FusedMatMulBiasAct,
        FusedResidualLN,
        FusedResidualRmsNorm,
        FusedAttentionBlock,
        // Claimed then expanded by `expand::expand_cpu_nop_fused` (CPU thunk
        // catch-all would Nop these).
        FusedConvBiasAct,
        FusedTransformerLayer,
        // Claimed; `LowerControlFlow` (fusion + CpuBackend::compile) expands
        // to Where / unrolled body replicas before thunks.
        If,
        While,
        AdaLayerNorm,
        GatedResidual,
        RoundToFormat,
        DoubleSingle,
        // User-registered custom ops dispatched through
        // `mahbot_rlx_cpu::op_registry`. Lowering panics with a clear
        // message if the named CPU kernel isn't registered.
        Custom,
        // User-defined sub-graph. Body is a regular Graph compiled
        // recursively in compile_thunks.
        CustomFn,
        // FFT primitive (1D last-axis, 2N real-block layout, f64
        // power-of-2 sizes). Other backends panic at lowering;
        // pin FFT-containing graphs to Device::Cpu for now.
        Fft,
        // Op::Fft with FftAlgo::PocketFft: the native pocketfft row kernel.
        FftPocketFft,
        FftQ,
        FftButterflyStage,
        LogMel,
        WelchPeaks,
        // C64 surface: ComplexNormSq is the canonical real-valued
        // magnitude for complex inputs; Conjugate pairs with it. Both
        // have CPU thunks in mahbot-rlx-cpu.
        ComplexNormSq,
        Conjugate,
    ]
};
