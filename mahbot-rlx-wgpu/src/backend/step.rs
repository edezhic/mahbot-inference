// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::kernels::{
    AdaLayerNormParams, ArgmaxParams, AttentionMaskParams, AttentionParams, AxialRope2dParams,
    BatchElementwiseRegionParams, BatchNormInferenceParams, BinaryC64Params, BinaryParams,
    CastParams, ComplexCastParams, ComplexWirtingerParams, ConcatManyParams, Conv1dImplicitParams,
    Conv1dParams, Conv2dParams, Conv3dParams, CopyParams, CumScanParams, CumsumParams,
    DequantMatmulMlxParams, DequantMatmulParams, ElementwiseRegionParams, ExpandParams,
    FftButterflyStageParams, FmaParams, FramesParams, FusedConvBiasActParams,
    FusedResidualLnParams, FusedResidualLnTeeParams, FusedResidualRmsNormParams, FusedSwiGLUParams,
    GatedDeltaNetParams, GatedResidualParams, GatherAxisParams, GatherPackedParams, GatherParams,
    GroupNormParams, GroupedMatmulParams, GruParams, Im2Col2dParams, IndexingNdParams,
    KvPackParams, KvRead, KvUnpackParams, LayerNorm2dParams, LayerNormParams, LstmParams,
    Mamba2Params, MatmulQkvParams, MatmulStridedParams, NarrowConcatParams, NarrowSplitParams,
    NormRopeParams, Pool1dParams, Pool2dParams, Pool3dParams, QuantI8Params, ReduceParams,
    ResizeNearest2xParams, ReverseParams, RnnParams, RopeParams, RoundToFormatParams, SampleParams,
    ScaledLowpParams, ScatterAddParams, SelectiveScanParams, SnakeBetaParams, SoftmaxParams,
    TopKParams, TransposeParams, UnaryParams, WelchPeaksGpuParams, WhereParams,
};

use super::RowMove;
use super::helpers::{MatmulCompute, MatmulQkvKind};

#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct CastF32ToF16Params {
    pub src_off: u32,
    pub len: u32,
    pub dst_off: u32,
    pub scale_bits: u32,
    /// 0 — a region of the f32 arena into an f16 buffer, scaled by `scale_bits`; 1 — an in-arena
    /// narrow (f32 slot → half slot); 2 — an in-arena widen (half slot → f32 slot). The in-arena
    /// modes are the only ones that read and write one buffer.
    pub mode: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}
unsafe impl bytemuck::Pod for CastF32ToF16Params {}
unsafe impl bytemuck::Zeroable for CastF32ToF16Params {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QuantI8Kernel {
    Quantize,
    Dequantize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScaledLowpKernel {
    QuantScale,
    Quantize,
    MatmulDecode,
}

/// Which `indexing_nd.wgsl` entry point a [`Step::IndexingNd`] dispatches. Separate from
/// `mahbot_rlx_gpu_dispatch::indexing::KernelKind` because that carries the kernel's scalars, which
/// here already live in [`IndexingNdParams`], and because wgpu needs a fifth variant: the scatter
/// prologue is its own dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IndexingNdKernel {
    GatherNd,
    GatherElements,
    ScatterElements,
    ScatterNd,
    CopySanitize,
}

/// One dispatch step in the compiled schedule. `dead_code` is allowed at the enum level: several
/// variants carry fields (mask_buf, meta_idx, compute_precision discriminants) that are only
/// consulted at compile time during bind-group construction, or are kept to extend buffer lifetimes
/// (mask_buf).
#[allow(dead_code)]
pub(crate) enum Step {
    CastF32ToF16 {
        params: CastF32ToF16Params,
    },
    Matmul {
        m: u32,
        k: u32,
        n: u32,
        /// The GEMM's column extent when this step dispatches one *chunk* of it: the convolution GEMM
        /// routes gather and multiply a conv's output columns a chunk at a time (`ConvColPanel`), so `n` is
        /// the chunk while the output slab is still the conv's whole `c_out × spatial`. The kernel pick and
        /// the tuning lookup read this — a chunk must not move a conv onto another kernel or another tuning
        /// bucket — and so does C's row stride (`MatmulParams::c_ld`); the dispatch grid and B's row stride
        /// read `n`.
        n_geometry: u32,
        a_off_f32: u32,
        b_off_f32: u32,
        c_off_f32: u32,
        batch: u32,
        a_batch_stride: u32,
        b_batch_stride: u32,
        c_batch_stride: u32,
        has_bias: u32,
        bias_off_f32: u32,
        act_id: u32, // 0xFFFF = no activation
        b_is_param: bool,
        /// True iff this GEMM is the 1×1 pointwise-conv route. Its `m` is the output (channel) axis rather
        /// than a bucket row axis, so a narrowed active extent (PLAN L1) would leave the channels past it
        /// unwritten, and nothing else vetoes this step — so `safe_for_active_extent` refuses the mode for
        /// the whole graph, and `step_name` reports it as `conv1x1_gemm` in place of `matmul`.
        from_conv1x1: bool,
        compute_precision: MatmulCompute,
    },
    Binary {
        params: BinaryParams,
    },
    SnakeBeta {
        params: SnakeBetaParams,
    },
    Compare {
        params: BinaryParams,
    },
    Unary {
        params: UnaryParams,
        f16_mirror: bool,
    },
    Where {
        params: WhereParams,
    },
    Fma {
        params: FmaParams,
    },
    Reduce {
        params: ReduceParams,
    },
    Softmax {
        params: SoftmaxParams,
    },
    AttentionMask {
        params: AttentionMaskParams,
    },
    LayerNorm {
        params: LayerNormParams,
    },
    GroupNorm {
        params: GroupNormParams,
    },
    LayerNorm2d {
        params: LayerNorm2dParams,
    },
    Cumsum {
        params: CumsumParams,
    },
    CumScan {
        params: CumScanParams,
    },
    FftHost {
        src_byte_off: u32,
        dst_byte_off: u32,
        outer: u32,
        n_complex: u32,
        inverse: bool,
        norm_tag: u32,
        dtype_tag: u32,
    },
    /// Fixed-point 1D FFT (`Op::FftQ`) — host fallback.
    FftQHost {
        src_byte_off: u32,
        dst_byte_off: u32,
        outer: u32,
        n_complex: u32,
        inverse: bool,
        norm_tag: u32,
        scale_tag: u32,
    },
    ScanHost {
        desc: mahbot_rlx_cpu::thunk::ScanHostDesc,
    },
    HostOp {
        desc: mahbot_rlx_cpu::thunk::HostOpDesc,
        /// One flag per `desc.inputs` entry, in that order: whether that operand is a *parameter's*
        /// storage, by the graph. The run-time operand-fit net judges only the operands flagged here — the
        /// arena's record is keyed by byte offset alone, so only the graph can say which operands are its
        /// to judge (`crate::buffer::first_unstageable_operand`).
        param_operands: Vec<bool>,
    },
    /// Native CPU ScatterNd / ScatterElements / GatherNd / GatherElements via span readback (correct
    /// for `I64` indices; no mini-graph rebuild). The residual fallback for shapes [`Step::IndexingNd`]
    /// declines — packed I64 indices, non-f32 gathered elements, any non-overwrite reduction, and the
    /// two CPU-only ScatterElements branches.
    CpuIndexing {
        thunk: mahbot_rlx_cpu::thunk::IndexingThunk,
    },
    IndexingNd {
        params: IndexingNdParams,
        kernel: IndexingNdKernel,
        meta_idx: usize,
    },
    ScaledLowp {
        params: ScaledLowpParams,
        kernel: ScaledLowpKernel,
        threads: u32,
    },
    QuantI8 {
        params: QuantI8Params,
        kernel: QuantI8Kernel,
        threads: u32,
    },
    BatchNormInference {
        params: BatchNormInferenceParams,
        threads: u32,
    },
    WelchPeaksHost {
        spec_byte_off: u32,
        dst_byte_off: u32,
        welch_batch: u32,
        n_fft: u32,
        n_segments: u32,
        k: u32,
    },
    LogMelHost {
        spec_byte_off: u32,
        filt_byte_off: u32,
        dst_byte_off: u32,
        outer: u32,
        n_fft: u32,
        n_bins: u32,
        n_mels: u32,
    },
    Im2ColHost {
        x_byte_off: u32,
        col_byte_off: u32,
        n: u32,
        c_in: u32,
        h: u32,
        w: u32,
        h_out: u32,
        w_out: u32,
        kh: u32,
        kw: u32,
        sh: u32,
        sw: u32,
        ph: u32,
        pw: u32,
        dh: u32,
        dw_dil: u32,
    },
    RngNormalHost {
        dst_byte_off: u32,
        len: u32,
        mean: f32,
        scale: f32,
        key: u64,
        op_seed: Option<f32>,
    },
    RngUniformHost {
        dst_byte_off: u32,
        len: u32,
        low: f32,
        high: f32,
        key: u64,
        op_seed: Option<f32>,
    },
    /// f32 value-move / staging copy used to put a tensor where a kernel can bind it (e.g. a small
    /// param into the arena's tail scratch region) and to materialize a node whose slot differs from
    /// its input's. `copy_route` decides where it runs: a copy-kernel dispatch over a bind window
    /// covering both operands when one exists, otherwise a host round-trip.
    BufferCopy {
        // u64: staging copies for >4 GiB GGUF decode arenas address tensors past the 4 GiB mark; a u32
        // byte offset truncates and stages garbage.
        src_byte_off: u64,
        dst_byte_off: u64,
        bytes: u32,
    },
    /// A row move: `rows` rows of `bytes` each, `src_stride`/`dst_stride` bytes apart, in one
    /// step — one dispatch over a bind window, or a batched device copy when none covers them.
    BufferCopyRows {
        src_byte_off: u64,
        dst_byte_off: u64,
        bytes: u32,
        rows: u32,
        src_stride: u32,
        dst_stride: u32,
    },
    Copy {
        params: CopyParams,
    },
    Cast {
        params: CastParams,
    },
    ComplexCast {
        params: ComplexCastParams,
    },
    BinaryC64 {
        params: BinaryC64Params,
    },
    ComplexNormSq {
        params: ComplexWirtingerParams,
    },
    ConjugateC64 {
        params: ComplexWirtingerParams,
    },
    FftButterflyStage {
        params: FftButterflyStageParams,
    },
    ElementwiseRegion {
        params: ElementwiseRegionParams,
    },
    BatchElementwiseRegion {
        params: BatchElementwiseRegionParams,
    },
    Transpose {
        params: TransposeParams,
        meta_idx: usize,
    },
    TransposeHost {
        in_byte_off: usize,
        out_byte_off: usize,
        in_dims: Vec<u32>,
        out_dims: Vec<u32>,
        in_strides: Vec<usize>,
        param_operand: bool,
    },
    NarrowHost {
        in_byte_off: usize,
        out_byte_off: usize,
        outer: u32,
        inner: u32,
        axis_in_size: u32,
        start: u32,
        axis_out_size: u32,
        param_operand: bool,
    },
    Narrow {
        params: NarrowConcatParams,
    },
    NarrowSplit {
        params: NarrowSplitParams,
    },
    Concat {
        params: NarrowConcatParams,
    }, // one Step per input
    ConcatMany {
        params: ConcatManyParams,
    },
    /// Host Concat when inputs/output cannot share one ≤4 GiB bind window (sharded arenas / F5-scale
    /// DiT).
    ConcatHost {
        dst_byte_off: usize,
        outer: u32,
        inner: u32,
        total_axis: u32,
        inputs: Vec<(usize, u32, u32)>,
        param_operands: Vec<bool>,
    },
    ConcatHostPieces {
        dst_byte_off: usize,
        outer: u32,
        inner: u32,
        total_axis: u32,
        inputs: Vec<(usize, u32, u32)>,
        starts: Vec<u32>,
        param_operands: Vec<bool>,
    },
    Gather {
        params: GatherParams,
    },
    GatherAxis {
        params: GatherAxisParams,
    },
    GatherPacked {
        params: GatherPackedParams,
    },
    Attention {
        params: AttentionParams,
        /// Whether the step runs the tiled band entry. `params.mask_kind` cannot carry it: a
        /// causal-window step writes its own `3` there for the entry's in-band test, and the fused
        /// entry reads that same `3`.
        band: bool,
        /// Whether K/V are a plane the graph declared narrow — half, two elements a word, or packed,
        /// one code a byte — the fused entries then run the module whose `kv_at` reads that width.
        /// The uniform cannot carry it: the width is settled when the module is validated, so the
        /// variant is picked here.
        kv: KvRead,
        mask_buf: Option<wgpu::Buffer>,
    },
    /// One f32 row into a resident plane's packed form. `pack` picks the module the step was
    /// lowered against: its head width and block are the module's own literals.
    KvPack {
        params: KvPackParams,
        pack: mahbot_rlx_ir::op::KvPack,
    },
    /// Packed resident rows back to f32 values, the inverse of `KvPack`.
    KvUnpack {
        params: KvUnpackParams,
        pack: mahbot_rlx_ir::op::KvPack,
    },
    Rope {
        params: RopeParams,
    },
    NormRope {
        params: NormRopeParams,
    },
    Expand {
        params: ExpandParams,
        meta_idx: usize,
    },
    /// Native WGSL `Op::Reverse` (per-axis flip), per-axis dims/strides/flags in the meta storage
    /// buffer.
    Reverse {
        params: ReverseParams,
        meta_idx: usize,
    },
    ExpandHost {
        in_byte_off: usize,
        out_byte_off: usize,
        in_dims: Vec<u32>,
        out_dims: Vec<u32>,
        param_operand: bool,
    },
    Argmax {
        params: ArgmaxParams,
    },
    Pool2d {
        params: Pool2dParams,
    },
    Conv2d {
        params: Conv2dParams,
    },
    Im2ColGpu {
        params: Im2Col2dParams,
        images: u32,
    },
    Conv2dTiled {
        params: Conv2dParams,
    },
    Pool1d {
        params: Pool1dParams,
    },
    Pool3d {
        params: Pool3dParams,
    },
    Conv1d {
        params: Conv1dParams,
    },
    Conv1dImplicit {
        params: Conv1dImplicitParams,
    },
    Conv3d {
        params: Conv3dParams,
    },
    ScatterAdd {
        params: ScatterAddParams,
    },
    TopK {
        params: TopKParams,
    },
    WelchPeaksGpu {
        params: WelchPeaksGpuParams,
    },
    /// The mel front-end's per-frame framing (`narrow` + `reshape` per frame, stacked by one `concat`)
    /// lowered to a single strided read of the source — `frames.wgsl`.
    Frames {
        params: FramesParams,
    },
    GroupedMatmul {
        params: GroupedMatmulParams,
    },
    Sample {
        params: SampleParams,
    },
    SelectiveScan {
        params: SelectiveScanParams,
    },
    Mamba2 {
        params: Mamba2Params,
    },
    Gru {
        params: GruParams,
    },
    Rnn {
        params: RnnParams,
    },
    /// Host-staged GRU fallback (hidden > 256).
    GruHost {
        x: u32,
        w_ih: u32,
        w_hh: u32,
        b_ih: u32,
        b_hh: u32,
        h0: u32,
        dst: u32,
        batch: u32,
        seq: u32,
        input_size: u32,
        hidden: u32,
        num_layers: u32,
        bidirectional: bool,
        carry: bool,
    },
    /// Host-staged Elman RNN fallback.
    RnnHost {
        x: u32,
        w_ih: u32,
        w_hh: u32,
        bias: u32,
        h0: u32,
        dst: u32,
        batch: u32,
        seq: u32,
        input_size: u32,
        hidden: u32,
        num_layers: u32,
        bidirectional: bool,
        carry: bool,
        relu: bool,
    },
    DequantMatmul {
        params: DequantMatmulParams,
    },
    DequantMatmulInt8Host {
        m: u32,
        k: u32,
        n: u32,
        block_size: u32,
        is_asymmetric: bool,
        x_byte_off: u64,
        w_byte_off: u64,
        scale_byte_off: u64,
        zp_byte_off: u64,
        out_byte_off: u64,
    },
    DequantMatmulMlx {
        params: DequantMatmulMlxParams,
    },
    /// MLX host fallback (`RLX_MLX_DEQUANT_GPU_DISABLE` or bisect).
    DequantMatmulMlxHost {
        m: u32,
        k: u32,
        n: u32,
        scheme: mahbot_rlx_ir::quant::QuantScheme,
        x_byte_off: u64,
        w_byte_off: u64,
        scale_byte_off: u64,
        zp_byte_off: u64,
        out_byte_off: u64,
    },
    Conv2dHost {
        n: u32,
        c_in: u32,
        c_out: u32,
        h: u32,
        w: u32,
        h_out: u32,
        w_out: u32,
        kh: u32,
        kw: u32,
        sh: u32,
        sw: u32,
        ph: u32,
        pw: u32,
        dh: u32,
        dw: u32,
        groups: u32,
        in_byte_off: u64,
        w_byte_off: u64,
        out_byte_off: u64,
    },
    /// Split-binding embedding gather for >4 GiB arenas. The table and the idx/output slots are more
    /// than one ≤4 GiB binding window apart, so the single-arena-binding `Step::Gather` cannot reach
    /// the output.
    GatherSplit {
        n_out: u32,
        n_idx: u32,
        dim: u32,
        vocab: u32,
        idx_bias: f32,
        table_byte_off: u64,
        idx_byte_off: u64,
        out_byte_off: u64,
    },
    DequantMatmulGguf {
        m: u32,
        k: u32,
        n: u32,
        scheme_id: u32,
        // Arena BYTE offsets must be u64: GGUF decode arenas exceed 4 GiB (Orpheus-3B Q4_K_M is ~10 GiB),
        // so a u32 byte offset truncates for any tensor past the 4 GiB mark and the host dequant reads
        // garbage.
        x_byte_off: u64,
        w_byte_off: u64,
        out_byte_off: u64,
    },
    DequantGroupedMatmulGguf {
        m: u32,
        k: u32,
        n: u32,
        num_experts: u32,
        scheme_id: u32,
        x_byte_off: u64,
        w_byte_off: u64,
        idx_byte_off: u64,
        out_byte_off: u64,
    },
    DequantGroupedMatmulMlxHost {
        m: u32,
        k: u32,
        n: u32,
        num_experts: u32,
        scheme: mahbot_rlx_ir::quant::QuantScheme,
        x_byte_off: u64,
        w_byte_off: u64,
        scale_byte_off: u64,
        zp_byte_off: u64,
        idx_byte_off: u64,
        out_byte_off: u64,
        scale_bf16: bool,
    },
    GatedDeltaNet {
        params: GatedDeltaNetParams,
        /// Host-path byte offsets (only used when `use_gpu` is false). `u64` so logical addresses on >4 GiB
        /// sharded arenas are not truncated.
        q_byte_off: u64,
        k_byte_off: u64,
        v_byte_off: u64,
        g_byte_off: u64,
        beta_byte_off: u64,
        state_byte_off: u64,
        dst_byte_off: u64,
        use_gpu: bool,
    },
    Lstm {
        x_byte_off: u32,
        w_ih_byte_off: u32,
        w_hh_byte_off: u32,
        bias_byte_off: u32,
        h0_byte_off: u32,
        c0_byte_off: u32,
        dst_byte_off: u32,
        batch: u32,
        seq: u32,
        input_size: u32,
        hidden: u32,
        num_layers: u32,
        bidirectional: bool,
        carry: bool,
    },
    LstmGpu {
        params: LstmParams,
    },
    /// Host-staged NCHW `Op::ConvTranspose2d` (compact-staged through the conv-backward-input kernel
    /// where the geometry permits, the whole-arena CPU kernel otherwise).
    ConvTranspose2dHost {
        src_byte_off: u32,
        weight_byte_off: u32,
        dst_byte_off: u32,
        n: u32,
        c_in: u32,
        h: u32,
        w_in: u32,
        c_out: u32,
        h_out: u32,
        w_out: u32,
        kh: u32,
        kw: u32,
        sh: u32,
        sw: u32,
        ph: u32,
        pw: u32,
        dh: u32,
        dw: u32,
        groups: u32,
    },
    ConvTranspose2d {
        params: Conv3dParams,
    },
    ConvTranspose2dTiled {
        params: Conv3dParams,
    },
    ConvTranspose3d {
        params: Conv3dParams,
    },
    ConvTranspose3dHost {
        src_byte_off: u32,
        weight_byte_off: u32,
        dst_byte_off: u32,
        n: u32,
        c_in: u32,
        d: u32,
        h: u32,
        w_in: u32,
        c_out: u32,
        d_out: u32,
        h_out: u32,
        w_out: u32,
        kd: u32,
        kh: u32,
        kw: u32,
        sd: u32,
        sh: u32,
        sw: u32,
        pd: u32,
        ph: u32,
        pw: u32,
        dd: u32,
        dh: u32,
        dw: u32,
        groups: u32,
    },
    GroupNormHost {
        src_byte_off: u32,
        gamma_byte_off: u32,
        beta_byte_off: u32,
        dst_byte_off: u32,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
        num_groups: u32,
        eps: f32,
    },
    LayerNorm2dHost {
        src_byte_off: u32,
        gamma_byte_off: u32,
        beta_byte_off: u32,
        dst_byte_off: u32,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
        eps: f32,
    },
    ResizeNearest2xHost {
        src_byte_off: u32,
        dst_byte_off: u32,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
    },
    ReverseHost {
        src_byte_off: u32,
        dst_byte_off: u32,
        dims: Vec<u32>,
        rev_mask: Vec<bool>,
        elem_bytes: u32,
    },
    ArgReduceHost {
        src_byte_off: u32,
        dst_byte_off: u32,
        outer: u32,
        reduced: u32,
        inner: u32,
        is_max: bool,
    },
    AxialRope2dHost {
        src_byte_off: u32,
        dst_byte_off: u32,
        batch: u32,
        seq: u32,
        hidden: u32,
        end_x: u32,
        end_y: u32,
        head_dim: u32,
        num_heads: u32,
        theta: f32,
        repeat_factor: u32,
    },
    ResizeNearest2x {
        params: ResizeNearest2xParams,
    },
    AxialRope2d {
        params: AxialRope2dParams,
    },
    RoundToFormat {
        params: RoundToFormatParams,
    },
    DoubleSingle {
        params: crate::kernels::DoubleSingleParams,
    },
    WgpuGpuKernel {
        name: String,
        workgroups: (u32, u32, u32),
    },
    CustomHost {
        name: String,
        in_specs: Vec<(usize, mahbot_rlx_ir::Shape)>, // (byte_off, shape)
        out_byte_off: usize,
        out_shape: mahbot_rlx_ir::Shape,
        attrs: Vec<u8>,
    },
    FusedResidualLn {
        params: FusedResidualLnParams,
    },
    MatmulQkv {
        params: MatmulQkvParams,
        kind: MatmulQkvKind,
    },
    /// Batched matmul reading A / B through strided views (`matmul_coop_f32_strided`); lowered from
    /// `crate::unfuse::STRIDED_BMM`.
    MatmulStrided {
        params: MatmulStridedParams,
    },
    FusedResidualLnTee {
        params: FusedResidualLnTeeParams,
    },
    FusedResidualRmsNorm {
        params: FusedResidualRmsNormParams,
    },
    FusedSwiGLU {
        params: FusedSwiGLUParams,
    },
    FusedConvBiasAct {
        params: FusedConvBiasActParams,
    },
    AdaLayerNorm {
        params: AdaLayerNormParams,
    },
    GatedResidual {
        params: GatedResidualParams,
    },
}

impl ConcatManyParams {
    pub fn workgroups(&self) -> u32 {
        self.ins[..self.count as usize]
            .iter()
            .map(|e| (e[1] * self.inner).div_ceil(super::MOVE_WORKGROUP))
            .sum()
    }
}

/// A copy step's operands: `bytes` of one row at `src`, `row` rows of them at `dst`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CopyGeometry {
    pub src: u64,
    pub dst: u64,
    pub bytes: u64,
    pub row: RowMove,
}

impl CopyGeometry {
    /// `(src, dst, span)`: the furthest byte either operand touches, measured from whichever of the
    /// two starts further out — the window a route must fit, not what one row moves.
    pub(crate) fn extent(self) -> (u64, u64, u64) {
        let spread = u64::from(self.row.rows.saturating_sub(1));
        let src_end = self.src + spread * u64::from(self.row.src_stride) + self.bytes;
        let dst_end = self.dst + spread * u64::from(self.row.dst_stride) + self.bytes;
        (
            self.src,
            self.dst,
            src_end.max(dst_end) - self.src.max(self.dst),
        )
    }

    /// The destination start of each row, in order — the mirror entries a row move overwrites.
    pub(crate) fn dst_rows(self) -> impl Iterator<Item = u64> {
        (0..u64::from(self.row.rows)).map(move |r| self.dst + r * u64::from(self.row.dst_stride))
    }
}

impl Step {
    /// The geometry of either copy kind, or `None` for every other step.
    pub(crate) fn copy_geometry(&self) -> Option<CopyGeometry> {
        match *self {
            Step::BufferCopy {
                src_byte_off,
                dst_byte_off,
                bytes,
            } => Some(CopyGeometry {
                src: src_byte_off,
                dst: dst_byte_off,
                bytes: u64::from(bytes),
                row: RowMove::SINGLE,
            }),
            Step::BufferCopyRows {
                src_byte_off,
                dst_byte_off,
                bytes,
                rows,
                src_stride,
                dst_stride,
            } => Some(CopyGeometry {
                src: src_byte_off,
                dst: dst_byte_off,
                bytes: u64::from(bytes),
                row: RowMove {
                    rows,
                    src_stride,
                    dst_stride,
                },
            }),
            _ => None,
        }
    }

    pub fn safe_for_active_extent(&self) -> bool {
        match self {
            Step::Binary { .. }
            | Step::SnakeBeta { .. }
            | Step::Compare { .. }
            | Step::Unary { .. }
            | Step::Where { .. }
            | Step::Fma { .. }
            | Step::Reduce { .. }
            | Step::Softmax { .. }
            | Step::LayerNorm { .. }
            | Step::GroupNorm { .. }
            // LayerNorm2d: one workgroup per (batch, spatial) position and full-extent `plane` strides are
            // baked at compile time; the step never scales, so it must not veto the whole-graph active-extent
            // gate — same call as `Step::GroupNorm`.
            | Step::LayerNorm2d { .. }
            | Step::FusedResidualLn { .. }
            | Step::FusedResidualLnTee { .. }
            | Step::FusedResidualRmsNorm { .. }
            | Step::FusedSwiGLU { .. }
            | Step::FusedConvBiasAct { .. }
            | Step::AdaLayerNorm { .. }
            | Step::GatedResidual { .. }
            | Step::Cumsum { .. }
            | Step::CumScan { .. }
            | Step::Copy { .. }
            | Step::Cast { .. }
            | Step::ComplexCast { .. }
            | Step::BinaryC64 { .. }
            | Step::ComplexNormSq { .. }
            | Step::ConjugateC64 { .. }
            | Step::FftButterflyStage { .. }
            | Step::ElementwiseRegion { .. }
            | Step::BatchElementwiseRegion { .. }
            | Step::Argmax { .. }
            | Step::TopK { .. }
            | Step::WelchPeaksGpu { .. }
            | Step::Sample { .. }
            | Step::Gather { .. }
            | Step::GatherAxis { .. }
            | Step::GatherSplit { .. }
            | Step::GroupedMatmul { .. }
            | Step::DequantMatmul { .. }
            | Step::DequantMatmulMlx { .. }
            | Step::DequantMatmulMlxHost { .. }
            | Step::DequantMatmulGguf { .. }
            | Step::DequantMatmulInt8Host { .. }
            | Step::Conv2dHost { .. }
            | Step::DequantGroupedMatmulGguf { .. }
            | Step::DequantGroupedMatmulMlxHost { .. }
            | Step::Lstm { .. }
            | Step::ConvTranspose2dHost { .. }
            | Step::ConvTranspose3dHost { .. }
            | Step::GroupNormHost { .. }
            | Step::LayerNorm2dHost { .. }
            | Step::ResizeNearest2xHost { .. }
            | Step::ReverseHost { .. }
            | Step::ArgReduceHost { .. }
            | Step::AxialRope2dHost { .. }
            | Step::GruHost { .. }
            | Step::RnnHost { .. }
            | Step::Conv1d { .. }
            | Step::Conv2d { .. }
            | Step::Conv2dTiled { .. }
            | Step::Conv3d { .. }
            | Step::ConvTranspose2d { .. }
            | Step::ConvTranspose2dTiled { .. }
            | Step::ConvTranspose3d { .. }
            | Step::Pool1d { .. }
            | Step::Pool2d { .. }
            | Step::Pool3d { .. }
            | Step::AxialRope2d { .. }
            | Step::ResizeNearest2x { .. }
            | Step::RoundToFormat { .. }
            | Step::DoubleSingle { .. }
            | Step::ScatterAdd { .. }
            | Step::BufferCopy { .. }
            | Step::BufferCopyRows { .. } => true,
            Step::FftHost { .. }
            | Step::FftQHost { .. }
            | Step::ScanHost { .. }
            | Step::HostOp { .. }
            | Step::CpuIndexing { .. }
            | Step::ConcatHost { .. }
            | Step::ConcatHostPieces { .. }
            | Step::TransposeHost { .. }
            | Step::NarrowHost { .. }
            | Step::ExpandHost { .. } => true,
            Step::Im2ColHost { .. }
            | Step::RngNormalHost { .. }
            | Step::RngUniformHost { .. }
            | Step::WelchPeaksHost { .. }
            | Step::LogMelHost { .. } => true,
            Step::Matmul {
                from_conv1x1: true,
                ..
            } => false,
            // Matmul: c_batch_stride is set at compile time at full m, independent of params.m.
            Step::Matmul { .. } => true,
            Step::Im2ColGpu { .. } | Step::Conv1dImplicit { .. } => false,
            Step::Frames { .. } => true,
            Step::CustomHost { .. } => false,
            Step::WgpuGpuKernel { .. } => false,
            // Same active-extent reasoning as Matmul: per-batch output strides are baked at compile time,
            // scaling m only adjusts the per-thread bound check.
            Step::MatmulQkv { .. } => true,
            // Strides are fixed at compile time from the full shapes.
            Step::MatmulStrided { .. } => false,
            Step::CastF32ToF16 { .. } => true,
            // The pack's only extent is a row's block count, a width rather than a bucket axis.
            Step::KvPack { .. } => false,
            Step::KvUnpack { .. } => false,
            // Attention: WGSL kernel uses `seq_q_stride`/`seq_k_stride` (full extent, set at compile time) for
            // per-(batch, head) offset math, and `params.seq_q`/`params.seq_k` for loop bounds only.
            Step::Attention { .. } => true,
            // SelectiveScan: WGSL kernel uses `params.seq_stride` (full extent, set at compile time) for
            // per-batch stride math;
            Step::SelectiveScan { .. } => true,
            // GatedDeltaNet: same seq_stride discipline as SelectiveScan. Host fallback does not scale (full
            // arena readback).
            Step::GatedDeltaNet { use_gpu: true, .. } => true,
            Step::GatedDeltaNet { use_gpu: false, .. } => true,
            // Mamba2: same seq_stride discipline as SelectiveScan.
            Step::Mamba2 { .. } => true,
            // GRU/RNN: per-batch workgroups; seq_stride is full-extent, seq is the loop bound only.
            Step::Gru { .. } => true,
            Step::Rnn { .. } => true,
            Step::LstmGpu { .. } => true,
            Step::Narrow { .. } => true,
            // The split copy's only extent is a row width, not a row count: it never scales, so it must not
            // veto the whole-graph gate (same call as `LayerNorm2d`).
            Step::NarrowSplit { .. } => true,
            Step::Concat { .. } => true,
            Step::ConcatMany { .. } => true,
            // Rope: WGSL kernel uses `seq_stride` (full extent, set at compile time) for per-batch buffer
            // offset math and explicit `batch` for index decomposition.
            Step::Rope { .. } => true,
            Step::NormRope { .. } => true,
            Step::Transpose { params, .. } => params.bucket_outermost == 1,
            // Expand: when `bucket_outermost==1`, run/dispatch scale `out_total`. When 0 (broadcast into the
            // bucket axis), launch stays full-extent but must NOT veto the whole-graph active-extent gate —
            // Bonsai-27B has many such expands and was stuck computing full max_seq.
            Step::Expand { .. } => true,
            // Reverse: the run path scales `total` exactly when `scale_leading == 1` (the bucket axis is not
            // flipped) and stays full-extent otherwise — the same per-instance decision `Step::Expand` makes.
            Step::Reverse { .. } => true,
            // Only `n_idx` is a bucket axis (the gathered rows); the table's own geometry is not, so this
            // scales exactly as `Step::Gather` does and must not veto the gate for the rest of the schedule.
            Step::GatherPacked { .. } => true,
            // The `meta` strides are baked from the full shape, so shrinking the thread count alone would
            // decompose flat positions against the wrong extents, so these steps skip `scale()`.
            Step::IndexingNd { .. } => false,
            Step::ScaledLowp { .. } => false,
            Step::QuantI8 { .. } | Step::BatchNormInference { .. } => false,
            Step::AttentionMask { .. } => false,
        }
    }
}

pub(crate) fn step_name(step: &Step) -> &'static str {
    match step {
        Step::CastF32ToF16 { .. } => "cast_f32_to_f16",
        Step::Matmul {
            from_conv1x1: true, ..
        } => "conv1x1_gemm",
        Step::Matmul { .. } => "matmul",
        Step::Binary { .. } => "binary",
        Step::SnakeBeta { .. } => "snake_beta",
        Step::Compare { .. } => "compare",
        Step::Unary { .. } => "unary",
        Step::Where { .. } => "where",
        Step::Fma { .. } => "fma",
        Step::Reduce { .. } => "reduce",
        Step::Softmax { .. } => "softmax",
        Step::AttentionMask { .. } => "attention_mask",
        Step::LayerNorm { .. } => "layer_norm",
        Step::Cumsum { .. } => "cumsum",
        Step::CumScan { .. } => "cum_scan",
        Step::FftHost { .. } => "fft_host",
        Step::FftQHost { .. } => "fft_q_host",
        Step::WelchPeaksHost { .. } => "welch_peaks_host",
        Step::LogMelHost { .. } => "log_mel_host",
        Step::Im2ColHost { .. } => "im2col_host",
        Step::RngNormalHost { .. } => "rng_normal_host",
        Step::RngUniformHost { .. } => "rng_uniform_host",
        Step::BufferCopy { .. } => "buffer_copy",
        Step::BufferCopyRows { .. } => "buffer_copy_rows",
        Step::Copy { .. } => "copy",
        Step::Cast { .. } => "cast",
        Step::ComplexCast { .. } => "complex_cast",
        Step::BinaryC64 { .. } => "binary_c64",
        Step::ComplexNormSq { .. } => "complex_norm_sq",
        Step::FftButterflyStage { .. } => "fft_butterfly_stage",
        Step::ConjugateC64 { .. } => "conjugate_c64",
        Step::Transpose { .. } => "transpose",
        Step::TransposeHost { .. } => "transpose_host",
        Step::NarrowHost { .. } => "narrow_host",
        Step::Narrow { .. } => "narrow",
        Step::NarrowSplit { .. } => "narrow_split",
        Step::Concat { .. } => "concat",
        Step::ConcatMany { .. } => "concat_many",
        Step::ConcatHost { .. } => "concat_host",
        Step::ConcatHostPieces { .. } => "concat_host_pieces",
        Step::Gather { .. } => "gather",
        Step::GatherAxis { .. } => "gather_axis",
        Step::GatherPacked { .. } => "gather_packed",
        Step::Attention { band: true, .. } => "attention_band",
        Step::Attention { .. } => "attention",
        Step::KvPack { .. } => "kv_pack",
        Step::KvUnpack { .. } => "kv_unpack",
        Step::Rope { .. } => "rope",
        Step::NormRope { .. } => "norm_rope",
        Step::Expand { .. } => "expand",
        Step::Reverse { .. } => "reverse",
        Step::ExpandHost { .. } => "expand_host",
        Step::Argmax { .. } => "argmax",
        Step::Pool2d { .. } => "pool2d",
        Step::Conv2d { .. } => "conv2d",
        Step::Conv2dTiled { .. } => "conv2d_tiled",
        Step::Im2ColGpu { .. } => "im2col_gpu",
        Step::Pool1d { .. } => "pool1d",
        Step::Pool3d { .. } => "pool3d",
        Step::Conv1d { .. } => "conv1d",
        Step::Conv1dImplicit { .. } => "conv1d_implicit",
        Step::Conv3d { .. } => "conv3d",
        Step::ScatterAdd { .. } => "scatter_add",
        Step::TopK { .. } => "topk",
        Step::WelchPeaksGpu { .. } => "welch_peaks_gpu",
        Step::Frames { .. } => "frames",
        Step::GroupedMatmul { .. } => "grouped_matmul",
        Step::Sample { .. } => "sample",
        Step::SelectiveScan { .. } => "selective_scan",
        Step::Mamba2 { .. } => "mamba2",
        Step::Gru { .. } => "gru",
        Step::Rnn { .. } => "rnn",
        Step::GruHost { .. } => "gru_host",
        Step::RnnHost { .. } => "rnn_host",
        Step::DequantMatmul { .. } => "dequant_matmul",
        Step::DequantMatmulMlx { .. } => "dequant_matmul_mlx",
        Step::DequantMatmulMlxHost { .. } => "dequant_matmul_mlx_host",
        Step::GatherSplit { .. } => "gather_split",
        Step::DequantMatmulGguf { .. } => "dequant_matmul_gguf",
        Step::DequantMatmulInt8Host { .. } => "dequant_matmul_int8_host",
        Step::Conv2dHost { .. } => "conv2d_host",
        Step::DequantGroupedMatmulGguf { .. } => "dequant_grouped_matmul_gguf",
        Step::DequantGroupedMatmulMlxHost { .. } => "dequant_grouped_matmul_mlx_host",
        Step::GatedDeltaNet { .. } => "gated_delta_net",
        Step::Lstm { .. } => "lstm",
        Step::LstmGpu { .. } => "lstm_gpu",
        Step::ConvTranspose2dHost { .. } => "conv_transpose2d_host",
        Step::ConvTranspose2d { .. } => "conv_transpose2d",
        Step::ConvTranspose2dTiled { .. } => "conv_transpose2d_tiled",
        Step::ConvTranspose3d { .. } => "conv_transpose3d",
        Step::ConvTranspose3dHost { .. } => "conv_transpose3d_host",
        Step::GroupNorm { .. } => "group_norm",
        Step::LayerNorm2d { .. } => "layer_norm2d",
        Step::GroupNormHost { .. } => "group_norm_host",
        Step::LayerNorm2dHost { .. } => "layer_norm2d_host",
        Step::ResizeNearest2xHost { .. } => "resize_nearest2x_host",
        Step::ReverseHost { .. } => "reverse_host",
        Step::ArgReduceHost { .. } => "argreduce_host",
        Step::AxialRope2dHost { .. } => "axial_rope2d_host",
        Step::AxialRope2d { .. } => "axial_rope2d",
        Step::ResizeNearest2x { .. } => "resize_nearest2x",
        Step::RoundToFormat { .. } => "round_to_format",
        Step::DoubleSingle { .. } => "double_single",
        Step::WgpuGpuKernel { .. } => "wgpu_gpu_kernel",
        Step::CustomHost { .. } => "custom_host",
        Step::ScanHost { .. } => "scan_host",
        Step::HostOp { .. } => "host_op",
        Step::CpuIndexing { .. } => "cpu_indexing",
        Step::QuantI8 { kernel, .. } => match kernel {
            QuantI8Kernel::Quantize => "quantize_i8",
            QuantI8Kernel::Dequantize => "dequantize_i8",
        },
        Step::BatchNormInference { .. } => "batch_norm_inference",
        Step::ScaledLowp { kernel, .. } => match kernel {
            ScaledLowpKernel::QuantScale => "scaled_quant_scale",
            ScaledLowpKernel::Quantize => "scaled_quantize",
            ScaledLowpKernel::MatmulDecode => "scaled_matmul_decode",
        },
        Step::IndexingNd { kernel, .. } => match kernel {
            IndexingNdKernel::GatherNd => "gather_nd",
            IndexingNdKernel::GatherElements => "gather_elements",
            IndexingNdKernel::ScatterElements => "scatter_elements",
            IndexingNdKernel::ScatterNd => "scatter_nd",
            IndexingNdKernel::CopySanitize => "indexing_copy_sanitize",
        },
        Step::FusedResidualLn { .. } => "fused_residual_ln",
        Step::FusedResidualLnTee { .. } => "fused_residual_ln_tee",
        Step::FusedResidualRmsNorm { .. } => "fused_residual_rms_norm",
        Step::FusedSwiGLU { .. } => "fused_swiglu",
        Step::FusedConvBiasAct { .. } => "fused_conv_bias_act",
        Step::AdaLayerNorm { .. } => "ada_layer_norm",
        Step::GatedResidual { .. } => "gated_residual",
        Step::MatmulQkv { .. } => "matmul_qkv",
        Step::MatmulStrided { .. } => "matmul_strided",
        Step::ElementwiseRegion { .. } => "elementwise_region",
        Step::BatchElementwiseRegion { .. } => "batch_elementwise_region",
    }
}

pub(crate) fn step_is_tail_host(step: &Step) -> bool {
    matches!(step, Step::WelchPeaksHost { .. } | Step::LogMelHost { .. })
}

/// Whether a device step owns a slot in an executable's `uniforms` and `bind_groups`: every step
/// that does not run on the host. The run loop advances `gpu_ui` for every step it dispatches or
/// skips at this run's extent (whose pre-built bind group still occupies its index), but not for a
/// `step_is_tail_host` step, which it passes over at the top of the pass — that is safe because the
/// placement guard admits such a step only as the schedule's last, so no later step's index moves.
pub(crate) fn step_owns_slot(step: &Step) -> bool {
    !step_runs_on_host(step)
}

pub(crate) fn step_runs_on_host(step: &Step) -> bool {
    match step {
        Step::GatedDeltaNet { use_gpu, .. } => !*use_gpu,
        Step::GatherSplit { .. }
        | Step::DequantMatmulGguf { .. }
        | Step::DequantMatmulInt8Host { .. }
        | Step::DequantMatmulMlxHost { .. }
        | Step::Conv2dHost { .. }
        | Step::DequantGroupedMatmulGguf { .. }
        | Step::DequantGroupedMatmulMlxHost { .. }
        | Step::Lstm { .. }
        | Step::ConvTranspose2dHost { .. }
        | Step::ConvTranspose3dHost { .. }
        | Step::GroupNormHost { .. }
        | Step::LayerNorm2dHost { .. }
        | Step::ResizeNearest2xHost { .. }
        | Step::ReverseHost { .. }
        | Step::ArgReduceHost { .. }
        | Step::AxialRope2dHost { .. }
        | Step::GruHost { .. }
        | Step::RnnHost { .. }
        | Step::CustomHost { .. }
        | Step::FftHost { .. }
        | Step::FftQHost { .. }
        | Step::ScanHost { .. }
        | Step::HostOp { .. }
        | Step::CpuIndexing { .. }
        | Step::ConcatHost { .. }
        | Step::ConcatHostPieces { .. }
        | Step::TransposeHost { .. }
        | Step::NarrowHost { .. }
        | Step::ExpandHost { .. }
        | Step::Im2ColHost { .. }
        | Step::RngNormalHost { .. }
        | Step::RngUniformHost { .. }
        | Step::BufferCopy { .. }
        | Step::BufferCopyRows { .. } => true,
        _ => false,
    }
}

/// The kinds [`step_runs_on_host`] calls host work whose route may still hand the step to the
/// enclosing device batch: `run.rs`'s `step_breaks_batch` applies this as the one term in front of
/// both of its join arms, and the plan-time placement guard [`assert_hosted_audio_step_placement`]
/// reads the same set — so a third join arm has to be named here, or its own arm would never fire
/// on a step this says nothing about.
pub(crate) fn step_may_join_batch(step: &Step) -> bool {
    matches!(
        step,
        Step::DequantMatmulGguf { .. } | Step::BufferCopy { .. } | Step::BufferCopyRows { .. }
    )
}

pub(crate) fn step_needs_pass_flush(step: &Step, prev: &Step) -> bool {
    match step {
        Step::CastF32ToF16 { .. } => matches!(
            prev,
            Step::Unary {
                f16_mirror: false,
                ..
            }
        ),
        Step::Matmul {
            compute_precision: MatmulCompute::CoopF16Vk,
            ..
        }
        | Step::MatmulQkv {
            kind: MatmulQkvKind::CoopF16Vk,
            ..
        } => matches!(prev, Step::Unary { .. } | Step::CastF32ToF16 { .. }),
        // Discrete Vulkan/DX12: a copy is dispatched work in the run's batch, so this arm keeps
        // elementwise work in a pass of its own after either copy kind, where the copy's own command
        // buffer used to put it there.
        Step::Binary { .. }
        | Step::SnakeBeta { .. }
        | Step::Unary { .. }
        | Step::Where { .. }
        | Step::Fma { .. }
        | Step::Compare { .. }
        | Step::AttentionMask { .. }
            if crate::device::coop_discrete_backend() =>
        {
            matches!(
                prev,
                Step::Matmul { .. }
                    | Step::MatmulQkv { .. }
                    | Step::BufferCopy { .. }
                    | Step::BufferCopyRows { .. }
                    | Step::Gather { .. }
                    | Step::GatherPacked { .. }
                    | Step::Frames { .. }
                    | Step::Reduce { .. }
            )
        }
        _ => false,
    }
}

/// REFUSED: a device step after the hosted audio step, which this route's walk cannot execute — the
/// later step's own uniform write runs past the vector.
pub(crate) fn assert_hosted_audio_step_placement(schedule: &[Step]) {
    let Some(first) = schedule.iter().position(step_is_tail_host) else {
        return;
    };
    if let Some(after) = schedule[first..].iter().position(|s| !step_is_tail_host(s)) {
        let i = first + after;
        panic!(
            "mahbot-rlx-wgpu: REFUSED (hosted audio step placement): `{}` at schedule index {i} follows \
             the hosted audio step `{}` at index {first}, which this route performs only in a \
             deferred tail at the end of the schedule, so the later step runs against one that has \
             not run (a host step reads a slot nothing wrote, a device step's uniform lands past \
             the pre-pass cursor). Put the hosted audio step(s) last, after device work, or move \
             this graph to a backend that computes them in place.",
            step_name(&schedule[i]),
            step_name(&schedule[first]),
        );
    }
    let carried = first > 0
        && (!step_runs_on_host(&schedule[first - 1]) || step_may_join_batch(&schedule[first - 1]));
    if !carried {
        let why = match first {
            0 => "it is the first step of the schedule".to_string(),
            _ => format!(
                "the step before it is `{}` at index {}, which this route runs on the host",
                step_name(&schedule[first - 1]),
                first - 1
            ),
        };
        panic!(
            "mahbot-rlx-wgpu: REFUSED (hosted audio step placement): the hosted audio step `{}` at \
             schedule index {first} is not reached from a device batch — {why} — and the deferred \
             tail that performs these steps is only reached by a carried batch. Precede it with \
             device work this route dispatches (a packed multiply or buffer copy whose route joins \
             counts), or move this graph to a backend that computes it in place.",
            step_name(&schedule[first]),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_packed_multiply_step_is_deferred_to_the_host_tail() {
        let int4 = mahbot_rlx_ir::quant::QuantScheme::Int4Block { block_size: 32 };
        let packed: [Step; 7] = [
            Step::DequantMatmul {
                params: bytemuck::Zeroable::zeroed(),
            },
            Step::DequantMatmulMlx {
                params: bytemuck::Zeroable::zeroed(),
            },
            Step::DequantMatmulGguf {
                m: 1,
                k: 1,
                n: 1,
                scheme_id: 0,
                x_byte_off: 0,
                w_byte_off: 0,
                out_byte_off: 0,
            },
            Step::DequantMatmulInt8Host {
                m: 1,
                k: 1,
                n: 1,
                block_size: 32,
                is_asymmetric: false,
                x_byte_off: 0,
                w_byte_off: 0,
                scale_byte_off: 0,
                zp_byte_off: 0,
                out_byte_off: 0,
            },
            Step::DequantMatmulMlxHost {
                m: 1,
                k: 1,
                n: 1,
                scheme: int4,
                x_byte_off: 0,
                w_byte_off: 0,
                scale_byte_off: 0,
                zp_byte_off: 0,
                out_byte_off: 0,
            },
            Step::DequantGroupedMatmulGguf {
                m: 1,
                k: 1,
                n: 1,
                num_experts: 1,
                scheme_id: 0,
                x_byte_off: 0,
                w_byte_off: 0,
                idx_byte_off: 0,
                out_byte_off: 0,
            },
            Step::DequantGroupedMatmulMlxHost {
                m: 1,
                k: 1,
                n: 1,
                num_experts: 1,
                scheme: int4,
                x_byte_off: 0,
                w_byte_off: 0,
                scale_byte_off: 0,
                zp_byte_off: 0,
                idx_byte_off: 0,
                out_byte_off: 0,
                scale_bf16: false,
            },
        ];
        for step in &packed {
            assert!(
                !step_is_tail_host(step),
                "{} is a packed multiply this backend would defer past its own step",
                step_name(step)
            );
        }
    }

    #[test]
    fn a_hosted_audio_step_is_walked_only_last_and_from_a_device_batch() {
        let device = || Step::Unary {
            params: bytemuck::Zeroable::zeroed(),
            f16_mirror: false,
        };
        let host = || Step::NarrowHost {
            in_byte_off: 0,
            out_byte_off: 0,
            outer: 1,
            inner: 1,
            axis_in_size: 1,
            start: 0,
            axis_out_size: 1,
            param_operand: false,
        };
        let mel = || Step::LogMelHost {
            spec_byte_off: 0,
            filt_byte_off: 0,
            dst_byte_off: 0,
            outer: 1,
            n_fft: 1,
            n_bins: 1,
            n_mels: 1,
        };
        let peaks = || Step::WelchPeaksHost {
            spec_byte_off: 0,
            dst_byte_off: 0,
            welch_batch: 1,
            n_fft: 1,
            n_segments: 1,
            k: 1,
        };
        let copy = || Step::BufferCopy {
            src_byte_off: 0,
            dst_byte_off: 0,
            bytes: 4,
        };
        let packed = || Step::DequantMatmulGguf {
            m: 1,
            k: 1,
            n: 1,
            scheme_id: 0,
            x_byte_off: 0,
            w_byte_off: 0,
            out_byte_off: 0,
        };

        for ok in [
            vec![device(), mel()],
            vec![device(), mel(), peaks()],
            vec![copy(), mel()],
            vec![packed(), mel()],
            vec![device(), device()],
        ] {
            assert_hosted_audio_step_placement(&ok);
        }

        for (bad, names) in [
            (
                vec![mel()],
                &["log_mel_host", "first step of the schedule"][..],
            ),
            (
                vec![host(), mel()],
                &["log_mel_host", "narrow_host", "runs on the host"],
            ),
            (vec![mel(), device()], &["unary", "log_mel_host"]),
        ] {
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                assert_hosted_audio_step_placement(&bad)
            }));
            let payload = caught.expect_err("this placement must be refused");
            let msg = payload
                .downcast_ref::<String>()
                .cloned()
                .unwrap_or_default();
            assert!(
                msg.starts_with("mahbot-rlx-wgpu: REFUSED (hosted audio step placement)"),
                "the refusal must carry its stable marker, got: {msg}"
            );
            for name in names {
                assert!(
                    msg.contains(name),
                    "the refusal must name `{name}`, got: {msg}"
                );
            }
        }
    }
}
