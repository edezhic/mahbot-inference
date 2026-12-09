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
    LayerNorm2dParams, LayerNormParams, LstmParams, Mamba2Params, MatmulQkvParams,
    MatmulStridedParams, NarrowConcatParams, NarrowSplitParams, NormRopeParams, Pool1dParams,
    Pool2dParams, Pool3dParams, QuantI8Params, ReduceParams, ResizeNearest2xParams, ReverseParams,
    RnnParams, RopeParams, RoundToFormatParams, SampleParams, ScaledLowpParams, ScatterAddParams,
    SelectiveScanParams, SnakeBetaParams, SoftmaxParams, TopKParams, TransposeParams, UnaryParams,
    WelchPeaksGpuParams, WhereParams,
};

use super::attention_route::BAND_MASK_KIND;
use super::helpers::{MatmulCompute, MatmulQkvKind};

/// f32 → f16 element-wise cast, mirroring an arena region into the
/// f16 shadow buffer. Used as a pre-pass before `matmul_coop16` so
/// the matmul's A operand (a runtime activation, not a Param) is
/// readable as f16.
///
/// Currently unused — the matmul_coop16 kernel stages A through
/// workgroup-shared memory directly from the f32 arena. Kept for
/// future paths that may want a one-shot cast (e.g. before a chain
/// of f16-only kernels operating on a fixed activation region).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct CastF32ToF16Params {
    /// f32-element offset into the arena window.
    pub src_off: u32,
    pub len: u32,
    /// f16-element offset into whichever f16 buffer this step binds: the weight
    /// mirror, whose window starts at `f16_base_elem` rather than at element 0, so
    /// the mirror index is `src_off - f16_base_elem`; or the dense attention
    /// route's own operand buffer, whose regions are packed from element 0, so the
    /// index is that buffer's region start.
    pub dst_off: u32,
    /// A scalar applied on the way through, bitcast: `0` is "none" (the value is
    /// written as it is). The dense attention route folds the score scale into
    /// its Kᵀ cast, which is the one pass that already walks those operands —
    /// that is what lets the route spend no pass at all on the masked scale.
    pub scale_bits: u32,
}
unsafe impl bytemuck::Pod for CastF32ToF16Params {}
unsafe impl bytemuck::Zeroable for CastF32ToF16Params {}

/// Which `quant_i8.wgsl` entry point a [`Step::QuantI8`] dispatches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QuantI8Kernel {
    Quantize,
    Dequantize,
}

/// Which `scaled_lowp.wgsl` entry point a [`Step::ScaledLowp`] dispatches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScaledLowpKernel {
    QuantScale,
    Quantize,
    MatmulDecode,
}

/// Which `indexing_nd.wgsl` entry point a [`Step::IndexingNd`] dispatches.
///
/// Separate from `mahbot_rlx_gpu_dispatch::indexing::KernelKind` because that carries
/// the kernel's scalars, which here already live in [`IndexingNdParams`], and
/// because wgpu needs a fifth variant: the scatter prologue is its own
/// dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IndexingNdKernel {
    GatherNd,
    GatherElements,
    ScatterElements,
    ScatterNd,
    CopySanitize,
}

/// One dispatch step in the compiled schedule.
///
/// `dead_code` is allowed at the enum level: several variants carry
/// fields (mask_buf, meta_idx, compute_precision discriminants) that
/// are only consulted at compile time during bind-group construction,
/// or are kept to extend buffer lifetimes (mask_buf). A few variants
/// (CastF32ToF16, Copy, the unreachable F16 compute_precision) are
/// retained for future paths.
#[allow(dead_code)]
pub(crate) enum Step {
    CastF32ToF16 {
        params: CastF32ToF16Params,
    },
    Matmul {
        m: u32,
        k: u32,
        n: u32,
        /// The GEMM's column extent when this step dispatches one *chunk* of it: the
        /// convolution GEMM routes gather and multiply a conv's output columns a chunk at a
        /// time (`ConvColPanel`), so `n` is the chunk while the output slab is still the
        /// conv's whole `c_out × spatial`. The kernel pick and the tuning lookup read this —
        /// a chunk must not move a conv onto another kernel or another tuning bucket — and
        /// so does C's row stride (`MatmulParams::c_ld`); the dispatch grid and B's row
        /// stride read `n`. `0` means the step is the whole GEMM and `n` is the geometry.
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
        // True iff input B is a Param node — i.e. a model weight that
        // doesn't change between `run()` calls. Read from the f16
        // shadow buffer (half memory bandwidth) when set + the device
        // exposes SHADER_F16. Set at compile time; consulted only by
        // the dispatch arm's weight-side families — the two convolution
        // GEMM routes hold their weight in A, so this is false there, which
        // is what keeps those families out of reach at those two sites.
        b_is_param: bool,
        /// True iff this GEMM is the 1×1 pointwise-conv route. Its `m` is the
        /// output (channel) axis rather than a bucket row axis, so a narrowed
        /// active extent (PLAN L1) would leave the channels past it unwritten,
        /// and nothing else vetoes this step — so `safe_for_active_extent`
        /// refuses the mode for the whole graph, and `step_name` reports it as
        /// `conv1x1_gemm` in place of `matmul`.
        from_conv1x1: bool,
        // Compute precision for the inner FMA. F32 = full precision
        // (the historical / default path). F16 = mixed-precision
        // (operands cast to f16, multiply in f16 for 2× ALU on Apple,
        // accumulator in f32). Set at compile time from the IR's
        // dtype after AutoMixedPrecision policy, or by the conv GEMM
        // routes, whose weight in A leaves `conv_gemm` only CoopF32
        // and F32 to choose between.
        compute_precision: MatmulCompute,
    },
    Binary {
        params: BinaryParams,
    },
    /// The whole DAC snake `y = x + beta·sin²(alpha·x)` in one dispatch, in
    /// place of the five `binary`/`activation` steps it is written as (see
    /// `snake_beta.wgsl` and `detect_snake_beta_pattern`). A device element-wise
    /// step in `Step::Binary`'s sense: it reads its operands' arena slots at the
    /// addresses its params name and writes its own, and it honours the run's
    /// active extent by scaling its row count.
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
    /// The many-row attention route's masked scale: the scale, the logit cap
    /// and the five mask kinds `attention.wgsl`'s fused entry point applies, in
    /// place over a `[rows, cols]` score matrix the dense multiply just wrote
    /// (see `attention_route`). Rows are `(batch, head, query row)` major, so a
    /// row's mask address is derived from its index exactly as the fused kernel
    /// derives it. The softmax that follows is the ordinary dense one
    /// (`Step::Softmax`), over the same matrix.
    AttentionMask {
        params: AttentionMaskParams,
    },
    LayerNorm {
        params: LayerNormParams,
    },
    /// Native WGSL NCHW GroupNorm (replaces the whole-arena `GroupNormHost`
    /// staging on backends where GPU norms are trusted).
    GroupNorm {
        params: GroupNormParams,
    },
    /// Native WGSL `Op::LayerNorm2d` (channels-first, NCHW).
    LayerNorm2d {
        params: LayerNorm2dParams,
    },
    Cumsum {
        params: CumsumParams,
    },
    CumScan {
        params: CumScanParams,
    },
    /// Explicit host FFT (D2H → mahbot-rlx-cpu → H2D). The only `Op::Fft` step
    /// the backend has, so it carries every dtype / size / non-pow-2 form.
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
    ///
    /// The arena holds integer tensors as f32 *values*, so the adapter converts
    /// f32->i32 on the way in and back on the way out.
    FftQHost {
        src_byte_off: u32,
        dst_byte_off: u32,
        outer: u32,
        n_complex: u32,
        inverse: bool,
        norm_tag: u32,
        scale_tag: u32,
    },
    /// General `Op::Scan` recurrence — D2H the input span → run the compiled
    /// body loop on the CPU → H2D. Enables IIR (`biquad`/`sosfilt`) on wgpu.
    ScanHost {
        desc: mahbot_rlx_cpu::thunk::ScanHostDesc,
    },
    /// A nested-body op via arena readback + shared [`HostOpDesc`].
    HostOp {
        desc: mahbot_rlx_cpu::thunk::HostOpDesc,
        /// One flag per `desc.inputs` entry, in that order: whether that operand is a
        /// *parameter's* storage, by the graph. The run-time operand-fit net judges only
        /// the operands flagged here — the arena's record is keyed by byte offset alone, so
        /// only the graph can say which operands are its to judge
        /// (`crate::buffer::first_unstageable_operand`). Every other host step's
        /// `param_operand(s)` field means the same.
        param_operands: Vec<bool>,
    },
    /// Native CPU ScatterNd / ScatterElements / GatherNd / GatherElements
    /// via span readback (correct for `I64` indices; no mini-graph rebuild).
    ///
    /// The residual fallback for shapes [`Step::IndexingNd`] declines — packed
    /// I64 indices, non-f32 gathered elements, any non-overwrite reduction, and
    /// the two CPU-only ScatterElements branches.
    CpuIndexing {
        thunk: mahbot_rlx_cpu::thunk::IndexingThunk,
    },
    /// Native on-device ONNX ND indexing (`indexing_nd.wgsl`).
    ///
    /// Replaces the `Step::CpuIndexing` readback → CPU → upload round trip for
    /// the shapes [`mahbot_rlx_gpu_dispatch::indexing`] can plan. One step is one
    /// dispatch, so a scatter emits two: the `CopySanitize` prologue and then
    /// the scatter itself.
    IndexingNd {
        params: IndexingNdParams,
        kernel: IndexingNdKernel,
        meta_idx: usize,
    },
    /// Native general low-precision quantize / decode-GEMM (`scaled_lowp.wgsl`),
    /// replacing the generic CPU host route for `Op::ScaledQuantScale` /
    /// `ScaledQuantize` / `ScaledMatMul`.
    ScaledLowp {
        params: ScaledLowpParams,
        kernel: ScaledLowpKernel,
        /// 1-D thread count. Unused for `MatmulDecode`, which dispatches 16x16
        /// tiles derived from `params.m` / `params.n`.
        threads: u32,
    },
    /// Native INT8 `Op::Quantize` / `Op::Dequantize` (`quant_i8.wgsl`).
    QuantI8 {
        params: QuantI8Params,
        kernel: QuantI8Kernel,
        /// 1-D thread count — output WORDS for quantize, elements for dequantize.
        threads: u32,
    },
    /// Native `Op::BatchNormInference`, one thread per element.
    BatchNormInference {
        params: BatchNormInferenceParams,
        threads: u32,
    },
    /// Welch PSD top-K — D2H → mahbot-rlx-cpu → H2D.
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
    /// NCHW im2col host path (D2H → mahbot-rlx-cpu → H2D).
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
    /// Host fill for [`Op::RngNormal`] (fill → H2D).
    RngNormalHost {
        dst_byte_off: u32,
        len: u32,
        mean: f32,
        scale: f32,
        key: u64,
        op_seed: Option<f32>,
    },
    /// Host fill for [`Op::RngUniform`] (fill → H2D).
    RngUniformHost {
        dst_byte_off: u32,
        len: u32,
        low: f32,
        high: f32,
        key: u64,
        op_seed: Option<f32>,
    },
    /// f32 value-move / staging copy used to put a tensor where a kernel can
    /// bind it (e.g. a small param into the arena's tail scratch region) and to
    /// materialize a node whose slot differs from its input's. `copy_route`
    /// decides where it runs: a copy-kernel dispatch over a bind window covering
    /// both operands when one exists, otherwise a host round-trip. At run time a
    /// dispatch-routed copy joins the enclosing batch of device work instead of
    /// creating a submission of its own (`CopyRoute::joins_batch`); the host
    /// route keeps its own submission, its own waits and its own readback.
    BufferCopy {
        // u64: staging copies for >4 GiB GGUF decode arenas address tensors past
        // the 4 GiB mark; a u32 byte offset truncates and stages garbage.
        src_byte_off: u64,
        dst_byte_off: u64,
        bytes: u32,
    },
    Copy {
        params: CopyParams,
    },
    /// Numeric `Op::Cast` compute pass (`cast.wgsl`): float→int truncate+
    /// saturate, →Bool, or identity, on the f32-uniform arena. Distinct from
    /// `Copy` (which is a value-preserving move) so the cast semantics are
    /// explicit; identity casts still take the cheaper `BufferCopy` path.
    Cast {
        params: CastParams,
    },
    /// Standalone complex `Op::Cast` (`complex_cast.wgsl`): real↔C64,
    /// real↔C128, C64↔C128 lane moves on the f32-uniform arena. Kept off the
    /// fused-region path (the region kernel is scalar-per-f32-lane and cannot
    /// re-pair complex lanes). Dispatched over the complex-element index.
    ComplexCast {
        params: ComplexCastParams,
    },
    /// C64 element-wise binary (`binary_c64.wgsl`): Add/Sub/Mul/Div with each
    /// thread reading both `[re, im]` lanes of its operands. Excluded from
    /// `fuse_elementwise_chains` (the fused scalar-per-thread kernel can't read
    /// the partner `im` lane). Dispatched over the complex-element index.
    BinaryC64 {
        params: BinaryC64Params,
    },
    /// `|z|² = re² + im²` (`complex_wirtinger.wgsl` / `complex_norm_sq`).
    /// `n` is the complex-element count; output is real F32.
    ComplexNormSq {
        params: ComplexWirtingerParams,
    },
    /// Element-wise C64 conjugate: `(re, -im)` (`conjugate_c64`).
    ConjugateC64 {
        params: ComplexWirtingerParams,
    },
    /// Ternary-pruned radix-2 butterfly stage (`fft_butterfly_stage.wgsl`).
    FftButterflyStage {
        params: FftButterflyStageParams,
    },
    /// PLAN L2 — fused N-ary element-wise region. Lowered from
    /// `Op::ElementwiseRegion` by `MarkElementwiseRegions`. Kernel
    /// interprets the chain encoding per-element (saves N kernel
    /// dispatches + N global-memory round-trips vs the decomposed
    /// atomic ops).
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
    /// Host permutation for a virtual arena whose input and output cannot
    /// share one storage binding window.
    TransposeHost {
        in_byte_off: usize,
        out_byte_off: usize,
        in_dims: Vec<u32>,
        out_dims: Vec<u32>,
        in_strides: Vec<usize>,
        /// Whether the operand read (`in_byte_off`) is a parameter's storage — see
        /// [`Step::HostOp`]'s `param_operands`.
        param_operand: bool,
    },
    /// Host slice for a virtual arena whose source and destination straddle
    /// storage binding windows.
    NarrowHost {
        in_byte_off: usize,
        out_byte_off: usize,
        outer: u32,
        inner: u32,
        axis_in_size: u32,
        start: u32,
        axis_out_size: u32,
        /// Whether the operand read (`in_byte_off`) is a parameter's storage — see
        /// [`Step::HostOp`]'s `param_operands`.
        param_operand: bool,
    },
    Narrow {
        params: NarrowConcatParams,
    },
    /// One row cut into 2–3 contiguous last-axis pieces, one dispatch where the
    /// decompose emits one `narrow` per piece (`narrow_split.wgsl`).
    NarrowSplit {
        params: NarrowSplitParams,
    },
    Concat {
        params: NarrowConcatParams,
    }, // one Step per input
    /// Every input of one `Op::Concat` copied in one dispatch, where the form
    /// above costs one per input (`concat_many.wgsl`).
    ConcatMany {
        params: ConcatManyParams,
    },
    /// Host Concat when inputs/output cannot share one ≤4 GiB bind window
    /// (sharded arenas / F5-scale DiT). Reads each operand separately so the
    /// span need not be contiguous.
    ConcatHost {
        dst_byte_off: usize,
        outer: u32,
        inner: u32,
        total_axis: u32,
        /// `(src_byte_off, axis_len, numel)` per input.
        inputs: Vec<(usize, u32, u32)>,
        /// One flag per `inputs` entry, in that order — see [`Step::HostOp`]'s
        /// `param_operands`.
        param_operands: Vec<bool>,
    },
    /// Host-merge selected Concat pieces into an output that other inputs already
    /// filled via GPU Concat (cross-shard leftovers).
    ConcatHostPieces {
        dst_byte_off: usize,
        outer: u32,
        inner: u32,
        total_axis: u32,
        inputs: Vec<(usize, u32, u32)>,
        /// Axis start position for each entry in `inputs`.
        starts: Vec<u32>,
        /// One flag per `inputs` entry, in that order — see [`Step::HostOp`]'s
        /// `param_operands`.
        param_operands: Vec<bool>,
    },
    Gather {
        params: GatherParams,
    },
    GatherAxis {
        params: GatherAxisParams,
    },
    /// Rows out of a packed GGUF Q8_0 table, dequantised on device — the
    /// `mahbot.gather_packed` route (`kernels/gather_packed.wgsl`). An ordinary
    /// device step: no host round trip, no submission of its own.
    GatherPacked {
        params: GatherPackedParams,
    },
    Attention {
        params: AttentionParams,
        mask_buf: Option<wgpu::Buffer>,
    },
    Rope {
        params: RopeParams,
    },
    /// RmsNorm over head rows, then the NeoX rotation of each row's halves —
    /// one dispatch where the decompose emits two (`kernels/norm_rope.wgsl`).
    NormRope {
        params: NormRopeParams,
    },
    Expand {
        params: ExpandParams,
        meta_idx: usize,
    },
    /// Native WGSL `Op::Reverse` (per-axis flip), per-axis dims/strides/flags in
    /// the meta storage buffer.
    Reverse {
        params: ReverseParams,
        meta_idx: usize,
    },
    /// Host broadcast when GPU Expand cannot cover the full output window
    /// (sharded F5 DiT: large Expand was only filling a prefix).
    ExpandHost {
        in_byte_off: usize,
        out_byte_off: usize,
        in_dims: Vec<u32>,
        out_dims: Vec<u32>,
        /// Whether the operand read (`in_byte_off`) is a parameter's storage — see
        /// [`Step::HostOp`]'s `param_operands`.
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
    /// GPU im2col: gather a conv's receptive fields into a `col` matrix in the
    /// arena scratch tail, one panel per image of the batch. Always immediately
    /// followed by a `Step::Matmul` (weight @ col → NCHW output, one image per
    /// z slice), whose kernel `conv_gemm` picks. `images` is the grid's z extent —
    /// the uniform the shader reads does not carry it.
    Im2ColGpu {
        params: Im2Col2dParams,
        images: u32,
    },
    /// 2D register-blocked 1D conv (`conv1d_tiled.wgsl`) — same `Conv2dParams`
    /// as `Conv2d` but a `TCO×TL` output tile per thread that reuses the input
    /// across output channels. Used for the `one_d` (kw==1) vocoder convs.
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
    /// The convolution GEMM routes' implicit form (`conv1d_implicit.wgsl`): the
    /// direct cooperative entry's 32×32 tile with B gathered through the conv's
    /// taps into workgroup memory, so no im2col panel is materialised. One
    /// workgroup covers one row group — three output row tiles — and the grid's `y`
    /// adds one group for every 96 rows of output past the first, so the gather
    /// serves every tile of its own group. Admitted only for the shape class the
    /// route wins in — see the `Op::Conv` arm in `compile/lower.rs`.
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
    /// The mel front-end's per-frame framing (`narrow` + `reshape` per frame,
    /// stacked by one `concat`) lowered to a single strided read of the source —
    /// `frames.wgsl`. See `lower.rs`'s `detect_frames_pattern`.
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
    /// Native WGSL Mamba-2 SSD scan (state_size ≤ 256).
    Mamba2 {
        params: Mamba2Params,
    },
    /// Native WGSL GRU, one dispatch per (layer, dir), hidden ≤ 256.
    Gru {
        params: GruParams,
    },
    /// Native WGSL Elman RNN, one dispatch per (layer, dir), hidden ≤ 256.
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
    /// Int8 block dequant+matmul on the host (Kitten / ONNX Int8BlockAsym).
    ///
    /// The wgpu SPIR-V `dequant_matmul` path is wrong on discrete NVIDIA
    /// (Kitten NSF → ~0.05 DC mush) while Apple Metal is fine, so the
    /// non-GGUF DequantMatMul is hosted there.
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
    /// MLX affine / mxfp4 / mxfp8 on-device WGSL dequant-matmul.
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
    /// NCHW Conv2d on the host (discrete Vulkan/DX12 wgpu).
    ///
    /// Kitten's vocoder is dominated by 1×L "2d" convs; the SPIR-V tiled/direct
    /// paths still collapse NSF on NVIDIA even when Int8 dequant is hosted.
    /// Absolute byte offsets (may be weight-tagged).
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
    /// Split-binding embedding gather for >4 GiB arenas. The table and the
    /// idx/output slots are more than one ≤4 GiB binding window apart, so the
    /// single-arena-binding `Step::Gather` cannot reach the output. Runs as a host
    /// segment: its own submission and its own copy-back.
    /// BYTE offsets are u64 (arena exceeds 4 GiB).
    GatherSplit {
        n_out: u32,
        n_idx: u32,
        dim: u32,
        vocab: u32,
        /// Added to each f32 index before truncation, as the folded `Add` did.
        idx_bias: f32,
        table_byte_off: u64,
        idx_byte_off: u64,
        out_byte_off: u64,
    },
    /// GGUF K-quant — host fused dequant+matmul between GPU segments.
    ///
    /// Plan-time classification, and a conservative over-approximation: at run
    /// time a call of the tiled one-row arm with an addressable X window — one
    /// row, and the row-grouped GEMM above one — is device-only work the run
    /// encodes into the enclosing batch
    /// ([`crate::gguf_gpu::DequantMatmulPath::OneRowDevice`] /
    /// [`crate::gguf_gpu::DequantMatmulPath::GroupedDevice`]), and so is Q8_0's
    /// multi-row call, which that ladder admits over the scheme's own 32-element
    /// blocks rather than the staged tile.
    DequantMatmulGguf {
        m: u32,
        k: u32,
        n: u32,
        scheme_id: u32,
        // Arena BYTE offsets must be u64: GGUF decode arenas exceed 4 GiB
        // (Orpheus-3B Q4_K_M is ~10 GiB), so a u32 byte offset truncates for
        // any tensor past the 4 GiB mark and the host dequant reads garbage.
        x_byte_off: u64,
        w_byte_off: u64,
        out_byte_off: u64,
    },
    /// GGUF K-quant — host fused dequant+grouped matmul between GPU segments.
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
    /// MLX-affine MoE grouped matmul on the host (no SPIR-V kernel; mirrors
    /// [`Step::DequantMatmulMlxHost`] with a stacked-expert weight + idx).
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
    /// Gated-DeltaNet scan (qwen35 / Bonsai linear layers).
    /// `use_gpu=false` forces host readback (`RLX_WGPU_GDN_HOST=1`).
    GatedDeltaNet {
        params: GatedDeltaNetParams,
        /// Host-path byte offsets (only used when `use_gpu` is false).
        /// `u64` so logical addresses on >4 GiB sharded arenas are not truncated.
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
    /// Native WGSL LSTM, one dispatch per (layer, dir), hidden ≤ 256.
    LstmGpu {
        params: LstmParams,
    },
    /// Host-staged NCHW `Op::ConvTranspose2d` (compact-staged through the
    /// conv-backward-input kernel where the geometry permits, the whole-arena
    /// CPU kernel otherwise).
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
    /// Native WGSL `Op::ConvTranspose2d`: the 3-D gather with its depth axis
    /// pinned to one (reuses [`Conv3dParams`] layout, `d = d_out = kd = 1`).
    ///
    /// The whole operator, and so the destination for every 2-D form
    /// [`Step::ConvTranspose2dTiled`] does not claim.
    ConvTranspose2d {
        params: Conv3dParams,
    },
    /// Native WGSL `Op::ConvTranspose2d` in its phase-decomposed tiled GEMM
    /// (reuses [`Conv3dParams`] layout; see `conv_transpose2d_tiled.wgsl`).
    ///
    /// A fast path *over* [`Step::ConvTranspose2d`], not a replacement: only
    /// the unit-height, unit-batch, ungrouped, undilated `k ≤ 2·s` family
    /// reaching here is proven for it (`lower.rs`,
    /// `conv_transpose2d_tiled_fits`), and everything else keeps the gather.
    /// The distinct name is what makes the serving form attributable: a
    /// measurement of this operation has to be able to say which of the two it
    /// timed.
    ConvTranspose2dTiled {
        params: Conv3dParams,
    },
    /// Native WGSL `Op::ConvTranspose3d` (reuses [`Conv3dParams`] layout).
    ConvTranspose3d {
        params: Conv3dParams,
    },
    /// Host-staged NCDHW `Op::ConvTranspose3d`.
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
    /// Host-staged NCHW GroupNorm (readback → CPU → writeback).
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
    /// Host-staged NCHW LayerNorm2d (readback → CPU → writeback).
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
    /// Host-staged nearest 2× upsample on NCHW (readback → CPU → writeback).
    ResizeNearest2xHost {
        src_byte_off: u32,
        dst_byte_off: u32,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
    },
    /// Host-staged batch-general reverse/flip (readback → CPU → writeback).
    ReverseHost {
        src_byte_off: u32,
        dst_byte_off: u32,
        dims: Vec<u32>,
        rev_mask: Vec<bool>,
        elem_bytes: u32,
    },
    /// Host-staged ArgMax/ArgMin (readback → CPU → writeback).
    ArgReduceHost {
        src_byte_off: u32,
        dst_byte_off: u32,
        outer: u32,
        reduced: u32,
        inner: u32,
        is_max: bool,
    },
    /// Host-staged `Op::AxialRope2d` (readback → CPU → writeback).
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
    /// Native WGSL `Op::ResizeNearest2x` (NCHW nearest 2× upsample).
    ResizeNearest2x {
        params: ResizeNearest2xParams,
    },
    /// Native WGSL `Op::AxialRope2d`.
    AxialRope2d {
        params: AxialRope2dParams,
    },
    /// Native WGSL `Op::RoundToFormat`.
    RoundToFormat {
        params: RoundToFormatParams,
    },
    /// Native WGSL `Op::DoubleSingle`.
    DoubleSingle {
        params: crate::kernels::DoubleSingleParams,
    },
    /// Raw-GPU custom op (`WgpuGpuKernel`): a WGSL compute dispatch straight
    /// against the arena buffer, no host roundtrip. Its bind group + storage
    /// params buffer live in the parallel `bind_groups` / `uniforms` vecs like
    /// any other GPU step; `name` resolves the cached pipeline at dispatch.
    WgpuGpuKernel {
        name: String,
        workgroups: (u32, u32, u32),
    },
    /// Generic host-delegate for any `onnx.*` custom op with a registered mahbot-rlx-cpu
    /// reference kernel but no wgpu shader (Einsum / Mod / ScatterND / …). Stages
    /// each operand off-GPU (dtype-aware, per its `Shape`), runs the CPU
    /// reference, and writes the result back. See `crate::custom_host`.
    CustomHost {
        name: String,
        // `usize`, not `u32`: a parked param's offset carries `WEIGHT_BUF_TAG`.
        in_specs: Vec<(usize, mahbot_rlx_ir::Shape)>, // (byte_off, shape)
        out_byte_off: usize,
        out_shape: mahbot_rlx_ir::Shape,
        attrs: Vec<u8>,
    },
    FusedResidualLn {
        params: FusedResidualLnParams,
    },
    /// Split-write QKV matmul. Replaces a (FusedMatMulBiasAct → Narrow×3)
    /// pattern with one dispatch that writes Q, K, V into separate
    /// contiguous buffers from a single matmul pass. See
    /// `kernels/matmul_qkv.wgsl`.
    MatmulQkv {
        params: MatmulQkvParams,
        kind: MatmulQkvKind,
    },
    /// Batched matmul reading A / B through strided views
    /// (`matmul_coop_f32_strided`); lowered from `crate::unfuse::STRIDED_BMM`.
    MatmulStrided {
        params: MatmulStridedParams,
    },
    /// `fused_residual_ln_tee` — does (Add → LN) but writes the sum to
    /// a separate arena slot (the eliminated Add's old slot). Fires
    /// when the Add has multi-consumer downstream (vision pre-norm).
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
    /// The dispatch's workgroup count: one per 64-element run of any piece.
    ///
    /// The step copies the **planned** run whatever extent the walk is at, and that
    /// is not an omission: the axis a walk trims is the leading one, which is not
    /// necessarily this concat's — a framing over a row source stacks
    /// `[1, B, frame_len]` pieces, so the walked axis is `B`, inside `inner`, and
    /// the `narrow`s that built the pieces have already trimmed it. Shortening the
    /// concat axis there drops frames they wrote. Rows past the walk that this step
    /// still writes are rows nothing reads at that extent.
    pub fn workgroups(&self) -> u32 {
        self.ins[..self.count as usize]
            .iter()
            .map(|e| (e[1] * self.inner).div_ceil(super::MOVE_WORKGROUP))
            .sum()
    }
}

impl Step {
    /// True when this Step variant honors active-extent dispatch (PLAN L1).
    /// Coverage: simple element-wise + reductions + matmul + linalg
    /// + reductions/argmax/topk/sample + gather + conv + pool +
    /// scatter (zero output + scale num_updates) + macros gated to
    /// batch=1 (Attention, SelectiveScan).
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
            // LayerNorm2d: one workgroup per (batch, spatial) position and
            // full-extent `plane` strides are baked at compile time; the step
            // never scales, so it must not veto the whole-graph active-extent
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
            | Step::BufferCopy { .. } => true,
            // FFT: full-extent transform per row, no active-extent
            // scaling. Marking true so a graph that mixes FFT with
            // active-extent-safe ops still gets the optimization for
            // the rest of the schedule.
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
            // The 1×1 pointwise-conv route's `m` is the output-channel axis, so
            // scaling it would leave channels unwritten; veto the mode for the
            // whole graph, as the im2col gather does for the gather route.
            Step::Matmul {
                from_conv1x1: true,
                ..
            } => false,
            // Matmul: c_batch_stride is set at compile time at full m,
            // independent of params.m. With scaled m, threads with
            // global_row >= m early-return; per-batch output offsets
            // stay correct. Safe at any batch.
            Step::Matmul { .. } => true,
            // im2col params (offsets + spatial extents) are baked at compile
            // time for a fixed conv shape; they cannot be active-extent
            // scaled. Returning false disables the fast path for any graph
            // that contains an im2col conv (conv-heavy models don't use it).
            // im2col params (offsets + spatial extents) are baked at compile
            // time for a fixed conv shape, and the implicit route's extents
            // (`out_len`, `c_out`) are its gather's own: neither has a folded
            // extent to scale, so both veto the mode for the whole graph.
            Step::Im2ColGpu { .. } | Step::Conv1dImplicit { .. } => false,
            // Unlike im2col, this one scales, and the trim lands on the frames a
            // caller bucketing the frame axis reads: `total` counts whole frames
            // (`outer · n_frames · frame_len`, row-major in frame order, and the
            // fold is only taken where `outer == 1`), so the runner's
            // `ceil(total · active/upper)` is the destination's own prefix — out to
            // a frame boundary when the ratio divides, and part-way into a frame
            // when it does not (the pin's `ceil(390 · 1/100)` = 4 words, the first
            // frame's head), where the per-row steps this replaces would have cut a
            // word out of *every* frame instead. Where a source carries rows of its
            // own the fold is not taken at all (see `detect_frames_pattern`), so
            // those steps keep their own scaling rather than losing the mode.
            Step::Frames { .. } => true,
            // Generic host custom-op reads exact per-node shapes off the arena;
            // disable the active-extent optimization when one is present.
            Step::CustomHost { .. } => false,
            // Raw-GPU custom op: window/params/workgroups are baked at compile
            // time from the full shapes — no active-extent scaling.
            Step::WgpuGpuKernel { .. } => false,
            // Same active-extent reasoning as Matmul: per-batch output
            // strides are baked at compile time, scaling m only adjusts
            // the per-thread bound check.
            Step::MatmulQkv { .. } => true,
            // Strides are fixed at compile time from the full shapes.
            Step::MatmulStrided { .. } => false,
            Step::CastF32ToF16 { .. } => true,
            // Attention: WGSL kernel uses `seq_q_stride`/`seq_k_stride`
            // (full extent, set at compile time) for per-(batch, head)
            // offset math, and `params.seq_q`/`params.seq_k` for loop
            // bounds only. Scaling seq_q/seq_k shrinks the iteration
            // without corrupting per-head strides. Safe at any batch.
            Step::Attention { .. } => true,
            // SelectiveScan: WGSL kernel uses `params.seq_stride`
            // (full extent, set at compile time) for per-batch stride
            // math; `params.seq` is the loop bound only. Safe at any
            // batch under active-extent scaling of seq.
            Step::SelectiveScan { .. } => true,
            // GatedDeltaNet: same seq_stride discipline as SelectiveScan.
            // Host fallback does not scale (full arena readback).
            Step::GatedDeltaNet { use_gpu: true, .. } => true,
            Step::GatedDeltaNet { use_gpu: false, .. } => true,
            // Mamba2: same seq_stride discipline as SelectiveScan.
            Step::Mamba2 { .. } => true,
            // GRU/RNN: per-batch workgroups; seq_stride is full-extent, seq is
            // the loop bound only. Safe under active-extent scaling.
            Step::Gru { .. } => true,
            Step::Rnn { .. } => true,
            Step::LstmGpu { .. } => true,
            // Narrow + Concat: kernel iterates `params.total` in
            // row-major order with outer as the leading dim. Scaling
            // total by actual/upper effectively scales outer by the
            // same factor (since total = outer * axis_size * inner).
            // Output positions past scaled_total stay untouched.
            // **Conservative assumption**: bucket axis is outer.
            // Cases where the bucket axis is the narrow/concat axis
            // itself are unsafe — fall back to full extent there.
            Step::Narrow { .. } => true,
            // The split copy's only extent is a row width, not a row count: it
            // never scales, so it must not veto the whole-graph gate (same call
            // as `LayerNorm2d`).
            Step::NarrowSplit { .. } => true,
            Step::Concat { .. } => true,
            // ConcatMany copies the planned run, which is correct at any extent
            // (see `ConcatManyParams::workgroups`): the axis the walk trims is not
            // necessarily this concat's, so the step shortens nothing.
            Step::ConcatMany { .. } => true,
            // Rope: WGSL kernel uses `seq_stride` (full extent, set
            // at compile time) for per-batch buffer offset math and
            // explicit `batch` for index decomposition. `params.seq`
            // and `params.n_total` are runtime-scaled iteration
            // bounds. Safe at any batch.
            Step::Rope { .. } => true,
            // NormRope: `seq` is the only scaled extent; the head-row offsets
            // are derived from it inside the kernel.
            Step::NormRope { .. } => true,
            // Transpose: precomputed `bucket_outermost` flag in
            // params (set to 1 at compile time iff `perm[0] == 0`).
            // Active path scales `out_total` by `actual / upper`
            // proportional to `out_dim_0`. Other transposes (where
            // bucket axis moves) fall back to full extent.
            Step::Transpose { params, .. } => params.bucket_outermost == 1,
            // Expand: when `bucket_outermost==1`, run/dispatch scale `out_total`.
            // When 0 (broadcast into the bucket axis), launch stays full-extent
            // but must NOT veto the whole-graph active-extent gate — Bonsai-27B
            // has many such expands and was stuck computing full max_seq.
            Step::Expand { .. } => true,
            // Reverse: the run path scales `total` exactly when
            // `scale_leading == 1` (the bucket axis is not flipped) and stays
            // full-extent otherwise — the same per-instance decision
            // `Step::Expand` makes.
            Step::Reverse { .. } => true,
            // Only `n_idx` is a bucket axis (the gathered rows); the table's own
            // geometry is not, so this scales exactly as `Step::Gather` does and
            // must not veto the gate for the rest of the schedule.
            Step::GatherPacked { .. } => true,
            // The `meta` strides are baked from the full shape, so shrinking the
            // thread count alone would decompose flat positions against the
            // wrong extents, so these steps skip `scale()`.
            Step::IndexingNd { .. } => false,
            // Shapes are baked into the params; scaling only the thread count
            // would quantize a prefix and leave the rest stale.
            Step::ScaledLowp { .. } => false,
            // Shapes are baked into the params; scaling only the thread count
            // would quantize a prefix and leave the rest stale.
            Step::QuantI8 { .. } | Step::BatchNormInference { .. } => false,
            // The many-row attention route's masked scale: its rows are
            // `(batch, head, query row)` major and the regions the route bumps
            // through are sized in that order, so no single folded extent can be
            // rescaled to leave exactly the rows the caller asked for untouched —
            // the score multiply's own `m` is the local query row, which is not
            // the bucket axis either. Vetoing the mode for the whole graph is the
            // conservative half of that (the mode is all-or-nothing), and the
            // fused path this route replaces keeps whatever extent it had.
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
        // The two-sided band kernel is a different pipeline from the fused
        // entry's (`kernels::attention_band_kernel`, picked from the mask kind),
        // so the schedule report names it rather than folding it into
        // `"attention"`: a kind-5 step's cost is the band's, not a dense pass's.
        Step::Attention { params, .. } if params.mask_kind == BAND_MASK_KIND => "attention_band",
        Step::Attention { .. } => "attention",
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

/// Whether a device step owns a slot in an executable's `uniforms` and
/// `bind_groups`: every step that does not run on the host. It fixes the slot
/// *order*: the compile-time allocation and the uniform staging loop both walk
/// the schedule by this rule, and `set_sample_seeds` walks `uniforms` by it. The
/// run loop advances `gpu_ui` for every step it dispatches or skips at this run's
/// extent (whose pre-built bind group still occupies its index), but not for a
/// `step_is_tail_host` step, which it passes over at the top of the pass — that
/// is safe because the placement guard admits such a step only as the
/// schedule's last, so no later step's index moves. A new family that owns no
/// slot must be added here.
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
        | Step::BufferCopy { .. } => true,
        _ => false,
    }
}

/// The kinds [`step_runs_on_host`] calls host work whose route may still hand the step to
/// the enclosing device batch: `Step::DequantMatmulGguf` (a provably device-only packed
/// multiply, `WgpuExecutable::joined_dequant_gguf`, dispatched into the batch's open pass)
/// and `Step::BufferCopy` (a copy whose route answer is the device one,
/// `CopyRoute::joins_batch`, encoded into the batch's encoder). `run.rs`'s
/// `step_breaks_batch` applies this as the one term in front of both of its join arms, and
/// the plan-time placement guard [`assert_hosted_audio_step_placement`] reads the same set —
/// so a third join arm has to be named here, or its own arm would never fire on a step this
/// says nothing about.
pub(crate) fn step_may_join_batch(step: &Step) -> bool {
    matches!(
        step,
        Step::DequantMatmulGguf { .. } | Step::BufferCopy { .. }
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
        // Discrete Vulkan/DX12: Kitten NSF collapses when Binary/Unary follow
        // MatMul in the same compute pass (peak ~0.05). End the pass so the
        // matmul writes are visible before elementwise. Metal is fine without.
        //
        // `BufferCopy` is in the `prev` list because a *joined* copy is dispatched
        // work in the run's batch (in a pass of its own), so this arm now decides
        // for it: it keeps elementwise work in a pass of its own after the copy,
        // where the copy's own command buffer used to put it there.
        //
        // `AttentionMask` is the many-row attention route's masked scale — a
        // pass over the score matrix a `Step::Matmul` has just written, in place
        // — so it is the same read-after-matmul shape as the kernels above.
        //
        // `Frames` is a producer in that same shape: one dispatch writing the
        // whole frame matrix an elementwise front-end reads back.
        //
        // `GatherPacked` is `Gather`'s device twin — it writes f32 rows a following
        // elementwise step reads — so it is a producer on the same terms.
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
                    | Step::Gather { .. }
                    | Step::GatherPacked { .. }
                    | Step::Frames { .. }
                    | Step::Reduce { .. }
            )
        }
        _ => false,
    }
}

/// REFUSED: the hosted-audio-step placements this route's walk cannot execute.
///
/// `Step::WelchPeaksHost` / `Step::LogMelHost` are the one
/// family the run's walk does not walk: the device batch skips them (`run_inner`'s pass
/// loop) and `run_tail_host_audio_ops` performs every one of them once the whole schedule
/// has been walked, out of the batch that got there. So the only executable arrangement
/// is *the hosted audio steps as the schedule's last steps, with the device work that
/// feeds them in the same batch* — drop either half and the arrangement does not return,
/// or does not write what its consumer reads.
///
/// Measured — macOS, wgpu over Metal, Apple M3 Pro, each arrangement in its own process, at
/// spectrum `[3, 64]` (`n_fft = 32`), filters `[8, 17]`, mel `[3, 8]` (the packed
/// arrangement adds `x [1, 256]` and a 9216-byte Q4_K `[256, 64]` weight, mel `[1, 8]`).
/// The refused arrangements were measured before this guard landed; the preserved one and
/// the two switch states are pinned by `tests/hosted_audio_step_placement.rs`:
///
/// * `mel_only` (`[log_mel_host]`): **never returned**, killed at a 45 s bound; 771/771
///   `sample(1)` frames in `run_inner → step_breaks_batch` — the walk, not a GPU wait.
/// * `mel_then_device` (`[binary, log_mel_host, binary]`): **exit 101 in <0.1 s**, panic
///   `src/backend/run.rs:931:57: index out of bounds: the len is 2 but the index is 2` —
///   the later device step's own uniform write runs past the vector.
/// * `mel_then_argmax` (`[binary, log_mel_host, wgpu_gpu_kernel]`): **returned**, its
///   consumer reading 24 zeros for the mel where the host log-mel of that spectrum is
///   finite (1.016…1.483), and an argmax of `[0,0,0]` where the host's is `[7,7,7]` —
///   the reading this fixture gave while `ArgMax` lowered to `Step::ArgReduceHost`
///   unconditionally. It now lowers to the builtin arg-reduce GPU kernel — a *device*
///   step, since the operand and the output share one arena window — so the arrangement
///   is `mel_then_device`'s with that kernel in place of the `binary`, and the refusal
///   names the kernel.
/// * `device_then_mel` under `RLX_WGPU_ONE_OP_PER_PASS=1` and under
///   `RLX_WGPU_SNAPSHOT=1`: **never returned**, killed at a 40 s bound; the snapshot run
///   printed its step-0 line and then stalled.
/// * `device_then_mel` / `mel_then_backward` / `packed_then_mel` / `copy_then_mel`, no
///   switches: each returned, its own check inside its child holding — the log-mel
///   arrangements against the route's own host reference at `1e-6` (the copy one's over
///   the row its copy wrote), the packed one on the degeneracy bar.
/// * `copy_then_mel` under `RLX_WGPU_HOST_BUFFER_COPY=1`: **stopped loudly** — the plan
///   admits a copy in front of the tail because its route is a run-time answer, and this
///   is the run whose answer is the host one (the packed multiply's join is not reachable
///   this way: no lever declines it).
///
/// Inferred rather than observed, from the walk and the uniform pre-pass: that the spin is
/// precisely the non-advancing `continue` in the run's host path (the site this function's
/// run-time twin guards); the pre-pass cursor's provenance in the `mel_then_device` panic;
/// that the snapshot stall is that same walk; and that those zeros are the never-written
/// slot rather than a genuine zero mel.
///
/// This check is two halves, both at plan time, before anything runs: the deferred steps
/// must be the schedule's tail, and the step in front of the tail must be one the walk can
/// carry a batch over. A run-time `assert!` in the walk covers what the plan cannot settle
/// — the switches, and a joinable step whose route declines the join.
///
/// The guard is four sites: this function, its call at the end of
/// `compile_static_inner` (`compile/lower.rs`), the one `assert!` in the walk
/// (`run.rs`), and the `step_may_join_batch` term `step_breaks_batch` gates both its
/// join arms with (behaviour-neutral there — each arm already answers false for every other
/// kind).
///
/// Residuals: (a) the switch-reached states are *stopped*, not made to advance — the two
/// switches above now stop a graph of this family loudly where they used to hang; (b) a
/// plan-host step in front of the tail is admitted although its join is a run-time answer,
/// and a run whose route declines the join stops loudly — pinned end to end by
/// `copy_then_mel` under `RLX_WGPU_HOST_BUFFER_COPY=1`, and for the packed multiply by
/// reading the walk only (the bisect levers turn Q1_0/Q8_0's arms off, not Q4_K's, so
/// nothing declines that one); (c) the uniform pre-pass's cursor still charges a deferred
/// step a slot, which is unreachable through this route once the refusal holds.
///
/// The capability consequence, exact: on this route the family is usable only where such a
/// step is last — the hosted steps ending the schedule — *and* device work precedes them in
/// the same batch (a joined packed multiply or buffer copy counts as that device work).
/// "Usable only at the tail" would be wrong: the device work in the same batch is the other
/// half. Generated op-coverage cannot express this (it is membership per backend), so the
/// restriction is recorded here.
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
    // A hosted step is reached from inside a device batch: the walk skips these steps
    // while carrying a batch over them, and performs them from that batch once the
    // schedule ends. A step that is device work, or one whose kind may join the batch
    // ([`step_may_join_batch`] — a packed multiply, a buffer copy), can carry it; a
    // step this route runs on the host cannot. The join itself is a run-time answer, so
    // a joinable step is admitted here and a run that declines the join stops loudly in
    // the walk (`run.rs`).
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

    /// The premise [`crate::gguf_gpu::dequant_route_defers_host_read`] states at the
    /// plan site: `step_is_tail_host` is this backend's only deferral of a host
    /// *read* — the host tensor cache defers uploads, the other direction — and no
    /// packed step is one. The table below is hand-maintained (a new packed step
    /// variant belongs in it) and is the one part the compiler cannot complete.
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

    /// The placement rule, on hand-built schedules: a hosted audio step is served only
    /// when it is last and the step in front of it is one the walk can carry a batch
    /// over — device work, or the two kinds whose route may join the batch.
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

        // Served: device work in front of the tail, several family steps in a row, a
        // joinable host step in front, and a schedule with no hosted step at all.
        for ok in [
            vec![device(), mel()],
            vec![device(), mel(), peaks()],
            vec![copy(), mel()],
            vec![packed(), mel()],
            vec![device(), device()],
        ] {
            assert_hosted_audio_step_placement(&ok);
        }

        // Refused: one case per refusal the guard can raise — nothing in front of the tail,
        // a plain host step in front of it, and a step after the deferred one — each of
        // which must name the arrangement it is about. The first and the third are real
        // graphs in `tests/hosted_audio_step_placement.rs`, which needs an adapter; this
        // table is where the rule is pinned without one, and no fixture there builds the
        // host-step predecessor, so this is its only pin.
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
