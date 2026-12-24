// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(unsafe_op_in_unsafe_fn)]
use crate::thunk::*;

/// Instrumentation: count of `FusedNomicLayer` thunks emitted by the full-layer fusion in this process.
pub static FUSED_NOMIC_LAYER_COUNT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
/// Storage width of one lane of a fused region operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneKind {
    F32,
    F16,
    Bf16,
    F64,
}

impl LaneKind {
    /// Pick the lane from the width the memory plan actually assigned.
    pub fn resolve(dtype: mahbot_rlx_ir::DType, elem_bytes: usize) -> Self {
        match (dtype, elem_bytes) {
            (mahbot_rlx_ir::DType::F16, 2) => LaneKind::F16,
            (mahbot_rlx_ir::DType::BF16, 2) => LaneKind::Bf16,
            (mahbot_rlx_ir::DType::F64, 8) => LaneKind::F64,
            _ => LaneKind::F32,
        }
    }

    /// Read one lane and widen it to the region's `f32` working precision.
    ///
    /// # Safety
    /// `base + off` must point at a slot of at least `(idx + 1)` lanes.
    #[inline(always)]
    pub unsafe fn load(self, base: *const u8, off: usize, idx: usize) -> f32 {
        unsafe {
            let p = base.add(off);
            match self {
                LaneKind::F32 => *(p as *const f32).add(idx),
                LaneKind::F16 => half::f16::from_bits(*(p as *const u16).add(idx)).to_f32(),
                LaneKind::Bf16 => half::bf16::from_bits(*(p as *const u16).add(idx)).to_f32(),
                LaneKind::F64 => *(p as *const f64).add(idx) as f32,
            }
        }
    }

    /// Narrow the region's `f32` result back into one lane.
    ///
    /// # Safety
    /// `base + off` must point at a writable slot of at least `(idx + 1)` lanes.
    #[inline(always)]
    pub unsafe fn store(self, base: *mut u8, off: usize, idx: usize, v: f32) {
        unsafe {
            let p = base.add(off);
            match self {
                LaneKind::F32 => *(p as *mut f32).add(idx) = v,
                LaneKind::F16 => *(p as *mut u16).add(idx) = half::f16::from_f32(v).to_bits(),
                LaneKind::Bf16 => *(p as *mut u16).add(idx) = half::bf16::from_f32(v).to_bits(),
                LaneKind::F64 => *(p as *mut f64).add(idx) = v as f64,
            }
        }
    }
}

/// A pre-compiled kernel call with all args resolved to arena offsets.
#[derive(Clone, strum_macros::IntoStaticStr)]
pub enum Thunk {
    /// Skip (Input/Param already in arena)
    Nop,
    /// Fused element-wise region: ONE pass applies the whole `chain` of scalar steps per output element
    /// (bias-add → relu → … collapse into a single kernel, no intermediate tensors).
    ElementwiseRegion {
        dst: usize,
        len: u32,
        input_offs: Vec<usize>,
        chain: Vec<mahbot_rlx_ir::op::ChainStep>,
        scalar_input_mask: u32,
        input_modulus: [u32; 16],
        /// Storage lane of each input, parallel to `input_offs`.
        in_lanes: Vec<LaneKind>,
        /// Storage lane of `dst`.
        out_lane: LaneKind,
    },
    /// C = A @ B (BLAS sgemm)
    Sgemm {
        a: usize,
        b: usize,
        c: usize,
        m: u32,
        k: u32,
        n: u32,
    },
    /// `C[m,n] = A[m,k](f32) @ B[k,n](BF16)` — dequant-on-the-fly GEMM with a BF16 right-hand (half the
    /// weight memory traffic; used for a bf16-resident LM head).
    SgemmHalf {
        a: usize,
        b: usize,
        c: usize,
        m: u32,
        k: u32,
        n: u32,
        a_kind: HalfKind,
        b_kind: HalfKind,
        c_kind: HalfKind,
    },
    SgemmBf16 {
        a: usize,
        b: usize,
        c: usize,
        m: u32,
        k: u32,
        n: u32,
    },
    /// `C[m,n] = A[m,k](f32) @ B[k,n](F16)` — IEEE-half twin of [`Self::SgemmBf16`].
    SgemmF16 {
        a: usize,
        b: usize,
        c: usize,
        m: u32,
        k: u32,
        n: u32,
    },
    /// `C[m,n] = op(A) @ op(B)` with optional transpose of each operand, done via cblas trans flags (no
    /// materialized transpose).
    SgemmT {
        a: usize,
        b: usize,
        c: usize,
        m: u32,
        k: u32,
        n: u32,
        ta: bool,
        tb: bool,
    },
    /// Fused SGD-with-momentum parameter update, one pass per param.
    SgdMomentum {
        param: usize,
        vel: usize,
        grad: usize,
        p_out: usize,
        v_out: usize,
        lr: f32,
        mom: f32,
        len: u32,
    },
    /// Complex (C64) dense GEMM `C = A·B`.
    CgemmC64 {
        a: usize,
        b: usize,
        c: usize,
        m: u32,
        k: u32,
        n: u32,
    },
    /// Batched f64 matmul. Both inputs and output have a leading batch axis of size `batch`.
    BatchedDgemmF64 {
        a: usize,
        b: usize,
        c: usize,
        batch: u32,
        m: u32,
        k: u32,
        n: u32,
        /// `true` when operand `a`/`b` has batch dim 1 and is BROADCAST across every output batch (per-matrix
        /// stride 0 — reuse matrix 0).
        a_bcast: bool,
        b_bcast: bool,
    },
    /// Batched f32 matmul — same loop-per-batch shape as `BatchedDgemmF64` but calling `sgemm`.
    BatchedSgemm {
        a: usize,
        b: usize,
        c: usize,
        batch: u32,
        m: u32,
        k: u32,
        n: u32,
        /// `true` when operand `a`/`b` has batch dim 1 and is BROADCAST across every output batch (its
        /// per-matrix stride is 0 — reuse matrix 0).
        a_bcast: bool,
        b_bcast: bool,
    },
    /// C = A @ B via Accelerate cblas_dgemm. Mirror of `Sgemm` at f64.
    Dgemm {
        a: usize,
        b: usize,
        c: usize,
        m: u32,
        k: u32,
        n: u32,
    },
    /// f64 N-D index walk used for both `Op::Transpose` and `Op::Expand`.
    TransposeF64 {
        src: usize,
        dst: usize,
        in_total: u32,
        out_dims: Vec<u32>,
        in_strides: Vec<u32>,
    },
    /// f64 element-wise activation. Single-input, single-output.
    ActivationF64 {
        src: usize,
        dst: usize,
        len: u32,
        kind: Activation,
    },
    /// Element-wise complex squared-magnitude: `|z|² = re² + im²`.
    ComplexNormSqF32 {
        src: usize,
        dst: usize,
        /// Logical element count (number of complex values).
        len: u32,
    },
    /// Element-wise C64 conjugate: writes `[re_i, -im_i]` per element.
    ConjugateC64 {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// C64 element-wise activation. Only kinds with well-defined complex extensions are supported: Neg,
    /// Exp, Log, Sqrt.
    ActivationC64 {
        src: usize,
        dst: usize,
        len: u32,
        kind: Activation,
    },
    /// f64 contiguous reduction along a single axis range.
    ReduceSumF64 {
        src: usize,
        dst: usize,
        outer: u32,
        reduced: u32,
        inner: u32,
        mean: bool,
    },
    /// f64 plain copy (Reshape / Cast at the same dtype).
    CopyF64 {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// i64 element copy (Reshape/Cast on i64 tensors).
    CopyI64 {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// Truncating f32 → i64 (ONNX Cast; toward zero).
    CastF32ToI64 {
        src: usize,
        dst: usize,
        len: u32,
    },
    CastF32ToF64 {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// Narrowing f64 → f32 (`x as f32`, round-to-nearest).
    CastF64ToF32 {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// Truncating f64 → i64 (ONNX Cast; toward zero).
    CastF64ToI64 {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// Truncating f64 → i32 (ONNX Cast; toward zero).
    CastF64ToI32 {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// f64 → Bool (`x != 0.0`). f64 is 8 bytes, Bool is 1; the generic Copy misreads widths entirely.
    CastF64ToBool {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// Narrowing i64 → i32 (`x as i32`, wrapping).
    CastI64ToI32 {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// i64 → f64 (`x as f64`). Both are 8 bytes, but the generic 4-byte Copy would move only half of each
    /// element AND bit-reinterpret (not a numeric convert).
    CastI64ToF64 {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// i32 → f64 (`x as f64`). 4-byte src → 8-byte dst; the generic Copy reads too few source bytes and
    /// writes the wrong width.
    CastI32ToF64 {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// f32 → f16 (`half::f16::from_f32`, round-to-nearest-even).
    CastF32ToF16 {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// f16 → f32 (`half::f16::to_f32`, exact).
    CastF16ToF32 {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// f32 → bf16 (`half::bf16::from_f32`, round-to-nearest-even).
    CastF32ToBf16 {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// bf16 → f32 (`half::bf16::to_f32`, exact).
    CastBf16ToF32 {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// Truncating f32 → i32 (ONNX Cast; toward zero).
    CastF32ToI32 {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// i64 → f32 (ONNX Cast on shape scalars, e.g. Albert head-dim).
    CastI64ToF32 {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// bool → i32 (BERT attention mask grid).
    CastBoolToI32 {
        src: usize,
        dst: usize,
        len: u32,
    },
    CastBoolToF32 {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// f32 → Bool (`x != 0.0`). Lets logical And/Or lower their {0,1} f32 arithmetic result straight back
    /// to a 1-byte Bool without a scalar `Compare` (whose thunk has no broadcast and would read a scalar
    /// rhs out of bounds).
    CastF32ToBool {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// i32 → f32 (BERT attention mask cast before subtract).
    CastI32ToF32 {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// i32 → i64 (widen integer indices/ids; e.g. an ONNX graph with I32 `context_tokens` feeding a
    /// codebook Gather whose kernel wants i64).
    CastI32ToI64 {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// i32 → bool: `out[i] = (in[i] != 0) as u8`.
    CastI32ToBool {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// i64 → bool: `out[i] = (in[i] != 0) as u8`.
    CastI64ToBool {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// bool → i64: `out[i] = in[i] as i64` (0/1). Widen a bool mask for CumSum/arith.
    CastBoolToI64 {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// Generic scalar cast for any numeric dtype pair not covered by a hand-written fast-path arm above
    /// (exotic widths: I8/I16/U8/U32, and F16/BF16 against any non-F32 dtype).
    CastGeneric {
        src: usize,
        dst: usize,
        len: u32,
        src_dtype: mahbot_rlx_ir::DType,
        dst_dtype: mahbot_rlx_ir::DType,
    },
    /// f64 element-wise binary with broadcast.
    BinaryFullF64 {
        lhs: usize,
        rhs: usize,
        dst: usize,
        len: u32,
        lhs_len: u32,
        rhs_len: u32,
        op: BinaryOp,
        /// Output shape dims (row-major). Empty in the fast path.
        out_dims_bcast: Vec<u32>,
        bcast_lhs_strides: Vec<u32>,
        bcast_rhs_strides: Vec<u32>,
    },
    /// f64 concat — byte-for-byte mirror of `Concat` but copies 8 bytes per element.
    ConcatF64 {
        dst: usize,
        outer: u32,
        inner: u32,
        total_axis: u32,
        inputs: Vec<(usize, u32, u32)>,
    },
    /// C64 element-wise binary with broadcast.
    BinaryFullC64 {
        lhs: usize,
        rhs: usize,
        dst: usize,
        /// Complex element count (NOT f32 count).
        len: u32,
        lhs_len: u32,
        rhs_len: u32,
        op: BinaryOp,
        out_dims_bcast: Vec<u32>,
        bcast_lhs_strides: Vec<u32>,
        bcast_rhs_strides: Vec<u32>,
    },
    /// Bounded scan. Holds a recursively-compiled body schedule + a pre-initialized body arena snapshot
    /// (constants filled).
    While {
        plan: Arc<super::WhilePlan>,
        inputs: Arc<Vec<usize>>,
        output: usize,
    },
    Scan {
        body: Arc<ThunkSchedule>,
        body_init: Arc<Vec<u8>>, // pristine body arena bytes
        body_input_off: usize,   // byte offset of the body's carry-Input slot
        body_output_off: usize,  // byte offset of the body's output slot
        outer_init_off: usize,   // outer-arena offset of the initial carry
        outer_final_off: usize,  // outer-arena offset of the final carry / trajectory base
        length: u32,
        carry_bytes: u32, // carry size in bytes
        /// When true, write each step's carry to the outer arena at offset `outer_final_off + t * carry_bytes`,
        /// producing a `[length, *carry]` stacked trajectory.
        save_trajectory: bool,
        /// Per-step `xs` inputs. For each: (body_x_input_off, outer_xs_base_off, per_step_bytes).
        xs_inputs: Arc<Vec<(usize, usize, u32)>>,
        /// Broadcast inputs — values constant across iterations.
        bcast_inputs: Arc<Vec<(usize, usize, u32)>>,
    },

    /// User-defined sub-graph (`Op::CustomFn`) — runs `fwd_body` once.
    CustomFn {
        body: Arc<ThunkSchedule>,
        body_init: Arc<Vec<u8>>,
        /// Per primal input: (body_input_off, outer_input_off, bytes).
        inputs: Arc<Vec<(usize, usize, u32)>>,
        body_output_off: usize,
        outer_output_off: usize,
        out_bytes: u32,
    },
    /// C = A @ B; C += bias; C = act(C)
    FusedMmBiasAct {
        a: usize,
        w: usize,
        bias: usize,
        c: usize,
        m: u32,
        k: u32,
        n: u32,
        act: Option<Activation>,
        /// How each operand's slot is stored, off the slot rather than the declared dtype: the planner keeps a
        /// half **param** packed at 2 B/elem while widening half **activations**, so a declared dtype does not
        /// say how the bytes lie.
        a_kind: HalfKind,
        w_kind: HalfKind,
        c_kind: HalfKind,
    },
    /// out = LN(x + residual + bias, gamma, beta)
    FusedResidualLN {
        x: usize,
        res: usize,
        bias: usize,
        g: usize,
        b: usize,
        out: usize,
        rows: u32,
        h: u32,
        eps: f32,
        has_bias: bool,
    },
    /// out = RmsNorm(x + residual + bias, gamma, beta)
    FusedResidualRmsNorm {
        x: usize,
        res: usize,
        bias: usize,
        g: usize,
        b: usize,
        out: usize,
        rows: u32,
        h: u32,
        eps: f32,
        has_bias: bool,
    },
    /// out = bias_add(data, bias, m, n) for Binary::Add with broadcast
    BiasAdd {
        src: usize,
        bias: usize,
        dst: usize,
        m: u32,
        n: u32,
    },
    /// Element-wise binary op with NumPy-style broadcast.
    BinaryFull {
        lhs: usize,
        rhs: usize,
        dst: usize,
        len: u32,
        lhs_len: u32,
        rhs_len: u32,
        op: BinaryOp,
        /// Output shape dims (row-major). Empty in the fast path.
        out_dims_bcast: Vec<u32>,
        /// Per-dim stride into `lhs` (0 where lhs broadcasts).
        bcast_lhs_strides: Vec<u32>,
        /// Per-dim stride into `rhs`.
        bcast_rhs_strides: Vec<u32>,
        /// Element size (4 = F32, 8 = I64).
        elem_bytes: u8,
    },
    /// Activation in-place
    ActivationInPlace {
        data: usize,
        len: u32,
        act: Activation,
    },
    /// Gather axis=0: table\[idx\] → out
    Gather {
        table: usize,
        table_len: u32,
        idx: usize,
        dst: usize,
        num_idx: u32,
        trailing: u32,
        /// 1 when the index tensor is i64 (ONNX Gather indices).
        idx_i64: u8,
        /// Element size of table/output (4 = f32, 8 = i64).
        table_bytes: u8,
        /// A table packed at 2 B/elem (1 = f16, 2 = bf16; 0 = not), its rows widened to the f32 output as they
        /// are gathered: a half embedding table stays half in the arena.
        table_half: u8,
    },
    /// Narrow: copy slice (`elem_bytes` = source element size: 4 for f32, 8 for f64).
    Narrow {
        src: usize,
        dst: usize,
        outer: u32,
        src_stride: u32,
        dst_stride: u32,
        inner: u32,
        elem_bytes: u8,
    },
    /// Reverse (flip) element order along the axes in `rev_mask`.
    Reverse {
        src: usize,
        dst: usize,
        dims: Vec<u32>,
        rev_mask: Vec<bool>,
        elem_bytes: u8,
    },
    /// Copy (reshape, expand)
    Copy {
        src: usize,
        dst: usize,
        len: u32,
    },
    /// Round f32 values to half precision **in f32 storage**.
    RoundHalf {
        src: usize,
        dst: usize,
        len: u32,
        /// `true` = bf16, `false` = IEEE f16.
        bf16: bool,
    },
    /// LayerNorm standalone
    LayerNorm {
        src: usize,
        g: usize,
        b: usize,
        dst: usize,
        rows: u32,
        h: u32,
        eps: f32,
    },
    /// GroupNorm on NCHW `[N,C,H,W]`.
    GroupNorm {
        src: usize,
        g: usize,
        b: usize,
        dst: usize,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
        num_groups: u32,
        eps: f32,
    },
    /// BatchNorm inference: frozen mean/var, feature axis last.
    BatchNormInference {
        src: usize,
        g: usize,
        b: usize,
        mean: usize,
        var: usize,
        dst: usize,
        count: u32,
        channels: u32,
        eps: f32,
    },
    /// LayerNorm2d on NCHW (SAM / candle semantics).
    LayerNorm2d {
        src: usize,
        g: usize,
        b: usize,
        dst: usize,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
        eps: f32,
    },
    /// ConvTranspose2d on NCHW.
    ConvTranspose2d {
        src: usize,
        weight: usize,
        dst: usize,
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
    /// 3D convolution on NCDHW. Input [N, C_in, D, H, W], weight [C_out, C_in/groups, kD, kH, kW], output
    /// [N, C_out, D_out, H_out, W_out].
    Conv3d {
        src: usize,
        weight: usize,
        dst: usize,
        /// a per-channel bias added in the store: a `FusedConvBiasAct` the CPU expand folded into the conv
        /// (`expand::fold_conv3d_bias`)
        bias: Option<usize>,
        n: u32,
        c_in: u32,
        d: u32,
        h: u32,
        w: u32,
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
    /// ConvTranspose3d on NCDHW. Weight [C_in, C_out/groups, kD, kH, kW].
    ConvTranspose3d {
        src: usize,
        weight: usize,
        dst: usize,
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
    /// Nearest 2× upsample on NCHW (per-batch slice).
    ResizeNearest2x {
        src: usize,
        dst: usize,
        n: u32,
        c: u32,
        h: u32,
        w: u32,
    },
    /// SAM2 axial 2-D RoPE on `[batch, seq, num_heads * head_dim]`.
    AxialRope2d {
        src: usize,
        dst: usize,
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
    /// RMSNorm: out = (x / sqrt(mean(x^2) + eps)) * gamma + beta.
    RmsNorm {
        src: usize,
        g: usize,
        b: usize,
        dst: usize,
        rows: u32,
        h: u32,
        eps: f32,
    },
    /// DiT adaLN-Zero modulation: `out = norm(x)·(1+scale)+shift`, one pass — mean/var (or RMS) and the
    /// per-conditioning affine fused, the pre-norm activation never materialized.
    AdaLayerNorm {
        src: usize,
        scale: usize,
        shift: usize,
        dst: usize,
        rows: u32,
        h: u32,
        eps: f32,
        /// `true` ⇒ LayerNorm (mean+var); `false` ⇒ RMSNorm (rms only).
        layer_norm: bool,
        /// Element count of the `scale`/`shift` buffers (they share a shape).
        mod_len: u32,
        /// Per-row element offset into `scale`/`shift` (broadcast map).
        mod_off: Vec<u32>,
    },
    /// DiT gated residual: `out = x + gate·y`.
    GatedResidual {
        x: usize,
        y: usize,
        gate: usize,
        dst: usize,
        rows: u32,
        h: u32,
        /// Element count of the `gate` buffer.
        gate_len: u32,
        /// Per-row element offset into `gate` (broadcast map).
        gate_off: Vec<u32>,
    },
    /// Softmax
    Softmax {
        data: usize,
        rows: u32,
        cols: u32,
        /// Distance between successive elements along the softmax axis.
        inner: u32,
    },
    /// Inclusive (or exclusive) cumulative sum along the last axis (callers pre-flatten higher-dim cumsums
    /// via reshape views).
    Cumsum {
        src: usize,
        dst: usize,
        rows: u32,
        cols: u32,
        exclusive: bool,
        /// Element dtype — the scan runs in f32 or i64 (integer position ids / ragged offsets, e.g. MOSS-TTS's
        /// `cumsum(attention_mask)-1` RoPE positions must NOT go through the f32 path, which reads the i64
        /// buffer as garbage).
        dtype: mahbot_rlx_ir::DType,
    },
    /// Inclusive (or exclusive) cumulative product / maximum along the last axis (f32).
    CumScan {
        src: usize,
        dst: usize,
        rows: u32,
        cols: u32,
        exclusive: bool,
        is_max: bool,
    },
    /// Mamba-style selective scan (plan #15).
    SelectiveScan {
        x: usize,
        delta: usize,
        a: usize,
        b: usize,
        c: usize,
        dst: usize,
        batch: u32,
        seq: u32,
        hidden: u32,
        state_size: u32,
    },

    GatedDeltaNet {
        q: usize,
        k: usize,
        v: usize,
        g: usize,
        beta: usize,
        /// Arena offset of the initial `[b, h, n, n]` state (valid only when `carry_state`; may legitimately be
        /// 0).
        state: usize,
        dst: usize,
        batch: u32,
        seq: u32,
        heads: u32,
        state_size: u32,
        /// When true (Kimi-K3 KDA), `g` is `[b, s, h, n]` (per key channel).
        gate_per_channel: bool,
        /// When true, resume from / write back the external `state` (decode).
        carry_state: bool,
    },

    /// Multi-layer (optionally bidirectional, optional carry) LSTM with packed weights.
    Lstm {
        x: usize,
        w_ih: usize,
        w_hh: usize,
        bias: usize,
        h0: usize,
        c0: usize,
        dst: usize,
        batch: u32,
        seq: u32,
        input_size: u32,
        hidden: u32,
        num_layers: u32,
        bidirectional: bool,
        carry: bool,
    },
    /// GRU (gate order r, z, n) with separate `b_ih`/`b_hh`. See `Op::Gru`.
    Gru {
        x: usize,
        w_ih: usize,
        w_hh: usize,
        b_ih: usize,
        b_hh: usize,
        h0: usize,
        dst: usize,
        batch: u32,
        seq: u32,
        input_size: u32,
        hidden: u32,
        num_layers: u32,
        bidirectional: bool,
        carry: bool,
    },
    /// Elman RNN (`tanh`/`relu`), single merged bias. See `Op::Rnn`.
    Rnn {
        x: usize,
        w_ih: usize,
        w_hh: usize,
        bias: usize,
        h0: usize,
        dst: usize,
        batch: u32,
        seq: u32,
        input_size: u32,
        hidden: u32,
        num_layers: u32,
        bidirectional: bool,
        carry: bool,
        relu: bool,
    },
    /// Mamba-2 / SSD scalar-decay SSM scan. See `Op::Mamba2`.
    Mamba2 {
        x: usize,
        dt: usize,
        a: usize,
        b: usize,
        c: usize,
        dst: usize,
        batch: u32,
        seq: u32,
        heads: u32,
        head_dim: u32,
        state_size: u32,
    },

    /// 1×1 conv fast path (plan #26). The general Conv2D thunk runs the textbook 7-deep loop; a 1×1
    /// stride-1 padding-0 groups-1 conv is mathematically a per-batch matmul, and dispatching it through
    /// BLAS is 3-10× faster than the scalar nest.
    Conv2D1x1 {
        src: usize,
        weight: usize,
        dst: usize,
        n: u32,
        c_in: u32,
        c_out: u32,
        hw: u32,
    },

    /// Fused dequant + matmul (plan #5). Today supports `QuantScheme::Int8Block` (symmetric); other schemes
    /// panic at lowering time with a clear message until kernels are added.
    DequantMatMul {
        x: usize,
        w_q: usize,   // packed i8 bytes for Int8 schemes
        scale: usize, // [k/block, n] f32 scale
        zp: usize,    // [k/block, n] f32 zero-point (0 for sym)
        dst: usize,
        m: u32,
        k: u32,
        n: u32,
        block_size: u32,
        is_asymmetric: bool,
    },

    /// GGUF-format dequant + matmul. Weight is a packed byte tensor in one of the K-quant super-block
    /// layouts (Q4_K, Q5_K, Q6_K, Q8_K).
    DequantMatMulGguf {
        x: usize,   // f32 activations [m, k]
        w_q: usize, // packed weight bytes (k*n elements packed)
        dst: usize, // f32 output [m, n]
        m: u32,
        k: u32,
        n: u32,
        scheme: mahbot_rlx_ir::quant::QuantScheme,
    },

    /// Int4 block dequant + matmul (packed nibbles, side scale/zp).
    DequantMatMulInt4 {
        x: usize,
        w_q: usize,
        scale: usize,
        zp: usize,
        dst: usize,
        m: u32,
        k: u32,
        n: u32,
        block_size: u32,
        is_asymmetric: bool,
    },

    /// FP8 dequant + matmul (per-tensor or per-column scale).
    DequantMatMulFp8 {
        x: usize,
        w_q: usize,
        scale: usize,
        dst: usize,
        m: u32,
        k: u32,
        n: u32,
        e5m2: bool,
    },

    /// NVFP4 (E2M1) block dequant + matmul — 16-wide groups, FP8 scales.
    DequantMatMulNvfp4 {
        x: usize,
        w_q: usize,
        scale: usize,
        global_scale: usize,
        dst: usize,
        m: u32,
        k: u32,
        n: u32,
    },

    /// MxFp4x2 two-level residual E2M1 DequantMatMul.
    DequantMatMulMxFp4x2 {
        x: usize,
        w_q: usize,
        scale: usize,
        dst: usize,
        m: u32,
        k: u32,
        n: u32,
        group: u32,
    },

    /// MLX affine / mxfp DequantMatMul — host dequant via `mahbot-rlx-mlx-io`.
    DequantMatMulMlx {
        x: usize,
        w_q: usize,
        scale: usize,
        zp: usize,
        dst: usize,
        m: u32,
        k: u32,
        n: u32,
        scheme: mahbot_rlx_ir::quant::QuantScheme,
    },

    /// Native low-precision scaled GEMM (FP8/FP6/FP4) — CPU reference oracle.
    ScaledMatMul {
        lhs: usize,
        rhs: usize,
        lhs_scale: usize,
        rhs_scale: usize,
        dst: usize,
        m: u32,
        k: u32,
        n: u32,
        lhs_fmt: mahbot_rlx_ir::ScaledFormat,
        rhs_fmt: mahbot_rlx_ir::ScaledFormat,
        layout: mahbot_rlx_ir::ScaleLayout,
    },

    /// Quantize f32 → packed low-precision codes (reads the scale tensor).
    ScaledQuantize {
        x: usize,
        scale: usize,
        dst: usize,
        rows: u32,
        cols: u32,
        fmt: mahbot_rlx_ir::ScaledFormat,
        layout: mahbot_rlx_ir::ScaleLayout,
    },

    /// Compute the per-tensor / per-block scale tensor for `Op::ScaledQuantize`.
    ScaledQuantScale {
        x: usize,
        dst: usize,
        rows: u32,
        cols: u32,
        fmt: mahbot_rlx_ir::ScaledFormat,
        layout: mahbot_rlx_ir::ScaleLayout,
    },

    /// Fused sample: logits [batch, vocab] → token ids \[batch\].
    Sample {
        logits: usize,
        dst: usize,
        batch: u32,
        vocab: u32,
        top_k: u32,       // 0 = disabled
        top_p: f32,       // 1.0 = disabled; <= 0 keeps one
        temperature: f32, // 1.0 = neutral
        seed: u64,
    },
    /// ONNX `RandomNormalLike` fill.
    RngNormal {
        dst: usize,
        len: u32,
        mean: f32,
        scale: f32,
        key: u64,
        op_seed: Option<f32>,
    },
    /// ONNX `RandomUniformLike` fill.
    RngUniform {
        dst: usize,
        len: u32,
        low: f32,
        high: f32,
        key: u64,
        op_seed: Option<f32>,
    },
    /// Attention SDPA. `mask` is the offset of the optional mask tensor (only meaningful when `mask_kind ==
    /// MaskKind::Custom` or `MaskKind::Bias`); other kinds synthesize the mask in-kernel.
    Attention {
        q: usize,
        k: usize,
        v: usize,
        mask: usize,
        out: usize,
        batch: u32,
        /// Query sequence length.
        seq: u32,
        /// Key/value sequence length. Differs from `seq` during cached decode.
        kv_seq: u32,
        heads: u32,
        /// GQA/MQA: number of key/value heads that the query heads share.
        kv_heads: u32,
        head_dim: u32,
        /// V/output per-head width. Equals `head_dim` for symmetric SDPA; only `!= head_dim` for MLA-style
        /// asymmetric attention (V read + output write use this; Q/K scores still use `head_dim`).
        v_head_dim: u32,
        mask_kind: mahbot_rlx_ir::op::MaskKind,
        /// Mask strides for `(batch, head, query, key)`, from `mask_strides_for_shape`.
        mask_batch_stride: u32,
        mask_head_stride: u32,
        mask_query_stride: u32,
        mask_key_stride: u32,
        /// Elements of the full mask tensor (`0` when there is no mask).
        mask_elems: u32,
        /// Softmax score scale (`Op::Attention::score_scale`).
        scale: f32,
        /// Attention logit soft-cap (`Op::Attention::attn_logit_softcap`).
        softcap: f32,
        q_row_stride: u32,
        k_row_stride: u32,
        v_row_stride: u32,
        /// Memory layout flag. `false` (the historical default) → `[B, S, H, D]` row-major: per-head offset is
        /// `bi*S*H*D + si*H*D + hi*D`.
        bhsd: bool,
        /// K and V are stored as packed halves: the route reads them at the width their slots hold.
        kv_half: bool,
        /// `Some` when K and V are packed planes — one signed code per element and one `f16` scale a
        /// block — read where they lie rather than widened back to f32.
        kv_pack: Option<mahbot_rlx_ir::op::KvPack>,
    },
    /// RoPE (rotary position embeddings). `src_row_stride` is elements per source row (defaults to `hidden`
    /// for the standalone case; set to `qkv_axis * inner` when the thunk fusion pass below rewires Rope to
    /// read directly from the fused QKV buffer — plan #45).
    Rope {
        src: usize,
        cos: usize,
        sin: usize,
        dst: usize,
        batch: u32,
        seq: u32,
        hidden: u32,
        head_dim: u32,
        n_rot: u32,
        cos_len: u32,
        /// Elements per position in the cos/sin tables — the table's own last dimension, NOT something derived
        /// from `head_dim` or `n_rot`.
        cos_row_stride: u32,
        src_row_stride: u32,
        /// `true` = GPT-J / llama.cpp-NORM interleaved pairs `(2i, 2i+1)`; `false` = HF / NeoX rotate-half
        /// pairs `(i, i+n_rot/2)`.
        interleaved: bool,
    },
    /// Fused attention block: QKV proj → split → \[RoPE\] → SDPA → output proj.
    FusedAttnBlock {
        hidden: usize,
        qkv_w: usize,
        out_w: usize,
        mask: usize,
        /// How to mask attention scores. `Custom` reads the per-key `mask` buffer (BERT-style padding);
        /// `Causal` / `SlidingWindow` are synthesized in-kernel with no buffer; `None` applies no mask.
        mask_kind: mahbot_rlx_ir::op::MaskKind,
        out: usize,
        qkv_b: usize,
        out_b: usize, // 0 = no bias
        cos: usize,
        sin: usize,
        cos_len: u32, // 0 = no RoPE
        batch: u32,
        seq: u32,
        hs: u32,
        nh: u32,
        dh: u32,
        /// QKV-projection input width (`in_dim`) and output-projection output width (`out_dim`).
        in_dim: u32,
        out_dim: u32,
        has_bias: bool,
        has_rope: bool,
        /// RoPE pairing: `true` = GPT-J interleaved `(2i,2i+1)`, `false` = NeoX rotate-half `(i,i+d/2)`.
        interleaved: bool,
    },
    /// Fused ENTIRE transformer layer: attention + residual + LN + FFN + residual + LN.
    FusedBertLayer {
        // attention
        hidden: usize,
        qkv_w: usize,
        qkv_b: usize,
        out_w: usize,
        out_b: usize,
        mask: usize,
        // LN1
        ln1_g: usize,
        ln1_b: usize,
        eps1: f32,
        // FFN (GELU)
        fc1_w: usize,
        fc1_b: usize,
        fc2_w: usize,
        fc2_b: usize,
        // LN2
        ln2_g: usize,
        ln2_b: usize,
        eps2: f32,
        // output
        out: usize,
        // dims
        batch: u32,
        seq: u32,
        hs: u32,
        nh: u32,
        dh: u32,
        int_dim: u32,
    },
    /// Fused Nomic transformer layer: attention+RoPE + residual + LN + SwiGLU FFN + residual + LN.
    FusedNomicLayer {
        hidden: usize,
        qkv_w: usize,
        out_w: usize,
        mask: usize,
        cos: usize,
        sin: usize,
        cos_len: u32,
        ln1_g: usize,
        ln1_b: usize,
        eps1: f32,
        fc11_w: usize,
        fc12_w: usize,
        fc2_w: usize,
        ln2_g: usize,
        ln2_b: usize,
        eps2: f32,
        out: usize,
        batch: u32,
        seq: u32,
        hs: u32,
        nh: u32,
        dh: u32,
        int_dim: u32,
        /// RoPE pairing, threaded from the consumed `FusedAttnBlock` (`true` = GPT-J interleaved, `false` =
        /// NeoX rotate-half).
        interleaved: bool,
    },
    /// Fused SwiGLU: out\[r,i\] = x\[r,i\] * silu(x[r, n_half+i]).
    FusedSwiGLU {
        src: usize,
        dst: usize,
        n_half: u32,
        total: u32,
        gate_first: bool,
    },
    /// In-place KV-cache append: write one row into `dst` at sequence index `pos`.
    KvAppend {
        src: usize,
        dst: usize,
        outer: u32,
        seq_cap: u32,
        pos: u32,
        inner_bytes: u32,
    },
    /// Pack `rows` consecutive rows into a resident plane's [`mahbot_rlx_ir::op::KvPack`] form: each
    /// head's codes, then its `f16` scales, at the plane's head-major byte offsets.
    KvPack {
        src: usize,
        dst: usize,
        pack: mahbot_rlx_ir::op::KvPack,
        rows: u32,
    },
    /// Unpack `rows` packed rows back to f32 elements.
    KvUnpack {
        src: usize,
        dst: usize,
        pack: mahbot_rlx_ir::op::KvPack,
        rows: u32,
    },
    /// `Op::DynamicUpdateSlice`: `rows` rows of `row_bytes` from `src` into `dst` (the operand's own slot,
    /// `extent` rows a slice) at the offset the one-element `start` holds when it runs, clamped to `[0,
    /// extent - rows]`; `outer` slices.
    DynamicUpdateSlice {
        src: usize,
        dst: usize,
        start: usize,
        start_dtype: mahbot_rlx_ir::DType,
        outer: u32,
        extent: u32,
        rows: u32,
        row_bytes: u32,
    },
    /// Concat along an axis: output[outer, axis, inner] = inputs concatenated.
    Concat {
        dst: usize,
        outer: u32,
        inner: u32,
        total_axis: u32,
        /// `(src_offset, axis_extent, input_numel)` — `input_numel` enables outer-dim broadcast when
        /// rank-deficient inputs are concatenated.
        inputs: Vec<(usize, u32, u32)>,
    },
    /// [`Self::Concat`] for 1- and 2-byte element types that are copied as they are (u8 / i8 / bool, u16 /
    /// i16 …): `Concat` moves 4-byte words, so these came out with half the elements missing and rows
    /// interleaved.
    ConcatBytes {
        dst: usize,
        elem_bytes: u8,
        outer: u32,
        inner: u32,
        total_axis: u32,
        inputs: Vec<(usize, u32, u32)>,
    },
    /// [`Self::Concat`] where an input or the output lives PACKED at 2 B/elem (f16 / bf16).
    ConcatHalf {
        dst: usize,
        dst_kind: HalfKind,
        outer: u32,
        inner: u32,
        total_axis: u32,
        /// `(src_offset, axis_extent, input_numel, layout)`.
        inputs: Vec<(usize, u32, u32, HalfKind)>,
    },
    /// Element-wise comparison: out = (lhs CMP rhs) ? 1 : 0 (Bool u8 or F32 0/1).
    Compare {
        lhs: usize,
        rhs: usize,
        dst: usize,
        len: u32,
        op: CmpOp,
        /// Nonzero when lhs/rhs are i64 (mask/range ops).
        inputs_i64: u8,
        /// Input element size (1 = Bool, 4 = F32, 8 = I64).
        inputs_elem_bytes: u8,
        /// Output element size (1 = Bool, 4 = F32).
        dst_elem_bytes: u8,
        lhs_scalar: bool,
        rhs_scalar: bool,
        /// TRUE element counts of each operand.
        lhs_len: u32,
        rhs_len: u32,
        /// Shape-aware broadcast metadata (mirrors `BinaryFull`).
        out_dims_bcast: Vec<u32>,
        bcast_lhs_strides: Vec<u32>,
        bcast_rhs_strides: Vec<u32>,
    },
    /// Reduction along a contiguous range of axes.
    Reduce {
        src: usize,
        dst: usize,
        outer: u32,
        reduced: u32,
        inner: u32,
        op: ReduceOp,
    },
    /// Histogram: bucket `n` input elements into `bins` equal-width buckets over `[min, max]` and write f32
    /// counts into `dst[bins]`.
    Histogram {
        src: usize,
        dst: usize,
        n: u32,
        bins: u32,
        min: f32,
        max: f32,
    },
    /// Index of the max (`is_max`) or min along the reduced axis; writes the winning index as an f32 into
    /// `dst`.
    ArgReduce {
        src: usize,
        dst: usize,
        outer: u32,
        reduced: u32,
        inner: u32,
        is_max: bool,
    },
    /// Top-K **indices** along the last axis.
    TopK {
        src: usize,
        dst: usize,
        outer: u32,
        axis_dim: u32,
        k: u32,
        indices_i64: u8,
    },
    /// Indexed batched matmul: out\[i\] = input\[i\] @ weight[expert_idx\[i\]].
    GroupedMatMul {
        input: usize,
        weight: usize,
        expert_idx: usize,
        dst: usize,
        m: u32,
        k_dim: u32,
        n: u32,
        num_experts: u32,
        /// `weight` holds `[E, N, K]` rather than `[E, K, N]`, so each expert's GEMM runs with B transposed
        /// instead of materializing the swap.
        w_transposed: bool,
    },
    /// GGUF K-quant packed expert stack + grouped matmul (MoE FFN).
    DequantGroupedMatMulGguf {
        input: usize,
        w_q: usize,
        expert_idx: usize,
        dst: usize,
        m: u32,
        k_dim: u32,
        n: u32,
        num_experts: u32,
        scheme: mahbot_rlx_ir::quant::QuantScheme,
    },
    /// MLX-affine grouped expert matmul: per row, dequant expert `idx[row]`'s affine slab
    /// (codes+scales+biases) and matmul.
    DequantGroupedMatMulMlx {
        input: usize,
        w_q: usize,
        scale: usize,
        zp: usize,
        expert_idx: usize,
        dst: usize,
        m: u32,
        k_dim: u32,
        n: u32,
        num_experts: u32,
        /// Packed-code bytes per expert (`total_w_q_bytes / num_experts`).
        slab_bytes: u32,
        scheme: mahbot_rlx_ir::quant::QuantScheme,
        /// Scales/biases stored as BF16 (2 bytes) instead of F32 — halves the resident scale memory (the MoE
        /// scale slabs rival the packed codes at 2-bit).
        scale_bf16: bool,
    },
    /// Materialize packed MoE weights to F32 `[E, K, N]`.
    DequantMoEWeightsGguf {
        w_q: usize,
        dst: usize,
        k_dim: u32,
        n: u32,
        num_experts: u32,
        scheme: mahbot_rlx_ir::quant::QuantScheme,
    },
    /// Scatter-add: dst[indices\[i\] * trailing + j] += updates[i * trailing + j].
    ScatterAdd {
        updates: usize,
        indices: usize,
        dst: usize,
        num_updates: u32,
        out_dim: u32,
        trailing: u32,
    },
    /// ONNX ScatterND: copy `data`, write `updates` at multi-index locations.
    ScatterNd {
        data: usize,
        indices: usize,
        updates: usize,
        dst: usize,
        data_shape: Vec<u32>,
        indices_shape: Vec<u32>,
        data_len: u32,
        updates_len: u32,
        indices_len: u32,
        indices_i64: u8,
        reduction: mahbot_rlx_ir::ScatterNdReduction,
    },
    /// ONNX ScatterElements along `axis`.
    ScatterElements {
        data: usize,
        indices: usize,
        updates: usize,
        dst: usize,
        data_shape: Vec<u32>,
        /// Shape of `indices`. ONNX lets it be *smaller* than `data` along any axis, and then the flat position
        /// of an index decomposes by the indices' strides, not the data's — without this the kernel has to
        /// guess and gets every row but the first wrong.
        indices_shape: Vec<u32>,
        data_len: u32,
        updates_len: u32,
        indices_len: u32,
        indices_i64: u8,
        axis: i32,
        reduction: mahbot_rlx_ir::ScatterNdReduction,
    },
    /// ONNX GatherND.
    GatherNd {
        data: usize,
        indices: usize,
        dst: usize,
        data_shape: Vec<u32>,
        indices_shape: Vec<u32>,
        data_len: u32,
        indices_len: u32,
        out_len: u32,
        indices_i64: u8,
        batch_dims: i32,
    },
    /// ONNX GatherElements / take_along_axis.
    GatherElements {
        data: usize,
        indices: usize,
        dst: usize,
        data_shape: Vec<u32>,
        indices_shape: Vec<u32>,
        data_len: u32,
        indices_len: u32,
        out_len: u32,
        indices_i64: u8,
        /// Byte width of a data/output element (GatherElements preserves dtype).
        data_elem_bytes: u8,
        axis: i32,
    },
    /// Ternary select: out = cond != 0 ? on_true : on_false.
    Where {
        cond: usize,
        on_true: usize,
        on_false: usize,
        dst: usize,
        len: u32,
        elem_bytes: u8,
        /// Element size for cond (1 = Bool mask, 4 = F32 0/1).
        cond_elem_bytes: u8,
        cond_scalar: bool,
        true_scalar: bool,
        false_scalar: bool,
    },
    /// Single-rounded fused multiply-add: `dst = a*b + c` (one rounding — enables error-free transforms /
    /// compensated arithmetic).
    Fma {
        a: usize,
        b: usize,
        c: usize,
        dst: usize,
        len: u32,
        elem_bytes: u8,
    },
    /// General N-D transpose / broadcast. `out_dims[i]` is the output's dim i length; `in_strides[i]` is
    /// the input stride (in elements) used to index that dim — 0 for broadcast dims (Expand).
    Transpose {
        src: usize,
        dst: usize,
        in_total: u32,
        out_dims: Vec<u32>,
        in_strides: Vec<u32>,
        elem_bytes: u8,
    },
    /// Gather along an arbitrary axis. `outer = product(dims[..axis])`, `trailing =
    /// product(dims[axis+1..])`, `axis_dim` = the dimension being indexed into.
    GatherAxis {
        table: usize,
        idx: usize,
        dst: usize,
        outer: u32,
        axis_dim: u32,
        num_idx: u32,
        trailing: u32,
        idx_i64: u8,
        table_bytes: u8,
    },
    /// 2D pooling (Max or Mean). Input layout [N, C, H, W], output [N, C, H_out, W_out].
    Pool2D {
        src: usize,
        dst: usize,
        n: u32,
        c: u32,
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
        kind: ReduceOp,
    },
    /// 3D pooling (Max or Mean). Input `[N, C, D, H, W]`, output `[N, C, D_out, H_out, W_out]`.
    Pool3D {
        src: usize,
        dst: usize,
        n: u32,
        c: u32,
        d: u32,
        h: u32,
        w: u32,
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
        kind: ReduceOp,
    },
    /// 2D convolution. Input [N, C_in, H, W], weight [C_out, C_in_per_group, kH, kW], output [N, C_out,
    /// H_out, W_out].
    Conv2D {
        src: usize,
        weight: usize,
        dst: usize,
        n: u32,
        c_in: u32,
        h: u32,
        w: u32,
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

    /// INT8 quantize. Reads `x` as f32, writes `q` as i8.
    Quantize {
        x: usize,
        q: usize,
        len: u32,
        chan_axis: u32,
        chan_dim: u32,
        inner: u32,
        scales: Vec<f32>,
        zero_points: Vec<i32>,
    },

    /// INT8 dequantize — inverse of `Thunk::Quantize`.
    Dequantize {
        q: usize,
        x: usize,
        len: u32,
        chan_axis: u32,
        chan_dim: u32,
        inner: u32,
        scales: Vec<f32>,
        zero_points: Vec<i32>,
    },

    /// `Op::DoubleSingle`: f64 emulated as `(hi, lo)` f32 pairs.
    DoubleSingle {
        op: mahbot_rlx_ir::double_single::DfOp,
        plan: mahbot_rlx_ir::double_single::DfPlan,
        a: usize,
        a_len: usize,
        b: usize,
        b_len: usize,
        out: usize,
        out_len: usize,
    },

    /// `Op::RoundToFormat`: round to a float format emulated on f32, with an optional power-of-two scale
    /// (see `mahbot_rlx_ir::FloatFormat`).
    RoundToFormat {
        x: usize,
        out: usize,
        len: u32,
        last_dim: u32,
        amax: Option<usize>,
        format: mahbot_rlx_ir::FloatFormat,
        scaling: mahbot_rlx_ir::FormatScaling,
    },

    /// NCHW im2col, the `Op::Im2Col` form a 2-D conv lowers to.
    Im2Col {
        x: usize,
        col: usize,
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

    /// User-registered custom op (CPU side).
    CustomOp {
        kernel: Arc<dyn CpuKernel>,
        inputs: Vec<(usize, u32, Shape)>, // (offset, len_elements, shape)
        output: (usize, u32, Shape),      // (offset, len_elements, shape)
        attrs: Vec<u8>,
    },

    /// 1D FFT along the last axis. Input/output are `[..., 2N]` real-block layout (first N real, second N
    /// imag along the transformed axis).
    Fft1d {
        src: usize,
        dst: usize,
        outer: u32,
        n_complex: u32,
        inverse: bool,
        norm_tag: u32,
        dtype: mahbot_rlx_ir::DType,
        /// `Native` → the radix/Bluestein kernels; otherwise [`execute_fft1d_pocketfft`].
        algo: mahbot_rlx_ir::FftAlgo,
    },
    /// Fixed-point 1D FFT — see `mahbot_rlx_ir::Op::FftQ`.
    Fft1dQ {
        src: usize,
        dst: usize,
        outer: u32,
        n_complex: u32,
        inverse: bool,
        norm_tag: u32,
        scale_tag: u32,
    },
    FftButterflyStage {
        state_src: usize,
        state_dst: usize,
        gate_src: usize,
        rev_src: usize,
        tw_re_src: usize,
        tw_im_src: usize,
        batch: u32,
        n_fft: u32,
        stage: u32,
    },
    LogMel {
        spec: usize,
        filters: usize,
        dst: usize,
        outer: u32,
        n_fft: u32,
        n_bins: u32,
        n_mels: u32,
    },
    WelchPeaks {
        spec: usize,
        dst: usize,
        welch_batch: u32,
        n_fft: u32,
        n_segments: u32,
        k: u32,
    },
}

/// Compiled thunk schedule — the runtime hot path.
#[derive(Clone)]
pub struct ThunkSchedule {
    pub thunks: Vec<Thunk>,
    /// TIDE merged placement mask (union across layers).
    pub moe_resident: Option<std::sync::Arc<[bool]>>,
    /// Per MoE layer placement (`layer[e]`); preferred when set.
    pub moe_resident_layers: Option<std::sync::Arc<Vec<std::sync::Arc<[bool]>>>>,
    /// MoE router TopK capture (per-layer refresh).
    pub moe_topk_capture: Option<std::sync::Arc<crate::moe_topk_capture::MoeTopkCapture>>,
    /// Cached config values.
    pub mask_threshold: f32,
    pub mask_neg_inf: f32,
    pub score_skip: f32,
    /// Pre-compiled closure dispatch (zero match overhead).
    pub compiled_fns: Vec<Arc<dyn Fn(*mut u8) + Send + Sync>>,
    /// Runtime-mutable RNG policy for [`Thunk::RngNormal`] / [`Thunk::RngUniform`].
    pub rng: Arc<std::sync::RwLock<mahbot_rlx_ir::RngOptions>>,
}

impl ThunkSchedule {
    pub fn strip_nops(&mut self) {
        self.thunks.retain(|t| !matches!(t, Thunk::Nop));
        // compiled_fns must be rebuilt after stripping — caller should call strip_nops() before
        // compile_closures().
        self.compiled_fns.clear();
    }
}

/// Get the arena byte offset for a node.
pub(crate) fn node_offset(arena: &Arena, id: NodeId) -> usize {
    if arena.has_buffer(id) {
        arena.byte_offset(id)
    } else {
        usize::MAX
    }
}

/// Every byte-offset that a thunk reads from.
pub(crate) fn thunk_read_offsets(t: &Thunk) -> Vec<usize> {
    match t {
        Thunk::Sgemm { a, b, .. } => vec![*a, *b],
        Thunk::SgemmBf16 { a, b, .. } => vec![*a, *b],
        Thunk::SgemmF16 { a, b, .. } => vec![*a, *b],
        Thunk::SgemmT { a, b, .. } => vec![*a, *b],
        Thunk::SgdMomentum {
            param, vel, grad, ..
        } => vec![*param, *vel, *grad],
        Thunk::BatchedDgemmF64 { a, b, .. } => vec![*a, *b],
        Thunk::BatchedSgemm { a, b, .. } => vec![*a, *b],
        Thunk::FusedMmBiasAct { a, w, bias, .. } => vec![*a, *w, *bias],
        Thunk::ElementwiseRegion { input_offs, .. } => input_offs.clone(),
        Thunk::BiasAdd { src, bias, .. } => vec![*src, *bias],
        Thunk::BinaryFull { lhs, rhs, .. } => vec![*lhs, *rhs],
        Thunk::BinaryFullF64 { lhs, rhs, .. } => vec![*lhs, *rhs],
        Thunk::BinaryFullC64 { lhs, rhs, .. } => vec![*lhs, *rhs],
        Thunk::ComplexNormSqF32 { src, .. } => vec![*src],
        Thunk::ConjugateC64 { src, .. } => vec![*src],
        Thunk::While { inputs, .. } => inputs.to_vec(),
        Thunk::Scan {
            outer_init_off,
            xs_inputs,
            ..
        } => {
            let mut v = vec![*outer_init_off];
            for (_, outer_xs_off, _) in xs_inputs.iter() {
                v.push(*outer_xs_off);
            }
            v
        }
        Thunk::CustomFn { inputs, .. } => {
            inputs.iter().map(|(_, outer_off, _)| *outer_off).collect()
        }
        Thunk::ActivationInPlace { data, .. } => vec![*data],
        Thunk::LayerNorm { src, g, b, .. } | Thunk::GroupNorm { src, g, b, .. } => {
            vec![*src, *g, *b]
        }
        Thunk::BatchNormInference {
            src,
            g,
            b,
            mean,
            var,
            ..
        } => vec![*src, *g, *b, *mean, *var],
        Thunk::ResizeNearest2x { src, .. } => vec![*src],
        Thunk::AxialRope2d { src, .. } => vec![*src],
        Thunk::FusedResidualLN {
            x, res, bias, g, b, ..
        } => vec![*x, *res, *bias, *g, *b],
        Thunk::FusedResidualRmsNorm {
            x, res, bias, g, b, ..
        } => vec![*x, *res, *bias, *g, *b],
        Thunk::RmsNorm { src, g, b, .. } => vec![*src, *g, *b],
        Thunk::AdaLayerNorm {
            src, scale, shift, ..
        } => vec![*src, *scale, *shift],
        Thunk::GatedResidual { x, y, gate, .. } => vec![*x, *y, *gate],
        Thunk::Softmax { data, .. } => vec![*data],
        Thunk::Cumsum { src, .. } => vec![*src],
        Thunk::CumScan { src, .. } => vec![*src],
        Thunk::Sample { logits, .. } => vec![*logits],
        Thunk::ArgReduce { src, .. } => vec![*src],
        Thunk::RngNormal { .. } | Thunk::RngUniform { .. } => vec![],
        Thunk::DequantMatMul {
            x, w_q, scale, zp, ..
        } => vec![*x, *w_q, *scale, *zp],
        Thunk::DequantMatMulGguf { x, w_q, .. } => vec![*x, *w_q],
        Thunk::DequantMatMulInt4 {
            x, w_q, scale, zp, ..
        } => vec![*x, *w_q, *scale, *zp],
        Thunk::DequantMatMulFp8 { x, w_q, scale, .. } => vec![*x, *w_q, *scale],
        Thunk::DequantMatMulNvfp4 {
            x,
            w_q,
            scale,
            global_scale,
            ..
        } => vec![*x, *w_q, *scale, *global_scale],
        Thunk::DequantMatMulMxFp4x2 { x, w_q, scale, .. } => vec![*x, *w_q, *scale],
        Thunk::DequantMatMulMlx {
            x, w_q, scale, zp, ..
        } => vec![*x, *w_q, *scale, *zp],
        Thunk::ScaledMatMul {
            lhs,
            rhs,
            lhs_scale,
            rhs_scale,
            ..
        } => vec![*lhs, *rhs, *lhs_scale, *rhs_scale],
        Thunk::ScaledQuantize { x, scale, .. } => vec![*x, *scale],
        Thunk::ScaledQuantScale { x, .. } => vec![*x],
        Thunk::Conv2D1x1 { src, weight, .. } => vec![*src, *weight],
        Thunk::SelectiveScan {
            x, delta, a, b, c, ..
        } => vec![*x, *delta, *a, *b, *c],
        Thunk::GatedDeltaNet {
            q,
            k,
            v,
            g,
            beta,
            state,
            carry_state,
            ..
        } => {
            let mut v = vec![*q, *k, *v, *g, *beta];
            if *carry_state {
                v.push(*state);
            }
            v
        }
        Thunk::Attention { q, k, v, mask, .. } => vec![*q, *k, *v, *mask],
        Thunk::KvPack { src, .. } => vec![*src],
        Thunk::KvUnpack { src, .. } => vec![*src],
        Thunk::Fft1dQ { src, .. } => vec![*src],
        Thunk::Rope { src, cos, sin, .. } => vec![*src, *cos, *sin],
        Thunk::FusedAttnBlock {
            hidden,
            qkv_w,
            out_w,
            mask,
            qkv_b,
            out_b,
            cos,
            sin,
            ..
        } => vec![*hidden, *qkv_w, *out_w, *mask, *qkv_b, *out_b, *cos, *sin],
        Thunk::FusedSwiGLU { src, .. } => vec![*src],
        Thunk::Concat { inputs, .. } => inputs.iter().map(|(off, _, _)| *off).collect(),
        Thunk::ConcatHalf { inputs, .. } => inputs.iter().map(|(off, ..)| *off).collect(),
        Thunk::ConcatBytes { inputs, .. } => inputs.iter().map(|(off, _, _)| *off).collect(),
        Thunk::ConcatF64 { inputs, .. } => inputs.iter().map(|(off, _, _)| *off).collect(),
        Thunk::Narrow { src, .. } => vec![*src],
        Thunk::Copy { src, .. } => vec![*src],
        Thunk::RoundHalf { src, .. } => vec![*src],
        Thunk::Gather { table, idx, .. } => vec![*table, *idx],
        Thunk::Histogram { src, .. } => vec![*src],
        // Anything not enumerated → return the dst as a "read" too, forcing the fusion to bail (read_count >=
        // 2 → skip).
        _ => vec![],
    }
}

/// A scan body compiled into a self-contained CPU schedule plus the byte offsets needed to drive it.
pub struct ScanBodyPlan {
    pub body: ThunkSchedule,
    pub body_init: Vec<u8>,
    pub body_input_off: usize,
    pub body_output_off: usize,
    pub carry_bytes: usize,
    /// Body-arena offsets of the broadcast inputs, in declaration order.
    pub bcast_body_offs: Vec<usize>,
    /// Body-arena offsets of the per-step (`xs`) inputs, in declaration order.
    pub xs_body_offs: Vec<usize>,
}

impl std::fmt::Debug for ScanBodyPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScanBodyPlan")
            .field("carry_bytes", &self.carry_bytes)
            .field("body_input_off", &self.body_input_off)
            .field("body_output_off", &self.body_output_off)
            .field("num_bcast", &self.bcast_body_offs.len())
            .field("num_xs", &self.xs_body_offs.len())
            .finish()
    }
}

/// How one GEMM operand is laid out in the arena: full f32, or packed 2 B/elem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HalfKind {
    /// 4 B/elem f32 — either a genuine f32 tensor or a widened half slot.
    F32,
    /// 2 B/elem bfloat16 bits.
    Bf16,
    /// 2 B/elem IEEE binary16 bits.
    F16,
}

impl HalfKind {
    /// Packed layouts need widening before an f32 kernel may read them.
    pub fn packed(self) -> bool {
        !matches!(self, HalfKind::F32)
    }
}
