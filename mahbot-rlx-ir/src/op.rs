// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Operation types — every tensor op in the RLX IR.

use crate::DType;

#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Activation {
    Gelu,
    GeluApprox,
    Silu, // SwiGLU gate activation
    Relu,
    Sigmoid,
    Tanh,
    Exp,
    Log,
    Sqrt,
    Rsqrt,
    Neg,
    Abs,
    Sin,
    Cos,
    Tan,
    Atan,
    Recip,
    /// Round half-to-even, in f32 (`x.round()`); the primitive for composing fake-quant chains.
    Round,
    Floor,
    Ceil,
    /// `sign(x)` = -1/0/+1 (sign of zero is 0).
    Sign,
    Softplus,
    /// ELU (α=1): `x if x>0 else eˣ-1`.
    Elu,
    Erf,
    /// HardSwish `x·clamp(x+3,0,6)/6`.
    HardSwish,
    /// HardSigmoid `clamp(x/6+0.5,0,1)`.
    HardSigmoid,
    /// Mish `x·tanh(softplus(x))`.
    Mish,
    /// Softsign `x/(1+|x|)`.
    Softsign,
    /// LogSigmoid `log(σ(x)) = min(x,0) − ln(1+e^(−|x|))`.
    LogSigmoid,
}

impl Activation {
    /// Activations the fused-region kernels carry an opcode for; fusing the rest would silently mis-evaluate them.
    pub fn region_fusable(self) -> bool {
        !matches!(
            self,
            Activation::Floor
                | Activation::Ceil
                | Activation::Sign
                | Activation::Softplus
                | Activation::Elu
                | Activation::Erf
                | Activation::HardSwish
                | Activation::HardSigmoid
                | Activation::Mish
                | Activation::Softsign
                | Activation::LogSigmoid
        )
    }
}

#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
    Pow,
    /// C `fmod` (sign of dividend) — matches Rust `%`.
    Mod,
    /// Bitwise ops on integer-valued operands (GPU: `(int)a op (int)b`).
    BitAnd,
    BitOr,
    BitXor,
    /// Left/right shift: `a << b` / `a >> b` on integer-valued operands.
    Shl,
    Shr,
    /// `atan2(a, b)` = angle of the point `(b, a)`, i.e. Rust's `a.atan2(b)`; standalone kernel only (not region-fusable).
    Atan2,
}

impl BinaryOp {
    /// Ops the fused-region kernels carry opcodes for; fusing the rest would silently mis-evaluate them.
    pub fn region_fusable(self) -> bool {
        matches!(
            self,
            BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::Mul
                | BinaryOp::Div
                | BinaryOp::Max
                | BinaryOp::Min
                | BinaryOp::Pow
        )
    }
}

#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// ONNX ScatterND `reduction`: `none` overwrites, the rest combine with the existing value (duplicate indices).
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ScatterNdReduction {
    #[default]
    None,
    Add,
    Mul,
    Max,
    Min,
}

/// What kind of attention mask the kernel should apply. New variants go last: bincode stores the declaration order as the discriminant.
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MaskKind {
    /// No masking — every position attends to every position.
    None,
    /// Causal (autoregressive) — position `qi` attends only to `ki <= qi`.
    Causal,
    /// Sliding window — position `qi` attends to `ki ∈ [qi - w, qi]`.
    SlidingWindow(usize),
    /// Read mask values from input 3: `[batch, key_len]`, `1.0` = valid, `<0.5` = ignored.
    Custom,
    /// Additive bias `[batch, heads, query_len, key_len]` added to `QK^T·scale` before softmax.
    Bias,
    /// Two-sided window `ki ∈ [qi - w, qi + w]`; unlike `SlidingWindow` there is no causal edge.
    Window(usize),
}

#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Sum,
    Mean,
    Max,
    Min,
    Prod,
}

/// Parameter-free per-variant discriminant for backend-supported-set checks.
#[non_exhaustive]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpKind {
    Input,
    Param,
    Constant,
    Activation,
    Cast,
    Quantize,
    Dequantize,
    RoundToFormat,
    DoubleSingle,
    Binary,
    Compare,
    Where,
    Fma,
    ElementwiseRegion,
    TransformRegion,
    BatchElementwiseRegion,
    MatMul,
    DotGeneral,
    LayerNorm,
    LayerNorm2d,
    GroupNorm,
    BatchNormInference,
    RmsNorm,
    ResizeNearest2x,
    Attention,
    Rope,
    AxialRope2d,
    Reshape,
    Transpose,
    Narrow,
    Concat,
    KvAppend,
    KvPack,
    Expand,
    Gather,
    Reverse,
    Pad,
    Slice,
    Roll,
    Clamp,
    Tile,
    Trilu,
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
    ComplexNormSq,
    Conjugate,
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
    SelectiveScan,
    GatedDeltaNet,
    Lstm,
    Gru,
    Rnn,
    Mamba2,
    FusedSwiGLU,
    FusedMatMulBiasAct,
    FusedMatMulResidual,
    FusedConvBiasAct,
    FusedResidualLN,
    FusedResidualRmsNorm,
    FusedAttentionBlock,
    FusedTransformerLayer,
    If,
    While,
    Scan,
    /// User-registered op; the per-op identity lives in `Op::Custom::name`.
    Custom,
    CustomFn,
    Fft,
    /// `Op::Fft` with pocketfft rounding — a separate kind so legalization can rewrite it for backends without the kernel.
    FftPocketFft,
    FftQ,
    FftButterflyStage,
    LogMel,
    WelchPeaks,
    // ── Diffusion Transformer (DiT) modulation ──
    AdaLayerNorm,
    GatedResidual,
    DynamicUpdateSlice,
    KvUnpack,
}

/// An operand inside a fused `ChainStep`: either a graph input or an `ElementwiseRegion` input.
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChainOperand {
    Input(u32),
    Step(u32),
}

/// One step in a fused element-wise chain; each step produces exactly one scalar result per element.
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq)]
pub enum ChainStep {
    Activation(Activation, ChainOperand),
    Cast(DType, ChainOperand),
    Binary(BinaryOp, ChainOperand, ChainOperand),
    Compare(CmpOp, ChainOperand, ChainOperand),
    /// 3-input element-wise select `cond ? on_true : on_false`; `cond` is truthy above 0.5.
    Where(ChainOperand, ChainOperand, ChainOperand),
}

#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RegionPrologue {
    #[default]
    None,
    /// Input is half-resolution NCHW; output shape is 2× H×W (nearest 2×).
    ResizeNearest2x,
}

#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq)]
pub enum TransformStep {
    ResizeNearest2x(ChainOperand),
}

/// Pairing convention for `Op::Rope`: families bake the rotation into their weights differently, so the style is explicit.
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RopeStyle {
    #[default]
    NeoX,
    GptJ,
}

/// Pre-modulation normalization flavor for `Op::AdaLayerNorm`; both normalize over the last axis with no affine.
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AdaNormKind {
    #[default]
    LayerNorm,
    RmsNorm,
}

/// An operation in the RLX IR graph.
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PadMode {
    Constant(f32),
    /// Mirror across the edge, excluding the edge element.
    Reflect,
    Replicate,
    Circular,
}

/// The packed form a resident key/value plane can be stored in: one signed 8-bit code per element
/// and one `f16` scale per `block` of them. Both sides of one cache share one form; each side
/// carries its own scales.
///
/// The scales sit beside the head they belong to, not beside the whole row: a head is `head_dim`
/// code bytes and then its `head_dim / block` scales, so a reader that has found a head's first
/// element finds that head's scales a fixed `head_dim` bytes on, whatever row it is in. A block that
/// did not divide the head width would straddle two heads and the two would have to share a scale.
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KvPack {
    /// Elements sharing one scale. Divides `head_dim`, so a block never straddles a head.
    pub block: usize,
    /// The head width the row is laid out in.
    pub head_dim: usize,
    /// The key/value head count the plane's row holds: a packed row states bytes, so it no longer
    /// states its heads.
    pub kv_heads: usize,
}

impl KvPack {
    /// Bytes one head occupies: its codes, then one `f16` scale a block.
    pub const fn head_bytes(&self) -> usize {
        self.head_dim + self.head_dim / self.block * 2
    }

    /// Bytes one whole row of `kv_heads` heads occupies.
    pub const fn row_bytes(&self) -> usize {
        self.kv_heads * self.head_bytes()
    }

    /// The geometry every pack writer and packed reader rests on: a non-zero block of whole
    /// four-code words that divides the head width in an even block count, and a non-zero head
    /// width and head count. Returns the first broken rule as a clause naming no op, so a caller can
    /// put its op in front of it. The block divides the head so it never straddles one, and the
    /// block count is even so two `f16` scales share a word.
    pub fn geometry_error(&self) -> Option<String> {
        if self.block == 0 {
            return Some("packs its plane in 0-element blocks".to_string());
        }
        if self.head_dim == 0 || self.kv_heads == 0 {
            return Some("needs a non-zero head width and head count".to_string());
        }
        if !self.block.is_multiple_of(4) {
            return Some(format!(
                "packs {}-element blocks, which are not whole four-code words",
                self.block
            ));
        }
        if !self.head_dim.is_multiple_of(self.block) {
            return Some(format!(
                "packs {}-element blocks, which do not divide the head width {}",
                self.block, self.head_dim
            ));
        }
        if !(self.head_dim / self.block).is_multiple_of(2) {
            return Some(format!(
                "packs {} blocks of {} per head, an odd count that cannot pair its scales",
                self.head_dim / self.block,
                self.block
            ));
        }
        None
    }
}

#[non_exhaustive]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    // ── Graph inputs ──
    Input {
        name: String,
    },

    Param {
        name: String,
    },

    Constant {
        data: Vec<u8>,
    },

    // ── Element-wise unary ──
    Activation(Activation),

    Cast {
        to: DType,
    },

    /// INT8 quantize: `q[i] = saturate_i8(round(x[i] / scale[c]))`, scale per block of `block_size`.
    Quantize {
        axis: Option<usize>,
        scales: Vec<f32>,
        zero_points: Vec<i32>,
    },

    Dequantize {
        axis: Option<usize>,
        scales: Vec<f32>,
        zero_points: Vec<i32>,
    },

    /// Round every element to a binary float format emulated on f32 — the "compute in f16 / f8" primitive.
    RoundToFormat {
        format: crate::number_format::FloatFormat,
        scaling: crate::number_format::FormatScaling,
    },

    /// Double-single arithmetic: f64 carried as `(hi, lo)` F32 pairs in a trailing axis of 2.
    DoubleSingle(crate::double_single::DfOp),

    // ── Element-wise binary ──
    Binary(BinaryOp),

    // ── Comparison ──
    Compare(CmpOp),

    Where,

    /// Fused multiply-add with a SINGLE rounding: distinct from `mul` then `add`.
    Fma,

    /// Fused element-wise region: an N-step chain over inputs referenced by index (graph input or region input).
    ElementwiseRegion {
        chain: Vec<ChainStep>,
        num_inputs: u32,
        scalar_input_mask: u32,
        input_modulus: [u32; 16],
        prologue: RegionPrologue,
        prologue_input: u32,
    },

    /// Fused transform chain (resize, crop, color); decomposed by `mahbot_rlx_fusion::DecomposeFusionRegions`.
    TransformRegion {
        steps: Vec<TransformStep>,
        num_inputs: u32,
    },

    /// The same chain over `num_batch_inputs` planes (horizontal fusion).
    BatchElementwiseRegion {
        chain: Vec<ChainStep>,
        num_batch_inputs: u32,
        scalar_input_mask: u32,
        input_modulus: [u32; 16],
        prologue: RegionPrologue,
        prologue_input: u32,
    },

    // ── Linear algebra ──
    MatMul,

    DotGeneral {
        lhs_contracting: Vec<usize>,
        rhs_contracting: Vec<usize>,
        lhs_batch: Vec<usize>,
        rhs_batch: Vec<usize>,
    },

    // ── Normalization ──
    LayerNorm {
        axis: i32,
        eps: f32,
    },

    GroupNorm {
        num_groups: usize,
        eps: f32,
    },

    LayerNorm2d {
        eps: f32,
    },

    ResizeNearest2x,

    RmsNorm {
        axis: i32,
        eps: f32,
    },

    /// BatchNorm inference with frozen running statistics; inputs `x`, `gamma`, `beta`, `running_mean`, `running_var`.
    BatchNormInference {
        eps: f32,
    },

    // ── Attention ──
    Attention {
        num_heads: usize,
        head_dim: usize,
        /// Per-head output width; `None` means `head_dim`. `Some(v)` with `v != head_dim` is asymmetric attention.
        v_head_dim: Option<usize>,
        mask_kind: MaskKind,
        score_scale: Option<f32>,
        attn_logit_softcap: Option<f32>,
        /// `Some` when the key and value operands are packed planes: both sides of one cache share
        /// one form, and the two sides' scales are separate, so each is read with its own.
        kv_pack: Option<KvPack>,
    },

    /// RoPE applied to one tensor: `x, cos, sin → x`; apply separately to Q and K.
    Rope {
        head_dim: usize,
        n_rot: usize,
        style: RopeStyle,
    },

    AxialRope2d {
        end_x: usize,
        end_y: usize,
        head_dim: usize,
        num_heads: usize,
        theta: f32,
        repeat_factor: usize,
    },

    // ── Shape manipulation ──
    Reshape {
        new_shape: Vec<i64>,
    },
    Transpose {
        perm: Vec<usize>,
    },
    Narrow {
        axis: usize,
        start: usize,
        len: usize,
    },
    /// Strided slice: output element `j` reads input index `start + j*step`.
    Slice {
        axis: usize,
        start: usize,
        len: usize,
        step: i64,
    },
    /// Cyclic shift (`jnp.roll`); a negative shift is a positive shift of `len - |shift|`.
    Roll {
        shifts: Vec<i64>,
        dims: Vec<usize>,
    },
    Concat {
        axis: usize,
    },
    /// In-place KV-cache append: write `row` into `cache` at index `pos` along `axis`; the output is the cache.
    KvAppend {
        axis: usize,
        pos: usize,
    },
    /// Pack one row into a resident plane's [`KvPack`] form: `x → codes and scales`, each block's
    /// scale taken from that block's own largest magnitude. The row is `[1, 1, n]` f32; the packed
    /// row is `[1, 1, pack.row_bytes()]` u8, which the append writes and attention reads where it lies.
    KvPack {
        pack: KvPack,
    },
    /// Unpack `n` rows from a resident plane's [`KvPack`] form back to f32 values: `[..., rows *
    /// row_bytes]` u8 rows become `[..., rows * kv_heads * head_dim]` f32 rows, each code read as
    /// its signed 8-bit value times the block's f16 scale.
    KvUnpack {
        pack: KvPack,
    },
    Expand {
        target_shape: Vec<i64>,
    },
    Gather {
        axis: usize,
    },
    /// Reverse the element order along each listed axis.
    Reverse {
        axes: Vec<usize>,
    },
    /// Pad each axis by `pads[i] = [before, after]` per `PadMode`.
    Pad {
        pads: Vec<[usize; 2]>,
        mode: PadMode,
    },
    Clamp {
        min: f32,
        max: f32,
    },
    Tile {
        reps: Vec<usize>,
    },
    /// Keep the upper or lower triangle relative to `diag`, zeroing the rest; last two axes only.
    Trilu {
        upper: bool,
        diagonal: i64,
    },

    // ── Reduction ──
    Reduce {
        op: ReduceOp,
        axes: Vec<usize>,
        keep_dim: bool,
    },

    /// Histogram of `x` into `bins` equal-width buckets over `[min, max]`; output is `[bins]` counts.
    Histogram {
        bins: usize,
        min: f32,
        max: f32,
    },

    /// Selective scan (Mamba-style SSM step) over `x, dt, a, b, c`.
    SelectiveScan {
        state_size: usize,
    },

    /// Gated DeltaNet linear-attention recurrence (Qwen3.5 trunk, Qwen3-Next, Kimi-Linear); state `S[h, i, j]` is implicit and reset per batch.
    GatedDeltaNet {
        state_size: usize,
        carry_state: bool,
        gate_per_channel: bool,
    },

    /// LSTM (PyTorch gate order i, f, g, o); inputs `[x, w_ih, w_hh, bias]` (`+ [h0, c0]` when carry).
    Lstm {
        hidden_size: usize,
        num_layers: usize,
        bidirectional: bool,
        carry: bool,
    },

    /// GRU (PyTorch gate order r, z, n); the new-gate reset applies after the hidden bias, so `b_ih`/`b_hh` cannot be merged.
    Gru {
        hidden_size: usize,
        num_layers: usize,
        bidirectional: bool,
        carry: bool,
    },

    /// Elman RNN; `w_ih [hidden, in]`, `w_hh [hidden, hidden]`, merged `bias [hidden]` per layer × direction.
    Rnn {
        hidden_size: usize,
        num_layers: usize,
        bidirectional: bool,
        carry: bool,
        relu: bool,
    },

    /// Mamba-2 / SSD scalar-decay scan; inputs `[x, dt, a, b, c]`, state zero-initialized per sequence.
    Mamba2 {
        head_dim: usize,
        state_size: usize,
    },

    /// Fused dequant + matmul; `num_inputs()` is scheme-dependent — 4 for Int8 schemes, 2 for GGUF K-quant (scales live in the packed bytes), 4 for `Nvfp4Block`.
    DequantMatMul {
        scheme: crate::quant::QuantScheme,
    },

    /// Native low-precision GEMM, TN layout (`out = lhs · rhsᵀ`); operands carry logical dims with `dtype = U8`, the byte packing is backend-paired.
    ScaledMatMul {
        lhs_format: crate::quant::ScaledFormat,
        rhs_format: crate::quant::ScaledFormat,
        scale_layout: crate::quant::ScaleLayout,
    },

    /// Quantize to packed codes for `Op::ScaledMatMul`: `code[i] = encode(format, x[i] / scale(block_of(i)))`.
    ScaledQuantize {
        format: crate::quant::ScaledFormat,
        scale_layout: crate::quant::ScaleLayout,
    },

    /// Per-tensor or per-block scale for `format`; output dtype follows `ScaleLayout::scale_dtype`.
    ScaledQuantScale {
        format: crate::quant::ScaledFormat,
        scale_layout: crate::quant::ScaleLayout,
    },

    /// Fused sampling: logits → top-k → top-p → softmax → multinomial.
    ///
    /// A greedy draw — [`sample_is_greedy`] — lowers to argmax with a first-hit tie break on
    /// every backend and has no seedable step.
    Sample {
        top_k: usize,     // 0 = disabled
        top_p: f32,       // 1.0 = disabled; <= 0 keeps the single most probable token
        temperature: f32, // 1.0 = neutral (draws)
        seed: u64,        // 0 = backend's constant default seed
    },

    /// ONNX `RandomNormalLike` / `RandomNormal`: at most one shape input.
    RngNormal {
        mean: f32,
        scale: f32,
        key: u64,
        op_seed: Option<f32>,
    },

    RngUniform {
        low: f32,
        high: f32,
        key: u64,
        op_seed: Option<f32>,
    },

    /// Inclusive cumulative sum along an axis; same shape in and out.
    Cumsum {
        axis: i32,
        exclusive: bool,
    },

    /// Inclusive cumulative product; `exclusive` shifts so output `[0]` is the identity.
    CumProd {
        axis: i32,
        exclusive: bool,
    },

    /// Inclusive cumulative max; `exclusive` shifts so output `[0]` is the identity.
    CumMax {
        axis: i32,
        exclusive: bool,
    },

    /// Index of the max along `axis`; indices are **f32-encoded** (the IR boundary is f32-only).
    ArgMax {
        axis: usize,
        keep_dim: bool,
    },

    ArgMin {
        axis: usize,
        keep_dim: bool,
    },

    Softmax {
        axis: i32,
    },

    /// Top-K **indices** along the last axis, f32-encoded, sorted descending.
    TopK {
        k: usize,
    },

    /// Indexed batched matmul — the MoE GEMM primitive; inputs `[input, weight, expert_idx]`.
    GroupedMatMul,

    /// Fused GGUF K-quant dequant + `GroupedMatMul`; `weight` is packed super-block bytes.
    DequantGroupedMatMul {
        scheme: crate::quant::QuantScheme,
    },

    /// MLX-affine grouped expert matmul — the MoE analogue for mlx-community checkpoints.
    DequantGroupedMatMulMlx {
        scheme: crate::quant::QuantScheme,
    },

    /// Dequant a packed MoE expert stack to F32 `[num_experts, K, N]`.
    DequantMoEWeights {
        scheme: crate::quant::QuantScheme,
    },

    /// Scatter-add along `axis` — the "unpermute" half of MoE routing; the shape is the transpose of `Op::Gather`.
    ScatterAdd {
        axis: usize,
    },

    /// ONNX ScatterND: copy `data`, write `updates` at the multi-index locations from `indices`.
    ScatterNd {
        reduction: ScatterNdReduction,
    },

    /// ONNX ScatterElements: per-element scatter along `axis`.
    ScatterElements {
        axis: i32,
        reduction: ScatterNdReduction,
    },

    /// ONNX GatherND: gather slices from `data` indexed by the trailing axis of `indices`.
    GatherNd {
        batch_dims: i32,
    },

    /// ONNX GatherElements / `take_along_axis`: the output shape is the `indices` shape.
    GatherElements {
        axis: i32,
    },

    // ── Convolution ──
    Conv {
        kernel_size: Vec<usize>,
        stride: Vec<usize>,
        padding: Vec<usize>,
        dilation: Vec<usize>,
        groups: usize,
    },

    /// NCHW im2col for the conv-as-matmul lowering: `[N, C, H, W]` → `[M, C·kH·kW]`.
    Im2Col {
        kernel_size: Vec<usize>,
        stride: Vec<usize>,
        padding: Vec<usize>,
        dilation: Vec<usize>,
    },

    /// Transposed 2D convolution; weight layout (PyTorch) `[C_in, C_out / groups, kH, kW]`.
    ConvTranspose2d {
        kernel_size: Vec<usize>,
        stride: Vec<usize>,
        padding: Vec<usize>,
        dilation: Vec<usize>,
        output_padding: Vec<usize>,
        groups: usize,
    },

    /// 3D convolution on NCDHW; weight layout `[C_out, C_in / groups, kD, kH, kW]`.
    Conv3d {
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        groups: usize,
    },

    /// Transposed 3D convolution; weight layout (PyTorch) `[C_in, C_out / groups, kD, kH, kW]`.
    ConvTranspose3d {
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        output_padding: [usize; 3],
        groups: usize,
    },

    // ── Pooling ──
    Pool {
        kind: ReduceOp,
        kernel_size: Vec<usize>,
        stride: Vec<usize>,
        padding: Vec<usize>,
    },

    /// Element-wise `|z|² = z.re² + z.im²`; input `C64`, output F32.
    ComplexNormSq,

    Conjugate,

    // ── Fused operations (created by optimization passes) ──
    FusedMatMulBiasAct {
        activation: Option<Activation>,
    },

    /// Fused matmul + residual add + activation: `matmul(lhs, rhs) + residual`, one output.
    FusedMatMulResidual,

    /// Fused conv + bias + activation, created from `Conv → Reshape → Expand → Add → Act`.
    FusedConvBiasAct {
        kernel_size: Vec<usize>,
        stride: Vec<usize>,
        padding: Vec<usize>,
        dilation: Vec<usize>,
        groups: usize,
        activation: Option<Activation>,
        has_residual: bool,
    },

    FusedResidualLN {
        has_bias: bool,
        eps: f32,
    },

    FusedResidualRmsNorm {
        has_bias: bool,
        eps: f32,
    },

    /// Fused SwiGLU: split the input into up/gate halves, `silu(gate) * up`.
    FusedSwiGLU {
        cast_to: Option<DType>,
        /// `true` stores gate in the low half `[.., 0..N)` and up in the high half.
        gate_first: bool,
    },

    /// Fused full transformer layer: attention + residual+LN + FFN, intermediates never leave registers.
    FusedTransformerLayer {
        num_heads: usize,
        head_dim: usize,
        intermediate_size: usize,
        eps1: f32,
        eps2: f32,
        activation: Activation,
        has_bias: bool,
    },

    /// Fused attention block: QKV projection → split → [RoPE] → SDPA → output projection.
    FusedAttentionBlock {
        num_heads: usize,
        head_dim: usize,
        has_bias: bool,
        has_rope: bool,
    },

    // ── Control flow (subgraphs as op payloads) ──
    If {
        then_branch: Box<crate::Graph>,
        else_branch: Box<crate::Graph>,
    },

    /// Loop while `cond` is true over the initial loop-carried values.
    While {
        cond: Box<crate::Graph>,
        body: Box<crate::Graph>,
        max_iterations: Option<usize>,
    },

    /// Bounded-length loop with a fixed-shape carry, optional per-step inputs and optional stacked output.
    Scan {
        body: Box<crate::Graph>,
        length: u32,
        save_trajectory: bool,
        /// Number of broadcast inputs — values constant across iterations.
        num_bcast: u32,
        /// Number of per-step `xs` inputs; total outer inputs are `1 + num_bcast + num_xs`.
        num_xs: u32,
    },

    /// User-registered custom op; `name` keys into `op_registry` for shape inference, lowering and verification.
    Custom {
        name: String,
        num_inputs: u32,
        attrs: Vec<u8>,
    },

    /// 1D FFT along the last axis; the algorithm, and so the rounding, is part of the op.
    Fft {
        inverse: bool,
        norm: crate::fft::FftNorm,
        #[cfg_attr(feature = "serialize", serde(default))]
        algo: crate::fft::FftAlgo,
    },

    /// Fixed-point FFT over I32 in the same 2N-block layout `Op::Fft` uses for F32.
    FftQ {
        inverse: bool,
        norm: crate::fft::FftNorm,
        scale: crate::fft::FftQScale,
    },

    /// Ternary pruned radix-2 butterfly stage on interleaved complex storage.
    FftButterflyStage {
        stage: u32,
        n_fft: u32,
    },

    /// Log-mel spectrogram from the block-layout FFT spectrum.
    LogMel,

    /// Top-K Welch peaks from block-layout segment spectra.
    WelchPeaks {
        k: usize,
        n_segments: usize,
    },

    /// User-defined sub-graph: the caller wraps a forward computation.
    CustomFn {
        fwd_body: Box<crate::Graph>,
        num_inputs: u32,
    },

    // ── Diffusion Transformer (DiT) modulation ──
    AdaLayerNorm {
        norm: AdaNormKind,
        eps: f32,
    },

    /// Gated residual `out = x + gate * y` (the DiT post-sublayer combination).
    GatedResidual,

    /// `operand` with `update` written at a runtime offset along `axis` (JAX's `dynamic_update_slice_in_dim`).
    DynamicUpdateSlice {
        axis: usize,
    },
}

/// Whether an [`Op::Sample`] draw is greedy (`top_k == 1` or `temperature <= 0`), in which case
/// every backend lowers it to argmax with a first-hit tie break instead of drawing.
pub fn sample_is_greedy(top_k: usize, temperature: f32) -> bool {
    top_k == 1 || temperature <= 0.0
}

impl Op {
    /// Every nested `Graph` this op carries, in field order.
    pub fn subgraphs(&self) -> Vec<&crate::Graph> {
        match self {
            Op::If {
                then_branch,
                else_branch,
            } => vec![then_branch, else_branch],
            Op::While { cond, body, .. } => vec![cond, body],
            Op::Scan { body, .. } => vec![body],
            Op::CustomFn { fwd_body, .. } => vec![&**fwd_body],
            _ => Vec::new(),
        }
    }

    pub fn subgraphs_mut(&mut self) -> Vec<&mut crate::Graph> {
        match self {
            Op::If {
                then_branch,
                else_branch,
            } => vec![then_branch, else_branch],
            Op::While { cond, body, .. } => vec![cond, body],
            Op::Scan { body, .. } => vec![body],
            Op::CustomFn { fwd_body, .. } => vec![&mut **fwd_body],
            _ => Vec::new(),
        }
    }

    /// Parameter-free per-variant discriminant for backend-supported-set checks.
    pub fn kind(&self) -> OpKind {
        match self {
            Op::Input { .. } => OpKind::Input,
            Op::Param { .. } => OpKind::Param,
            Op::Constant { .. } => OpKind::Constant,
            Op::Activation(_) => OpKind::Activation,
            Op::Cast { .. } => OpKind::Cast,
            Op::Quantize { .. } => OpKind::Quantize,
            Op::Dequantize { .. } => OpKind::Dequantize,
            Op::RoundToFormat { .. } => OpKind::RoundToFormat,
            Op::DoubleSingle(_) => OpKind::DoubleSingle,
            Op::Binary(_) => OpKind::Binary,
            Op::Compare(_) => OpKind::Compare,
            Op::Where => OpKind::Where,
            Op::Fma => OpKind::Fma,
            Op::ElementwiseRegion { .. } => OpKind::ElementwiseRegion,
            Op::TransformRegion { .. } => OpKind::TransformRegion,
            Op::BatchElementwiseRegion { .. } => OpKind::BatchElementwiseRegion,
            Op::MatMul => OpKind::MatMul,
            Op::DotGeneral { .. } => OpKind::DotGeneral,
            Op::LayerNorm { .. } => OpKind::LayerNorm,
            Op::LayerNorm2d { .. } => OpKind::LayerNorm2d,
            Op::GroupNorm { .. } => OpKind::GroupNorm,
            Op::BatchNormInference { .. } => OpKind::BatchNormInference,
            Op::RmsNorm { .. } => OpKind::RmsNorm,
            Op::ResizeNearest2x => OpKind::ResizeNearest2x,
            Op::Attention { .. } => OpKind::Attention,
            Op::Rope { .. } => OpKind::Rope,
            Op::AxialRope2d { .. } => OpKind::AxialRope2d,
            Op::Reshape { .. } => OpKind::Reshape,
            Op::Transpose { .. } => OpKind::Transpose,
            Op::Narrow { .. } => OpKind::Narrow,
            Op::Concat { .. } => OpKind::Concat,
            Op::KvAppend { .. } => OpKind::KvAppend,
            Op::KvPack { .. } => OpKind::KvPack,
            Op::KvUnpack { .. } => OpKind::KvUnpack,
            Op::Expand { .. } => OpKind::Expand,
            Op::Gather { .. } => OpKind::Gather,
            Op::Reverse { .. } => OpKind::Reverse,
            Op::Pad { .. } => OpKind::Pad,
            Op::Slice { .. } => OpKind::Slice,
            Op::Roll { .. } => OpKind::Roll,
            Op::Clamp { .. } => OpKind::Clamp,
            Op::Tile { .. } => OpKind::Tile,
            Op::Trilu { .. } => OpKind::Trilu,
            Op::Reduce { .. } => OpKind::Reduce,
            Op::Histogram { .. } => OpKind::Histogram,
            Op::Softmax { .. } => OpKind::Softmax,
            Op::Cumsum { .. } => OpKind::Cumsum,
            Op::CumProd { .. } => OpKind::CumProd,
            Op::CumMax { .. } => OpKind::CumMax,
            Op::ArgMax { .. } => OpKind::ArgMax,
            Op::ArgMin { .. } => OpKind::ArgMin,
            Op::TopK { .. } => OpKind::TopK,
            Op::Sample { .. } => OpKind::Sample,
            Op::RngNormal { .. } => OpKind::RngNormal,
            Op::RngUniform { .. } => OpKind::RngUniform,
            Op::Conv { .. } => OpKind::Conv,
            Op::Im2Col { .. } => OpKind::Im2Col,
            Op::ConvTranspose2d { .. } => OpKind::ConvTranspose2d,
            Op::Conv3d { .. } => OpKind::Conv3d,
            Op::ConvTranspose3d { .. } => OpKind::ConvTranspose3d,
            Op::Pool { .. } => OpKind::Pool,
            Op::ComplexNormSq => OpKind::ComplexNormSq,
            Op::Conjugate => OpKind::Conjugate,
            Op::GroupedMatMul => OpKind::GroupedMatMul,
            Op::DequantGroupedMatMul { .. } => OpKind::DequantGroupedMatMul,
            Op::DequantGroupedMatMulMlx { .. } => OpKind::DequantGroupedMatMulMlx,
            Op::DequantMoEWeights { .. } => OpKind::DequantMoEWeights,
            Op::ScatterAdd { .. } => OpKind::ScatterAdd,
            Op::ScatterNd { .. } => OpKind::ScatterNd,
            Op::ScatterElements { .. } => OpKind::ScatterElements,
            Op::GatherNd { .. } => OpKind::GatherNd,
            Op::GatherElements { .. } => OpKind::GatherElements,
            Op::DequantMatMul { .. } => OpKind::DequantMatMul,
            Op::ScaledMatMul { .. } => OpKind::ScaledMatMul,
            Op::ScaledQuantize { .. } => OpKind::ScaledQuantize,
            Op::ScaledQuantScale { .. } => OpKind::ScaledQuantScale,
            Op::SelectiveScan { .. } => OpKind::SelectiveScan,
            Op::GatedDeltaNet { .. } => OpKind::GatedDeltaNet,
            Op::Lstm { .. } => OpKind::Lstm,
            Op::Gru { .. } => OpKind::Gru,
            Op::Rnn { .. } => OpKind::Rnn,
            Op::Mamba2 { .. } => OpKind::Mamba2,
            Op::FusedSwiGLU { .. } => OpKind::FusedSwiGLU,
            Op::FusedMatMulBiasAct { .. } => OpKind::FusedMatMulBiasAct,
            Op::FusedMatMulResidual => OpKind::FusedMatMulResidual,
            Op::FusedConvBiasAct { .. } => OpKind::FusedConvBiasAct,
            Op::FusedResidualLN { .. } => OpKind::FusedResidualLN,
            Op::FusedResidualRmsNorm { .. } => OpKind::FusedResidualRmsNorm,
            Op::FusedAttentionBlock { .. } => OpKind::FusedAttentionBlock,
            Op::FusedTransformerLayer { .. } => OpKind::FusedTransformerLayer,
            Op::If { .. } => OpKind::If,
            Op::While { .. } => OpKind::While,
            Op::Scan { .. } => OpKind::Scan,
            Op::Custom { .. } => OpKind::Custom,
            Op::CustomFn { .. } => OpKind::CustomFn,
            Op::Fft { algo, .. } if *algo != crate::fft::FftAlgo::Native => OpKind::FftPocketFft,
            Op::Fft { .. } => OpKind::Fft,
            Op::FftQ { .. } => OpKind::FftQ,
            Op::FftButterflyStage { .. } => OpKind::FftButterflyStage,
            Op::LogMel => OpKind::LogMel,
            Op::WelchPeaks { .. } => OpKind::WelchPeaks,
            Op::AdaLayerNorm { .. } => OpKind::AdaLayerNorm,
            Op::GatedResidual => OpKind::GatedResidual,
            Op::DynamicUpdateSlice { .. } => OpKind::DynamicUpdateSlice,
        }
    }

    // Capability predicates (`is_elementwise`, `is_blas`, `is_fusion_boundary`, `is_reduction`, `is_transform`).

    /// Operand count this op accepts.
    pub fn arity(&self) -> Arity {
        match self {
            // Leaves; also caught by `verify`'s `is_leaf` check.
            Op::Input { .. } | Op::Param { .. } | Op::Constant { .. } => Arity::Exact(0),

            // An optional seed/state operand.
            Op::RngNormal { .. } | Op::RngUniform { .. } => Arity::Range { min: 0, max: 1 },

            // Genuinely variadic (`Concat`, `While`).
            Op::Concat { .. } => Arity::AtLeast(1),
            // Predicate, then the branch captures.
            Op::If { .. } => Arity::AtLeast(1),
            // Loop-carried values; zero is degenerate but not something this should start rejecting.
            Op::While { .. } => Arity::AtLeast(0),

            _ => Arity::Exact(self.exact_num_inputs()),
        }
    }

    /// Minimum operands this op requires.
    pub fn num_inputs(&self) -> usize {
        self.arity().min_operands()
    }

    /// The fixed-arity table; ops with optional or variadic operands are handled in `arity`.
    fn exact_num_inputs(&self) -> usize {
        match self {
            // Handled in `arity`; left as explicit arms so the match stays exhaustive.
            Op::Input { .. }
            | Op::Param { .. }
            | Op::Constant { .. }
            | Op::RngNormal { .. }
            | Op::RngUniform { .. }
            | Op::Concat { .. }
            | Op::If { .. }
            | Op::While { .. } => {
                unreachable!("{self} has a non-exact arity; see Op::arity")
            }
            Op::Activation(_)
            | Op::Cast { .. }
            | Op::Reshape { .. }
            | Op::Quantize { .. }
            | Op::Dequantize { .. }
            | Op::Transpose { .. }
            | Op::Narrow { .. }
            | Op::Reverse { .. }
            | Op::Pad { .. }
            | Op::Slice { .. }
            | Op::Roll { .. }
            | Op::Clamp { .. }
            | Op::Tile { .. }
            | Op::Trilu { .. }
            | Op::Expand { .. }
            | Op::Reduce { .. }
            | Op::Histogram { .. }
            | Op::Softmax { .. }
            | Op::FusedSwiGLU { .. }
            | Op::TopK { .. }
            | Op::Cumsum { .. }
            | Op::CumProd { .. }
            | Op::CumMax { .. }
            | Op::ArgMax { .. }
            | Op::ArgMin { .. }
            | Op::Sample { .. }
            | Op::ResizeNearest2x => 1,
            Op::RoundToFormat { scaling, .. } => match scaling {
                crate::number_format::FormatScaling::PerTensor => 2,
                _ => 1,
            },
            Op::DoubleSingle(df) => df.num_inputs(),
            Op::Binary(_)
            | Op::Compare(_)
            | Op::Gather { .. }
            | Op::MatMul
            | Op::ScatterAdd { .. } => 2,
            Op::GatherNd { .. } | Op::GatherElements { .. } => 2,
            Op::ScatterNd { .. } | Op::ScatterElements { .. } => 3, // data, indices, updates
            Op::GroupedMatMul => 3,                                 // input, weight, expert_idx
            Op::DequantGroupedMatMul { .. } => 3,                   // input, packed_w, expert_idx
            Op::DequantGroupedMatMulMlx { .. } => 5, // input, w, scales, biases, expert_idx
            Op::DequantMoEWeights { .. } => 1,       // packed_w
            // `x, w_q, scale, zp` — or `x, packed_w_bytes` for GGUF schemes.
            Op::DequantMatMul { scheme } => {
                if scheme.is_gguf() {
                    2
                } else if scheme.mxfp4x2_config().is_some() {
                    3 // x, w_q (packed [plane0|plane1]), scale ([s0|s1])
                } else {
                    4
                }
            }
            Op::ScaledMatMul { .. } => 4, // lhs, rhs, lhs scale, rhs scale
            Op::ScaledQuantize { .. } => 2, // x, scale
            Op::ScaledQuantScale { .. } => 1, // x
            Op::SelectiveScan { .. } => 5, // x, delta, a, b, c
            Op::GatedDeltaNet { carry_state, .. } if *carry_state => 6, // + state in/out
            Op::GatedDeltaNet { .. } => 5, // q, k, v, g, beta
            Op::Lstm { carry, .. } => {
                if *carry { 6 } else { 4 } // x, w_ih, w_hh, bias (+ h0, c0)
            }
            Op::Gru { carry, .. } => {
                if *carry { 6 } else { 5 } // x, w_ih, w_hh, b_ih, b_hh (+ h0)
            }
            Op::Rnn { carry, .. } => {
                if *carry { 5 } else { 4 } // x, w_ih, w_hh, bias (+ h0)
            }
            Op::Mamba2 { .. } => 5, // x, dt, a, b, c
            Op::Where => 3,         // cond, on_true, on_false
            Op::Fma => 3,           // a, b, c  (a*b + c)
            Op::Attention { mask_kind, .. } => match mask_kind {
                MaskKind::Custom | MaskKind::Bias => 4, // Q, K, V, mask
                _ => 3,                                 // Q, K, V (mask synthesized in-kernel)
            },
            Op::Rope { .. } => 3, // x, cos, sin
            Op::AxialRope2d { .. } => 1,
            Op::LayerNorm { .. }
            | Op::LayerNorm2d { .. }
            | Op::GroupNorm { .. }
            | Op::RmsNorm { .. } => 3, // input, gamma, beta
            Op::BatchNormInference { .. } => 5, // x, gamma, beta, mean, var
            Op::FusedMatMulBiasAct { .. } => 3, // input, weight, bias
            Op::FusedMatMulResidual => 3,       // lhs, rhs, residual
            Op::FusedConvBiasAct {
                has_residual: true, ..
            } => 4, // + residual (z)
            Op::FusedConvBiasAct { .. } => 3,   // input, weight, bias
            Op::FusedResidualLN { has_bias: true, .. } => 5, // x, residual, bias, gamma, beta
            Op::FusedResidualLN {
                has_bias: false, ..
            } => 4, // x, residual, gamma, beta
            Op::FusedResidualRmsNorm { has_bias: true, .. } => 5, // x, residual, bias, gamma, beta
            Op::FusedResidualRmsNorm {
                has_bias: false, ..
            } => 4, // x, residual, gamma, beta
            Op::Conv { .. } | Op::ConvTranspose2d { .. } => 2, // input, weight (bias via Add)
            Op::Conv3d { .. } | Op::ConvTranspose3d { .. } => 2, // input, weight (bias via Add)
            Op::Im2Col { .. } => 1,
            Op::Pool { .. } => 1,
            Op::ComplexNormSq => 1,   // z (C64)
            Op::Conjugate => 1,       // z (C64)
            Op::KvAppend { .. } => 2, // cache, row
            Op::KvPack { .. } => 1,   // the row
            Op::KvUnpack { .. } => 1, // the packed rows
            Op::DotGeneral { .. } => 2,
            Op::FusedAttentionBlock {
                has_bias, has_rope, ..
            } => 4 + if *has_bias { 2 } else { 0 } + if *has_rope { 2 } else { 0 },
            Op::Scan {
                num_bcast, num_xs, ..
            } => 1 + *num_bcast as usize + *num_xs as usize,
            Op::FusedTransformerLayer { has_bias, .. } => {
                // Must match `mahbot_rlx_unfuse::expand_ftl`, which is what actually reads these operands.
                if *has_bias { 14 } else { 8 }
            }
            Op::ElementwiseRegion { num_inputs, .. } => *num_inputs as usize,
            Op::TransformRegion { num_inputs, .. } => *num_inputs as usize,
            Op::BatchElementwiseRegion {
                num_batch_inputs, ..
            } => *num_batch_inputs as usize,
            Op::Custom { num_inputs, .. } => *num_inputs as usize,
            Op::CustomFn { num_inputs, .. } => *num_inputs as usize,
            Op::Fft { .. } | Op::FftQ { .. } => 1,
            Op::FftButterflyStage { .. } => 5,
            Op::LogMel => 2,
            Op::WelchPeaks { .. } => 1,
            Op::AdaLayerNorm { .. } => 3,       // x, scale, shift
            Op::GatedResidual => 3,             // x, y, gate
            Op::DynamicUpdateSlice { .. } => 3, // operand, update, start
        }
    }
}

impl core::fmt::Display for Op {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Op::Input { name } => write!(f, "input(\"{name}\")"),
            Op::Param { name } => write!(f, "param(\"{name}\")"),
            Op::Constant { data } => write!(f, "const({}B)", data.len()),
            Op::Activation(a) => write!(f, "{a:?}"),
            Op::Quantize { axis, scales, .. } => match axis {
                None => write!(f, "quantize(s={})", scales[0]),
                Some(d) => write!(f, "quantize(axis={d},nch={})", scales.len()),
            },
            Op::Dequantize { axis, scales, .. } => match axis {
                None => write!(f, "dequantize(s={})", scales[0]),
                Some(d) => write!(f, "dequantize(axis={d},nch={})", scales.len()),
            },
            Op::RoundToFormat { format, scaling } => {
                write!(
                    f,
                    "round_to({})",
                    crate::number_format::NumberFormat::Float {
                        format: *format,
                        scaling: *scaling,
                    }
                )
            }
            Op::DoubleSingle(df) => write!(f, "{df}"),
            Op::Cast { to } => write!(f, "cast({to})"),
            Op::Binary(op) => write!(f, "{op:?}"),
            Op::Compare(op) => write!(f, "{op:?}"),
            Op::Where => write!(f, "where"),
            Op::Fma => write!(f, "fma"),
            Op::MatMul => write!(f, "matmul"),
            Op::DotGeneral { .. } => write!(f, "dot_general"),
            Op::LayerNorm { eps, .. } => write!(f, "layer_norm(eps={eps})"),
            Op::GroupNorm { num_groups, eps } => {
                write!(f, "group_norm(groups={num_groups},eps={eps})")
            }
            Op::BatchNormInference { eps } => write!(f, "batch_norm_inference(eps={eps})"),
            Op::ResizeNearest2x => write!(f, "resize_nearest_2x"),
            Op::RmsNorm { eps, .. } => write!(f, "rms_norm(eps={eps})"),
            Op::Attention {
                num_heads,
                head_dim,
                v_head_dim,
                mask_kind,
                score_scale,
                attn_logit_softcap,
                kv_pack,
            } => {
                let mut s = match mask_kind {
                    MaskKind::Custom => format!("attention(h={num_heads},d={head_dim})"),
                    MaskKind::None => format!("attention(h={num_heads},d={head_dim},nomask)"),
                    MaskKind::Causal => format!("attention(h={num_heads},d={head_dim},causal)"),
                    MaskKind::SlidingWindow(w) => {
                        format!("attention(h={num_heads},d={head_dim},sw={w})")
                    }
                    MaskKind::Window(w) => {
                        format!("attention(h={num_heads},d={head_dim},band={w})")
                    }
                    MaskKind::Bias => format!("attention(h={num_heads},d={head_dim},bias)"),
                };
                if let Some(vd) = v_head_dim {
                    s.push_str(&format!(",vd={vd}"));
                }
                if let Some(sc) = score_scale {
                    s.push_str(&format!(",scale={sc}"));
                }
                if let Some(cap) = attn_logit_softcap {
                    s.push_str(&format!(",softcap={cap}"));
                }
                if let Some(pack) = kv_pack {
                    s.push_str(&format!(",packed/{}", pack.block));
                }
                write!(f, "{s}")
            }
            Op::Rope {
                head_dim,
                n_rot,
                style,
            } => write!(f, "rope(d={head_dim}, n_rot={n_rot}, style={style:?})"),
            Op::AxialRope2d {
                end_x,
                end_y,
                head_dim,
                num_heads,
                theta,
                repeat_factor,
            } => write!(
                f,
                "axial_rope2d({end_x}x{end_y},h={num_heads},d={head_dim},θ={theta},r={repeat_factor})"
            ),
            Op::Reshape { new_shape } => write!(f, "reshape({new_shape:?})"),
            Op::Transpose { perm } => write!(f, "transpose({perm:?})"),
            Op::Narrow { axis, start, len } => write!(f, "narrow({axis},{start},{len})"),
            Op::Slice {
                axis,
                start,
                len,
                step,
            } => {
                write!(f, "slice({axis},{start},{len},step={step})")
            }
            Op::Roll { shifts, dims } => write!(f, "roll({shifts:?},dims={dims:?})"),
            Op::Clamp { min, max } => write!(f, "clamp({min},{max})"),
            Op::Tile { reps } => write!(f, "tile({reps:?})"),
            Op::Trilu { upper, diagonal } => write!(f, "trilu(upper={upper},diag={diagonal})"),
            Op::Reverse { axes } => write!(f, "reverse({axes:?})"),
            Op::Pad { pads, mode } => write!(f, "pad({pads:?},{mode:?})"),
            Op::Concat { axis } => write!(f, "concat(axis={axis})"),
            Op::KvAppend { axis, pos } => write!(f, "kv_append(axis={axis}, pos={pos})"),
            Op::KvPack { pack } => write!(f, "kv_pack(block={})", pack.block),
            Op::KvUnpack { pack } => write!(f, "kv_unpack(block={})", pack.block),
            Op::Expand { .. } => write!(f, "expand"),
            Op::Gather { axis } => write!(f, "gather(axis={axis})"),
            Op::Reduce { op, axes, .. } => write!(f, "reduce_{op:?}({axes:?})"),
            Op::Histogram { bins, min, max } => {
                write!(f, "histogram(bins={bins},[{min},{max}])")
            }
            Op::Softmax { axis } => write!(f, "softmax(axis={axis})"),
            Op::Cumsum { axis, exclusive } => {
                if *exclusive {
                    write!(f, "cumsum(axis={axis},excl)")
                } else {
                    write!(f, "cumsum(axis={axis})")
                }
            }
            Op::CumProd { axis, exclusive } => {
                if *exclusive {
                    write!(f, "cumprod(axis={axis},excl)")
                } else {
                    write!(f, "cumprod(axis={axis})")
                }
            }
            Op::CumMax { axis, exclusive } => {
                if *exclusive {
                    write!(f, "cummax(axis={axis},excl)")
                } else {
                    write!(f, "cummax(axis={axis})")
                }
            }
            Op::ArgMax { axis, keep_dim } => write!(f, "argmax(axis={axis},keep={keep_dim})"),
            Op::ArgMin { axis, keep_dim } => write!(f, "argmin(axis={axis},keep={keep_dim})"),
            Op::Sample {
                top_k,
                top_p,
                temperature,
                ..
            } => {
                write!(f, "sample(t={temperature}")?;
                if *top_k > 0 {
                    write!(f, ",k={top_k}")?;
                }
                if *top_p < 1.0 {
                    write!(f, ",p={top_p}")?;
                }
                write!(f, ")")
            }
            Op::RngNormal {
                mean,
                scale,
                key,
                op_seed,
            } => {
                write!(f, "rng_normal({mean},{scale},key={key}")?;
                if let Some(s) = op_seed {
                    write!(f, ",seed={s}")?;
                }
                write!(f, ")")
            }
            Op::RngUniform {
                low,
                high,
                key,
                op_seed,
            } => {
                write!(f, "rng_uniform({low},{high},key={key}")?;
                if let Some(s) = op_seed {
                    write!(f, ",seed={s}")?;
                }
                write!(f, ")")
            }
            Op::TopK { k } => write!(f, "topk(k={k})"),
            Op::GroupedMatMul => write!(f, "grouped_matmul"),
            Op::DequantGroupedMatMul { scheme } => {
                write!(f, "dequant_grouped_matmul({scheme})")
            }
            Op::DequantGroupedMatMulMlx { scheme } => {
                write!(f, "dequant_grouped_matmul_mlx({scheme})")
            }
            Op::DequantMoEWeights { scheme } => write!(f, "dequant_moe_weights({scheme})"),
            Op::DequantMatMul { scheme } => write!(f, "dequant_matmul({scheme})"),
            Op::ScaledMatMul {
                lhs_format,
                rhs_format,
                scale_layout,
            } => write!(f, "scaled_matmul({lhs_format}×{rhs_format},{scale_layout})"),
            Op::ScaledQuantize {
                format,
                scale_layout,
            } => write!(f, "scaled_quantize({format},{scale_layout})"),
            Op::ScaledQuantScale {
                format,
                scale_layout,
            } => write!(f, "scaled_quant_scale({format},{scale_layout})"),
            Op::SelectiveScan { state_size } => write!(f, "ssm_scan(n={state_size})"),
            Op::GatedDeltaNet {
                state_size,
                carry_state,
                gate_per_channel,
            } => {
                let gpc = if *gate_per_channel { ",gpc" } else { "" };
                if *carry_state {
                    write!(f, "gated_delta_net(n={state_size},carry{gpc})")
                } else {
                    write!(f, "gated_delta_net(n={state_size}{gpc})")
                }
            }
            Op::Lstm {
                hidden_size,
                num_layers,
                bidirectional,
                carry,
            } => {
                let dir = if *bidirectional { "bi" } else { "uni" };
                let c = if *carry { ",carry" } else { "" };
                write!(f, "lstm(h={hidden_size},layers={num_layers},{dir}{c})")
            }
            Op::Gru {
                hidden_size,
                num_layers,
                bidirectional,
                carry,
            } => {
                let dir = if *bidirectional { "bi" } else { "uni" };
                let c = if *carry { ",carry" } else { "" };
                write!(f, "gru(h={hidden_size},layers={num_layers},{dir}{c})")
            }
            Op::Rnn {
                hidden_size,
                num_layers,
                bidirectional,
                carry,
                relu,
            } => {
                let dir = if *bidirectional { "bi" } else { "uni" };
                let act = if *relu { "relu" } else { "tanh" };
                let c = if *carry { ",carry" } else { "" };
                write!(f, "rnn(h={hidden_size},layers={num_layers},{dir},{act}{c})")
            }
            Op::Mamba2 {
                head_dim,
                state_size,
            } => write!(f, "mamba2(p={head_dim},n={state_size})"),
            Op::ScatterAdd { axis } => write!(f, "scatter_add(axis={axis})"),
            Op::ScatterNd { reduction } => write!(f, "scatter_nd({reduction:?})"),
            Op::ScatterElements { axis, reduction } => {
                write!(f, "scatter_elements(axis={axis},{reduction:?})")
            }
            Op::GatherNd { batch_dims } => write!(f, "gather_nd(batch_dims={batch_dims})"),
            Op::GatherElements { axis } => write!(f, "gather_elements(axis={axis})"),
            Op::Conv { kernel_size, .. } => write!(f, "conv2d({kernel_size:?})"),
            Op::Im2Col { kernel_size, .. } => write!(f, "im2col({kernel_size:?})"),
            Op::ConvTranspose2d { kernel_size, .. } => {
                write!(f, "conv_transpose2d({kernel_size:?})")
            }
            Op::Conv3d { stride, .. } => write!(f, "conv3d(stride={stride:?})"),
            Op::ConvTranspose3d { stride, .. } => {
                write!(f, "conv_transpose3d(stride={stride:?})")
            }
            Op::LayerNorm2d { eps } => write!(f, "layer_norm2d(eps={eps})"),
            Op::Pool {
                kind, kernel_size, ..
            } => write!(f, "pool_{kind:?}({kernel_size:?})"),
            Op::ComplexNormSq => write!(f, "complex_norm_sq"),
            Op::Conjugate => write!(f, "conjugate"),
            Op::FusedMatMulBiasAct { activation } => {
                write!(f, "fused_mm_bias")?;
                if let Some(a) = activation {
                    write!(f, "_{a:?}")?;
                }
                Ok(())
            }
            Op::FusedMatMulResidual => write!(f, "fused_mm_residual"),
            Op::FusedConvBiasAct {
                activation,
                has_residual,
                ..
            } => {
                write!(f, "fused_conv_bias")?;
                if *has_residual {
                    write!(f, "_res")?;
                }
                if let Some(a) = activation {
                    write!(f, "_{a:?}")?;
                }
                Ok(())
            }
            Op::FusedResidualLN { has_bias, eps } => {
                write!(f, "fused_residual")?;
                if *has_bias {
                    write!(f, "_bias")?;
                }
                write!(f, "_ln(eps={eps})")
            }
            Op::FusedResidualRmsNorm { has_bias, eps } => {
                write!(f, "fused_residual")?;
                if *has_bias {
                    write!(f, "_bias")?;
                }
                write!(f, "_rms(eps={eps})")
            }
            Op::FusedSwiGLU {
                cast_to,
                gate_first,
            } => {
                let mut s = match cast_to {
                    Some(dt) => format!("fused_swiglu(cast={dt}"),
                    None => "fused_swiglu(".to_string(),
                };
                if *gate_first {
                    s.push_str(",gate_first");
                }
                s.push(')');
                write!(f, "{s}")
            }
            Op::FusedAttentionBlock {
                num_heads,
                head_dim,
                has_bias,
                has_rope,
            } => {
                write!(f, "fused_attn(h={num_heads},d={head_dim}")?;
                if *has_bias {
                    write!(f, ",bias")?;
                }
                if *has_rope {
                    write!(f, ",rope")?;
                }
                write!(f, ")")
            }
            Op::If { .. } => write!(f, "if(...)"),
            Op::While { max_iterations, .. } => match max_iterations {
                Some(n) => write!(f, "while(...max={n})"),
                None => write!(f, "while(...)"),
            },
            Op::Scan {
                length,
                save_trajectory,
                num_xs,
                ..
            } => {
                let traj = if *save_trajectory { ",traj" } else { "" };
                let xs = if *num_xs > 0 {
                    format!(",xs={}", num_xs)
                } else {
                    String::new()
                };
                write!(f, "scan(len={length}{xs}{traj})")
            }
            Op::FusedTransformerLayer {
                num_heads,
                head_dim,
                intermediate_size,
                has_bias,
                ..
            } => {
                write!(
                    f,
                    "fused_layer(h={num_heads},d={head_dim},int={intermediate_size}"
                )?;
                if *has_bias {
                    write!(f, ",bias")?;
                }
                write!(f, ")")
            }
            Op::ElementwiseRegion {
                chain,
                num_inputs,
                scalar_input_mask,
                input_modulus: _,
                prologue,
                prologue_input: _,
            } => {
                let pro = match prologue {
                    RegionPrologue::None => "",
                    RegionPrologue::ResizeNearest2x => ",prologue=resize2x",
                };
                if *scalar_input_mask != 0 {
                    write!(
                        f,
                        "ew_region(in={num_inputs},steps={},scalar_mask=0x{:x}{pro})",
                        chain.len(),
                        scalar_input_mask
                    )
                } else {
                    write!(f, "ew_region(in={num_inputs},steps={}{pro})", chain.len())
                }
            }
            Op::TransformRegion { steps, num_inputs } => {
                write!(f, "transform_region(in={num_inputs},steps={})", steps.len())
            }
            Op::BatchElementwiseRegion {
                chain,
                num_batch_inputs,
                scalar_input_mask,
                prologue,
                ..
            } => write!(
                f,
                "batch_ew_region(batch={num_batch_inputs},steps={},mask=0x{:x},prologue={prologue:?})",
                chain.len(),
                scalar_input_mask
            ),
            Op::Custom {
                name,
                num_inputs,
                attrs,
            } => write!(f, "custom({name},in={num_inputs},attrs={}B)", attrs.len()),
            Op::CustomFn { num_inputs, .. } => write!(f, "custom_fn(in={num_inputs})"),
            Op::Fft {
                inverse,
                norm,
                algo,
            } => {
                if *algo == crate::fft::FftAlgo::Native {
                    write!(f, "fft(inverse={inverse}, norm={norm:?})")
                } else {
                    write!(f, "fft(inverse={inverse}, norm={norm:?}, algo={algo:?})")
                }
            }
            Op::FftQ {
                inverse,
                norm,
                scale,
            } => write!(
                f,
                "fft_q(inverse={inverse}, norm={norm:?}, scale={scale:?})"
            ),
            Op::FftButterflyStage { stage, n_fft } => {
                write!(f, "fft_butterfly_stage(stage={stage}, n_fft={n_fft})")
            }
            Op::LogMel => write!(f, "log_mel()"),
            Op::WelchPeaks { k, n_segments } => {
                write!(f, "welch_peaks(k={k}, n_segments={n_segments})")
            }
            Op::AdaLayerNorm { norm, eps } => write!(f, "ada_layer_norm({norm:?},eps={eps})"),
            Op::GatedResidual => write!(f, "gated_residual"),
            Op::DynamicUpdateSlice { axis } => write!(f, "dynamic_update_slice(axis={axis})"),
        }
    }
}

#[cfg(test)]
mod subgraph_accessor_tests {

    /// Number of boxed nested-graph fields across the enum; every recursive consumer must see them all.
    const SUBGRAPH_FIELD_COUNT: usize = 6;

    /// Drift guard: a variant that gains a nested graph must also bump this count.
    #[test]
    fn subgraph_accessor_covers_every_nested_graph() {
        let src = include_str!("op.rs");
        let needle = concat!("Box<crate::", "Graph>");
        let declared = src.matches(needle).count();
        assert_eq!(
            declared, SUBGRAPH_FIELD_COUNT,
            "an Op variant gained or lost a nested graph field ({declared} found, \
             {SUBGRAPH_FIELD_COUNT} expected): update Op::subgraphs, \
             Op::subgraphs_mut and SUBGRAPH_FIELD_COUNT together"
        );
    }
}

/// How many operands an `Op` accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arity {
    Exact(usize),
    /// Between `min` and `max` operands, inclusive — an optional trailing operand such as a seed.
    Range {
        min: usize,
        max: usize,
    },
    AtLeast(usize),
}

impl Arity {
    pub fn accepts(self, n: usize) -> bool {
        match self {
            Arity::Exact(k) => n == k,
            Arity::Range { min, max } => n >= min && n <= max,
            Arity::AtLeast(min) => n >= min,
        }
    }

    pub fn min_operands(self) -> usize {
        match self {
            Arity::Exact(k) | Arity::AtLeast(k) => k,
            Arity::Range { min, .. } => min,
        }
    }

    pub fn max_operands(self) -> Option<usize> {
        match self {
            Arity::Exact(k) => Some(k),
            Arity::Range { max, .. } => Some(max),
            Arity::AtLeast(_) => None,
        }
    }

    /// Whether any operand count is permitted (`AtLeast(0)`).
    pub fn is_unconstrained(self) -> bool {
        matches!(self, Arity::AtLeast(0))
    }
}

impl core::fmt::Display for Arity {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Arity::Exact(k) => write!(f, "{k}"),
            Arity::Range { min, max } => write!(f, "{min} to {max}"),
            Arity::AtLeast(k) => write!(f, "at least {k}"),
        }
    }
}

#[cfg(test)]
mod arity_tests {
    use super::*;

    /// The seven ops lifted out of the fixed-arity table; their reported count must not move.
    #[test]
    fn lifted_ops_keep_their_reported_count() {
        let cases: [(Op, Arity, usize); 7] = [
            (Op::Input { name: "x".into() }, Arity::Exact(0), 0),
            (Op::Param { name: "w".into() }, Arity::Exact(0), 0),
            (Op::Constant { data: vec![] }, Arity::Exact(0), 0),
            (
                Op::RngNormal {
                    mean: 0.0,
                    scale: 1.0,
                    key: 0,
                    op_seed: None,
                },
                Arity::Range { min: 0, max: 1 },
                0,
            ),
            (
                Op::RngUniform {
                    low: 0.0,
                    high: 1.0,
                    key: 0,
                    op_seed: None,
                },
                Arity::Range { min: 0, max: 1 },
                0,
            ),
            // The one intentional change: 0 → 1, since a `Concat` of nothing is not a graph anyone builds.
            (Op::Concat { axis: 0 }, Arity::AtLeast(1), 1),
            (
                Op::While {
                    cond: Box::new(crate::Graph::new("c")),
                    body: Box::new(crate::Graph::new("b")),
                    max_iterations: Some(1),
                },
                Arity::AtLeast(0),
                0,
            ),
        ];
        for (op, want_arity, want_count) in cases {
            assert_eq!(op.arity(), want_arity, "arity for {op}");
            assert_eq!(op.num_inputs(), want_count, "num_inputs for {op}");
        }
    }
}

#[cfg(test)]
mod mask_kind_encoding_tests {

    /// bincode encodes the *declaration index* as the discriminant and the LIR AOT cache stores it, so variants are only ever appended.
    #[test]
    fn mask_kind_variants_stay_append_only() {
        let src = include_str!("op.rs");
        let head = "pub enum MaskKind {";
        let start = src.find(head).expect("MaskKind enum") + head.len();
        let body = &src[start..];
        let body = &body[..body.find("\n}").expect("MaskKind body end")];
        let declared: Vec<&str> = body
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with("///"))
            .map(|line| line.trim_end_matches(','))
            .collect();
        assert_eq!(
            declared,
            [
                "None",
                "Causal",
                "SlidingWindow(usize)",
                "Custom",
                "Bias",
                "Window(usize)",
            ],
            "MaskKind declaration order changed; bincode encodes it as the \
             discriminant, so a new kind must be appended and the existing five \
             must keep their slots"
        );
    }
}
