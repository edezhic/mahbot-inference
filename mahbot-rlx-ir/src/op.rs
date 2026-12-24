// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Operation types — every tensor op in the RLX IR.

use crate::DType;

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

/// What kind of attention mask the kernel should apply.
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
    ElementwiseRegion,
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
    Expand,
    Gather,
    Reverse,
    Pad,
    Clamp,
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
    FusedSwiGLU,
    FusedMatMulBiasAct,
    FusedConvBiasAct,
    FusedResidualLN,
    FusedResidualRmsNorm,
    /// User-registered op; the per-op identity lives in `Op::Custom::name`.
    Custom,
    // ── Diffusion Transformer (DiT) modulation ──
    GatedResidual,
    KvUnpack,
}

/// An operand inside a fused `ChainStep`: either a graph input or an `ElementwiseRegion` input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChainOperand {
    Input(u32),
    Step(u32),
}

/// One step in a fused element-wise chain; each step produces exactly one scalar result per element.
#[derive(Debug, Clone, PartialEq)]
pub enum ChainStep {
    Activation(Activation, ChainOperand),
    Cast(DType, ChainOperand),
    Binary(BinaryOp, ChainOperand, ChainOperand),
}

/// Pairing convention for `Op::Rope`: families bake the rotation into their weights differently, so the style is explicit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RopeStyle {
    #[default]
    NeoX,
    GptJ,
}

/// An operation in the RLX IR graph.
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

    /// Fused element-wise region: an N-step chain over inputs referenced by index (graph input or region input).
    ElementwiseRegion {
        chain: Vec<ChainStep>,
        num_inputs: u32,
        scalar_input_mask: u32,
        input_modulus: [u32; 16],
    },

    /// The same chain over `num_batch_inputs` planes (horizontal fusion).
    BatchElementwiseRegion {
        chain: Vec<ChainStep>,
        num_batch_inputs: u32,
        scalar_input_mask: u32,
        input_modulus: [u32; 16],
    },

    // ── Linear algebra ──
    MatMul,

    // ── Normalization ──
    LayerNorm {
        axis: i32,
        eps: f32,
    },

    LayerNorm2d {
        eps: f32,
    },

    RmsNorm {
        axis: i32,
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

    // ── Reduction ──
    Reduce {
        op: ReduceOp,
        axes: Vec<usize>,
        keep_dim: bool,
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

    /// Index of the max along `axis`; indices are **f32-encoded** (the IR boundary is f32-only).
    ArgMax {
        axis: usize,
        keep_dim: bool,
    },

    Softmax {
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

    /// Transposed 2D convolution; weight layout (PyTorch) `[C_in, C_out / groups, kH, kW]`.
    ConvTranspose2d {
        kernel_size: Vec<usize>,
        stride: Vec<usize>,
        padding: Vec<usize>,
        dilation: Vec<usize>,
        output_padding: Vec<usize>,
        groups: usize,
    },

    // ── Fused operations (created by optimization passes) ──
    FusedMatMulBiasAct {
        activation: Option<Activation>,
    },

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

    /// User-registered custom op; `name` keys into `op_registry` for shape inference, lowering and verification.
    Custom {
        name: String,
        num_inputs: u32,
        attrs: Vec<u8>,
    },

    // ── Diffusion Transformer (DiT) modulation ──
    /// Gated residual `out = x + gate * y` (the DiT post-sublayer combination).
    GatedResidual,
}

/// Whether an [`Op::Sample`] draw is greedy (`top_k == 1` or `temperature <= 0`), in which case
/// every backend lowers it to argmax with a first-hit tie break instead of drawing.
pub fn sample_is_greedy(top_k: usize, temperature: f32) -> bool {
    top_k == 1 || temperature <= 0.0
}

impl Op {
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
            Op::ElementwiseRegion { .. } => OpKind::ElementwiseRegion,
            Op::BatchElementwiseRegion { .. } => OpKind::BatchElementwiseRegion,
            Op::MatMul => OpKind::MatMul,
            Op::LayerNorm { .. } => OpKind::LayerNorm,
            Op::LayerNorm2d { .. } => OpKind::LayerNorm2d,
            Op::RmsNorm { .. } => OpKind::RmsNorm,
            Op::Attention { .. } => OpKind::Attention,
            Op::Rope { .. } => OpKind::Rope,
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
            Op::Clamp { .. } => OpKind::Clamp,
            Op::Reduce { .. } => OpKind::Reduce,
            Op::Softmax { .. } => OpKind::Softmax,
            Op::ArgMax { .. } => OpKind::ArgMax,
            Op::Sample { .. } => OpKind::Sample,
            Op::Conv { .. } => OpKind::Conv,
            Op::ConvTranspose2d { .. } => OpKind::ConvTranspose2d,
            Op::DequantMatMul { .. } => OpKind::DequantMatMul,
            Op::ScaledMatMul { .. } => OpKind::ScaledMatMul,
            Op::ScaledQuantize { .. } => OpKind::ScaledQuantize,
            Op::ScaledQuantScale { .. } => OpKind::ScaledQuantScale,
            Op::FusedSwiGLU { .. } => OpKind::FusedSwiGLU,
            Op::FusedMatMulBiasAct { .. } => OpKind::FusedMatMulBiasAct,
            Op::FusedConvBiasAct { .. } => OpKind::FusedConvBiasAct,
            Op::FusedResidualLN { .. } => OpKind::FusedResidualLN,
            Op::FusedResidualRmsNorm { .. } => OpKind::FusedResidualRmsNorm,
            Op::Custom { .. } => OpKind::Custom,
            Op::GatedResidual => OpKind::GatedResidual,
        }
    }

    // Capability predicates (`is_elementwise`, `is_blas`, `is_fusion_boundary`, `is_reduction`).

    /// Operand count this op accepts.
    pub fn arity(&self) -> Arity {
        match self {
            Op::Input { .. } | Op::Param { .. } | Op::Constant { .. } => Arity::Exact(0),
            Op::Concat { .. } => Arity::AtLeast(1),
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
            Op::Input { .. } | Op::Param { .. } | Op::Constant { .. } | Op::Concat { .. } => {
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
            | Op::Clamp { .. }
            | Op::Expand { .. }
            | Op::Reduce { .. }
            | Op::Softmax { .. }
            | Op::FusedSwiGLU { .. }
            | Op::ArgMax { .. }
            | Op::Sample { .. } => 1,
            Op::RoundToFormat { scaling, .. } => match scaling {
                crate::number_format::FormatScaling::PerTensor => 2,
                _ => 1,
            },
            Op::DoubleSingle(df) => df.num_inputs(),
            Op::Binary(_) | Op::Gather { .. } | Op::MatMul => 2,
            Op::DequantMatMul { scheme } => {
                if scheme.is_gguf() {
                    2
                } else if scheme.mxfp4x2_config().is_some() {
                    3 // x, w_q (packed [plane0|plane1]), scale ([s0|s1])
                } else {
                    4
                }
            }
            Op::ScaledMatMul { .. } => 4,
            Op::ScaledQuantize { .. } => 2,
            Op::ScaledQuantScale { .. } => 1,
            Op::Attention { mask_kind, .. } => match mask_kind {
                MaskKind::Custom | MaskKind::Bias => 4, // Q, K, V, mask
                _ => 3,                                 // Q, K, V (mask synthesized in-kernel)
            },
            Op::Rope { .. } => 3,
            Op::LayerNorm { .. } | Op::LayerNorm2d { .. } | Op::RmsNorm { .. } => 3,
            Op::FusedMatMulBiasAct { .. } => 3,
            Op::FusedConvBiasAct {
                has_residual: true, ..
            } => 4,
            Op::FusedConvBiasAct { .. } => 3,
            Op::FusedResidualLN { has_bias: true, .. } => 5,
            Op::FusedResidualLN {
                has_bias: false, ..
            } => 4,
            Op::FusedResidualRmsNorm { has_bias: true, .. } => 5,
            Op::FusedResidualRmsNorm {
                has_bias: false, ..
            } => 4,
            Op::Conv { .. } | Op::ConvTranspose2d { .. } => 2,
            Op::KvAppend { .. } => 2,
            Op::KvPack { .. } => 1,
            Op::KvUnpack { .. } => 1,
            Op::ElementwiseRegion { num_inputs, .. } => *num_inputs as usize,
            Op::BatchElementwiseRegion {
                num_batch_inputs, ..
            } => *num_batch_inputs as usize,
            Op::Custom { num_inputs, .. } => *num_inputs as usize,
            Op::GatedResidual => 3,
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
            Op::MatMul => write!(f, "matmul"),
            Op::LayerNorm { eps, .. } => write!(f, "layer_norm(eps={eps})"),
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
            Op::Reshape { new_shape } => write!(f, "reshape({new_shape:?})"),
            Op::Transpose { perm } => write!(f, "transpose({perm:?})"),
            Op::Narrow { axis, start, len } => write!(f, "narrow({axis},{start},{len})"),
            Op::Clamp { min, max } => write!(f, "clamp({min},{max})"),
            Op::Reverse { axes } => write!(f, "reverse({axes:?})"),
            Op::Pad { pads, mode } => write!(f, "pad({pads:?},{mode:?})"),
            Op::Concat { axis } => write!(f, "concat(axis={axis})"),
            Op::KvAppend { axis, pos } => write!(f, "kv_append(axis={axis}, pos={pos})"),
            Op::KvPack { pack } => write!(f, "kv_pack(block={})", pack.block),
            Op::KvUnpack { pack } => write!(f, "kv_unpack(block={})", pack.block),
            Op::Expand { .. } => write!(f, "expand"),
            Op::Gather { axis } => write!(f, "gather(axis={axis})"),
            Op::Reduce { op, axes, .. } => write!(f, "reduce_{op:?}({axes:?})"),
            Op::Softmax { axis } => write!(f, "softmax(axis={axis})"),
            Op::ArgMax { axis, keep_dim } => write!(f, "argmax(axis={axis},keep={keep_dim})"),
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
            Op::Conv { kernel_size, .. } => write!(f, "conv2d({kernel_size:?})"),
            Op::ConvTranspose2d { kernel_size, .. } => {
                write!(f, "conv_transpose2d({kernel_size:?})")
            }
            Op::LayerNorm2d { eps } => write!(f, "layer_norm2d(eps={eps})"),
            Op::FusedMatMulBiasAct { activation } => {
                write!(f, "fused_mm_bias")?;
                if let Some(a) = activation {
                    write!(f, "_{a:?}")?;
                }
                Ok(())
            }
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
            Op::ElementwiseRegion {
                chain,
                num_inputs,
                scalar_input_mask,
                input_modulus: _,
            } => {
                if *scalar_input_mask != 0 {
                    write!(
                        f,
                        "ew_region(in={num_inputs},steps={},scalar_mask=0x{:x})",
                        chain.len(),
                        scalar_input_mask
                    )
                } else {
                    write!(f, "ew_region(in={num_inputs},steps={})", chain.len())
                }
            }
            Op::BatchElementwiseRegion {
                chain,
                num_batch_inputs,
                scalar_input_mask,
                ..
            } => write!(
                f,
                "batch_ew_region(batch={num_batch_inputs},steps={},mask=0x{:x})",
                chain.len(),
                scalar_input_mask
            ),
            Op::Custom {
                name,
                num_inputs,
                attrs,
            } => write!(f, "custom({name},in={num_inputs},attrs={}B)", attrs.len()),
            Op::GatedResidual => write!(f, "gated_residual"),
        }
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

    /// The ops lifted out of the fixed-arity table; their reported count must not move.
    #[test]
    fn lifted_ops_keep_their_reported_count() {
        let cases: [(Op, Arity, usize); 4] = [
            (Op::Input { name: "x".into() }, Arity::Exact(0), 0),
            (Op::Param { name: "w".into() }, Arity::Exact(0), 0),
            (Op::Constant { data: vec![] }, Arity::Exact(0), 0),
            // The one intentional change: 0 → 1, since a `Concat` of nothing is not a graph anyone builds.
            (Op::Concat { axis: 0 }, Arity::AtLeast(1), 1),
        ];
        for (op, want_arity, want_count) in cases {
            assert_eq!(op.arity(), want_arity, "arity for {op}");
            assert_eq!(op.num_inputs(), want_count, "num_inputs for {op}");
        }
    }
}
