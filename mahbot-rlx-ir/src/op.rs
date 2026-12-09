// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Operation types — every tensor op in the RLX IR.
//!
//! Designed for pattern-matching fusion: ops are grouped by category so
//! fusion passes can reason about them structurally.

use crate::DType;

/// Unary element-wise activation functions.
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
    /// `sin(x)`.
    Sin,
    /// `cos(x)`.
    Cos,
    /// `tan(x)`.
    Tan,
    /// `atan(x)`.
    Atan,
    /// Reciprocal `1 / x`.
    Recip,
    /// Round to nearest integer (half-to-even), in f32 — `x.round()`.
    /// Useful as a primitive for composing custom quantization schemes
    /// (Mul-by-recip-scale → Round → Clamp → Mul-by-scale = a
    /// hand-rolled fake-quant that the elementwise-region pass can
    /// fuse into a single kernel).
    Round,
    /// `floor(x)`.
    Floor,
    /// `ceil(x)`.
    Ceil,
    /// `sign(x)` = -1/0/+1 (sign of zero is 0).
    Sign,
    /// `softplus(x) = ln(1 + eˣ)`.
    Softplus,
    /// ELU (α=1): `x if x>0 else eˣ-1`.
    Elu,
    /// `erf(x)` (Gauss error function).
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
    /// Activations that may be folded into a fused `ElementwiseRegion` /
    /// `TransformRegion` chain. The newer scalar activations
    /// (`Floor`/`Ceil`/`Sign`/`Softplus`/`Elu`) run only on the standalone
    /// kernel path for now — the per-backend fused-region kernels don't yet
    /// carry their opcodes, and their `default` passthrough would silently
    /// mis-evaluate them. Keeping them unfused is correct; a fused kernel is a
    /// perf follow-up.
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

/// Binary element-wise operations.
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
    /// `atan2(a, b)` — quadrant-aware arctangent (angle of the point `(b, a)`,
    /// i.e. Rust's `a.atan2(b)`). Standalone kernel only (not
    /// region-fusable — the fused-region kernels don't carry its opcode).
    Atan2,
}

impl BinaryOp {
    /// Ops that may fold into a fused `ElementwiseRegion`. The newer ops
    /// (`Mod` + bitwise) run only on the standalone binary kernel for now — the
    /// per-backend fused-region kernels don't carry their opcodes yet (a
    /// perf follow-up), and their `default` would silently mis-evaluate them.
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

/// Comparison operations (return Bool tensor).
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

/// Reduction applied when ONNX-style [`Op::ScatterNd`] writes updates.
///
/// Matches the ONNX ScatterND `reduction` attribute (opset 16+): `none`
/// overwrites; `add`/`mul`/`max`/`min` combine with the existing value
/// (required for duplicate indices).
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

/// What kind of attention mask the kernel should apply.
///
/// Borrowed from MAX's `nn/attention/mha_mask.mojo` pattern: one
/// attention kernel handles all variants by branching on
/// the mask kind, instead of forcing every caller to materialize a mask
/// tensor. The win is two-fold:
///   1. **`None`** — single unpadded sequence: no mask load, no per-key
///      compare in the inner loop.
///   2. **`Causal`** — autoregressive decode: kernel generates the upper-
///      triangular fill from `(qi, ki)` directly; no `seq²` mask tensor
///      ever exists.
///
/// `Custom` is the existing path — read mask values from the 4th input.
///
/// New variants are appended at the end: bincode encodes the declaration order
/// as the discriminant, so an insertion renumbers every later kind and silently
/// mis-decodes a stale LIR AOT cache.
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MaskKind {
    /// No masking — every position attends to every position.
    None,
    /// Causal (autoregressive) — position `qi` attends only to `ki <= qi`.
    Causal,
    /// Sliding window — position `qi` attends to `ki ∈ [qi - w, qi]`.
    SlidingWindow(usize),
    /// Read mask values from the input tensor (default; matches BERT
    /// padding-mask behavior). Tensor shape `[batch, key_len]` with
    /// `1.0` = valid, `<0.5` = ignored.
    Custom,
    /// Additive per-head, per-query bias tensor
    /// `[batch, num_heads, query_len, key_len]` added to the
    /// `QK^T · scale` scores before softmax. Lets DETR-style boxRPB
    /// and other learned position biases reuse the fast `Op::Attention`
    /// path instead of decomposing into matmul + add + softmax + matmul.
    Bias,
    /// Two-sided window — position `qi` attends to `ki ∈ [qi - w, qi + w]`.
    /// The band a bidirectional encoder's local layers use (Gemma's encoder:
    /// `w` = 512 over a ±512 window). Unlike [`MaskKind::SlidingWindow`] there
    /// is no causal edge, so `|qi - ki| > w` is the whole rule.
    Window(usize),
}

/// Reduction operations along specified axes.
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Sum,
    Mean,
    Max,
    Min,
    Prod,
}

/// PLAN L4: discriminant for each [`Op`] variant. Used by
/// [`Op::kind`] + the `Backend::supported_ops` trait method to declare
/// which ops a backend can lower; the `LegalizeForBackend` pass in
/// `mahbot-rlx-compile` checks the graph against this set and fails the compile
/// when an unsupported op is present (instead of silent fallback).
// See the note on `Op`. Same reasoning, same trade.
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
    /// Fused sampling / geometry chain (FKL-style transform region).
    TransformRegion,
    /// Same element-wise chain over multiple batch planes (horizontal fusion).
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
    /// ONNX `RandomNormalLike` — shape from input 0, output filled at runtime.
    RngNormal,
    /// ONNX `RandomUniformLike`.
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
    /// User-registered op dispatched through `op_registry`. All
    /// custom ops (Sparse-LU, FFT, eigensolve, ...) share this kind;
    /// the per-op identity lives in `Op::Custom::name`.
    Custom,
    /// User-defined sub-graph. See [`Op::CustomFn`] /
    /// [`crate::Graph::custom_fn`].
    CustomFn,
    /// 1D FFT primitive (forward or inverse) — see [`Op::Fft`].
    Fft,
    /// [`Op::Fft`] with [`crate::fft::FftAlgo::PocketFft`] rounding. A separate
    /// kind so legalization can tell the two apart: a backend without a native
    /// pocketfft kernel (every one but CPU) gets it rewritten into elementwise
    /// passes (`mahbot_rlx_fusion::lower_pocketfft`) instead of running its own FFT.
    FftPocketFft,
    /// Fixed-point 1D FFT — see [`Op::FftQ`].
    FftQ,
    /// Ternary pruned radix-2 butterfly stage — see [`Op::FftButterflyStage`].
    FftButterflyStage,
    /// Whisper-style log-mel from block-layout FFT spectrum — see [`Op::LogMel`].
    LogMel,
    /// Welch PSD top-K spikes from block-layout FFT spectra — see [`Op::WelchPeaks`].
    WelchPeaks,
    // ── Diffusion Transformer (DiT) modulation ──────────────────
    /// Fused adaptive-norm modulation `norm(x)·(1+scale)+shift` — see
    /// [`Op::AdaLayerNorm`].
    AdaLayerNorm,
    /// Gated residual `x + gate·y` with broadcast gate — see
    /// [`Op::GatedResidual`].
    GatedResidual,
    /// In-place write at a runtime offset — see [`Op::DynamicUpdateSlice`].
    DynamicUpdateSlice,
}

/// An operand inside a fused [`ChainStep`] — either a graph-level input
/// to the [`Op::ElementwiseRegion`] (by index 0..num_inputs) or the
/// result of a previous step in the chain (by index 0..step_position).
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChainOperand {
    Input(u32),
    Step(u32),
}

/// One step in a fused element-wise chain. Each step produces exactly
/// one scalar result (per element); later steps can refer to it via
/// [`ChainOperand::Step`]. The whole chain runs per element in registers.
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq)]
pub enum ChainStep {
    Activation(Activation, ChainOperand),
    Cast(DType, ChainOperand),
    Binary(BinaryOp, ChainOperand, ChainOperand),
    Compare(CmpOp, ChainOperand, ChainOperand),
    /// 3-input element-wise select: `cond ? on_true : on_false`. Mirrors
    /// `Op::Where` inside a chain. `cond` is treated as truthy iff
    /// non-zero. Lets the optimizer fold attention masks / clamp-style
    /// patterns into a single region kernel instead of breaking the
    /// chain at the first `Op::Where`.
    Where(ChainOperand, ChainOperand, ChainOperand),
}

/// Pre-region memory transform fused into [`Op::ElementwiseRegion`].
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RegionPrologue {
    #[default]
    None,
    /// Input is half-resolution NCHW; output shape is 2× H×W (nearest 2×).
    ResizeNearest2x,
}

/// One sampling step in [`Op::TransformRegion`].
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq)]
pub enum TransformStep {
    ResizeNearest2x(ChainOperand),
}

/// Pairing convention for [`Op::Rope`]. Different model families bake RoPE
/// into their weights differently, so the rotation kernel needs a flavor:
///
/// - [`RopeStyle::NeoX`] (default): HF / GPT-NeoX "rotate-half" — dimension `i`
///   pairs with `i + n_rot/2`. Used by HF-safetensors checkpoints (Llama, Qwen,
///   Gemma, …).
/// - [`RopeStyle::GptJ`]: GPT-J / llama.cpp `NORM` — adjacent pairs `(2i, 2i+1)`.
///   GGUF Llama weights are permuted by the HF→GGUF converter for this layout,
///   so GGUF-backed Llama inference must rotate with this flavor.
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RopeStyle {
    #[default]
    NeoX,
    GptJ,
}

/// Pre-modulation normalization flavor for [`Op::AdaLayerNorm`] (DiT adaLN-Zero).
/// Both normalize over the last axis with **no learnable affine** — the affine
/// comes from the per-conditioning `scale`/`shift` inputs instead.
///
/// - [`AdaNormKind::LayerNorm`]: mean-subtract + variance-normalize (DiT / PixArt
///   / SD3 / FLUX adaLN blocks — `LayerNorm(elementwise_affine=False)`).
/// - [`AdaNormKind::RmsNorm`]: root-mean-square normalize only (adaLN variants
///   that pre-norm with RMSNorm).
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AdaNormKind {
    #[default]
    LayerNorm,
    RmsNorm,
}

/// An operation in the RLX IR graph.
///
/// Operations are categorized for fusion analysis:
/// - Element-wise ops fuse with anything reading their output
/// How [`Op::Pad`] fills the region added around the input.
///
/// Semantics match NumPy `pad` / PyTorch `F.pad`:
/// - `Constant(v)` — fill with the scalar `v`.
/// - `Reflect` — mirror across the edge, **excluding** the edge element
///   (`abcd` → `cb|abcd|cb`). Requires `pad < axis_len`.
/// - `Replicate` — repeat the edge element (`abcd` → `aa|abcd|dd`).
/// - `Circular` — wrap around (`abcd` → `cd|abcd|ab`). Requires `pad ≤ axis_len`.
///
/// Not `Eq`/`Hash` because `Constant` carries an `f32` — mirrors [`Op`], which
/// already holds `f32` attributes (e.g. `eps`) and is only `PartialEq`.
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PadMode {
    /// Fill padded positions with a constant scalar.
    Constant(f32),
    /// Mirror across the edge, excluding the edge element.
    Reflect,
    /// Repeat the edge element.
    Replicate,
    /// Wrap around (periodic).
    Circular,
}

/// - Matmul/Conv are BLAS-dispatched and form fusion boundaries
/// - Reductions are fusion roots (drive the loop iteration)
// `non_exhaustive` so that adding an op is not a breaking change for every
// downstream crate that matches on this enum. rlx adds ops continuously and
// model crates construct them heavily while matching on them rarely — the
// asymmetry is what makes this worth the one-time cost of adding catch-all arms.
//
// It is deliberately landed BEFORE any schedule-IR work: with it in place an
// op addition cannot be confused with an intentional API break, and the
// downstream churn happens once, in isolation, rather than mixed into a larger
// change where an accidental break would be invisible.
#[non_exhaustive]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    // ── Graph inputs ────────────────────────────────────────────
    /// Model input with a name (shape on the Node).
    Input {
        name: String,
    },

    /// Model parameter (weight/bias) with a name.
    Param {
        name: String,
    },

    /// Constant tensor embedded in the graph.
    Constant {
        data: Vec<u8>,
    },

    // ── Element-wise unary ──────────────────────────────────────
    /// Unary activation: one input, same shape output.
    Activation(Activation),

    /// Cast to a different dtype.
    Cast {
        to: DType,
    },

    /// INT8 quantization. Input f32; output i8 same shape.
    ///   `q[i] = saturate_i8(round(x[i] / scale[c]) + zero_point[c])`
    /// where `c` selects the per-channel scale/zp when `axis = Some(d)`
    /// (`c = idx[d]`), or always uses index 0 when `axis = None`
    /// (per-tensor). The `scales` / `zero_points` payload length must
    /// match `1` for per-tensor and `input.dim(d)` for per-channel.
    /// Static — typically produced at calibration time and baked
    /// into the loaded model. Use `Op::Dequantize` for the inverse.
    Quantize {
        axis: Option<usize>,
        scales: Vec<f32>,
        zero_points: Vec<i32>,
    },

    /// INT8 dequantization (inverse of `Op::Quantize`). Input i8;
    /// output f32 same shape.
    ///   `x[i] = (q[i] - zero_point[c]) · scale[c]`
    /// where `c` is selected by `axis` exactly as in `Op::Quantize`.
    Dequantize {
        axis: Option<usize>,
        scales: Vec<f32>,
        zero_points: Vec<i32>,
    },

    /// Round every element to a binary float format emulated on `f32` — the
    /// "compute in f16 / f8 / f4 / fNeXmY" primitive behind
    /// [`crate::number_format::NumberFormat`].
    ///
    /// `out[i] = s · format.round(x[i] / s)` where the power-of-two scale `s`
    /// comes from `scaling`: `1` for `None`, [`FloatFormat::block_scale`] of
    /// each block for `Block(n)` (runs of `n` along the last axis), or
    /// [`FloatFormat::pow2_scale`] of the whole tensor's largest magnitude for
    /// `PerTensor` — in which case that
    /// magnitude arrives as a second, scalar input (`reduce_max(abs(x))`), so
    /// the kernel stays a single elementwise pass. Bit-identical on every
    /// backend to [`FloatFormat::round_slice_scaled`].
    ///
    /// [`FloatFormat::pow2_scale`]: crate::number_format::FloatFormat::pow2_scale
    /// [`FloatFormat::block_scale`]: crate::number_format::FloatFormat::block_scale
    /// [`FloatFormat::round_slice_scaled`]: crate::number_format::FloatFormat::round_slice_scaled
    RoundToFormat {
        format: crate::number_format::FloatFormat,
        scaling: crate::number_format::FormatScaling,
    },

    /// Double-single (df) arithmetic: f64 values carried as F32 `(hi, lo)`
    /// pairs in a trailing axis of 2, for backends without native f64. See
    /// [`crate::double_single`]; produced by `mahbot_rlx_compile::lower_f64`.
    DoubleSingle(crate::double_single::DfOp),

    // ── Element-wise binary ─────────────────────────────────────
    /// Binary op with broadcasting: two inputs, output shape is broadcast result.
    Binary(BinaryOp),

    // ── Comparison ──────────────────────────────────────────────
    /// Element-wise comparison: two inputs, Bool output.
    Compare(CmpOp),

    /// Select elements: cond (Bool), on_true, on_false → output.
    Where,

    /// Fused multiply-add with a SINGLE rounding: `a*b + c`. Distinct from a
    /// `mul` then `add` (two roundings) — the single rounding is what makes
    /// error-free transforms (TwoProduct) and compensated/double-word
    /// arithmetic possible. Inputs: a, b, c.
    ///
    /// The native (single-rounding) kernel is **elementwise on equal-shaped
    /// operands** — broadcast a scalar to the common shape first. Backends
    /// without a native FMA fall back to `mul`+`add` via `LowerFma` (two
    /// roundings, but broadcasts), so this only constrains the precise path.
    Fma,

    /// Fused element-wise region (PLAN L2). Holds an N-step chain of
    /// element-wise operations. Inputs are referenced by index 0..num_inputs;
    /// each step's result can be referenced by later steps via
    /// `ChainOperand::Step(idx)`. The output is the last step's result.
    /// Emitted by `MarkElementwiseRegions` in `mahbot-rlx-fusion` from chains of
    /// Activation/Cast/Binary/Compare/Where ops with single-consumer
    /// intermediates and broadcast-compatible shapes. Backends that
    /// don't have a region kernel can decompose back to the original
    /// chain via `unfuse::unfuse_elementwise_regions`.
    ///
    /// `scalar_input_mask` is a per-input bitfield (bit `i` set ⇒
    /// input `i` is a scalar broadcast — has shape `[1]`). Kept as a
    /// fast-path indicator that lets kernels skip the modulo entirely
    /// when they detect a scalar.
    ///
    /// `input_modulus[i]` is the per-input element count, used by
    /// kernels to compute `arena[input_offs[i] + (gid % input_modulus[i])]`
    /// — the trailing-shape broadcast pattern. `0` means "no broadcast"
    /// (input matches the output element count; kernel reads `gid`
    /// directly). `1` means scalar; any other value means the input
    /// has fewer elements than the output and they tile by modulo.
    /// Only a trailing broadcast can be expressed this way — one divisor
    /// tiles a trailing slice, and `out_elems % in_elems == 0` is *not*
    /// sufficient (a `[1, C, 1, 1]` operand divides cleanly and needs
    /// `(gid / L) % C`). The admission rule is
    /// `region_encode::region_input_modulus`, enforced by the verifier and
    /// by each backend's lowering. Lets chains include bias / scale / eps /
    /// mask factors that previously broke the chain at a Binary op with
    /// mismatched shapes.
    ElementwiseRegion {
        chain: Vec<ChainStep>,
        num_inputs: u32,
        scalar_input_mask: u32,
        input_modulus: [u32; 16],
        /// FKL-style closed fusion: apply before the element-wise chain.
        prologue: RegionPrologue,
        /// External input index that supplies the prologue transform source (default 0).
        prologue_input: u32,
    },

    /// Fused transform chain (resize, future crop/color). Decompose via
    /// `mahbot_rlx_fusion::DecomposeFusionRegions` when no native kernel exists.
    TransformRegion {
        steps: Vec<TransformStep>,
        num_inputs: u32,
    },

    /// Identical [`Op::ElementwiseRegion`] chain over `num_batch_inputs` tensors
    /// (horizontal / z-plane fusion). Inputs are separate batch slices.
    BatchElementwiseRegion {
        chain: Vec<ChainStep>,
        num_batch_inputs: u32,
        scalar_input_mask: u32,
        input_modulus: [u32; 16],
        prologue: RegionPrologue,
        prologue_input: u32,
    },

    // ── Linear algebra ──────────────────────────────────────────
    /// Matrix multiply. Inputs: [.., M, K] × [.., K, N] → [.., M, N].
    /// Batch dimensions are broadcast.
    MatMul,

    /// Matrix multiply with explicit dimension specification.
    /// Like XLA's DotGeneral — handles arbitrary batch/contracting dims.
    DotGeneral {
        lhs_contracting: Vec<usize>,
        rhs_contracting: Vec<usize>,
        lhs_batch: Vec<usize>,
        rhs_batch: Vec<usize>,
    },

    // ── Normalization ───────────────────────────────────────────
    /// Layer normalization: input, gamma, beta → normalized output.
    /// `axis` is the feature dimension (usually -1).
    LayerNorm {
        axis: i32,
        eps: f32,
    },

    /// Group normalization on NCHW tensors: `input`, `gamma`, `beta` → same shape.
    /// Normalizes over `(C/num_groups) × H × W` per group.
    GroupNorm {
        num_groups: usize,
        eps: f32,
    },

    /// LayerNorm2d on NCHW: normalize across the channel axis at each spatial
    /// position (candle / SAM `LayerNorm2d` semantics — not PyTorch's H×W norm).
    LayerNorm2d {
        eps: f32,
    },

    /// Nearest-neighbor 2× upsample on NCHW (doubles spatial dims 2 and 3).
    ResizeNearest2x,

    /// RMS normalization: input, gamma → normalized output.
    RmsNorm {
        axis: i32,
        eps: f32,
    },

    /// BatchNorm inference with frozen running statistics.
    /// Inputs: `x`, `gamma`, `beta`, `running_mean`, `running_var`.
    /// Feature dimension is the last axis of `x`; stats are 1-D `[C]`.
    BatchNormInference {
        eps: f32,
    },

    // ── Attention ───────────────────────────────────────────────
    /// Scaled dot-product attention: Q, K, V, \[mask\] → output.
    /// The compiler can lower this to fused SDPA or flash attention.
    /// `mask_kind` controls how masking is applied — `Custom` reads from
    /// the 4th input tensor; `None` / `Causal` / `SlidingWindow` / `Window`
    /// skip the mask load and apply the mask directly in the inner loop. See
    /// `MaskKind` for the rationale.
    ///
    /// `score_scale`: when `Some(s)`, dot-product scores are multiplied by
    /// `s` instead of the default `1/sqrt(head_dim)` (Gemma uses `head_dim^-0.5`
    /// explicitly in config). `attn_logit_softcap`: when `Some(c)`, applies
    /// `c * tanh(s/c)` to the scaled scores **before** the mask/bias is added and
    /// before the softmax (Gemma 2); a `c` that is zero or negative is disabled.
    ///
    /// ## Operand layout
    ///
    /// Q/K/V (and the output) carry the heads explicitly and are accepted in two
    /// rank-4 layouts — both end in `head_dim`, so backends disambiguate by which
    /// axis equals `num_heads`:
    ///
    /// - **`[B, S, H, D]`** (heads at axis 2) — the dominant convention, produced
    ///   by Llama/Moshi-style `reshape([B, S, H, D])` after the QKV projection.
    ///   The CPU and wgpu kernels attend over axis 1 (`S`).
    /// - **`[B, H, S, D]`** (heads at axis 1) — already head-canonical.
    ///
    /// Rank-3 `[B, S, D]` is single-head and head-canonical. `K`/`V` may have a
    /// different sequence length than `Q` (`S_k >= S_q`) for KV-cache decode; the
    /// causal mask places the `S_q` queries at the **end** of the `S_k` keys
    /// (query `qi` is at absolute position `S_k - S_q + qi`).
    Attention {
        num_heads: usize,
        head_dim: usize,
        /// Value/output per-head width. `None` ⇒ same as `head_dim` (the common
        /// case). `Some(v)` with `v != head_dim` is asymmetric SDPA — Q/K use
        /// `head_dim` for the scores, V is read with `v_head_dim` and the output
        /// is `num_heads * v_head_dim` wide. Used by DeepSeek/Kimi **MLA**, which
        /// otherwise zero-pads V to `head_dim` and slices the output back.
        v_head_dim: Option<usize>,
        mask_kind: MaskKind,
        score_scale: Option<f32>,
        attn_logit_softcap: Option<f32>,
    },

    /// Rotary position embedding applied to one tensor: x, cos, sin → x_rotated.
    /// Apply separately to Q and K. `head_dim` is the per-head width; `n_rot`
    /// is how many leading dims get NeoX RoPE (pair offset `n_rot/2`). When
    /// `n_rot < head_dim`, trailing dims are copied unchanged (Qwen3.5 MRoPE).
    Rope {
        head_dim: usize,
        n_rot: usize,
        /// Rotation pairing convention (default [`RopeStyle::NeoX`]).
        style: RopeStyle,
    },

    /// SAM2 axial 2-D RoPE on `[batch, seq, num_heads * head_dim]`.
    AxialRope2d {
        end_x: usize,
        end_y: usize,
        head_dim: usize,
        num_heads: usize,
        theta: f32,
        repeat_factor: usize,
    },

    // ── Shape manipulation ──────────────────────────────────────
    Reshape {
        new_shape: Vec<i64>,
    },
    Transpose {
        perm: Vec<usize>,
    },
    /// Select a contiguous slice along an axis.
    Narrow {
        axis: usize,
        start: usize,
        len: usize,
    },
    /// Strided slice along an axis: output element `j` reads input index
    /// `start + j*step` for `j` in `0..len`. `step` may be negative (reverse);
    /// `step != 0`. All accessed indices must lie in `[0, axis_len)`. The
    /// contiguous `step == 1` case is [`Op::Narrow`]; this covers `x[::2]`,
    /// `x[::-1]`, dilation, and general strided indexing. No backend has a
    /// native kernel; both legalize to `narrow`/`reverse`/`gather` via
    /// `mahbot_rlx_fusion::LowerSlice`.
    Slice {
        axis: usize,
        start: usize,
        len: usize,
        step: i64,
    },
    /// Cyclic shift along one or more axes — `jnp.roll` / `torch.roll`.
    ///
    /// `out[.., i, ..] = x[.., (i - shift) mod n, ..]` for each `(shift, dim)`
    /// pair, applied in order. Shifts may be negative or exceed the axis length;
    /// both are reduced modulo `n`. Output shape always equals input shape —
    /// nothing is dropped or introduced, which is what separates this from
    /// [`Op::Slice`] and from a circular [`Op::Pad`].
    ///
    /// No backend has a native kernel: `mahbot_rlx_fusion::LowerRoll` legalizes each
    /// axis to `concat(narrow(tail), narrow(head))`, which every backend already
    /// supports. A native kernel is worth adding only if a workload shows the
    /// two-copy decomposition is hot — the copies are the whole cost, so a fused
    /// version saves one pass, not an order of magnitude.
    Roll {
        /// Shift amount per entry of `dims`, same length as `dims`.
        shifts: Vec<i64>,
        /// Axes to roll. Repeats are allowed and compose.
        dims: Vec<usize>,
    },
    /// Concatenate along an axis.
    Concat {
        axis: usize,
    },
    /// In-place KV-cache append: write `row` (input 1) into `cache` (input 0)
    /// at index `pos` along `axis`, and return the `[..pos+1..]` prefix of
    /// `cache` — the output **aliases `cache`'s buffer** (no copy). Replaces the
    /// decode `concat(past_kv, new_row)` whose full-cache copy is O(context);
    /// this writes a single row (O(1)). The planner assigns the output `cache`'s
    /// slot (see `collect_view_aliases`); backends encode a 1-row write.
    KvAppend {
        axis: usize,
        pos: usize,
    },
    /// Expand (broadcast) to a target shape.
    Expand {
        target_shape: Vec<i64>,
    },
    /// Gather elements by index along an axis (embedding lookup).
    Gather {
        axis: usize,
    },
    /// Reverse (flip) the element order along each listed axis. Output shape
    /// equals the input shape; element `[…, i, …]` on a reversed axis of size
    /// `d` reads input `[…, d-1-i, …]`. Batch-general — only the listed axes
    /// flip, all others pass through unchanged (the right primitive for
    /// reversing a `[batch, seq, …]` sequence without a batch=1 assumption).
    Reverse {
        axes: Vec<usize>,
    },
    /// Pad each axis by `pads[i] = [before, after]` (aligned to the input rank)
    /// per [`PadMode`]. Output axis `i` grows by `before + after`. Single tensor
    /// input; the constant fill value lives in the mode, not an input.
    ///
    /// No backend has a native kernel; both legalize it to
    /// `narrow`/`reverse`/`concat`/`gather`/`full` via
    /// `mahbot_rlx_fusion::LowerPad`, so the decomposition is the semantic oracle.
    Pad {
        pads: Vec<[usize; 2]>,
        mode: PadMode,
    },
    /// Elementwise `clamp(x, min, max)`. Decomposes to `max`/`min` (native on
    /// every backend); no dedicated kernel needed.
    Clamp {
        min: f32,
        max: f32,
    },
    /// Tile (repeat) the input `reps[i]` times along axis `i` (`reps` aligned to
    /// the input rank). Decomposes to `concat`.
    Tile {
        reps: Vec<usize>,
    },
    /// Keep the upper (`upper=true`) or lower triangle relative to `diagonal`;
    /// zero the rest. Operates on the last two axes. Decomposes to a multiply by
    /// a constant triangular mask.
    Trilu {
        upper: bool,
        diagonal: i64,
    },

    // ── Reduction ───────────────────────────────────────────────
    /// Reduce along specified axes.
    Reduce {
        op: ReduceOp,
        axes: Vec<usize>,
        keep_dim: bool,
    },

    /// Histogram of `x` into `bins` equal-width buckets over `[min, max]`.
    /// Output is a 1-D f32 tensor `[bins]` of counts. Elements outside
    /// `[min, max]` are dropped; `x == max` lands in the last bin (half-open
    /// buckets, closed at the top — matches `numpy.histogram`). Native on CPU;
    /// decomposes to `Compare`+`Reduce::Sum` on every other backend (see
    /// `LowerHistogram`). Introduced for the data-pattern recording harness.
    Histogram {
        bins: usize,
        min: f32,
        max: f32,
    },

    /// Selective scan (plan #15) — Mamba-style state-space model
    /// step. The recurrence:
    ///   `h[t] = exp(Δ[t] * A) * h[t-1] + Δ[t] * B[t] * x[t]`
    ///   `y[t] = C[t] * h[t]`
    /// where state `h` has dimension `state_size` and the input has
    /// `(batch, seq, hidden)`.
    ///
    /// Inputs (in order):
    ///   `x [b, s, h]`      f32 input
    ///   `delta [b, s, h]`  f32 step size (per-position, per-channel)
    ///   `a [h, n]`         f32 transition matrix (one per channel)
    ///   `b [b, s, n]`      f32 input projection
    ///   `c [b, s, n]`      f32 output projection
    /// Output: `[b, s, h]` f32. State `h` is implicit; the kernel
    /// scans through the seq dimension carrying it.
    ///
    /// `state_size` = `n` is exposed for the cost model.
    SelectiveScan {
        state_size: usize,
    },

    /// Gated DeltaNet linear-attention recurrence — the per-layer
    /// kernel used by Qwen3.5/3.6 trunk "linear attention" blocks
    /// (and Qwen3-Next, Kimi-Linear). Mirrors
    /// `llama.cpp / src/models/delta-net-base.cpp` autoregressive
    /// path; chunked + fused variants ride the same op identity.
    ///
    /// **Math (per token `t`, head `h`, state size `n`):**
    /// state matrix `S[h, i, j]` is implicit (reset per batch).
    /// ```text
    ///   S[h]     *= exp(g[t,h])                     # scalar gate
    ///   sk[h,j]   = Σ_i S[h,i,j] * k[t,h,i]
    ///   d[h,j]    = (v[t,h,j] - sk[h,j]) * b[t,h]   # b = beta
    ///   S[h,i,j] += k[t,h,i] * d[h,j]               # outer-prod
    ///   o[t,h,j]  = Σ_i S[h,i,j] * (q[t,h,i] / √n)
    /// ```
    ///
    /// Inputs:
    ///   `q     [b, s, h_v, n]`  f32 queries (L2-normed by caller)
    ///   `k     [b, s, h_v, n]`  f32 keys    (L2-normed by caller;
    ///                            GQA-repeated to match `h_v`)
    ///   `v     [b, s, h_v, n]`  f32 values
    ///   `g     [b, s, h_v]`     f32 log-gate (exp'd inside kernel)
    ///   `beta  [b, s, h_v]`     f32 delta-rule mixing factor
    ///
    /// Output: `[b, s, h_v, n]` f32.
    ///
    /// When `carry_state` is true, a sixth input `state [b, h_v, n, n]`
    /// provides the initial SSM matrix per head; the kernel updates it
    /// in place across the sequence and leaves the final state in the
    /// same buffer (same layout as the internal scan state:
    /// `state[h, i, j]` row-major over `(n, n)` per head).
    ///
    /// When `gate_per_channel` is true (Kimi-K3 "KDA"), the `g` input is
    /// `[b, s, h_v, n]` (one log-gate per key channel) instead of `[b, s, h_v]`,
    /// and the state decay is applied per key-row: `S[i, j] *= exp(g[i])`
    /// (vs the scalar `S *= exp(g)` of the per-head gate). Everything else is
    /// identical; Qwen3-Next / Qwen3.5 use the per-head gate (`false`).
    GatedDeltaNet {
        state_size: usize,
        carry_state: bool,
        gate_per_channel: bool,
    },

    /// Multi-layer (optionally bidirectional) LSTM over a
    /// `[batch, seq, input]` sequence. Gate order i, f, g, o (PyTorch);
    /// recurrence per step:
    /// ```text
    ///   z      = x_t · w_ihᵀ + h_{t-1} · w_hhᵀ + bias
    ///   i,f,o  = σ(z_i), σ(z_f), σ(z_o);   g = tanh(z_g)
    ///   c_t    = f · c_{t-1} + i · g;      h_t = o · tanh(c_t)
    /// ```
    /// `D = 2 if bidirectional else 1`. Inputs `[x, w_ih, w_hh, bias]`
    /// (`+ [h0, c0]` when `carry`):
    ///   * `x`:    `[batch, seq, input]`
    ///   * `w_ih`: packed, all `(layer, direction)` blocks concatenated in
    ///     `layer`-major then `direction` order. Block `(l,d)` is
    ///     `[4*hidden, in_l]` with `in_l = input` for `l=0` else `D*hidden`.
    ///   * `w_hh`: packed `L*D` blocks of `[4*hidden, hidden]`.
    ///   * `bias`: packed `L*D` blocks of `[4*hidden]` (combined `b_ih+b_hh`).
    ///   * `h0`, `c0` (carry only): `[L*D, batch, hidden]`; the final
    ///     `hn`/`cn` are written back **in place** (decode threading).
    ///
    /// Output `y`: `[batch, seq, D*hidden]` — last layer's hidden states
    /// (forward ‖ reverse concatenated on the feature axis). With
    /// `num_layers = 1, bidirectional = false, carry = false` this is the
    /// plain single-layer LSTM and the weight shapes reduce to
    /// `[4*hidden, input]`, `[4*hidden, hidden]`, `[4*hidden]`.
    Lstm {
        hidden_size: usize,
        num_layers: usize,
        bidirectional: bool,
        carry: bool,
    },

    /// Gated Recurrent Unit (PyTorch). `D = 2 if bidirectional else 1`;
    /// gate order r, z, n. Recurrence:
    /// ```text
    ///   r = σ(x·W_irᵀ + b_ir + h·W_hrᵀ + b_hr)
    ///   z = σ(x·W_izᵀ + b_iz + h·W_hzᵀ + b_hz)
    ///   n = tanh(x·W_inᵀ + b_in + r ⊙ (h·W_hnᵀ + b_hn))
    ///   h' = (1 - z) ⊙ n + z ⊙ h
    /// ```
    /// The new-gate reset is applied to the hidden term *after* its bias,
    /// so `b_ih`/`b_hh` cannot be merged. Inputs `[x, w_ih, w_hh, b_ih, b_hh]`
    /// (`+ [h0]` when carry); packing matches [`Op::Lstm`] with `3*hidden`
    /// gate rows. `h0` `[L*D, batch, hidden]`. Output `[batch, seq, D*hidden]`.
    Gru {
        hidden_size: usize,
        num_layers: usize,
        bidirectional: bool,
        carry: bool,
    },

    /// Elman RNN (PyTorch): `h' = act(x·w_ihᵀ + h·w_hhᵀ + bias)` with
    /// `act = ReLU` when `relu` else `tanh`. Packed `w_ih` `[hidden, in_l]`,
    /// `w_hh` `[hidden, hidden]`, merged `bias` `[hidden]` (per layer ×
    /// direction). Inputs `[x, w_ih, w_hh, bias]` (`+ [h0]` when carry).
    /// Output `[batch, seq, D*hidden]`.
    Rnn {
        hidden_size: usize,
        num_layers: usize,
        bidirectional: bool,
        carry: bool,
        relu: bool,
    },

    /// Mamba-2 / SSD (structured state-space duality) scan — the
    /// scalar-decay SSM at the core of Mamba-2, sibling of
    /// [`Op::SelectiveScan`] / [`Op::GatedDeltaNet`]. Inputs
    /// `[x, dt, a, b, c]` (all `f32`):
    ///   * `x`:  `[batch, seq, heads, head_dim]`
    ///   * `dt`: `[batch, seq, heads]` — discretization step (already ≥ 0,
    ///     e.g. softplus'd by the caller)
    ///   * `a`:  `[heads]` — per-head decay rate (`dA = exp(dt·a)`)
    ///   * `b`:  `[batch, seq, heads, state_size]`
    ///   * `c`:  `[batch, seq, heads, state_size]`
    ///
    /// State `S [batch, heads, head_dim, state_size]` is zero-initialized
    /// per sequence. Recurrence per timestep `t`:
    /// ```text
    ///   dA_t = exp(dt_t · a)
    ///   S_t  = dA_t · S_{t-1} + (dt_t · x_t) ⊗ b_t
    ///   y_t  = Σ_n S_t[:, n] · c_t[n]
    /// ```
    /// Output `y`: `[batch, seq, heads, head_dim]` (same shape as `x`).
    Mamba2 {
        head_dim: usize,
        state_size: usize,
    },

    /// Fused dequant + matmul (plan #5). The biggest LLM-bandwidth
    /// win on Apple Silicon: dequantizes weights inside the matmul
    /// inner loop, never materializing f32 weights.
    ///
    /// **BREAKING CHANGE in 0.2.0:** `num_inputs()` is now
    /// scheme-dependent — **4** for legacy Int8 schemes, **2** for
    /// the new GGUF K-quant schemes (their scales/mins live inside
    /// the packed bytes, so no side-channel `scale` / `zp` tensors
    /// are fed in). Callers that assumed a fixed 4-input contract
    /// must inspect `scheme.is_gguf()` before reading inputs.
    ///
    /// Inputs (Int8 schemes — `scheme.is_gguf() == false`):
    ///   `x [m, k]`             f32 activations
    ///   `w_q [k, n]` packed    quantized weight bytes (i8 per
    ///                          element for Int8 schemes; 4-bit
    ///                          packed two-per-byte for Int4)
    ///   `scale [k/block, n]`   per-block f32 dequant scale
    ///   `zp    [k/block, n]`   per-block f32 zero-point
    ///                          (zero-tensor if symmetric)
    ///
    /// Inputs (`Nvfp4Block` — fixed group size 16 along K):
    ///   `x [m, k]`             f32 activations
    ///   `w_q [k,n/2]` packed   FP4 E2M1 codes (unsigned nibble 0..15)
    ///   `scale [k/16, n]` u8   FP8 E4M3 block scales (one byte / group)
    ///   `global_scale [1]` f32 per-tensor scale (pass `[1.0]` if unused)
    ///
    /// Inputs (GGUF schemes — `scheme.is_gguf() == true`):
    ///   `x [m, k]`             f32 activations
    ///   `packed_w [bytes]`     raw GGUF super-block bytes; the
    ///                          dequantizer reads the per-sub-block
    ///                          scales / mins / quants directly out
    ///                          of the buffer per the K-quant block
    ///                          layout (no side tensors).
    ///
    /// Output: `[m, n]` f32.
    ///
    /// `block_size` (on the Int8 schemes only) is the number of
    /// consecutive elements that share one (scale, zero_point) pair.
    /// The Op carries enough metadata that the kernel doesn't need
    /// a separate `QuantMap` lookup at run time.
    DequantMatMul {
        scheme: crate::quant::QuantScheme,
    },

    /// **Native low-precision tensor-core GEMM** with f32 accumulation —
    /// both operands are sub-f16 codes fed *directly* into the matmul, the
    /// opposite of `DequantMatMul` (which decodes weights to f32 first and
    /// keeps `x` in f32). This is the path that wins on Hopper / Ada /
    /// Blackwell (cublasLt FP8/FP4) and CDNA3 / CDNA4 (hipBLASLt). On CPU it
    /// is the decode-and-accumulate *reference* (no fp8 matrix HW).
    ///
    /// Layout is **TN** — both operands are K-last (`out = lhs · rhsᵀ`) so
    /// every block scale runs along the last/contraction axis uniformly, which
    /// is also the layout the FP8 block-scaled matmul convention prefers.
    ///
    /// Inputs (in order):
    ///   `lhs   [m, k]`  U8 — packed [`crate::ScaledFormat`] codes (logical dims)
    ///   `rhs   [n, k]`  U8 — packed codes (K-last, i.e. weight transposed)
    ///   `lhs_s        `  scale tensor, dtype per [`crate::ScaleLayout::scale_dtype`]
    ///   `rhs_s        `  scale tensor
    /// Output: `[m, n]` f32. Reconstruction: `decode(code)·scale(block)`.
    ///
    /// Operand `Shape`s carry **logical** element dims with `dtype = U8`; the
    /// physical byte layout (1 code/byte on the CPU oracle, packed nibbles on
    /// GPU) is a backend-paired detail shared by `ScaledQuantize` and the
    /// matmul kernel, so it never needs a `DType` variant.
    ScaledMatMul {
        lhs_format: crate::quant::ScaledFormat,
        rhs_format: crate::quant::ScaledFormat,
        scale_layout: crate::quant::ScaleLayout,
    },

    /// Quantize an f32/f16 tensor to packed low-precision codes for
    /// [`Op::ScaledMatMul`]. Inputs: `x` (f32) and `scale` (from
    /// [`Op::ScaledQuantScale`]); output is `DType::U8` codes of the same
    /// logical shape as `x`. `code[i] = encode(format, x[i] / scale(block_of(i)))`.
    ScaledQuantize {
        format: crate::quant::ScaledFormat,
        scale_layout: crate::quant::ScaleLayout,
    },

    /// Compute the (per-tensor or per-block) scale tensor for a tensor about
    /// to be quantized to `format`. Input: `x` (f32). Output dtype follows
    /// [`crate::ScaleLayout::scale_dtype`]. Split from `ScaledQuantize` to keep
    /// the IR single-output.
    ScaledQuantScale {
        format: crate::quant::ScaledFormat,
        scale_layout: crate::quant::ScaleLayout,
    },

    /// Fused sampling kernel: logits → optional top-k filter →
    /// optional top-p truncation → softmax → multinomial sample.
    /// One f32-encoded sampled token id per batch row (output
    /// shape `[batch]`).
    ///
    /// The `logits` operand is **read-only**: this op must never write
    /// through it, because other consumers of the same tensor observe
    /// whatever it leaves behind.
    ///
    /// `temperature == 1.0` is neutral and performs a genuine draw;
    /// lower → sharper, higher → flatter. A backend may lower to argmax
    /// only under the project's greedy rule — `temperature <= 0.0` or
    /// `top_k == 1` — every other configuration must draw, so the seed
    /// is never inert. `top_k == 0` disables, `top_p == 1.0` disables.
    /// `seed` seeds the draw; `0` is passed through to each backend's own
    /// constant default seed (not a process-global counter), so draws
    /// stay deterministic.
    /// Borrowed from MAX's nn/sampling.mojo.
    /// Latency-critical: never materializes the full softmax
    /// distribution on the host.
    Sample {
        top_k: usize,     // 0 = disabled
        top_p: f32,       // 1.0 = disabled
        temperature: f32, // 1.0 = neutral (draws)
        seed: u64,        // 0 = backend's constant default seed
    },

    /// ONNX `RandomNormalLike` / `RandomNormal`: zero or one shape-template
    /// input (Like uses the template's shape; `RandomNormal` with a `shape`
    /// attribute needs no input). Output shape is fixed on the node.
    /// at compile/execute time. Optional ONNX `seed` attribute (f32) overrides
    /// the mixed seed on the Ort backend.
    RngNormal {
        mean: f32,
        scale: f32,
        key: u64,
        op_seed: Option<f32>,
    },

    /// ONNX `RandomUniformLike`.
    RngUniform {
        low: f32,
        high: f32,
        key: u64,
        op_seed: Option<f32>,
    },

    /// Inclusive cumulative sum along an axis. Same shape in/out.
    /// Underpins ragged-tensor offsets, sampling (top-p prefix sum),
    /// and sequence-position math.
    /// `exclusive=true` shifts the result so output\[0\] = 0 (useful
    /// for offset arrays where the first segment starts at 0).
    Cumsum {
        axis: i32,
        exclusive: bool,
    },

    /// Inclusive cumulative product along an axis. Same shape in/out.
    /// `exclusive=true` shifts so output\[0\] = 1 (the multiplicative identity).
    /// Mirrors [`Op::Cumsum`]; native on CPU, decomposes to a masked
    /// reduce-product on wgpu.
    CumProd {
        axis: i32,
        exclusive: bool,
    },

    /// Inclusive cumulative maximum along an axis. Same shape in/out.
    /// `exclusive=true` shifts so output\[0\] = -inf. Native on CPU,
    /// decomposes to a masked reduce-max on wgpu.
    CumMax {
        axis: i32,
        exclusive: bool,
    },

    /// Index of the maximum along `axis`. Output drops that axis (or keeps it
    /// as size 1 when `keep_dim`). Indices are **f32-encoded** (rlx is f32 at
    /// the I/O boundary, matching [`Op::TopK`]).
    ArgMax {
        axis: usize,
        keep_dim: bool,
    },

    /// Index of the minimum along `axis`; see [`Op::ArgMax`].
    ArgMin {
        axis: usize,
        keep_dim: bool,
    },

    /// Softmax along an axis (reduction + element-wise).
    Softmax {
        axis: i32,
    },

    /// Top-K **indices** along the last axis. Output shape `[..., k]`,
    /// f32-encoded indices (rlx is f32-only at the I/O boundary).
    /// To recover the values, follow with a `Gather` against the
    /// original tensor — works because Gather already supports any axis.
    /// Ties broken by smaller index (matches NumPy / PyTorch
    /// `torch.topk(..., largest=True, sorted=True)`).
    /// Used by MoE gating; also useful for beam search.
    TopK {
        k: usize,
    },

    /// Indexed batched matmul. The MoE GEMM primitive.
    /// Inputs: `[input, weight, expert_idx]`
    ///   input       : [M, K]                — per-token activations
    ///   weight      : [num_experts, K, N]   — stacked expert weights
    ///   expert_idx  : \[M\]                   — f32-encoded expert id per token
    /// Output         : [M, N]                — output\[i\] = input\[i\] @ weight[expert_idx\[i\]]
    /// CPU is a real segmented GEMM: counting-sort tokens by expert, one GEMM per
    /// expert, then unpermute. GPU backends dispatch a dedicated grouped kernel.
    GroupedMatMul,

    /// Fused GGUF K-quant dequant + [`Op::GroupedMatMul`]. Same three
    /// inputs as `GroupedMatMul`, but `weight` is a U8 tensor holding
    /// `num_experts` contiguous packed expert slabs (GGML layout, expert
    /// dimension outermost). Scales live inside the packed bytes.
    DequantGroupedMatMul {
        scheme: crate::quant::QuantScheme,
    },

    /// MLX-affine grouped expert matmul — the [`Op::DequantGroupedMatMul`]
    /// analogue for mlx-community MoE, whose experts carry SEPARATE `scales`
    /// and `biases` tensors (not embedded in the packed bytes). Five inputs:
    ///   input   : [M, K]                       — one row per token
    ///   weight  : [E · out · (K·bits/32)] U8   — stacked affine code words
    ///   scales  : [E, out, n_groups] f32       — per-expert per-group scales
    ///   biases  : [E, out, n_groups] f32       — per-expert per-group biases
    ///   expert_idx : \[M\]                       — f32-encoded expert id per row
    /// Output    : [M, out]                     — output\[i\] = input\[i\] @ dequant(expert_idx\[i\])
    DequantGroupedMatMulMlx {
        scheme: crate::quant::QuantScheme,
    },

    /// Dequant a packed MoE expert stack to F32 `[num_experts, K, N]` in
    /// GroupedMatMul layout. Input: U8 packed bytes; output shape is
    /// declared on the node (`[E, K, N]`).
    DequantMoEWeights {
        scheme: crate::quant::QuantScheme,
    },

    /// Scatter-add along `axis`. The "unpermute" half of MoE routing, the
    /// transpose of [`Op::Gather`], and the shape every immersed-boundary or
    /// segment-reduction kernel wants (many grid cells accumulating into few
    /// slots).
    ///
    /// Inputs: `[updates, indices]`
    ///   updates : same rank as the output, with `axis` of length `num_updates`
    ///   indices : `[num_updates]` — destination position along `axis`
    /// Output    : node's declared shape; `out[.., indices[i], ..] += updates[.., i, ..]`
    ///
    /// Initial output is zero; repeated indices accumulate (sequentially on
    /// CPU, atomic-add on GPU).
    ///
    /// Indices must lie in `[0, out_dim)` — out of range is a caller error, not
    /// a supported "drop these" mode. The CPU kernel `debug_assert`s it; other
    /// backends are unchecked. This contract predates the `axis` parameter and
    /// is unchanged by it.
    ///
    /// # Index dtype
    ///
    /// `indices` may be [`crate::DType::I64`] (matching [`Op::Gather`]) or
    /// `F32`. The `F32` encoding is historical and exact only below `2^24`;
    /// [`crate::verify`](fn@crate::verify) rejects it when the destination is larger, since past
    /// that point distinct rows share a representation and updates land on the
    /// wrong slot with no error.
    ///
    /// # Axis support
    ///
    /// Backends implement `axis == 0` only. `mahbot_rlx_fusion::LowerScatterAddAxis`
    /// rewrites any other axis to `transpose → scatter → transpose` and
    /// normalizes `I64` indices to the `F32` the kernels read, so a backend
    /// never sees a form it does not handle. Adding a native strided kernel is
    /// a per-backend optimization, not a correctness requirement.
    ScatterAdd {
        /// Destination axis. `0` is the historical row-scatter behaviour.
        axis: usize,
    },

    /// ONNX ScatterND: copy `data`, then write `updates` at multi-index
    /// locations from `indices`.
    /// Inputs: `[data, indices, updates]`
    ///   data    : rank `r` tensor (output shape matches)
    ///   indices : rank `q`, trailing dim `k` indexes the first `k` axes of data
    ///   updates : shape `indices.shape[:-1] + data.shape[k:]`
    /// `reduction` selects overwrite vs accumulate (see [`ScatterNdReduction`]).
    ScatterNd {
        reduction: ScatterNdReduction,
    },

    /// ONNX ScatterElements: per-element scatter along `axis`.
    /// Inputs: `[data, indices, updates]` — output shape matches `data`.
    /// `indices` and `updates` share rank with `data`; along `axis` they
    /// select which coordinate to write.
    ScatterElements {
        axis: i32,
        reduction: ScatterNdReduction,
    },

    /// ONNX GatherND: gather slices from `data` indexed by the trailing
    /// axis of `indices`. Inputs: `[data, indices]`.
    /// `batch_dims` (default 0) skips leading shared batch axes.
    GatherNd {
        batch_dims: i32,
    },

    /// ONNX GatherElements / `take_along_axis`: output shape = `indices`
    /// shape; each output element is `data` with the `axis` coordinate
    /// replaced by the corresponding index. Inputs: `[data, indices]`.
    GatherElements {
        axis: i32,
    },

    // ── Convolution ─────────────────────────────────────────────
    /// 2D convolution on NCHW tensors. Also exposed as [`OpKind::Conv`] / `conv2d`.
    /// Weight layout: `[C_out, C_in / groups, kH, kW]`.
    Conv {
        kernel_size: Vec<usize>,
        stride: Vec<usize>,
        padding: Vec<usize>,
        dilation: Vec<usize>,
        groups: usize,
    },

    /// NCHW im2col for the conv-as-matmul lowering.
    /// Input `[N, C, H, W]`. Output `[M, C·kH·kW]` with
    /// `M = N · H_out · W_out`. When batch is `dynamic::sym::BATCH`,
    /// output rows use `dynamic::sym::ROWS` (bind `N · H_out · W_out`).
    Im2Col {
        kernel_size: Vec<usize>,
        stride: Vec<usize>,
        padding: Vec<usize>,
        dilation: Vec<usize>,
    },

    /// 2D transposed convolution on NCHW. Weight layout (PyTorch):
    /// `[C_in, C_out / groups, kH, kW]`.
    ConvTranspose2d {
        kernel_size: Vec<usize>,
        stride: Vec<usize>,
        padding: Vec<usize>,
        dilation: Vec<usize>,
        output_padding: Vec<usize>,
        groups: usize,
    },

    /// 3D convolution on NCDHW tensors (forward / cross-correlation).
    /// Weight layout: `[C_out, C_in / groups, kD, kH, kW]`. Kernel size is
    /// derived from the weight shape. Mirrors [`Op::Conv`] with a depth axis.
    Conv3d {
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        groups: usize,
    },

    /// 3D transposed convolution on NCDHW. Weight layout (PyTorch):
    /// `[C_in, C_out / groups, kD, kH, kW]`. Mirrors [`Op::ConvTranspose2d`].
    ConvTranspose3d {
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        output_padding: [usize; 3],
        groups: usize,
    },

    // ── Pooling ─────────────────────────────────────────────────
    Pool {
        kind: ReduceOp,
        kernel_size: Vec<usize>,
        stride: Vec<usize>,
        padding: Vec<usize>,
    },

    /// Element-wise complex squared-magnitude: `|z|² = z.re² + z.im²`.
    /// Input: 1 tensor with `DType::C64`. Output: same shape but
    /// `DType::F32` — a real-valued squared magnitude, e.g. for a loss on a
    /// complex-valued graph.
    ComplexNormSq,

    /// Element-wise complex conjugate: `z̄ = z.re - i·z.im` per element.
    /// Input: 1 tensor with `DType::C64`. Output: same shape, same dtype.
    Conjugate,

    // ── Fused operations (created by optimization passes) ──────
    /// Fused matmul + bias + activation. Created from MatMul → Add → Activation.
    FusedMatMulBiasAct {
        activation: Option<Activation>,
    },

    /// Fused matmul + full-tensor residual add: `matmul(lhs, rhs) + residual`,
    /// single output (same shape as the matmul result). Created from
    /// `Add(MatMul(a, b), residual)` when the MatMul feeds only the Add — the
    /// transformer's `add(skip, o_proj)` / `add(h, down_proj)` residuals. Unlike
    /// [`Op::FusedMatMulBiasAct`] the third input is a *full* `[m, n]` activation
    /// tensor (the residual/skip), not a rank-1 broadcast bias.
    ///
    /// No backend claims the fused epilogue today, so no pipeline emits it: the
    /// fusion pass is gated by `supports_op` and `unfuse` decomposes it back to
    /// MatMul + Add, so emitting it is always safe.
    ///
    /// Inputs: `[lhs, rhs, residual]`. Output: `[m, n]`.
    FusedMatMulResidual,

    /// Fused convolution + bias + activation. Created from
    /// `Conv → Reshape(bias→[1,C,1,1]) → Expand → Add → [Activation]`.
    ///
    /// Inputs: `[input, weight, bias]` — bias is rank-1 `[C_out]`, mirroring
    /// the bundled-bias convention of the quantized conv (not a separate
    /// broadcast Add).
    /// Fields mirror [`Op::Conv`] plus the epilogue activation.
    ///
    /// Only a backend that can apply the whole epilogue in one dispatch claims
    /// this op; every other backend decomposes it back to primitives in
    /// `unfuse`, so the fusion is always safe to emit.
    ///
    /// `has_residual`: when true a 4th input `residual` (full `[N,C,H,W]` tensor)
    /// is added before the activation — `act(conv + bias + residual)` — mapping
    /// to cuDNN's `z` operand. Used for ResNet `conv→bias→add(residual)→relu`.
    FusedConvBiasAct {
        kernel_size: Vec<usize>,
        stride: Vec<usize>,
        padding: Vec<usize>,
        dilation: Vec<usize>,
        groups: usize,
        activation: Option<Activation>,
        has_residual: bool,
    },

    /// Fused residual + optional bias + layer norm.
    /// Created from Add(x, residual) → [Add(bias)] → LayerNorm.
    FusedResidualLN {
        has_bias: bool,
        eps: f32,
    },

    /// Fused residual + optional bias + RMS norm.
    /// Created from Add(x, residual) → [Add(bias)] → RmsNorm.
    FusedResidualRmsNorm {
        has_bias: bool,
        eps: f32,
    },

    /// Fused SwiGLU: split input into up/gate halves, silu(gate) * up.
    /// Created from Split → Silu → Mul when fed by a concatenated matmul.
    ///
    /// `cast_to`: optional output dtype — when `Some(dt)` the kernel casts
    /// its result from the input dtype to `dt` in-register, saving a
    /// separate cast pass. Reserved for future fp8/fp4 quantization paths;
    /// for f32→f16 mixed precision the AutoMixedPrecision pass already
    /// inserts a Cast node so this stays `None` in current pipelines.
    FusedSwiGLU {
        cast_to: Option<DType>,
        /// When `true`, the concatenated input stores gate in the low half
        /// `[..., 0..N)` and up in the high half `[..., N..2N)` — the layout
        /// produced when gate projection is emitted before up in the builder.
        /// Default `false`: up @ low, gate @ high (canonical concat order).
        gate_first: bool,
    },

    /// Fused full transformer layer: attention block + residual+LN + FFN + residual+LN.
    /// All intermediates resident in registers/threadgroup memory; one kernel
    /// per layer instead of ~30 (the CPU's batch=1 win, lifted to IR so any
    /// backend can implement it as a monolithic kernel).
    ///
    /// Inputs: hidden, qkv_w, qkv_b, out_w, out_b,
    ///         ln1_g, ln1_b, fc1_w, fc1_b, fc2_w, fc2_b, ln2_g, ln2_b, mask
    /// Output: same shape as hidden.
    ///
    /// **Backend status:** same as FusedAttentionBlock. CPU implements the
    /// L1-cache-resident merge at the thunk level.
    FusedTransformerLayer {
        num_heads: usize,
        head_dim: usize,
        intermediate_size: usize,
        eps1: f32,
        eps2: f32,
        activation: Activation,
        has_bias: bool,
    },

    /// Fused attention block: QKV projection → split → \[RoPE\] → SDPA → output projection.
    /// Created by FuseAttentionBlock pass when batch*seq is small.
    /// All intermediates stay in L1 cache — no arena writes between ops.
    ///
    /// Inputs (in order):
    ///   hidden, qkv_w, out_w, mask,
    ///   [qkv_b, out_b]      if has_bias,
    ///   [rope_cos, rope_sin] if has_rope
    ///
    /// **Backend status:** CPU implements it at the *thunk* level — the CPU
    /// schedule recognizes the multi-thunk pattern and merges into a single
    /// FusedAttnBlock that keeps Q/K/V in stack buffers across stages (the
    /// L1-cache win).
    FusedAttentionBlock {
        num_heads: usize,
        head_dim: usize,
        has_bias: bool,
        has_rope: bool,
    },

    // ── Control flow (subgraphs as op payloads) ─────────────────
    //
    // `Op::If` is inlined (both branches, then a `Where`) by `LowerIf` /
    // `LowerControlFlow`. `Op::While` runs as a loop at run time on CPU
    // (`Thunk::While`) and through the one-op host fallback on wgpu,
    // `max_iterations` or not; a backend with no run-time loop unrolls it to
    // `max_iterations` and needs one.
    /// Conditional: pick between two subgraphs based on a boolean predicate.
    /// Inputs: [predicate, ...captures (used inside both branches)].
    /// `then_branch` and `else_branch` are sub-graphs that share the
    /// captured inputs and must produce identically-shaped outputs.
    /// Used for: shape-dependent execution, batched inference of
    /// dynamic-length sequences with padding masks.
    If {
        then_branch: Box<crate::Graph>,
        else_branch: Box<crate::Graph>,
    },

    /// Loop: iterate `body` while `cond` evaluates true.
    /// Inputs: [...initial loop-carried values].
    /// `cond`'s single output is a Bool scalar.
    /// `body`'s outputs become the next iteration's loop-carried inputs.
    /// The node's value is the first loop-carried value after the final
    /// iteration. `cond` and `body` read only the carried values (and
    /// constants), not params.
    /// Used for: KV-cache-driven autoregressive generation, beam search.
    While {
        cond: Box<crate::Graph>,
        body: Box<crate::Graph>,
        max_iterations: Option<usize>,
    },

    /// Bounded-length loop with a fixed-shape carry, optional per-step
    /// inputs, and optional stacked output. Mirrors JAX's `lax.scan`.
    ///
    /// Body signature: `(carry, x_t_0, ..., x_t_{num_xs-1}) → carry_next`
    /// — `1 + num_xs` Op::Inputs in NodeId construction order (first
    /// declared is the carry; the remaining `num_xs` are per-step
    /// slices). Single output (the next carry).
    ///
    /// Outer Op::Scan inputs (in order):
    ///   `[init_carry, xs_0, xs_1, ..., xs_{num_xs-1}]`
    /// Each `xs_i` has shape `[length, *per_step_shape_i]`; the body
    /// sees `xs_i[t]` (a `per_step_shape_i` slice) on iteration `t`.
    ///
    /// Outer Op::Scan output:
    ///   * `save_trajectory == false` — final carry, shape `*carry`.
    ///   * `save_trajectory == true`  — stacked trajectory of carries,
    ///     shape `[length, *carry]`. Row `t` is the carry after step
    ///     `t+1`, so row `length-1` matches the no-trajectory case.
    ///
    /// Mirrors JAX's `lax.scan`. Common uses include time-stepping
    /// integrators with time-varying drives, Mamba-style SSM scans
    /// reading per-step inputs, and RNN-style sequence processing.
    Scan {
        body: Box<crate::Graph>,
        length: u32,
        save_trajectory: bool,
        /// Number of "broadcast" inputs — values that are constant
        /// across iterations. Outer scan inputs in order:
        ///   `[init, bcast_0..bcast_{B-1}, xs_0..xs_{X-1}]`
        /// Body Op::Inputs in NodeId order:
        ///   `[carry, bcast_0..bcast_{B-1}, x_t_0..x_t_{X-1}]`
        /// CPU executor fills bcast slots ONCE before the iteration
        /// loop (xs slots are filled per-step). `0` (default)
        /// keeps the original carry+xs scan shape.
        num_bcast: u32,
        /// Number of per-step `xs` inputs. Total outer Op::Scan
        /// inputs is `1 + num_bcast + num_xs`.
        num_xs: u32,
    },

    /// User-registered custom op. `name` keys into the
    /// [`crate::op_registry`] for shape inference, decomposition, and
    /// per-backend execution. `attrs` is an opaque blob passed
    /// through to those callbacks (FFT direction, SparseLU
    /// reordering strategy, etc.). `num_inputs` is captured at
    /// construction time so [`Op::num_inputs`] stays infallible
    /// without a registry lookup. Build via [`crate::Graph::custom_op`].
    Custom {
        name: String,
        num_inputs: u32,
        attrs: Vec<u8>,
    },

    /// 1D Fast Fourier Transform along the last axis.
    ///
    /// **Layouts**
    /// - `F32` / `F64`: 2N real-block — last axis is `[re₀…re_{N-1}, im₀…im_{N-1}]`.
    /// - `C64`: interleaved `[re, im]` pairs per complex element along the last axis.
    ///
    /// **One axis only** — the transform runs over the last axis of the
    /// tensor. An ND transform is a `Transpose` → `Fft` → `Transpose` per
    /// axis, and needs `DType::C64`: the 2N-block layout describes a single
    /// complex axis.
    ///
    /// Default (`FftNorm::Backward`) is **unnormalized** on both directions:
    ///   `fft(x)[k] = Σ x[n]·exp(-2πi·nk/N)`
    ///   `ifft(y)[n] = Σ y[k]·exp(+2πi·nk/N)`
    /// so `ifft(fft(x)) = N·x`. Use `FftNorm::Forward` for gpu-fft-style
    /// `1/N` scaling on inverse, or `FftNorm::Ortho` for unitary scaling.
    Fft {
        inverse: bool,
        norm: crate::fft::FftNorm,
        /// The algorithm, and so the rounding (default [`crate::fft::FftAlgo::Native`]).
        #[cfg_attr(feature = "serialize", serde(default))]
        algo: crate::fft::FftAlgo,
    },

    /// Fixed-point FFT over `I32` data in the same 2N-block layout `Op::Fft`
    /// uses for `F32` (`n` real parts then `n` imaginary parts per row).
    ///
    /// Separate from [`Op::Fft`] rather than a dtype of it because it needs a
    /// parameter the floating-point transform does not: how to keep the
    /// datapath in range. That choice costs precision, so it is explicit —
    /// see [`crate::fft::FftQScale`].
    ///
    /// Radix-2 only; the length must be a power of two.
    FftQ {
        inverse: bool,
        norm: crate::fft::FftNorm,
        scale: crate::fft::FftQScale,
    },

    /// Ternary pruned radix-2 butterfly stage on interleaved complex state.
    ///
    /// Inputs:
    ///   0 — state `[batch, n_fft, 2]` (re/im on axis 2)
    ///   1 — gate `[half]` — 0 = identity, 1 = run butterfly (`half = n_fft/2`)
    ///   2 — rev `[half]` — 0 = forward, 1 = swap outputs when gate=1
    ///   3 — tw_re `[half]`
    ///   4 — tw_im `[half]`
    ///
    /// Output: `[batch, n_fft, 2]` same layout. Slots with gate=0 copy inputs
    /// without twiddle math.
    FftButterflyStage {
        stage: u32,
        n_fft: u32,
    },

    /// Log-mel spectrogram from RLX FFT block-layout spectrum.
    ///
    /// Inputs:
    ///   0 — spectrum `[..., 2*n_fft]` (re plane then im plane, same as `Op::Fft` output)
    ///   1 — mel filterbank `[n_mels, n_bins]` with `n_bins = n_fft/2 + 1`
    ///
    /// Output: `[..., n_mels]` with Whisper's compression applied **per
    /// frame** (`log10`, clamp to that frame's max − 8, `(x+4)/4`). Whisper
    /// itself floors at the max of the whole spectrogram, so a front end that
    /// needs that takes the global max from primitives instead.
    LogMel,

    /// Top-K Welch peaks from block-layout segment spectra.
    ///
    /// Input 0: spectrum `[batch * n_segments, 2*n_fft]` (re ∥ im planes).
    /// Output: `[batch, k*2]` interleaved `(bin, power)` per spike.
    WelchPeaks {
        k: usize,
        n_segments: usize,
    },

    /// User-defined sub-graph: the caller wraps a forward computation.
    ///
    /// `fwd_body` holds `num_inputs` Op::Inputs in NodeId construction
    /// order and one Op::Output (the primal y). Forward execution inlines
    /// this body once. `num_inputs` is captured so [`Op::num_inputs`] stays
    /// infallible. Build via [`crate::Graph::custom_fn`].
    CustomFn {
        fwd_body: Box<crate::Graph>,
        num_inputs: u32,
    },

    // ── Diffusion Transformer (DiT) modulation ──────────────────
    /// Fused adaptive-norm modulation — the signature DiT / adaLN-Zero op.
    ///
    /// ```text
    /// out = norm(x) * (1 + scale) + shift
    /// ```
    ///
    /// `norm` normalizes over the **last axis** with no learnable affine
    /// ([`AdaNormKind`]); the affine is supplied per-conditioning by `scale`
    /// and `shift`, which broadcast over every axis except the last (the DiT
    /// `[B, 1, D]` modulation over `[B, S, D]`). Folding the broadcast into the
    /// op avoids the `Op::Expand` materialization the decomposed form needs
    /// (`[B,1,D]→[B,S,D]` can't ride an `ElementwiseRegion`'s trailing-modulo
    /// broadcast) and keeps the pre-norm activation off the heap — mirroring
    /// [`Op::FusedResidualLN`].
    ///
    /// Inputs: `[x, scale, shift]`
    ///   - `x`:     `[..., D]`
    ///   - `scale`: broadcast-compatible with `x`, last dim `D` (e.g. `[B, 1, D]`)
    ///   - `shift`: same shape as `scale`
    ///
    /// Output shape == `x`. Backends without a native kernel decompose via
    /// `unfuse` into `norm → mul(1+scale) → add(shift)`.
    AdaLayerNorm {
        norm: AdaNormKind,
        eps: f32,
    },

    /// Gated residual `out = x + gate * y` (the DiT post-sublayer combine).
    ///
    /// `gate` broadcasts over every axis except the last (the `[B, 1, D]`
    /// modulation gate over `[B, S, D]`), so — like [`Op::AdaLayerNorm`] — the
    /// built-in broadcast avoids an `Op::Expand` of the gate. Used for both the
    /// attention (`gate_msa`) and MLP (`gate_mlp`) residual joins.
    ///
    /// Inputs: `[x, y, gate]`
    ///   - `x`:    residual stream `[..., D]`
    ///   - `y`:    sublayer output, same shape as `x`
    ///   - `gate`: broadcast-compatible with `x`, last dim `D` (e.g. `[B, 1, D]`)
    ///
    /// Output shape == `x`. Backends without a native kernel decompose via
    /// `unfuse` into `mul(gate, y) → add(x)`.
    GatedResidual,

    /// `operand` with `update` written at a runtime offset along `axis`
    /// (JAX's `lax.dynamic_update_slice_in_dim`): inputs `[operand, update,
    /// start]`, `start` a one-element tensor (f32 or an integer) read when the
    /// graph runs. Every other axis of `update` matches `operand`'s. A start
    /// past `operand`'s extent less `update`'s is clamped, as JAX clamps.
    ///
    /// The output aliases `operand`'s buffer: a decode step writes one cache
    /// row at its `position` in place, O(1) in the context, where `ScatterNd`
    /// copies the cache. Nothing may read `operand` after it. Backends
    /// without a native kernel get a `ScatterNd`
    /// (`mahbot_rlx_fusion::lower_dynamic_update_slice`).
    DynamicUpdateSlice {
        axis: usize,
    },
}

impl Op {
    /// Every nested [`Graph`](crate::Graph) this op carries, in field order.
    ///
    /// Empty for all but the control-flow / custom-body ops
    /// ([`Op::If`], [`Op::While`], [`Op::Scan`], [`Op::CustomFn`]). The empty
    /// `Vec` does not allocate, so the common path is free.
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

    /// Mutable counterpart of [`Op::subgraphs`], same order.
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

    /// PLAN L4: discriminant for backend-supported-set checks.
    /// Stable, parameter-free identity per variant — `Op::Activation(_)`
    /// and `Op::Activation(Relu)` share the same `OpKind::Activation`.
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

    // Capability predicates (`is_elementwise`, `is_blas`,
    // `is_fusion_boundary`, `is_reduction`, `is_transform_eligible`, …)
    // live in `crate::capability`, which classifies every `OpKind`
    // exhaustively instead of via open `matches!` lists.

    /// Operand count this op accepts.
    ///
    /// The single source of truth for arity. Prefer this over
    /// [`num_inputs`](Self::num_inputs), which collapses a range to its
    /// minimum and so cannot distinguish "exactly 2" from "2 or 3".
    pub fn arity(&self) -> Arity {
        match self {
            // Leaves. Also caught by the `is_leaf` check in `verify`, but
            // stating it here keeps the arity table complete rather than
            // relying on a second mechanism.
            Op::Input { .. } | Op::Param { .. } | Op::Constant { .. } => Arity::Exact(0),

            // An optional seed/state operand. This used to report `0` and be
            // re-checked by a hand-written special case in `verify` — the kind
            // of second source of truth that drifts.
            Op::RngNormal { .. } | Op::RngUniform { .. } => Arity::Range { min: 0, max: 1 },

            // Genuinely variadic. Reporting `0` here previously opted these out
            // of arity checking altogether.
            Op::Concat { .. } => Arity::AtLeast(1),
            // Predicate, then the branch captures. This said `Exact(1)` with
            // the note "captures handled separately" — but they are not
            // separate: `sccp` builds `vec![pred, x]`, and both
            // `mahbot-rlx-unfuse::expand_if` and the lowering read `inputs[1..]`
            // as the captures. `verify` therefore rejected every `If` that
            // captured anything.
            Op::If { .. } => Arity::AtLeast(1),
            // Loop-carried values; zero of them is degenerate but not something
            // this change should start rejecting.
            Op::While { .. } => Arity::AtLeast(0),

            _ => Arity::Exact(self.exact_num_inputs()),
        }
    }

    /// Minimum operands this op requires.
    ///
    /// Kept for callers that just need a count. For ops with an optional
    /// operand this is the *lower* bound, so it cannot be used to reject an
    /// operand list — use [`arity`](Self::arity) and [`Arity::accepts`].
    pub fn num_inputs(&self) -> usize {
        self.arity().min_operands()
    }

    /// The fixed-arity table. Ops with optional or variadic operands are
    /// handled in [`arity`](Self::arity) and never reach here.
    fn exact_num_inputs(&self) -> usize {
        match self {
            // Handled in `arity`. Left as explicit arms rather than deleted so
            // the match stays exhaustive, and as `unreachable!` rather than a
            // duplicated count so this cannot drift from `arity` — the exact
            // failure this refactor removed.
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
            // x, plus the tensor-wide max magnitude for per-tensor scaling.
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
            // x, w_q, scale, zp — or x, packed_w_bytes for GGUF
            // schemes (their scales/mins live inside the packed bytes,
            // see `QuantScheme::is_gguf`).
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
            // q, k, v, g, beta [, state], dy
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
            Op::DotGeneral { .. } => 2,
            Op::FusedAttentionBlock {
                has_bias, has_rope, ..
            } => 4 + if *has_bias { 2 } else { 0 } + if *has_rope { 2 } else { 0 },
            Op::Scan {
                num_bcast, num_xs, ..
            } => 1 + *num_bcast as usize + *num_xs as usize,
            Op::FusedTransformerLayer { has_bias, .. } => {
                // Must match `mahbot_rlx_unfuse::expand_ftl`, which is what actually
                // reads these operands:
                //   with bias (14): hidden, qkv_w, qkv_b, out_w, out_b, ln1_g,
                //     ln1_b, fc1_w, fc1_b, fc2_w, fc2_b, ln2_g, ln2_b, mask
                //   without bias (8): hidden, qkv_w, out_w, ln1_g, fc1_w,
                //     fc2_w, ln2_g, mask
                //
                // `has_bias` governs the LayerNorm betas too, not just the
                // projection biases — `expand_ftl` synthesizes zero betas in the
                // no-bias case rather than reading them. This said 10 for the
                // no-bias variant, counting `ln1_b`/`ln2_b` the lowering never
                // takes, so a correctly-built no-bias node failed the IR
                // verifier. Only in DEBUG, because `debug_assert_valid!` is
                // where the check lives and `cargo test --release` compiles it
                // out.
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
    use super::*;

    /// Number of boxed nested-graph fields declared across the whole [`Op`]
    /// enum. Every consumer that recurses into nested IR (structural hashing,
    /// verification, capability queries) goes through [`Op::subgraphs`], so a
    /// variant missing from the accessor would silently skip its body.
    const SUBGRAPH_FIELD_COUNT: usize = 6;

    /// Drift guard, in the spirit of the `opcodes.rs` bijection tests: a new
    /// variant that gains a nested graph must also appear in [`Op::subgraphs`]
    /// / [`Op::subgraphs_mut`], or every recursive consumer silently skips it.
    ///
    /// The needle is assembled with `concat!` so this test file's own source
    /// text does not match it.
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

    #[test]
    fn ops_without_bodies_report_no_subgraphs() {
        assert!(Op::MatMul.subgraphs().is_empty());
    }

    #[test]
    fn scan_exposes_its_body() {
        let body = crate::Graph::new("body");
        let op = Op::Scan {
            body: Box::new(body),
            length: 4,
            save_trajectory: false,
            num_bcast: 0,
            num_xs: 0,
        };
        let subs = op.subgraphs();
        assert_eq!(subs.len(), 1);
        assert_eq!(subs[0].name, "body");
    }
}

/// How many operands an [`Op`] accepts.
///
/// Replaces a bare `usize` where `0` had to stand in for three unrelated
/// things — a genuine leaf, an optional operand, and "variadic, don't check".
/// Because `verify` skipped anything reporting `0`, every variadic op opted
/// out of arity checking entirely, and the optional-operand case needed a
/// hand-written exception alongside the table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arity {
    /// Exactly `n` operands.
    Exact(usize),
    /// Between `min` and `max` operands, inclusive — an optional trailing
    /// operand such as a seed.
    Range { min: usize, max: usize },
    /// `n` or more — genuinely variadic (`Concat`, `While`).
    AtLeast(usize),
}

impl Arity {
    /// Whether `n` operands satisfy this arity.
    pub fn accepts(self, n: usize) -> bool {
        match self {
            Arity::Exact(k) => n == k,
            Arity::Range { min, max } => n >= min && n <= max,
            Arity::AtLeast(min) => n >= min,
        }
    }

    /// The fewest operands this arity permits.
    pub fn min_operands(self) -> usize {
        match self {
            Arity::Exact(k) | Arity::AtLeast(k) => k,
            Arity::Range { min, .. } => min,
        }
    }

    /// The most operands permitted, or `None` when unbounded.
    pub fn max_operands(self) -> Option<usize> {
        match self {
            Arity::Exact(k) => Some(k),
            Arity::Range { max, .. } => Some(max),
            Arity::AtLeast(_) => None,
        }
    }

    /// Whether any operand count is permitted (`AtLeast(0)`), i.e. this arity
    /// constrains nothing.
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

    #[test]
    fn exact_accepts_only_its_count() {
        let a = Arity::Exact(2);
        assert!(!a.accepts(1));
        assert!(a.accepts(2));
        assert!(!a.accepts(3));
        assert_eq!(a.min_operands(), 2);
        assert_eq!(a.max_operands(), Some(2));
        assert!(!a.is_unconstrained());
    }

    #[test]
    fn range_accepts_both_ends_inclusive() {
        let a = Arity::Range { min: 0, max: 1 };
        assert!(a.accepts(0));
        assert!(a.accepts(1));
        assert!(!a.accepts(2));
        assert_eq!(a.min_operands(), 0);
        assert_eq!(a.max_operands(), Some(1));
    }

    #[test]
    fn at_least_is_unbounded_above() {
        let a = Arity::AtLeast(1);
        assert!(!a.accepts(0));
        assert!(a.accepts(1));
        assert!(a.accepts(64));
        assert_eq!(a.max_operands(), None);
        // `AtLeast(1)` still constrains; only `AtLeast(0)` means "anything".
        assert!(!a.is_unconstrained());
        assert!(Arity::AtLeast(0).is_unconstrained());
    }

    /// The wording is spliced into `verify`'s "expects {} inputs, got {}", so
    /// it has to read as a count.
    #[test]
    fn display_reads_as_a_count() {
        assert_eq!(Arity::Exact(2).to_string(), "2");
        assert_eq!(Arity::Range { min: 0, max: 1 }.to_string(), "0 to 1");
        assert_eq!(Arity::AtLeast(1).to_string(), "at least 1");
    }

    /// `num_inputs` is the lower bound of `arity`, so the two can never
    /// disagree the way a second hand-maintained table would.
    #[test]
    fn num_inputs_is_the_arity_minimum() {
        let ops = [
            Op::Concat { axis: 0 },
            Op::Input { name: "x".into() },
            Op::Constant { data: vec![] },
            Op::RngNormal {
                mean: 0.0,
                scale: 1.0,
                key: 0,
                op_seed: None,
            },
            Op::MatMul,
            Op::Activation(Activation::Relu),
        ];
        for op in ops {
            assert_eq!(
                op.num_inputs(),
                op.arity().min_operands(),
                "num_inputs disagreed with arity for {op}"
            );
        }
    }

    /// The seven ops lifted out of the fixed-arity table are the only ones
    /// whose reported count could have moved. Pinning them states exactly what
    /// this refactor changed — and what it did not.
    ///
    /// Before, all seven reported `num_inputs() == 0`, and `verify` skipped
    /// anything reporting `0`.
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
            // The one intentional change: 0 -> 1. A `Concat` of nothing is not
            // a graph anyone meant to build, and reporting 0 exempted it from
            // arity checking altogether.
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

    /// `exact_num_inputs` must never be reached for the lifted ops — its arms
    /// for them are `unreachable!`, so a future edit that routes one back
    /// through the table panics instead of silently reporting `Exact(0)`.
    #[test]
    fn lifted_ops_never_reach_the_exact_table() {
        for op in [
            Op::Input { name: "x".into() },
            Op::Concat { axis: 0 },
            Op::RngUniform {
                low: 0.0,
                high: 1.0,
                key: 0,
                op_seed: None,
            },
        ] {
            // Would panic inside `exact_num_inputs` if `arity` stopped
            // intercepting it.
            let _ = op.arity();
        }
    }

    /// A range that cannot be satisfied would silently reject every graph.
    #[test]
    fn arity_bounds_are_well_formed() {
        let ops = [
            Op::Concat { axis: 0 },
            Op::Input { name: "x".into() },
            Op::RngUniform {
                low: 0.0,
                high: 1.0,
                key: 0,
                op_seed: None,
            },
            Op::MatMul,
            Op::Conv3d {
                stride: [1, 1, 1],
                padding: [0, 0, 0],
                dilation: [1, 1, 1],
                groups: 1,
            },
        ];
        for op in ops {
            let a = op.arity();
            if let Some(max) = a.max_operands() {
                assert!(
                    a.min_operands() <= max,
                    "{op} has an unsatisfiable arity {a:?}"
                );
            }
            assert!(a.accepts(a.min_operands()), "{op} rejects its own minimum");
        }
    }
}

#[cfg(test)]
mod mask_kind_encoding_tests {
    use super::*;

    /// bincode encodes serde's *declaration index* as the discriminant, and that
    /// is what the LIR AOT cache stores. `Window` was added
    /// without bumping the format version, which is only sound while every
    /// existing kind keeps its position; an insertion ahead of `Custom` / `Bias`
    /// renumbers them and silently mis-decodes an existing model. Pinned from
    /// source text, in the spirit of the subgraph-accessor drift guard above, so
    /// it runs in the plain (no `serialize`) test gate.
    #[test]
    fn mask_kind_variants_stay_append_only() {
        let src = include_str!("op.rs");
        let head = "pub enum MaskKind {";
        let start = src.find(head).expect("MaskKind enum") + head.len();
        let body = &src[start..];
        let body = &body[..body.find("\n}").expect("MaskKind body end")];
        // Every non-doc, non-blank line in the body is one variant declaration.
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

    /// `Display` is what the schedules and dumps are keyed on; keep the
    /// pre-existing spellings, and give the appended band its own.
    #[test]
    fn mask_kind_display_is_unchanged() {
        let attention = |mask_kind| Op::Attention {
            num_heads: 2,
            head_dim: 8,
            v_head_dim: None,
            mask_kind,
            score_scale: None,
            attn_logit_softcap: None,
        };
        assert_eq!(
            attention(MaskKind::None).to_string(),
            "attention(h=2,d=8,nomask)"
        );
        assert_eq!(
            attention(MaskKind::Causal).to_string(),
            "attention(h=2,d=8,causal)"
        );
        assert_eq!(
            attention(MaskKind::SlidingWindow(4)).to_string(),
            "attention(h=2,d=8,sw=4)"
        );
        assert_eq!(
            attention(MaskKind::Custom).to_string(),
            "attention(h=2,d=8)"
        );
        assert_eq!(
            attention(MaskKind::Bias).to_string(),
            "attention(h=2,d=8,bias)"
        );
        assert_eq!(
            attention(MaskKind::Window(4)).to_string(),
            "attention(h=2,d=8,band=4)"
        );
    }
}
