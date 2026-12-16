// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! WGSL kernel sources + per-kernel pipeline cache.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use bytemuck::{Pod, Zeroable};
pub const MATMUL_WGSL: &str = include_str!("matmul.wgsl");
pub const MATMUL_BF16W_WGSL: &str = include_str!("matmul_bf16w.wgsl");
pub const MATMUL_GEMV_WGSL: &str = include_str!("matmul_gemv.wgsl");
pub const MATMUL_WIDE_WGSL: &str = include_str!("matmul_wide.wgsl");
pub const MATMUL_WIDE_NV_WGSL: &str = include_str!("matmul_wide_nv.wgsl");
pub const MATMUL_WIDE_VEC4_WGSL: &str = include_str!("matmul_wide_vec4.wgsl");
pub const MATMUL_F16W_WGSL: &str = include_str!("matmul_f16w.wgsl");
pub const MATMUL_F16_COMPUTE_WGSL: &str = include_str!("matmul_f16_compute.wgsl");
pub const MATMUL_COOP16_WGSL: &str = include_str!("matmul_coop16.wgsl");
pub const MATMUL_COOP_F16_F32ACC_WGSL: &str = include_str!("matmul_coop_f16_f32acc.wgsl");
pub const MATMUL_COOP_F32_WGSL: &str = include_str!("matmul_coop_f32.wgsl");
pub const MATMUL_COOP_F32_DIRECT_WGSL: &str = include_str!("matmul_coop_f32_direct.wgsl");
pub const MATMUL_COOP_F32_EDGE_WGSL: &str = include_str!("matmul_coop_f32_edge.wgsl");
pub const MATMUL_COOP_F32_STRIDED_WGSL: &str = include_str!("matmul_coop_f32_strided.wgsl");
pub const MATMUL_COOP_F32_PORTABLE_WGSL: &str = include_str!("matmul_coop_f32_portable.wgsl");
pub const MATMUL_COOP_F16_VULKAN_WGSL: &str = include_str!("matmul_coop_f16_vulkan.wgsl");
pub const MATMUL_COOP_F16_VULKAN_WIDEN_WGSL: &str =
    include_str!("matmul_coop_f16_vulkan_widen.wgsl");
pub const MATMUL_COOP_F16_VULKAN_F32ACC_WGSL: &str =
    include_str!("matmul_coop_f16_vulkan_f32acc.wgsl");
pub const MATMUL_COOP_F16_VULKAN_F32ACC_32_WGSL: &str =
    include_str!("matmul_coop_f16_vulkan_f32acc_32.wgsl");
pub const MATMUL_COOP_F16_VULKAN_WIDEN_F32ACC_WGSL: &str =
    include_str!("matmul_coop_f16_vulkan_widen_f32acc.wgsl");
pub const MATMUL_QKV_COOP_F16_VK_WGSL: &str = include_str!("matmul_qkv_coop_f16_vk.wgsl");
pub const MATMUL_QKV_COOP_F16_VK_WIDEN_WGSL: &str =
    include_str!("matmul_qkv_coop_f16_vk_widen.wgsl");
pub const MATMUL_QKV_COOP_F16_VK_F32ACC_WGSL: &str =
    include_str!("matmul_qkv_coop_f16_vk_f32acc.wgsl");
pub const MATMUL_QKV_COOP_F16_VK_WIDEN_F32ACC_WGSL: &str =
    include_str!("matmul_qkv_coop_f16_vk_widen_f32acc.wgsl");
pub const CAST_F32_TO_F16_WGSL: &str = include_str!("cast_f32_to_f16.wgsl");
pub const CAST_ARENA_HALF_WGSL: &str = include_str!("cast_arena_half.wgsl");
pub const KV_PACK_WGSL: &str = include_str!("kv_pack.wgsl");
pub const KV_UNPACK_WGSL: &str = include_str!("kv_unpack.wgsl");
pub const RNG_PHILOX_WGSL: &str = include_str!("rng_philox.wgsl");
pub const FUSED_SWIGLU_WGSL: &str = include_str!("fused_swiglu.wgsl");
pub const FUSED_CONV_BIAS_ACT_WGSL: &str = include_str!("fused_conv_bias_act.wgsl");
pub const BINARY_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/binary.wgsl"));
pub const UNARY_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/unary.wgsl"));
pub const UNARY_F16_MIRROR_WGSL: &str = include_str!("unary_f16_mirror.wgsl");
pub const COMPARE_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/compare.wgsl"));
pub const WHERE_WGSL: &str = include_str!("where.wgsl");
pub const FMA_WGSL: &str = include_str!("fma.wgsl");
pub const REDUCE_WGSL: &str = include_str!("reduce.wgsl");
pub const SOFTMAX_WGSL: &str = include_str!("softmax.wgsl");
pub const LAYERNORM_WGSL: &str = include_str!("layernorm.wgsl");
pub const LAYERNORM_VEC4_WGSL: &str = include_str!("layernorm_vec4.wgsl");
pub const NORM_ROPE_WGSL: &str = include_str!("norm_rope.wgsl");
pub const NARROW_SPLIT_WGSL: &str = include_str!("narrow_split.wgsl");
pub const CONCAT_MANY_WGSL: &str = include_str!("concat_many.wgsl");
pub const GROUP_NORM_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/group_norm.wgsl"));
pub const LAYER_NORM2D_WGSL: &str = include_str!("layer_norm2d.wgsl");
pub const CUMSUM_WGSL: &str = include_str!("cumsum.wgsl");
pub const CUM_SCAN_WGSL: &str = include_str!("cum_scan.wgsl");
pub const COPY_WGSL: &str = include_str!("copy.wgsl");
pub const COPY_VEC4_WGSL: &str = include_str!("copy_vec4.wgsl");
pub const COPY_FROM_SLAB_WGSL: &str = include_str!("copy_from_slab.wgsl");
pub const COPY_FROM_SLAB_VEC4_WGSL: &str = include_str!("copy_from_slab_vec4.wgsl");
pub const STREAM_READ_WGSL: &str = include_str!("stream_read.wgsl");
pub const CAST_WGSL: &str = include_str!("cast.wgsl");
pub const COMPLEX_CAST_WGSL: &str = include_str!("complex_cast.wgsl");
pub const BINARY_C64_WGSL: &str = include_str!("binary_c64.wgsl");
pub const COMPLEX_WIRINGER_WGSL: &str = include_str!("complex_wirtinger.wgsl");
pub const FFT_BUTTERFLY_STAGE_WGSL: &str = include_str!("fft_butterfly_stage.wgsl");
pub const ELEMENTWISE_REGION_WGSL: &str =
    include_str!(concat!(env!("OUT_DIR"), "/elementwise_region.wgsl"));
pub const TRANSPOSE_WGSL: &str = include_str!("transpose.wgsl");
pub const TRANSPOSE_VEC4_WGSL: &str = include_str!("transpose_vec4.wgsl");
pub const NARROW_WGSL: &str = include_str!("narrow.wgsl");
pub const NARROW_VEC4_WGSL: &str = include_str!("narrow_vec4.wgsl");
pub const CONCAT_WGSL: &str = include_str!("concat.wgsl");
pub const CONCAT_VEC4_WGSL: &str = include_str!("concat_vec4.wgsl");
pub const FRAMES_WGSL: &str = include_str!("frames.wgsl");

pub const FRAMES_WORKGROUP: u32 = 64;
pub const GATHER_WGSL: &str = include_str!("gather.wgsl");
pub const GATHER_SPLIT_WGSL: &str = include_str!("gather_split.wgsl");
pub const GATHER_AXIS_WGSL: &str = include_str!("gather_axis.wgsl");
pub const GATHER_PACKED_WGSL: &str = include_str!("gather_packed.wgsl");
pub const ATTENTION_WGSL: &str = include_str!("attention.wgsl");
/// Banded (windowed) attention — the body [`attention_band_kernel`] prefixes with the tile
/// constants [`attention_band_form_at`] derives for the adapter's thread count. Not a standalone
/// module: it names `BM`, `C`, `DPER`, `THREADS` and `BK`, which the host declares, and writes its
/// staged tile as `%STAGE%`, which the host substitutes for `vec4<f16>` (16-bit operands, 32-bit
/// accumulation) or `vec4<f32>` (the fallback on an adapter without `Features::SHADER_F16`, the
/// `RLX_WGPU_ATTENTION_BAND_F32` baseline, and the windowed prompt pass, which replaces an f32
/// arrangement). Its `params.mask_kind` is the form it walks: `3` for the causal window
/// (`MaskKind::SlidingWindow`) and `5` for the two-sided band and the dense stand-in.
pub const ATTENTION_BAND_WGSL: &str = include_str!("attention_band.wgsl");
pub const ROPE_WGSL: &str = include_str!("rope.wgsl");
pub const EXPAND_WGSL: &str = include_str!("expand.wgsl");
pub const REVERSE_WGSL: &str = include_str!("reverse.wgsl");
/// On-device ONNX ND indexing (GatherND / GatherElements / ScatterElements / ScatterND + the
/// scatter prologue). Five entry points over one 3-binding layout: arena, `Params`, and the `meta`
/// shape/stride buffer.
pub const INDEXING_ND_WGSL: &str = include_str!("indexing_nd.wgsl");
pub const SCALED_LOWP_WGSL: &str = include_str!("scaled_lowp.wgsl");
pub const QUANT_I8_WGSL: &str = include_str!("quant_i8.wgsl");
pub const BATCH_NORM_INFERENCE_WGSL: &str =
    include_str!(concat!(env!("OUT_DIR"), "/batch_norm_inference.wgsl"));
pub const ARGMAX_WGSL: &str = include_str!("argmax.wgsl");
pub const POOL2D_WGSL: &str = include_str!("pool2d.wgsl");
pub const CONV2D_WGSL: &str = include_str!("conv2d.wgsl");
pub const CONV1D_TILED_WGSL: &str = include_str!("conv1d_tiled.wgsl");
pub const IM2COL2D_WGSL: &str = include_str!("im2col2d.wgsl");
pub const CONV1D_IMPLICIT_WGSL: &str = include_str!("conv1d_implicit.wgsl");
pub const POOL1D_WGSL: &str = include_str!("pool1d.wgsl");
pub const POOL3D_WGSL: &str = include_str!("pool3d.wgsl");
pub const CONV1D_WGSL: &str = include_str!("conv1d.wgsl");
pub const CONV3D_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/conv3d.wgsl"));
pub const CONV3D_CTILE_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/conv3d_ctile.wgsl"));
pub const CONV3D_CTILE_SPLIT_WGSL: &str =
    include_str!(concat!(env!("OUT_DIR"), "/conv3d_ctile_split.wgsl"));
/// The `Params` layout is shared with `copy.wgsl` so one Rust struct feeds both kernels; this
/// shader reads `n`/`in_off`/`out_off` and is only ever fed one row.
pub const COPY_TWO_WINDOW_WGSL: &str = r#"
struct Params { n: u32, in_off: u32, out_off: u32, _rows: u32, _in_stride: u32, _out_stride: u32, _p0: u32, _p1: u32, };
@group(0) @binding(0) var<storage, read_write> arena: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(64)
fn copy(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ngs: vec3<u32>) {
    let i = gid.x + gid.y * ngs.x * 64u;
    if (i >= params.n) { return; }
    dst[params.out_off + i] = arena[params.in_off + i];
}
"#;
pub const GROUP_NORM_SPLIT_WGSL: &str =
    include_str!(concat!(env!("OUT_DIR"), "/group_norm_split.wgsl"));
pub const CONV_TRANSPOSE3D_WGSL: &str = include_str!("conv_transpose3d.wgsl");
pub const CONV_TRANSPOSE2D_TILED_WGSL: &str = include_str!("conv_transpose2d_tiled.wgsl");

const TILED_TILE_U: u32 = 64;
const TILED_TILE_CO: u32 = 64;

pub(crate) fn conv_transpose2d_tiled_grid(w_out: u32, sw: u32, c_out: u32) -> [u32; 3] {
    [
        w_out.div_ceil(sw).div_ceil(TILED_TILE_U),
        c_out.div_ceil(TILED_TILE_CO),
        sw,
    ]
}

pub const AXIAL_ROPE2D_WGSL: &str = include_str!("axial_rope2d.wgsl");
pub const RESIZE_NEAREST2X_WGSL: &str = include_str!("resize_nearest2x.wgsl");
pub const ROUND_TO_FORMAT_WGSL: &str = include_str!("round_to_format.wgsl");
pub const DOUBLE_SINGLE_WGSL: &str = include_str!("double_single.wgsl");
pub const SCATTER_ADD_WGSL: &str = include_str!("scatter_add.wgsl");
pub const TOPK_WGSL: &str = include_str!("topk.wgsl");
pub const WELCH_PEAKS_GPU_WGSL: &str = include_str!("welch_peaks_gpu.wgsl");
pub const GROUPED_MATMUL_WGSL: &str = include_str!("grouped_matmul.wgsl");
/// The sample kernel's workgroup width. `sample.wgsl` spreads a one-row draw across it and the
/// dispatch is computed with it, so the two must be the same number — a shader wider than its
/// dispatch would leave part of the reduction unset.
pub const SAMPLE_LANES: u32 = 64;
pub const SAMPLE_STAGE: u32 = 2048;
pub const SAMPLE_WGSL: &str = include_str!("sample.wgsl");
pub const SELECTIVE_SCAN_WGSL: &str = include_str!("selective_scan.wgsl");
pub const GATED_DELTA_NET_WGSL: &str = include_str!("gated_delta_net.wgsl");
pub const MAMBA2_WGSL: &str = include_str!("mamba2.wgsl");
pub const GRU_WGSL: &str = include_str!("gru.wgsl");
pub const RNN_WGSL: &str = include_str!("rnn.wgsl");
pub const LSTM_WGSL: &str = include_str!("lstm.wgsl");
pub const DEQUANT_MATMUL_WGSL: &str = include_str!("dequant_matmul.wgsl");
pub const DEQUANT_MATMUL_MLX_WGSL: &str = include_str!("dequant_matmul_mlx.wgsl");
pub const DEQUANT_GGUF_WGSL: &str = include_str!("dequant_gguf.wgsl");
const GEMV_WIDE_MARKER: &str =
    "// >>> dequant_gemv_wide: subgroup-reduction arm (module split here)";

const fn marker_at(haystack: &[u8], needle: &[u8]) -> usize {
    let mut i = 0;
    while i + needle.len() <= haystack.len() {
        let mut j = 0;
        while j < needle.len() && haystack[i + j] == needle[j] {
            j += 1;
        }
        if j == needle.len() {
            return i;
        }
        i += 1;
    }
    panic!("dequant_gemv_gguf.wgsl: the `dequant_gemv_wide` marker is missing");
}

/// `dequant_gemv_gguf.wgsl` **up to** its subgroup section: the two shared-memory one-row entry
/// points (`dequant_gemv`, `dequant_gemv_tiled`). The cut is not cosmetic. wgpu refuses a shader
/// module that mentions a subgroup built-in on a device without `Features::SUBGROUP`, and those two
/// entry points are created on every device — so they are built from a module that does not contain
/// the wide arm at all.
pub const DEQUANT_GEMV_GGUF_WGSL: &str = {
    const FULL: &str = include_str!("dequant_gemv_gguf.wgsl");
    const AT: usize = marker_at(FULL.as_bytes(), GEMV_WIDE_MARKER.as_bytes());
    match std::str::from_utf8(FULL.as_bytes().split_at(AT).0) {
        Ok(shared) => shared,
        Err(_) => panic!("dequant_gemv_gguf.wgsl: the split is not on a char boundary"),
    }
};
pub const DEQUANT_GEMV_GGUF_WIDE_WGSL: &str = include_str!("dequant_gemv_gguf.wgsl");
const DEQUANT_GEMV_GGUF_F16_WGSL: &str = r#"// <<< dq_f16
fn dq_read_f16_pair(word: u32) -> vec2<f32> {
    return unpack2x16float(word);
}

fn dq_read_f16(rel: u32) -> f32 {
    return unpack2x16float(read_w(rel) | (read_w(rel + 1u) << 8u)).x;
}
// >>> dq_f16
"#;

const DQ_F16_MARKERS: (&str, &str) = ("// <<< dq_f16\n", "// >>> dq_f16\n");
const WIDE_COLS_MARKERS: (&str, &str) = ("// <<< wide_cols\n", "// >>> wide_cols\n");

fn marked_block(source: &str, (open, close): (&str, &str)) -> std::ops::Range<usize> {
    let start = source
        .find(open)
        .unwrap_or_else(|| panic!("the marker {open:?} is not in the source"))
        + open.len();
    let end = start
        + source[start..]
            .find(close)
            .unwrap_or_else(|| panic!("the marker {close:?} does not follow {open:?}"));
    start..end
}

fn splice_block(
    source: std::borrow::Cow<'static, str>,
    markers: (&str, &str),
    replacement: &str,
) -> std::borrow::Cow<'static, str> {
    let block = marked_block(&source, markers);
    if &source[block.clone()] == replacement {
        return source;
    }
    let mut spliced = String::with_capacity(source.len() + replacement.len());
    spliced.push_str(&source[..block.start]);
    spliced.push_str(replacement);
    spliced.push_str(&source[block.end..]);
    spliced.into()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum F16Decode {
    Software,
    Hardware,
}

pub(crate) fn gemv_gguf_source(wide: bool, f16: F16Decode) -> std::borrow::Cow<'static, str> {
    let base: std::borrow::Cow<'static, str> = if wide {
        DEQUANT_GEMV_GGUF_WIDE_WGSL.into()
    } else {
        DEQUANT_GEMV_GGUF_WGSL.into()
    };
    match f16 {
        F16Decode::Software => base,
        F16Decode::Hardware => {
            let hardware = &DEQUANT_GEMV_GGUF_F16_WGSL
                [marked_block(DEQUANT_GEMV_GGUF_F16_WGSL, DQ_F16_MARKERS)];
            splice_block(base, DQ_F16_MARKERS, hardware)
        }
    }
}

/// The f16 decode spelling this process's adapter admits, from
/// [`crate::device::shader_f16_in_f32_supported`]. The answer comes from the singleton, not the
/// caller's device (`Device` exposes no downlevel flags), on the crate's one-device-per-process
/// rule — the argument [`crate::device::device_queue`] makes.
fn adapter_f16() -> F16Decode {
    if crate::device::shader_f16_in_f32_supported() {
        F16Decode::Hardware
    } else {
        F16Decode::Software
    }
}

pub(crate) fn dequant_gemv_gguf_no_subgroup_wgsl() -> std::borrow::Cow<'static, str> {
    gemv_gguf_source(false, adapter_f16())
}

pub(crate) fn gemv_gguf_wide_source(
    cols_per_wg: u32,
    f16: F16Decode,
) -> std::borrow::Cow<'static, str> {
    let declaration = format!("const WIDE_COLS: u32 = {cols_per_wg}u;\n");
    splice_block(gemv_gguf_source(true, f16), WIDE_COLS_MARKERS, &declaration)
}

pub(crate) fn dequant_gemv_gguf_wide_wgsl(cols_per_wg: u32) -> std::borrow::Cow<'static, str> {
    gemv_gguf_wide_source(cols_per_wg, adapter_f16())
}

/// The shader that reads the adapter's real subgroup width and how many of them one 128-invocation
/// workgroup (the wide arm's width) holds. The workgroup is 128 invocations — the wide arm's own
/// width — because `num_subgroups` counts the subgroups *in a workgroup*: at one invocation it
/// would read 1 on every device and measure nothing.
pub const GGUF_SUBGROUP_PROBE_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> probe: array<u32>;

@compute @workgroup_size(128)
fn gemv_subgroup_probe(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_size) sg: u32,
    @builtin(num_subgroups) n: u32,
) {
    if (lid.x == 0u) {
        probe[0] = sg;
        probe[1] = n;
    }
}
"#;
pub const DEQUANT_GEMM_Q1_0_WGSL: &str = include_str!("dequant_gemm_q1_0.wgsl");
pub const DEQUANT_GEMM_GGUF_WGSL: &str = include_str!("dequant_gemm_gguf.wgsl");
pub const DEQUANT_GEMM_COOP_GGUF_WGSL: &str = include_str!("dequant_gemm_coop_gguf.wgsl");
pub const FUSED_RESIDUAL_LN_WGSL: &str = include_str!("fused_residual_ln.wgsl");
pub const FUSED_RESIDUAL_LN_TEE_VEC4_WGSL: &str = include_str!("fused_residual_ln_tee_vec4.wgsl");
pub const FUSED_RESIDUAL_LN_TEE_WGSL: &str = include_str!("fused_residual_ln_tee.wgsl");
pub const FUSED_RESIDUAL_RMS_NORM_WGSL: &str = include_str!("fused_residual_rms_norm.wgsl");
pub const ADA_LAYER_NORM_WGSL: &str = include_str!("ada_layer_norm.wgsl");
pub const GATED_RESIDUAL_WGSL: &str = include_str!("gated_residual.wgsl");
pub const MATMUL_QKV_WGSL: &str = include_str!("matmul_qkv.wgsl");
pub const MATMUL_QKV_COOP_F32_WGSL: &str = include_str!("matmul_qkv_coop_f32.wgsl");
pub const SNAKE_BETA_WGSL: &str = include_str!("snake_beta.wgsl");
/// Columns one `snake_beta.wgsl` workgroup covers, and so the width the run's dispatch divides a
/// row by. It must be the shader's own `@workgroup_size`; the unit test below holds the two to each
/// other.
pub const SNAKE_BETA_WG: u32 = 256;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MatmulParams {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub c_off: u32,
    pub batch: u32,
    pub a_batch_stride: u32,
    pub b_batch_stride: u32,
    pub c_batch_stride: u32,
    pub has_bias: u32,
    pub bias_off: u32,
    pub act_id: u32, // 0xFFFF = no activation
    pub _pad0: u32,
    /// C's row stride, in f32 elements.
    pub c_ld: u32,
    pub _pad2: u32,
}

/// One fused DAC snake, `y = x + beta·sin²(alpha·x)` — see `snake_beta.wgsl`. Eight words, so the
/// uniform struct is 16-byte aligned.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SnakeBetaParams {
    pub outer: u32,
    pub inner: u32,
    pub x_off: u32,
    pub alpha_off: u32,
    pub beta_off: u32,
    pub bias_off: u32,
    pub out_off: u32,
    pub has_bias: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BinaryParams {
    pub n: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub c_off: u32,
    pub op: u32,
    pub a_rep: u32,
    pub a_len: u32,
    pub b_rep: u32,
    pub b_len: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct UnaryParams {
    pub n: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub op: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct WhereParams {
    pub n: u32,
    pub cond_off: u32,
    pub x_off: u32,
    pub y_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FmaParams {
    pub n: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub c_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

#[repr(C)]
pub struct ReduceParams {
    pub outer: u32,
    pub reduce_dim: u32,
    pub inner: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub op: u32,
    pub _p0: u32,
    pub _p1: u32,
}

unsafe impl Pod for ReduceParams {}
unsafe impl Zeroable for ReduceParams {}
impl Copy for ReduceParams {}
impl Clone for ReduceParams {
    fn clone(&self) -> Self {
        *self
    }
}

impl std::fmt::Debug for ReduceParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ReduceParams {{ outer: {}, reduce_dim: {}, inner: {}, op: {} }}",
            self.outer, self.reduce_dim, self.inner, self.op
        )
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SoftmaxParams {
    pub outer: u32,
    pub inner: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
}

/// Layout for `attention_mask` — the many-row attention route's masked scale. 64 bytes: the 14
/// fields the pass reads, padded to 16 `u32`. Its own struct rather than the fused entry's
/// `Params`: that one is 36 `u32` of Q/K/V/output offsets and per-tensor strides this pass reads
/// none of, and it has no field for the score matrix the pass scales in place.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct AttentionMaskParams {
    pub rows: u32,
    pub cols: u32,
    pub seq_q: u32,
    pub heads: u32,
    pub scale_bits: u32,
    /// 0=None, 1=Causal, 2=Custom(binary), 3=SlidingWindow, 4=Bias(additive), 5=two-sided band
    /// (`MaskKind::Window`, and the id a dense square step takes when `plan_attention` routes it
    /// through the band kernel with `window` at the key extent). This pass reads 3 as the
    /// sliding-window kind; 5 is never read by it.
    pub mask_kind: u32,
    pub window: u32,
    pub scores_off: u32,
    pub mask_off: u32,
    pub mask_batch_stride: u32,
    pub mask_head_stride: u32,
    pub seq_q_stride: u32,
    pub seq_k_stride: u32,
    pub logit_softcap_bits: u32,
    pub _p1: u32,
    pub _p2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ResizeNearest2xParams {
    pub n_total: u32,
    pub planes: u32,
    pub h: u32,
    pub w: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct AxialRope2dParams {
    pub batch: u32,
    pub seq: u32,
    pub hidden: u32,
    pub end_x: u32,
    pub end_y: u32,
    pub head_dim: u32,
    pub num_heads: u32,
    pub repeat_factor: u32,
    pub theta: f32,
    pub in_off: u32,
    pub out_off: u32,
    pub n_total: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default)]
pub struct DoubleSingleParams {
    pub len: u32,
    pub rank: u32,
    pub op: u32,
    pub k: u32,
    pub m: u32,
    pub n: u32,
    pub a_batch: u32,
    pub b_batch: u32,
    pub red_len: u32,
    pub kept_rank: u32,
    pub red_rank: u32,
    pub kind: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub out_off: u32,
    pub _pad: u32,
    pub d0: [u32; 8],
    pub s0: [u32; 8],
    pub s1: [u32; 8],
    pub d1: [u32; 8],
    pub s2: [u32; 8],
}

impl DoubleSingleParams {
    pub fn from_plan(
        op: &mahbot_rlx_ir::double_single::DfOp,
        plan: &mahbot_rlx_ir::double_single::DfPlan,
    ) -> Self {
        use mahbot_rlx_ir::double_single::DfPlan;
        let mut p = Self::default();
        match plan {
            DfPlan::Elementwise {
                len,
                rank,
                out_dims,
                a_strides,
                b_strides,
            } => {
                p.kind = 0;
                p.len = *len as u32;
                p.rank = *rank as u32;
                p.op = op.code();
                p.d0 = *out_dims;
                p.s0 = *a_strides;
                p.s1 = *b_strides;
            }
            DfPlan::MatMul {
                batch,
                m,
                k,
                n,
                a_batch,
                b_batch,
            } => {
                p.kind = 1;
                p.len = (batch * m * n) as u32;
                p.m = *m as u32;
                p.k = *k as u32;
                p.n = *n as u32;
                p.a_batch = *a_batch as u32;
                p.b_batch = *b_batch as u32;
            }
            DfPlan::Sum {
                out_len,
                red_len,
                kept_rank,
                kept_dims,
                kept_strides,
                red_rank,
                red_dims,
                red_strides,
            } => {
                p.kind = 2;
                p.op = op.code();
                p.len = *out_len as u32;
                p.red_len = *red_len as u32;
                p.kept_rank = *kept_rank as u32;
                p.red_rank = *red_rank as u32;
                p.d0 = *kept_dims;
                p.s0 = *kept_strides;
                p.d1 = *red_dims;
                p.s2 = *red_strides;
            }
        }
        p
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RoundToFormatParams {
    pub n: u32,
    pub last_dim: u32,
    pub block: u32,
    pub mode: u32,
    pub man_bits: i32,
    pub emin: i32,
    pub emax: i32,
    pub max_normal: f32,
    pub in_off: u32,
    pub amax_off: u32,
    pub out_off: u32,
    pub _pad: u32,
}

impl RoundToFormatParams {
    pub fn threads(&self, n: u32) -> u32 {
        if self.mode >= 2 {
            let ld = self.last_dim.max(1);
            (n / ld) * ld.div_ceil(self.block.max(1))
        } else {
            n
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GroupNormParams {
    pub groups_total: u32,
    pub group_elems: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub gamma_off: u32,
    pub beta_off: u32,
    pub eps_bits: u32,
    pub num_groups: u32,
    pub c: u32,
    pub hw: u32,
    pub act: u32,
    pub chunks: u32,
    pub split: u32,
    pub half: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LayerNorm2dParams {
    pub positions: u32,
    pub c: u32,
    pub hw: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub gamma_off: u32,
    pub beta_off: u32,
    pub eps_bits: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LayerNormParams {
    pub outer: u32,
    pub inner: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub gamma_off: u32,
    pub beta_off: u32,
    pub eps_bits: u32, // bitcast::<u32>(eps)
    pub op: u32,       // 0=LayerNorm, 1=RmsNorm
    pub vec4: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct NormRopeParams {
    pub seq: u32,
    pub heads_a: u32,
    pub heads_b: u32,
    pub inner: u32,
    pub cos_row_stride: u32,
    pub eps_bits: u32,
    pub copy_in: u32,
    pub copy_out: u32,
    pub copy_len: u32,
    pub in_a: u32,
    pub out_a: u32,
    pub gamma_a: u32,
    pub beta_a: u32,
    pub in_b: u32,
    pub out_b: u32,
    pub gamma_b: u32,
    pub beta_b: u32,
    pub cos_off: u32,
    pub sin_off: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CumsumParams {
    pub outer: u32,
    pub inner: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub exclusive: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CumScanParams {
    pub outer: u32,
    pub inner: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub exclusive: u32,
    pub is_max: u32,
    pub _p0: u32,
    pub _p1: u32,
}

/// PLAN L2 — interpreted N-ary element-wise region. Fixed cap at 32 steps + 16 inputs (ample for
/// chains rlx produces). 12 padding bytes after `scalar_input_mask` align the next array on WGSL's
/// 16-byte uniform alignment boundary.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ElementwiseRegionParams {
    pub len: u32,
    pub num_inputs: u32,
    pub num_steps: u32,
    pub dst_off: u32,
    pub input_offs: [u32; 16],
    pub chain: [u32; 128], // 32 steps * 4 u32s
    pub scalar_input_mask: u32,
    pub prologue: u32,
    pub out_n: u32,
    pub out_c: u32,
    pub out_h: u32,
    pub out_w: u32,
    pub prologue_input: u32,
    pub input_modulus: [u32; 16],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BatchElementwiseRegionParams {
    pub slice_len: u32,
    pub num_batch: u32,
    pub num_steps: u32,
    pub base_dst_off: u32,
    pub slice_elems: u32,
    pub batch_input_offs: [u32; 64],
    pub chain: [u32; 128],
    pub scalar_input_mask: u32,
    pub input_modulus: [u32; 16],
}

/// Layout for a numeric `Op::Cast` (`cast.wgsl`). 32 bytes. `lo_bits`/`hi_bits` are f32-as-u32
/// clamp bounds.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CastParams {
    pub n: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub mode: u32,
    pub lo_bits: u32,
    pub hi_bits: u32,
    pub _p0: u32,
    pub _p1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ComplexCastParams {
    pub n: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub mode: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BinaryC64Params {
    pub n: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub c_off: u32,
    pub op: u32,
    pub n_a: u32,
    pub n_b: u32,
    pub _p0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ComplexWirtingerParams {
    pub n: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub c_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FftButterflyStageParams {
    pub batch: u32,
    pub n_fft: u32,
    pub stage: u32,
    pub half: u32,
    pub state_off: u32,
    pub out_off: u32,
    pub gate_off: u32,
    pub rev_off: u32,
    pub tw_re_off: u32,
    pub tw_im_off: u32,
    pub _p0: u32,
    pub _p1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CopyParams {
    pub n: u32,
    pub in_off: u32,
    pub out_off: u32,
    /// 1 for a single contiguous copy.
    pub rows: u32,
    /// f32 words between rows.
    pub in_stride: u32,
    pub out_stride: u32,
    pub _p0: u32,
    pub _p1: u32,
}

/// `kv_pack.wgsl`'s uniform. The two widths the kernel divides by are literals in its source, so this
/// carries only where the row starts and ends.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct KvPackParams {
    /// First element of the f32 rows, in the source slot's own units.
    pub src_off: u32,
    /// First byte of the packed rows, in the destination slot's.
    pub dst_off: u32,
    /// Blocks in one row: `kv_heads * head_dim / block`.
    pub total: u32,
    /// Rows the invocation set packs.
    pub rows: u32,
}

/// Uniform layout for the packed → f32 unpack (`kv_unpack.wgsl`). 32 bytes. `src_off` is a byte
/// offset and `dst_off` an f32 element offset, both from the bound window's base.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct KvUnpackParams {
    pub src_off: u32,
    pub dst_off: u32,
    pub total: u32,
    pub row_bytes: u32,
    pub row_elems: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

/// Uniform layout for the slab → arena move (`copy_from_slab.wgsl`). 16 bytes. The offsets are f32
/// words from each bound window's 256 B-aligned base.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CopyFromSlabParams {
    pub n: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub _p0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RngParams {
    pub n: u32,
    pub out_off: u32,
    pub a: f32,
    pub b: f32,
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub _p0: u32,
    pub _p1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FusedSwiGLUParams {
    pub n_half: u32,
    pub outer: u32,
    pub gate_first: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FusedConvBiasActParams {
    pub n: u32,
    pub c_in: u32,
    pub c_out: u32,
    pub h: u32,
    pub w: u32,
    pub h_out: u32,
    pub w_out: u32,
    pub kh: u32,
    pub kw: u32,
    pub sh: u32,
    pub sw: u32,
    pub ph: u32,
    pub pw: u32,
    pub dh: u32,
    pub dw: u32,
    pub groups: u32,
    pub in_off: u32,
    pub w_off: u32,
    pub out_off: u32,
    pub has_bias: u32,
    pub bias_off: u32,
    pub act_id: u32,
    pub has_residual: u32,
    pub residual_off: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct TransposeParams {
    pub rank: u32,
    pub out_total: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub bucket_outermost: u32,
    pub out_dim_0: u32,
    pub mode: u32,
    pub grid_y: u32,
    pub grid_z: u32,
    pub inner: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct NarrowConcatParams {
    pub total: u32, // total elements (output for narrow, input for concat)
    pub outer: u32,
    pub inner: u32,
    pub axis_in_size: u32,
    pub axis_out_size: u32,
    pub start: u32,
    pub in_off: u32,
    pub out_off: u32,
    /// `1` selects the `*_vec4` kernel (one 16 B vector per thread). Set only when `inner % 4 == 0` and
    /// both offsets are 16 B aligned — see `concat_vec4.wgsl` / `narrow_vec4.wgsl` and `vec4_move_ok`.
    pub vec4: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct NarrowSplitParams {
    pub src: u32,
    pub total: u32,
    pub end0: u32,
    pub end1: u32,
    pub dst0: u32,
    pub dst1: u32,
    pub dst2: u32,
    pub count: u32,
}

pub const CONCAT_MANY_MAX: usize = 16;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ConcatManyParams {
    pub inner: u32,
    pub out_off: u32,
    pub count: u32,
    /// Pads `ins` to its `vec4` stride; the struct is 272 B, the size the shader declares.
    pub _pad: u32,
    /// `(in_off, axis_len, start)` per input, in output order. `.w` is the `vec4` stride's spare lane.
    pub ins: [[u32; 4]; CONCAT_MANY_MAX],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FramesParams {
    pub src_off: u32,
    pub dst_off: u32,
    pub t: u32,
    /// The source's leading-dims product, which the destination keeps as its middle axis — and `1` in
    /// every schedule this fold emits: a source with rows of its own keeps its per-frame steps instead
    /// (`detect_frames_pattern`), because the mode the step scales trims a row axis.
    pub outer: u32,
    pub frame_len: u32,
    pub hop: u32,
    pub total: u32,
    /// Uniform stride padding, as in this crate's other param structs.
    pub _p0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GatherParams {
    pub n_out: u32,
    pub n_idx: u32,
    pub dim: u32,
    pub vocab: u32,
    pub in_off: u32,
    pub idx_off: u32,
    pub out_off: u32,
    pub idx_bias: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GatherAxisParams {
    pub total: u32,
    pub outer: u32,
    pub axis_dim: u32,
    pub num_idx: u32,
    pub trailing: u32,
    pub table_off: u32,
    pub idx_off: u32,
    pub out_off: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GatherPackedParams {
    pub n_idx: u32,
    pub cols: u32,
    /// Table rows, for clamping an out-of-range index.
    pub rows: u32,
    pub blocks_per_row: u32,
    pub tbl_byte_off: u32,
    pub idx_off: u32,
    pub out_off: u32,
    pub idx_bias: f32,
}

/// Layout for fused SDPA. Per-tensor (Q, K, V, output) strides are passed explicitly so the kernel
/// can read either canonical [B, H, S, D] or transposed [B, S, H, D] without inserting upstream
/// Transpose dispatches.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct AttentionParams {
    pub batch: u32,
    pub heads: u32,
    pub seq_q: u32,
    pub seq_k: u32,
    pub head_dim: u32,
    pub q_off: u32,
    pub k_off: u32,
    pub v_off: u32,
    pub out_off: u32,
    pub mask_off: u32,
    /// 0=None, 1=Causal, 2=Custom, 3=SlidingWindow, 4=Bias, 5=two-sided band. The fused entry reads
    /// 3 as the sliding-window kind; the band entry reads it as its causal-window form.
    pub mask_kind: u32,
    pub scale_bits: u32,
    pub window: u32,
    /// MASK address strides. Mask address math (per-element): addr = mask_off + b * mask_batch_stride +
    /// h * mask_head_stride + qi * seq_q_stride (per-query stride) + s * seq_k_stride (per-key stride)
    /// Setting some strides to 0 lets the kernel read a *broadcast* mask without materializing the
    /// broadcast. e.g.
    pub seq_q_stride: u32,
    pub seq_k_stride: u32,
    pub mask_batch_stride: u32,
    pub mask_head_stride: u32,
    pub kv_heads: u32,
    pub v_head_dim: u32,
    pub logit_softcap_bits: u32,

    // Q stride triple (in f32 elements). For [B, H, S, D]: q_batch_stride = H·S·D, q_head_stride =
    // S·D, q_seq_stride = D For [B, S, H, D]: q_batch_stride = S·H·D, q_head_stride = D, q_seq_stride
    // = H·D
    pub q_batch_stride: u32,
    pub q_head_stride: u32,
    pub q_seq_stride: u32,
    /// Key-range splits this step runs as: 1 (the default) is one workgroup per (batch, head), `n` is
    /// `n` workgroups over disjoint key ranges plus one merge dispatch. Never 0 — the lowerer writes
    /// `attention_route::attention_decode_key_splits`'s return, which is 1 or more — and read only by
    /// the decode entry and its merge.
    pub splits: u32,

    pub k_batch_stride: u32,
    pub k_head_stride: u32,
    pub k_seq_stride: u32,
    pub skip_masked: u32,

    pub v_batch_stride: u32,
    pub v_head_stride: u32,
    pub v_seq_stride: u32,
    pub _pad_v: u32,

    pub o_batch_stride: u32,
    pub o_head_stride: u32,
    pub o_seq_stride: u32,
    pub _pad_o: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RopeParams {
    pub n_total: u32,
    pub seq: u32,
    pub head_dim: u32,
    pub half: u32,
    pub in_off: u32,
    pub cos_off: u32,
    pub sin_off: u32,
    pub out_off: u32,
    pub last_dim: u32,
    /// PLAN L1 — set at compile time. Together with `seq_stride`, lets the WGSL kernel decompose
    /// iteration index into `(bi, si, d)` while indexing into the underlying full-extent buffer.
    pub batch: u32,
    pub seq_stride: u32,
    pub style: u32,
    pub rot_half: u32,
    /// Elements per row of the cos/sin tables — the table's OWN last dimension
    /// (`mahbot_rlx_ir::shape::rope_table_stride`), which is not `rot_half`.
    pub cos_row_stride: u32,
}

/// Layout for Expand. Mirrors TransposeParams (rank, total, offsets); per-axis dims/strides ride in
/// the meta storage buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ExpandParams {
    pub rank: u32,
    pub out_total: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub bucket_outermost: u32,
    pub out_dim_0: u32,
    pub _p2: u32,
    pub _p3: u32,
}

/// Layout for Reverse. Mirrors the WGSL `Params`; per-axis dims/strides/flags ride in the meta
/// storage buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ReverseParams {
    pub rank: u32,
    pub total: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub scale_leading: u32,
    pub dim_0: u32,
    pub _p0: u32,
    pub _p1: u32,
}

/// Layout for the two `quant_i8.wgsl` entry points. `affine` is `vec4`-strided on purpose: a scalar
/// array in a WGSL *uniform* buffer has a 16-byte stride, so a tightly packed host-side table would
/// be read from the wrong offsets.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct QuantI8Params {
    pub n: u32,
    pub chan_dim: u32,
    pub inner: u32,
    pub a_off: u32,
    pub out_off: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
    pub affine: [u32; 24],
}

pub const QUANT_I8_MAX_CHAN: usize = 12;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BatchNormInferenceParams {
    pub n: u32,
    pub channels: u32,
    pub eps: f32,
    pub src_off: u32,
    pub gamma_off: u32,
    pub beta_off: u32,
    pub mean_off: u32,
    pub var_off: u32,
    pub dst_off: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ScaledLowpParams {
    pub a_byte_off: u32,
    pub b_byte_off: u32,
    pub a_scale_byte_off: u32,
    pub b_scale_byte_off: u32,
    pub out_off: u32,
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub rows: u32,
    pub cols: u32,
    pub a_fmt: u32,
    pub b_fmt: u32,
    pub scale_mode: u32,
    pub block: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct IndexingNdParams {
    pub n: u32,
    pub data_off: u32,
    pub idx_off: u32,
    pub upd_off: u32,
    pub dst_off: u32,
    pub dst_len: u32,
    pub rank: u32,
    pub axis: u32,
    /// GatherElements wrap/clamp bound.
    pub axis_dim: i32,
    pub k: u32,
    pub slice: u32,
    pub tuples_per_batch: u32,
    pub batch_stride: u32,
    /// Always 0 on wgpu — the WGSL scatters are overwrite-only because core WGSL has no f32 atomics.
    pub reduction: u32,
    pub src_len: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ArgmaxParams {
    pub outer: u32,
    pub inner: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Pool2dParams {
    pub n: u32,
    pub c: u32,
    pub h: u32,
    pub w: u32,
    pub h_out: u32,
    pub w_out: u32,
    pub kh: u32,
    pub kw: u32,
    pub sh: u32,
    pub sw: u32,
    pub ph: u32,
    pub pw: u32,
    pub op: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Conv2dParams {
    pub n: u32,
    pub c_in: u32,
    pub c_out: u32,
    pub h: u32,
    pub w: u32,
    pub h_out: u32,
    pub w_out: u32,
    pub kh: u32,
    pub kw: u32,
    pub sh: u32,
    pub sw: u32,
    pub ph: u32,
    pub pw: u32,
    pub dh: u32,
    pub dw: u32,
    pub groups: u32,
    pub in_off: u32,
    pub w_off: u32,
    pub out_off: u32,
}

/// Layout for GPU im2col (NCHW, groups==1, one panel per image). 80 bytes (20 u32). One dispatch
/// writes one *chunk* of a conv's `col[k_total, spatial]` panel — the panel cut over the output's
/// spatial axis (`ConvColPanel`) — so `cols` is both the chunk's column count and the panel's row
/// stride, and `s0` is the chunk's first output column.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Im2Col2dParams {
    pub c_in: u32,
    pub h: u32,
    pub w: u32,
    pub h_out: u32,
    pub w_out: u32,
    pub kh: u32,
    pub kw: u32,
    pub sh: u32,
    pub sw: u32,
    pub ph: u32,
    pub pw: u32,
    pub dh: u32,
    pub dw: u32,
    pub in_off: u32,
    pub col_off: u32,
    pub k_total: u32,
    pub cols: u32,
    pub s0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Pool1dParams {
    pub n: u32,
    pub c: u32,
    pub l: u32,
    pub l_out: u32,
    pub kl: u32,
    pub sl: u32,
    pub pl: u32,
    pub op: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
    pub _p4: u32,
    pub _p5: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Pool3dParams {
    pub n: u32,
    pub c: u32,
    pub d: u32,
    pub h: u32,
    pub w: u32,
    pub d_out: u32,
    pub h_out: u32,
    pub w_out: u32,
    pub kd: u32,
    pub kh: u32,
    pub kw: u32,
    pub sd: u32,
    pub sh: u32,
    pub sw: u32,
    pub pd: u32,
    pub ph: u32,
    pub pw: u32,
    pub op: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Conv1dParams {
    pub n: u32,
    pub c_in: u32,
    pub c_out: u32,
    pub l: u32,
    pub l_out: u32,
    pub kl: u32,
    pub sl: u32,
    pub pl: u32,
    pub dl: u32,
    pub groups: u32,
    pub in_off: u32,
    pub w_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DequantGgufParams {
    pub w_byte_off: u32,
    pub dst_f32_off: u32,
    pub scheme_id: u32,
    pub num_blocks: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq, Eq, Hash)]
pub struct DequantGemvGgufParams {
    pub k: u32,
    pub n: u32,
    pub scheme_id: u32,
    pub x_f32_off: u32,
    pub w_byte_off: u32,
    pub out_f32_off: u32,
    /// Padding to the 32 bytes a WGSL uniform struct of eight words occupies (its alignment is 16), so
    /// the record written and the record read agree.
    pub _p0: u32,
    pub _p1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DequantGemmQ10Params {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub x_f32_off: u32,
    pub w_byte_off: u32,
    pub out_f32_off: u32,
    pub _p0: u32,
    pub _p1: u32,
}

/// Layout for the fused multi-row K-quant GEMM (`dequant_gemm_gguf.wgsl`). 32 bytes. `_p1` is
/// padding: a uniform binding size must be a multiple of 16 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq, Eq, Hash)]
pub struct DequantGemmGgufParams {
    pub m: u32,
    pub k: u32,
    pub ncols: u32,
    pub x_vec4_off: u32,
    pub w_byte_off: u32,
    pub split: u32,
    pub tail_row: u32,
    pub _p1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DequantMatmulParams {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub block_size: u32,
    pub scheme_id: u32,
    pub x_off: u32,
    pub w_off: u32,
    pub scale_off: u32,
    pub zp_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DequantMatmulMlxParams {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub kind: u32,
    pub bits: u32,
    pub group_size: u32,
    pub x_byte_off: u32,
    pub w_byte_off: u32,
    pub scale_byte_off: u32,
    pub zp_byte_off: u32,
    pub out_byte_off: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FusedResidualLnTeeParams {
    pub outer: u32,
    pub inner: u32,
    pub in_off: u32,
    pub residual_off: u32,
    pub bias_off: u32,
    pub gamma_off: u32,
    pub beta_off: u32,
    pub sum_off: u32,
    pub ln_out_off: u32,
    pub eps_bits: u32,
    pub has_bias: u32,
    /// 1 = RMS norm (scale by 1/rms, no mean subtraction), 0 = layer norm. Uses what used to be pad:
    /// the two norms share this kernel because they share the (multi-consumer Add -> norm) shape, and
    /// only the final scaling differs.
    pub is_rms: u32,
    pub vec4: u32,
}

/// Layout for matmul_qkv (split-write QKV matmul). 64 bytes (16 u32s); WebGPU uniform-buffer
/// 16-byte alignment OK.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MatmulQkvParams {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub q_off: u32,
    pub k_off: u32,
    pub v_off: u32,
    pub head_width: u32,
    pub has_bias: u32,
    pub bias_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
    pub _p4: u32,
}

/// `matmul_coop_f32_strided` uniform: All offsets / strides are f32 elements, offsets relative to
/// the bind window. 80 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MatmulStridedParams {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub batch: u32,
    pub b2: u32,
    pub c_off: u32,
    pub c_s0: u32,
    pub c_s1: u32,
    pub a_off: u32,
    pub a_s0: u32,
    pub a_s1: u32,
    pub a_sr: u32,
    pub a_sc: u32,
    pub b_off: u32,
    pub b_s0: u32,
    pub b_s1: u32,
    pub b_sr: u32,
    pub b_sc: u32,
    pub c_sr: u32,
    pub c_sc: u32,
}

pub type FusedResidualRmsNormParams = FusedResidualLnParams;

/// Layout for AdaLayerNorm. 112 bytes (28 u32s). Prefixed by 8 scalar u32s (32 bytes) so the vec4
/// array is naturally 16-byte aligned — no implicit WGSL padding.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct AdaLayerNormParams {
    pub outer: u32,
    pub inner: u32,
    pub in_off: u32,
    pub scale_off: u32,
    pub shift_off: u32,
    pub out_off: u32,
    pub eps_bits: u32,
    pub layer_norm: u32,
    pub lead_pack: [u32; 20],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GatedResidualParams {
    pub outer: u32,
    pub inner: u32,
    pub x_off: u32,
    pub y_off: u32,
    pub gate_off: u32,
    pub out_off: u32,
    pub _pre0: u32,
    pub _pre1: u32,
    pub lead_pack: [u32; 20],
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
    pub _pad3: u32,
}

#[inline]
pub fn lead_pack_uniform(src: [u32; 17]) -> [u32; 20] {
    let mut out = [0u32; 20];
    out[..17].copy_from_slice(&src);
    out
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FusedResidualLnParams {
    pub outer: u32,
    pub inner: u32,
    pub in_off: u32,
    pub residual_off: u32,
    pub bias_off: u32,
    pub gamma_off: u32,
    pub beta_off: u32,
    pub out_off: u32,
    pub eps_bits: u32,
    pub has_bias: u32,
    pub _p0: u32,
    pub _p1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Mamba2Params {
    pub batch: u32,
    pub seq: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub state_size: u32,
    pub x_off: u32,
    pub dt_off: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub c_off: u32,
    pub out_off: u32,
    pub seq_stride: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
    pub _p4: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GruParams {
    pub batch: u32,
    pub seq: u32,
    pub input_size: u32,
    pub hidden: u32,
    pub x_off: u32,
    pub wih_off: u32,
    pub whh_off: u32,
    pub bih_off: u32,
    pub bhh_off: u32,
    pub out_off: u32,
    pub seq_stride: u32,
    pub h0_off: u32,
    pub out_width: u32,
    pub dir_off: u32,
    pub reverse: u32,
    pub _p5: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RnnParams {
    pub batch: u32,
    pub seq: u32,
    pub input_size: u32,
    pub hidden: u32,
    pub x_off: u32,
    pub wih_off: u32,
    pub whh_off: u32,
    pub bias_off: u32,
    pub out_off: u32,
    pub seq_stride: u32,
    pub relu: u32,
    pub h0_off: u32,
    pub out_width: u32,
    pub dir_off: u32,
    pub reverse: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LstmParams {
    pub batch: u32,
    pub seq: u32,
    pub input_size: u32,
    pub hidden: u32,
    pub x_off: u32,
    pub wih_off: u32,
    pub whh_off: u32,
    pub bias_off: u32,
    pub out_off: u32,
    pub seq_stride: u32,
    pub h0_off: u32,
    pub c0_off: u32,
    pub out_width: u32,
    pub dir_off: u32,
    pub reverse: u32,
    /// 1 → write the final `hn`/`cn` back into `h0_off`/`c0_off` in place. Explicit rather than
    /// inferred from `h0_off != 0`, because arena offset 0 is a legal placement for the state tensor.
    pub carry: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SelectiveScanParams {
    pub batch: u32,
    pub seq: u32,
    pub hidden: u32,
    pub state_size: u32,
    pub x_off: u32,
    pub delta_off: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub c_off: u32,
    pub out_off: u32,
    /// PLAN L1 — full-extent seq stride for per-batch offset math.
    pub seq_stride: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
    pub _p4: u32,
    pub _p5: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GatedDeltaNetParams {
    pub batch: u32,
    pub seq: u32,
    pub heads: u32,
    pub state_size: u32,
    pub q_off: u32,
    pub k_off: u32,
    pub v_off: u32,
    pub g_off: u32,
    pub beta_off: u32,
    pub state_off: u32,
    pub out_off: u32,
    pub use_carry: u32,
    /// PLAN L1 — full-extent seq stride for per-batch offset math.
    pub seq_stride: u32,
    pub gate_per_channel: u32,
    pub _p2: u32,
    pub _p3: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SampleParams {
    pub outer: u32,
    pub inner: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub top_k: u32,
    pub top_p_bits: u32,
    pub temp_bits: u32,
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub scratch_off: u32,
    pub _p1: u32,
    pub _p2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GroupedMatmulParams {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub num_experts: u32,
    pub in_off: u32,
    pub w_off: u32,
    pub idx_off: u32,
    pub out_off: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct TopKParams {
    pub outer: u32,
    pub inner: u32,
    pub k: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct WelchPeaksGpuParams {
    pub spec_off: u32,
    pub dst_off: u32,
    pub welch_batch: u32,
    pub n_fft: u32,
    pub n_segments: u32,
    pub k: u32,
    pub n_bins: u32,
    pub _p0: u32,
    pub _p1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ScatterAddParams {
    pub op: u32, // 0 = zero phase, 1 = accumulate phase
    pub out_off: u32,
    pub upd_off: u32,
    pub idx_off: u32,
    pub out_total: u32,
    pub num_updates: u32,
    pub trailing: u32,
    pub out_dim: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Conv3dParams {
    pub n: u32,
    pub c_in: u32,
    pub c_out: u32,
    pub d: u32,
    pub h: u32,
    pub w: u32,
    pub d_out: u32,
    pub h_out: u32,
    pub w_out: u32,
    pub kd: u32,
    pub kh: u32,
    pub kw: u32,
    pub sd: u32,
    pub sh: u32,
    pub sw: u32,
    pub pd: u32,
    pub ph: u32,
    pub pw: u32,
    pub dd: u32,
    pub dh: u32,
    pub dw: u32,
    pub groups: u32,
    pub in_off: u32,
    pub w_off: u32,
    pub out_off: u32,
    pub bias_off: u32,
    pub has_bias: u32,
    pub act: u32,
    pub alpha: u32,
    pub split: u32,
    pub half: u32,
    pub res_max: u32,
    pub res_off: u32,
}

impl Conv3dParams {
    pub fn is_k3(&self) -> bool {
        (self.kd, self.kh, self.kw) == (1, 3, 3)
            && (self.sd, self.sh, self.sw) == (1, 1, 1)
            && (self.dd, self.dh, self.dw) == (1, 1, 1)
            && (self.pd, self.ph, self.pw) == (0, 1, 1)
            && self.groups <= 1
            && self.c_out > 4
    }
}

pub struct Kernel {
    pub pipeline: wgpu::ComputePipeline,
    pub bgl: wgpu::BindGroupLayout,
}

pub(crate) fn dump_wgsl(label: &str, wgsl: &str) {
    if let Some(dir) = mahbot_rlx_ir::env::var_os("RLX_WGPU_DUMP_WGSL") {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        wgsl.hash(&mut h);
        let path = std::path::Path::new(&dir).join(format!("{:016x}.wgsl", h.finish()));
        if !path.exists() {
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::fs::write(&path, format!("// {label}\n{wgsl}"));
        }
    }
}

pub(crate) fn with_numeric_helpers(wgsl: &str) -> std::borrow::Cow<'_, str> {
    with_numeric_helpers_as(wgsl, crate::device::fast_math())
}

fn with_numeric_helpers_as(wgsl: &str, fast_math: bool) -> std::borrow::Cow<'_, str> {
    let (exact, fast) = (
        mahbot_rlxsl::exact::wgsl_numeric_helpers(),
        mahbot_rlxsl::exact::wgsl_fast_numeric_helpers(),
    );
    if wgsl.contains("fn rlx_div_rn(") {
        return if fast_math {
            wgsl.replace(exact, fast).into()
        } else {
            wgsl.into()
        };
    }
    let calls = mahbot_rlxsl::exact::WGSL_HELPER_NAMES
        .iter()
        .any(|h| wgsl.contains(&format!("{h}(")));
    if calls {
        format!("{wgsl}\n{}", if fast_math { fast } else { exact }).into()
    } else {
        wgsl.into()
    }
}

/// Compile one of this crate's own kernels: mahbot_rlxsl's numeric helpers injected
/// ([`with_numeric_helpers`]), the source optionally dumped ([`dump_wgsl`]), the module built
/// through the **trusted** path with loop bounding off — the SAFETY note below carries the
/// termination audit. User shaders (`wgpu_gpu_custom`) never come through here and keep the guard.
pub(crate) fn kernel_module(device: &wgpu::Device, label: &str, wgsl: &str) -> wgpu::ShaderModule {
    let wgsl = with_numeric_helpers(wgsl);
    let wgsl = wgsl.as_ref();
    dump_wgsl(label, wgsl);
    let descriptor = wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    };
    // Loop bounding is off for this crate's own kernels. naga's forced bounding wraps every loop in an
    // iteration counter, which also keeps a fixed-trip accumulator loop from unrolling: upstream
    // measured the tiled matmul at 440 µs against 37 µs at 32×128×2 on Metal with the guard on, and
    // this tree measures the stand's rows 8-9% faster with it off (recognition 30 s 3.19 → 2.91 s,
    // synthesis typical 4.25 → 3.92 s, wake 31.6 → 24.2 ms, warm, paired takes). SAFETY: the only
    // relaxed check is loop bounding, and **every loop in this crate's WGSL makes guaranteed progress
    // toward its own exit test.** That is a property of the whole set, so it is audited as one: of the
    // 117 `loop {` blocks across `src/kernels/*.wgsl`, every `break` is guarded by a comparison, and
    // the ones that are not an obvious `i >= params.n` / `k < K` counter fall into three shapes, none
    // of which can stall — * a halving tree reduction, `if (stride == 0u) { break; }` with `stride =
    // stride >> 1u` (or `/ 2u`) from a constant power-of-two start, so it ends in `log2(start)`
    // iterations; * an early exit inside a loop that also carries a counted bound, where the counter
    // increments every iteration (`sample.wgsl`'s `done`, `best < 0.0`, `!found` and `cum >= top_p`,
    // all inside `if (picked_count >= k_limit) { break; }`); * a sentinel walk that steps a signed
    // index toward zero (`if (j < 0) { break; }`).
    let checks = wgpu::ShaderRuntimeChecks {
        force_loop_bounding: false,
        ..wgpu::ShaderRuntimeChecks::checked()
    };
    unsafe { device.create_shader_module_trusted(descriptor, checks) }
}

/// Build a 4-binding compute kernel: storage(rw) / uniform / storage(ro) / storage(rw).
/// `transpose_vec4.wgsl` is its user: binding 0 is the `vec4` arena (modes 1/2), binding 1 params,
/// binding 2 the axis metadata, and binding 3 a scalar alias of the same window for mode 3's
/// non-adjacent stores — the alias is a separate binding because a component store through the
/// `vec4` array is a whole-group read-modify-write on some backends, which two threads writing
/// different lanes of one group would race on.
fn build_kernel_4(
    device: &wgpu::Device,
    label: &'static str,
    wgsl: &str,
    entry_point: &'static str,
) -> Kernel {
    let module = kernel_module(device, label, wgsl);
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    Kernel { pipeline, bgl }
}

fn build_kernel_3(
    device: &wgpu::Device,
    label: &'static str,
    wgsl: &str,
    entry_point: &'static str,
) -> Kernel {
    build_kernel_3_with(device, label, wgsl, entry_point, true)
}

fn build_kernel_3_with(
    device: &wgpu::Device,
    label: &'static str,
    wgsl: &str,
    entry_point: &'static str,
    parts_read_only: bool,
) -> Kernel {
    let module = kernel_module(device, label, wgsl);
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: parts_read_only,
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    Kernel { pipeline, bgl }
}

/// Binding layout: storage + uniform + storage + storage — the GGUF GEMV's x (arena window) +
/// params + weight (arena window) + out (window), each arena window bound **once**. The windows are
/// disjoint — the planner keeps the input live until the store, and
/// `gguf_gpu::gemv_in_place_out_window` refuses an output window whose align-down base would reach
/// into the X row or the packed weight — so no two writable bindings share a range, which is what
/// WebGPU requires.
fn build_kernel_ro_u_ro_rw(
    device: &wgpu::Device,
    label: &'static str,
    wgsl: &str,
    entry_point: &'static str,
    in_place_arena: bool,
) -> Kernel {
    let module = kernel_module(device, label, wgsl);
    let storage = |read_only: bool| wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let arena_read_only = !in_place_arena;
    let entries = [
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: storage(arena_read_only),
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: storage(arena_read_only),
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: storage(false),
            count: None,
        },
    ];
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    Kernel { pipeline, bgl }
}

/// Read-only stream (`stream_read.wgsl`): binding 0 is the read-only source, binding 1 params,
/// binding 2 the one-f32-per-workgroup sink that keeps the loads live. Binding 0 has to be `read`:
/// the figure the probe takes is a read stream, and the shader must not be able to write it.
fn build_kernel_ro_u_rw(
    device: &wgpu::Device,
    label: &'static str,
    wgsl: &str,
    entry_point: &'static str,
) -> Kernel {
    let module = kernel_module(device, label, wgsl);
    let storage = |read_only: bool| wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: storage(true),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: storage(false),
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    Kernel { pipeline, bgl }
}

fn build_kernel_cast_f32_to_f16(
    device: &wgpu::Device,
    label: &'static str,
    wgsl: &str,
    entry_point: &'static str,
) -> Kernel {
    let module = kernel_module(device, label, wgsl);
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    Kernel { pipeline, bgl }
}

fn build_kernel_f32_rw_uniform_f16_rw(
    device: &wgpu::Device,
    label: &'static str,
    wgsl: &str,
    entry_point: &'static str,
) -> Kernel {
    let module = kernel_module(device, label, wgsl);
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    Kernel { pipeline, bgl }
}

fn build_kernel_coop_f16_vk(
    device: &wgpu::Device,
    label: &'static str,
    wgsl: &str,
    entry_point: &'static str,
) -> Kernel {
    let module = kernel_module(device, label, wgsl);
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    Kernel { pipeline, bgl }
}

/// A kernel the driver may refuse, as a value instead of the end of the process. wgpu 30's
/// `create_shader_module` / `create_compute_pipeline` are infallible by signature: a refusal is
/// reported *synchronously* to the device's error handler, and this crate installs none on native,
/// so wgpu's default handler panics. An error scope is what turns that report into a value —
/// `push_error_scope` opens one, the refusal is delivered to the innermost scope whose filter
/// matches on this thread, and `pop` hands it back as a future (`pollster` settles it, as
/// `crate::bandwidth`'s probe does for its own).
fn refused_as_none(
    device: &wgpu::Device,
    label: &'static str,
    build: impl FnOnce() -> Kernel,
) -> Option<Kernel> {
    let [validation, internal, out_of_memory] = [
        wgpu::ErrorFilter::Validation,
        wgpu::ErrorFilter::Internal,
        wgpu::ErrorFilter::OutOfMemory,
    ]
    .map(|filter| device.push_error_scope(filter));
    let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(build));
    let refused = [out_of_memory, internal, validation]
        .map(|scope| pollster::block_on(scope.pop()))
        .into_iter()
        .flatten()
        .next();
    let refusal = match (built, refused) {
        (Ok(kernel), None) => return Some(kernel),
        (Ok(_), Some(error)) => format!("the driver refused it ({error})"),
        (Err(_), Some(error)) => format!("the build panicked, and the driver refused it ({error})"),
        (Err(_), None) => "the build panicked".to_string(),
    };
    eprintln!("{label}: {refusal} — not built on this device");
    None
}

fn build_kernel(
    device: &wgpu::Device,
    label: &'static str,
    wgsl: &str,
    entry_point: &'static str,
) -> Kernel {
    let module = kernel_module(device, label, wgsl);
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    Kernel { pipeline, bgl }
}

/// [`refused_as_none`] for a builder of this file's shape — `(device, label, wgsl, entry_point) ->
/// Kernel` — so a getter names its builder once instead of carrying a wrapper of its own.
fn try_build(
    device: &wgpu::Device,
    label: &'static str,
    wgsl: &str,
    entry_point: &'static str,
    build: fn(&wgpu::Device, &'static str, &str, &'static str) -> Kernel,
) -> Option<Kernel> {
    refused_as_none(device, label, || build(device, label, wgsl, entry_point))
}

static MATMUL: OnceLock<Kernel> = OnceLock::new();
static MATMUL_WIDE: OnceLock<Kernel> = OnceLock::new();
static MATMUL_WIDE_NV: OnceLock<Kernel> = OnceLock::new();
static MATMUL_F16W: OnceLock<Kernel> = OnceLock::new();
static MATMUL_BF16W: OnceLock<Kernel> = OnceLock::new();
static MATMUL_F16_COMPUTE: OnceLock<Kernel> = OnceLock::new();
static MATMUL_COOP16: OnceLock<Option<Kernel>> = OnceLock::new();
static MATMUL_COOP_F16_F32ACC: OnceLock<Option<Kernel>> = OnceLock::new();
static MATMUL_COOP_F32: OnceLock<Option<Kernel>> = OnceLock::new();
static MATMUL_COOP_F32_DIRECT: OnceLock<Option<Kernel>> = OnceLock::new();
static MATMUL_COOP_F32_EDGE: OnceLock<Option<Kernel>> = OnceLock::new();
static MATMUL_COOP_F32_STRIDED: OnceLock<Option<Kernel>> = OnceLock::new();
static MATMUL_COOP_F32_PORTABLE: OnceLock<Option<Kernel>> = OnceLock::new();
static MATMUL_COOP_F16_VULKAN: OnceLock<Option<Kernel>> = OnceLock::new();
static MATMUL_COOP_F16_VULKAN_WIDEN: OnceLock<Option<Kernel>> = OnceLock::new();
static MATMUL_COOP_F16_VULKAN_F32ACC: OnceLock<Option<Kernel>> = OnceLock::new();
static MATMUL_COOP_F16_VULKAN_F32ACC_32: OnceLock<Option<Kernel>> = OnceLock::new();
static MATMUL_COOP_F16_VULKAN_WIDEN_F32ACC: OnceLock<Option<Kernel>> = OnceLock::new();
static CAST_F32_TO_F16: OnceLock<Kernel> = OnceLock::new();
static CAST_ARENA_HALF: OnceLock<Kernel> = OnceLock::new();
static BINARY: OnceLock<Kernel> = OnceLock::new();
static SNAKE_BETA: OnceLock<Kernel> = OnceLock::new();
static BINARY_C64: OnceLock<Kernel> = OnceLock::new();
static COMPLEX_CAST: OnceLock<Kernel> = OnceLock::new();
static COMPLEX_NORM_SQ: OnceLock<Kernel> = OnceLock::new();
static CONJUGATE_C64: OnceLock<Kernel> = OnceLock::new();
static FFT_BUTTERFLY_STAGE: OnceLock<Kernel> = OnceLock::new();
static UNARY: OnceLock<Kernel> = OnceLock::new();
static UNARY_F16_MIRROR: OnceLock<Kernel> = OnceLock::new();
static COMPARE: OnceLock<Kernel> = OnceLock::new();
static WHEREK: OnceLock<Kernel> = OnceLock::new();
static FMAK: OnceLock<Kernel> = OnceLock::new();
static REDUCE: OnceLock<Kernel> = OnceLock::new();
static SOFTMAX: OnceLock<Kernel> = OnceLock::new();
static AXIAL_ROPE2D: OnceLock<Kernel> = OnceLock::new();
static RESIZE_NEAREST2X: OnceLock<Kernel> = OnceLock::new();
static ROUND_TO_FORMAT: OnceLock<Kernel> = OnceLock::new();
static DOUBLE_SINGLE: OnceLock<Kernel> = OnceLock::new();
static LAYERNORM: OnceLock<Kernel> = OnceLock::new();
static LAYERNORM_VEC4: OnceLock<Kernel> = OnceLock::new();
static NORM_ROPE: OnceLock<Kernel> = OnceLock::new();
static NARROW_SPLIT: OnceLock<Kernel> = OnceLock::new();
static CONCAT_MANY: OnceLock<Kernel> = OnceLock::new();
static GROUP_NORM: OnceLock<Kernel> = OnceLock::new();
static GROUP_NORM_SPLIT: OnceLock<[Kernel; 3]> = OnceLock::new();
static LAYER_NORM2D: OnceLock<Kernel> = OnceLock::new();
static CUMSUM: OnceLock<Kernel> = OnceLock::new();
static CUM_SCAN: OnceLock<Kernel> = OnceLock::new();
static COPY: OnceLock<Kernel> = OnceLock::new();
static COPY_VEC4: OnceLock<Kernel> = OnceLock::new();
static COPY_FROM_SLAB: OnceLock<Kernel> = OnceLock::new();
static COPY_FROM_SLAB_VEC4: OnceLock<Kernel> = OnceLock::new();
static STREAM_READ: OnceLock<Kernel> = OnceLock::new();
static CAST: OnceLock<Kernel> = OnceLock::new();
static ELEMENTWISE_REGION: OnceLock<Kernel> = OnceLock::new();
static ELEMENTWISE_REGION_SPATIAL: OnceLock<Kernel> = OnceLock::new();
static TRANSPOSE: OnceLock<Kernel> = OnceLock::new();
static TRANSPOSE_VEC4: OnceLock<Kernel> = OnceLock::new();
static NARROW: OnceLock<Kernel> = OnceLock::new();
static NARROW_VEC4: OnceLock<Kernel> = OnceLock::new();
static CONCAT: OnceLock<Kernel> = OnceLock::new();
static CONCAT_VEC4: OnceLock<Kernel> = OnceLock::new();
static FRAMES: OnceLock<Kernel> = OnceLock::new();
static GATHER: OnceLock<Kernel> = OnceLock::new();
static GATHER_SPLIT: OnceLock<Kernel> = OnceLock::new();
static GATHER_AXIS: OnceLock<Kernel> = OnceLock::new();
static GATHER_PACKED: OnceLock<Kernel> = OnceLock::new();
static ATTENTION: OnceLock<Kernel> = OnceLock::new();
static ATTENTION_HALF: OnceLock<Kernel> = OnceLock::new();
/// The packed module, one per `(head_dim, block)`: both are substituted into its source.
static ATTENTION_PACKED: OnceLock<Mutex<HashMap<(u32, u32), &'static Kernel>>> = OnceLock::new();
static ATTENTION_DECODE_MERGE: OnceLock<Kernel> = OnceLock::new();
static ATTENTION_DECODE: OnceLock<Kernel> = OnceLock::new();
static ATTENTION_DECODE_HALF: OnceLock<Kernel> = OnceLock::new();
static ATTENTION_DECODE_PACKED: OnceLock<Mutex<HashMap<(u32, u32), &'static Kernel>>> =
    OnceLock::new();
static ATTENTION_DECODE_ONLINE: OnceLock<Kernel> = OnceLock::new();
static ATTENTION_DECODE_ONLINE_HALF: OnceLock<Kernel> = OnceLock::new();
static ATTENTION_DECODE_ONLINE_PACKED: OnceLock<Mutex<HashMap<(u32, u32), &'static Kernel>>> =
    OnceLock::new();
static ATTENTION_MASK: OnceLock<Kernel> = OnceLock::new();
static KV_PACK: OnceLock<Mutex<HashMap<(u32, u32), &'static Kernel>>> = OnceLock::new();
static KV_UNPACK: OnceLock<Mutex<HashMap<(u32, u32), &'static Kernel>>> = OnceLock::new();
static ROPE: OnceLock<Kernel> = OnceLock::new();
static EXPAND: OnceLock<Kernel> = OnceLock::new();
static REVERSE: OnceLock<Kernel> = OnceLock::new();
static QUANTIZE_I8: OnceLock<Kernel> = OnceLock::new();
static DEQUANTIZE_I8: OnceLock<Kernel> = OnceLock::new();
static BN_INFER: OnceLock<Kernel> = OnceLock::new();
static SCALED_QUANT_SCALE: OnceLock<Kernel> = OnceLock::new();
static SCALED_QUANTIZE: OnceLock<Kernel> = OnceLock::new();
static SCALED_MATMUL_DECODE: OnceLock<Kernel> = OnceLock::new();
static GATHER_ND: OnceLock<Kernel> = OnceLock::new();
static GATHER_ELEMENTS: OnceLock<Kernel> = OnceLock::new();
static SCATTER_ELEMENTS: OnceLock<Kernel> = OnceLock::new();
static SCATTER_ND_REDUCE: OnceLock<Kernel> = OnceLock::new();
static COPY_SANITIZE: OnceLock<Kernel> = OnceLock::new();
static ARGMAX: OnceLock<Kernel> = OnceLock::new();
static POOL2D: OnceLock<Kernel> = OnceLock::new();
static CONV2D: OnceLock<Kernel> = OnceLock::new();
static CONV1D_TILED: OnceLock<Kernel> = OnceLock::new();
static IM2COL2D: OnceLock<Kernel> = OnceLock::new();
static CONV1D_IMPLICIT: OnceLock<Option<Kernel>> = OnceLock::new();
static POOL1D: OnceLock<Kernel> = OnceLock::new();
static POOL3D: OnceLock<Kernel> = OnceLock::new();
static CONV1D: OnceLock<Kernel> = OnceLock::new();
static CONV3D: OnceLock<Kernel> = OnceLock::new();
static CONV3D_CTILE: OnceLock<Kernel> = OnceLock::new();
static CONV3D_CTILE_W2: OnceLock<Kernel> = OnceLock::new();
static CONV3D_CTILE_W4: OnceLock<Kernel> = OnceLock::new();
static CONV3D_CTILE_W4C8: OnceLock<Kernel> = OnceLock::new();
static CONV3D_K3_C8: OnceLock<Kernel> = OnceLock::new();
static CONV3D_ARGMAX: OnceLock<Kernel> = OnceLock::new();
static CONV3D_TOPK: OnceLock<Kernel> = OnceLock::new();
static CONV_TRANSPOSE3D: OnceLock<Kernel> = OnceLock::new();
static CONV_TRANSPOSE2D: OnceLock<Kernel> = OnceLock::new();
static CONV_TRANSPOSE2D_TILED: OnceLock<Kernel> = OnceLock::new();
static SCATTER_ADD: OnceLock<Kernel> = OnceLock::new();
static TOPK: OnceLock<Kernel> = OnceLock::new();
static WELCH_PEAKS_GPU: OnceLock<Kernel> = OnceLock::new();
static GROUPED_MATMUL: OnceLock<Kernel> = OnceLock::new();
static SAMPLE: OnceLock<Kernel> = OnceLock::new();
static SELECTIVE_SCAN: OnceLock<Kernel> = OnceLock::new();
static GATED_DELTA_NET: OnceLock<Kernel> = OnceLock::new();
static MAMBA2: OnceLock<Kernel> = OnceLock::new();
static GRU: OnceLock<Kernel> = OnceLock::new();
static RNN: OnceLock<Kernel> = OnceLock::new();
static LSTM: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_MATMUL: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_MATMUL_MLX: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_GGUF: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_GEMV_GGUF: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_GEMV_GGUF_TILED: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_GEMV_GGUF_WIDE: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_GEMV_GGUF_WIDE_ILP: OnceLock<Kernel> = OnceLock::new();
static GGUF_SUBGROUP_PROBE: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_GEMM_Q1_0: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_GEMM_Q4K: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_GEMM_Q6K: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_GEMM_Q8_0: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_GEMM_Q8_0_REASSEMBLY: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_GEMM_COOP_Q4K: OnceLock<Option<Kernel>> = OnceLock::new();
static DEQUANT_GEMM_COOP_Q6K: OnceLock<Option<Kernel>> = OnceLock::new();
static DEQUANT_GEMM_COOP_Q8_0: OnceLock<Option<Kernel>> = OnceLock::new();
static MATMUL_BT: OnceLock<Kernel> = OnceLock::new();
static FUSED_RESIDUAL_LN: OnceLock<Kernel> = OnceLock::new();
static FUSED_RESIDUAL_LN_TEE: OnceLock<Kernel> = OnceLock::new();
static FUSED_RESIDUAL_LN_TEE_VEC4: OnceLock<Kernel> = OnceLock::new();
static FUSED_RESIDUAL_RMS_NORM: OnceLock<Kernel> = OnceLock::new();
static ADA_LAYER_NORM: OnceLock<Kernel> = OnceLock::new();
static GATED_RESIDUAL: OnceLock<Kernel> = OnceLock::new();
static MATMUL_QKV: OnceLock<Kernel> = OnceLock::new();
static MATMUL_QKV_COOP_F32: OnceLock<Option<Kernel>> = OnceLock::new();
static MATMUL_QKV_COOP_F16_VK: OnceLock<Option<Kernel>> = OnceLock::new();
static MATMUL_QKV_COOP_F16_VK_WIDEN: OnceLock<Option<Kernel>> = OnceLock::new();
static MATMUL_QKV_COOP_F16_VK_F32ACC: OnceLock<Option<Kernel>> = OnceLock::new();
static MATMUL_QKV_COOP_F16_VK_WIDEN_F32ACC: OnceLock<Option<Kernel>> = OnceLock::new();

pub fn matmul_kernel(device: &wgpu::Device) -> &'static Kernel {
    MATMUL.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu matmul", MATMUL_WGSL, "matmul"))
}

pub fn matmul_gemv_kernel_cols(device: &wgpu::Device, cols: u32) -> &'static Kernel {
    static V64: OnceLock<Kernel> = OnceLock::new();
    static V16: OnceLock<Kernel> = OnceLock::new();
    static V8: OnceLock<Kernel> = OnceLock::new();
    let (cell, label) = match cols {
        64 => (&V64, "mahbot-rlx-wgpu matmul_gemv exact"),
        16 => (&V16, "mahbot-rlx-wgpu matmul_gemv c16"),
        8 => (&V8, "mahbot-rlx-wgpu matmul_gemv c8"),
        _ => return matmul_gemv_kernel(device),
    };
    cell.get_or_init(|| {
        let ksplit = if cols == 64 { 1 } else { 256 / cols };
        let src = MATMUL_GEMV_WGSL
            .replace(
                "const COLS: u32 = 32u;",
                &format!("const COLS: u32 = {cols}u;"),
            )
            .replace(
                "const KSPLIT: u32 = 8u;",
                &format!("const KSPLIT: u32 = {ksplit}u;"),
            )
            .replace(
                "var<workgroup> partial: array<array<f32, 32>, 32>;",
                &format!(
                    "var<workgroup> partial: array<array<f32, {cols}>, {}>;",
                    ksplit * 4
                ),
            )
            .replace(
                "@compute @workgroup_size(32, 8)",
                &format!("@compute @workgroup_size({cols}, {ksplit})"),
            );
        build_kernel(device, label, &src, "matmul_gemv")
    })
}

pub fn gemv_cols_for(n: u32) -> u32 {
    if let Some(c) =
        mahbot_rlx_ir::env::var("RLX_WGPU_GEMV_COLS").and_then(|v| v.parse::<u32>().ok())
        && matches!(c, 8 | 16 | 32 | 64)
    {
        return c;
    }
    let _ = n;
    if crate::device::fast_math() { 32 } else { 64 }
}

pub fn matmul_gemv_kernel(device: &wgpu::Device) -> &'static Kernel {
    static MATMUL_GEMV: OnceLock<Kernel> = OnceLock::new();
    MATMUL_GEMV.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu matmul_gemv",
            MATMUL_GEMV_WGSL,
            "matmul_gemv",
        )
    })
}

pub fn matmul_wide_kernel(device: &wgpu::Device) -> &'static Kernel {
    MATMUL_WIDE.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu matmul_wide",
            MATMUL_WIDE_WGSL,
            "matmul_wide",
        )
    })
}

pub fn matmul_wide_vec4_kernel(device: &wgpu::Device) -> &'static Kernel {
    static MATMUL_WIDE_VEC4: std::sync::OnceLock<Kernel> = std::sync::OnceLock::new();
    MATMUL_WIDE_VEC4.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu matmul_wide_vec4",
            MATMUL_WIDE_VEC4_WGSL,
            "matmul_wide_vec4",
        )
    })
}

pub fn matmul_wide_vec4_tail_kernel(device: &wgpu::Device) -> &'static Kernel {
    static MATMUL_WIDE_VEC4_TAIL: std::sync::OnceLock<Kernel> = std::sync::OnceLock::new();
    MATMUL_WIDE_VEC4_TAIL.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu matmul_wide_vec4_tail",
            MATMUL_WIDE_VEC4_WGSL,
            "matmul_wide_vec4_tail",
        )
    })
}

pub fn matmul_wide_nv_kernel(device: &wgpu::Device) -> &'static Kernel {
    MATMUL_WIDE_NV.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu matmul_wide_nv",
            MATMUL_WIDE_NV_WGSL,
            "matmul_wide_nv",
        )
    })
}

pub fn matmul_f16w_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !device.features().contains(wgpu::Features::SHADER_F16) {
        return None;
    }
    Some(MATMUL_F16W.get_or_init(|| {
        build_kernel_3(
            device,
            "mahbot-rlx-wgpu matmul_f16w",
            MATMUL_F16W_WGSL,
            "matmul_f16w",
        )
    }))
}

pub fn matmul_bf16w_kernel(device: &wgpu::Device) -> &'static Kernel {
    MATMUL_BF16W.get_or_init(|| {
        build_kernel_3(
            device,
            "mahbot-rlx-wgpu matmul_bf16w",
            MATMUL_BF16W_WGSL,
            "matmul_bf16w",
        )
    })
}

pub fn matmul_f16_compute_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !device.features().contains(wgpu::Features::SHADER_F16) {
        return None;
    }
    Some(MATMUL_F16_COMPUTE.get_or_init(|| {
        build_kernel_3(
            device,
            "mahbot-rlx-wgpu matmul_f16_compute",
            MATMUL_F16_COMPUTE_WGSL,
            "matmul_f16_compute",
        )
    }))
}

pub fn matmul_coop16_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    let feats = device.features();
    if !feats.contains(wgpu::Features::SHADER_F16)
        || !feats.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        || !crate::device::coop_f16_8x8_supported()
    {
        return None;
    }
    MATMUL_COOP16
        .get_or_init(|| {
            try_build(
                device,
                "mahbot-rlx-wgpu matmul_coop16",
                MATMUL_COOP16_WGSL,
                "matmul_coop16",
                build_kernel_3,
            )
        })
        .as_ref()
}

/// f16 operands with an f32 cooperative accumulator, 64×64 output tile per 64-thread workgroup (two
/// 32-wide subgroups, each owning a 64×32 half). B is read as f16 from the weight buffer; the
/// accumulator never leaves f32.
pub fn matmul_coop_f16_f32acc_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    let feats = device.features();
    if !feats.contains(wgpu::Features::SHADER_F16)
        || !feats.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        || device.limits().max_compute_workgroup_storage_size < COOP_F16_F32ACC_STORAGE
    {
        return None;
    }
    MATMUL_COOP_F16_F32ACC
        .get_or_init(|| {
            try_build(
                device,
                "mahbot-rlx-wgpu matmul_coop_f16_f32acc",
                MATMUL_COOP_F16_F32ACC_WGSL,
                "matmul_coop_f16_f32acc",
                build_kernel_3,
            )
        })
        .as_ref()
}

/// The workgroup storage `matmul_coop_f16_f32acc.wgsl` declares: two 2048-f16 ping-pong staging
/// buffers (4 KiB each) plus the 64 f32 zero lanes the accumulators are seeded from. Shared with
/// nothing else, but named here because the kernel getter refuses a device below it.
pub const COOP_F16_F32ACC_STORAGE: u32 = 4 * 1024 + 4 * 1024 + 256;

pub fn coop_f16_f32acc_grid(m: u32, n: u32) -> (u32, u32) {
    (n.div_ceil(64), m.div_ceil(64))
}

pub fn matmul_coop_f32_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    let feats = device.features();
    if !feats.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX) {
        return None;
    }
    MATMUL_COOP_F32
        .get_or_init(|| {
            try_build(
                device,
                "mahbot-rlx-wgpu matmul_coop_f32",
                MATMUL_COOP_F32_WGSL,
                "matmul_coop_f32",
                build_kernel,
            )
        })
        .as_ref()
}

pub fn matmul_coop_f32_direct_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        || crate::device::wgpu_device().map(|d| d.backend) != Some(wgpu::Backend::Metal)
    {
        return None;
    }
    MATMUL_COOP_F32_DIRECT
        .get_or_init(|| {
            try_build(
                device,
                "mahbot-rlx-wgpu matmul_coop_f32_direct",
                MATMUL_COOP_F32_DIRECT_WGSL,
                "matmul_coop_f32_direct",
                build_kernel,
            )
        })
        .as_ref()
}

/// Edge-tolerant Metal CoopF32 (`matmul_coop_f32_edge.wgsl`): any K / N, B may be an activation.
/// `None` when the feature is missing or the driver refuses the build.
pub fn matmul_coop_f32_edge_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
    {
        return None;
    }
    MATMUL_COOP_F32_EDGE
        .get_or_init(|| {
            try_build(
                device,
                "mahbot-rlx-wgpu matmul_coop_f32_edge",
                MATMUL_COOP_F32_EDGE_WGSL,
                "matmul_coop_f32_edge",
                build_kernel,
            )
        })
        .as_ref()
}

/// `matmul_coop_f32_strided.wgsl` — batched matmul reading A and B through strided views (see
/// [`MatmulStridedParams`]). `None` when the feature is missing or the driver refuses the build,
/// and `fold_strided_bmm` is only run when this answers `Some`.
pub fn matmul_coop_f32_strided_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
    {
        return None;
    }
    MATMUL_COOP_F32_STRIDED
        .get_or_init(|| {
            try_build(
                device,
                "mahbot-rlx-wgpu matmul_coop_f32_strided",
                MATMUL_COOP_F32_STRIDED_WGSL,
                "matmul_coop_f32_strided",
                build_kernel,
            )
        })
        .as_ref()
}

/// True when the aligned Metal CoopF32 kernel can take this shape directly.
pub fn coop_f32_metal_aligned(k: u32, n: u32) -> bool {
    k.is_multiple_of(8) && n.is_multiple_of(32)
}

/// The CoopF32 kernel for one matmul. The bind group (built at compile time) and the pipeline (set
/// at dispatch) must both come from here so they agree.
pub fn matmul_coop_f32_kernel_for(
    device: &wgpu::Device,
    k: u32,
    n: u32,
) -> Option<&'static Kernel> {
    if matches!(
        crate::device::wgpu_device().map(|d| d.backend),
        Some(wgpu::Backend::Metal)
    ) && !coop_f32_metal_aligned(k, n)
    {
        return matmul_coop_f32_edge_kernel(device);
    }
    matmul_coop_f32_active_kernel(device)
}

/// Portable 8×8 coop f32 matmul (`coopLoad`, 8×8 workgroups) — the discrete Vulkan form; `None`
/// when the feature or the 8×8 shape is missing, or when the driver refuses the build.
pub fn matmul_coop_f32_portable_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    let feats = device.features();
    if !feats.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        || !crate::device::coop_f32_8x8_supported()
    {
        return None;
    }
    MATMUL_COOP_F32_PORTABLE
        .get_or_init(|| {
            try_build(
                device,
                "mahbot-rlx-wgpu matmul_coop_f32_portable",
                MATMUL_COOP_F32_PORTABLE_WGSL,
                "matmul_coop_f32_portable",
                build_kernel,
            )
        })
        .as_ref()
}

fn coop_f16_vk_device_ready(device: &wgpu::Device) -> bool {
    if mahbot_rlx_ir::env::flag("RLX_WGPU_COOP_F16_VK_DISABLE")
        || !mahbot_rlx_ir::env::flag("RLX_WGPU_COOP_F16_VK_ENABLE")
    {
        return false;
    }
    device.features().contains(wgpu::Features::SHADER_F16)
        && device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        && crate::device::coop_f16_16x16_supported()
        && crate::device::coop_discrete_backend()
}

fn coop_f16_vk_f32acc_device_ready(device: &wgpu::Device) -> bool {
    coop_f16_vk_device_ready(device) && crate::device::coop_f16_16x16_f32_acc_supported()
}

/// The 32×32-block f32-accumulator coop kernel (one subgroup, 2×2 tiles). Same bind layout and
/// params as [`matmul_coop_f16_vulkan_f32acc_kernel`]; dispatch `(m / 32, n / 32, batch)`, so M and
/// N must be multiples of 32.
pub fn matmul_coop_f16_vulkan_f32acc_32_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !coop_f16_vk_f32acc_device_ready(device) {
        return None;
    }
    MATMUL_COOP_F16_VULKAN_F32ACC_32
        .get_or_init(|| {
            try_build(
                device,
                "mahbot-rlx-wgpu matmul_coop_f16_vulkan_f32acc_32",
                MATMUL_COOP_F16_VULKAN_F32ACC_32_WGSL,
                "matmul_coop_f16_vulkan_f32acc_32",
                build_kernel_coop_f16_vk,
            )
        })
        .as_ref()
}

pub fn matmul_coop_f16_vulkan_f32acc_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !coop_f16_vk_f32acc_device_ready(device) {
        return None;
    }
    MATMUL_COOP_F16_VULKAN_F32ACC
        .get_or_init(|| {
            try_build(
                device,
                "mahbot-rlx-wgpu matmul_coop_f16_vulkan_f32acc",
                MATMUL_COOP_F16_VULKAN_F32ACC_WGSL,
                "matmul_coop_f16_vulkan_f32acc",
                build_kernel_coop_f16_vk,
            )
        })
        .as_ref()
}

pub fn matmul_coop_f16_vulkan_widen_f32acc_kernel(
    device: &wgpu::Device,
) -> Option<&'static Kernel> {
    if !coop_f16_vk_f32acc_device_ready(device) {
        return None;
    }
    MATMUL_COOP_F16_VULKAN_WIDEN_F32ACC
        .get_or_init(|| {
            try_build(
                device,
                "mahbot-rlx-wgpu matmul_coop_f16_vulkan_widen_f32acc",
                MATMUL_COOP_F16_VULKAN_WIDEN_F32ACC_WGSL,
                "matmul_coop_f16_vulkan_widen_f32acc",
                build_kernel_coop_f16_vk,
            )
        })
        .as_ref()
}

pub(crate) fn coop_f16_vk_use_f32acc(device: &wgpu::Device) -> bool {
    !mahbot_rlx_ir::env::flag("RLX_WGPU_COOP_F16_VK_NO_F32ACC")
        && matmul_coop_f16_vulkan_f32acc_kernel(device).is_some()
}

fn pick_coop_f16_vk_matmul(
    device: &wgpu::Device,
    n: u32,
    loadt: fn(&wgpu::Device) -> Option<&'static Kernel>,
    loadt_f32acc: fn(&wgpu::Device) -> Option<&'static Kernel>,
    widen: fn(&wgpu::Device) -> Option<&'static Kernel>,
    widen_f32acc: fn(&wgpu::Device) -> Option<&'static Kernel>,
) -> Option<&'static Kernel> {
    let f32acc = coop_f16_vk_use_f32acc(device);
    // WHICH B-LOAD IS CORRECT IS MEASURED, NOT GUESSED. `matmul_coop_f16_vulkan.wgsl` and
    // `..._widen.wgsl` differ by exactly one token — `coopLoadT` vs `coopLoad` on B — against the same
    // `b_ptr` and the same `params.n` stride.
    let widen_b = crate::coop_probe::f16_vk_widen_choice(n, f32acc)?;
    if f32acc {
        if widen_b {
            return widen_f32acc(device).or_else(|| loadt_f32acc(device));
        }
        return loadt_f32acc(device);
    }
    if widen_b {
        widen(device).or_else(|| loadt(device))
    } else {
        loadt(device)
    }
}

/// Matmul CoopF16Vk kernel for column count `n` — the family's single resolution. The admission
/// (`derive_matmul_compute`), the bind group and the step's own dispatch all ask this function with
/// the same `n`, so the three cannot disagree about which variant serves the step: a device that
/// refuses the variant the others resolved refuses it here for all of them, and the step takes the
/// route its admission resolves instead.
pub fn matmul_coop_f16_vulkan_active_kernel(
    device: &wgpu::Device,
    n: u32,
) -> Option<&'static Kernel> {
    pick_coop_f16_vk_matmul(
        device,
        n,
        matmul_coop_f16_vulkan_kernel,
        matmul_coop_f16_vulkan_f32acc_kernel,
        matmul_coop_f16_vulkan_widen_kernel,
        matmul_coop_f16_vulkan_widen_f32acc_kernel,
    )
}

/// The 16×16-tile Vulkan CoopF16 kernel, `coopLoadT` on B. `None` when the device is not eligible
/// for this family at all, or when the driver refuses the build.
pub fn matmul_coop_f16_vulkan_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !coop_f16_vk_device_ready(device) {
        return None;
    }
    MATMUL_COOP_F16_VULKAN
        .get_or_init(|| {
            try_build(
                device,
                "mahbot-rlx-wgpu matmul_coop_f16_vulkan",
                MATMUL_COOP_F16_VULKAN_WGSL,
                "matmul_coop_f16_vulkan",
                build_kernel_coop_f16_vk,
            )
        })
        .as_ref()
}

pub const COOP_F16_VK_WIDEN_N: u32 = 768;

pub fn coop_f16_vk_widen_b_load(n: u32) -> bool {
    n > COOP_F16_VK_WIDEN_N && !mahbot_rlx_ir::env::flag("RLX_WGPU_COOP_F16_VK_LOAD_T")
}

/// The 16×16-tile Vulkan CoopF16 kernel reading B with `coopLoad`. `None` when the device is not
/// eligible for this family at all, or when the driver refuses the build.
pub fn matmul_coop_f16_vulkan_widen_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !coop_f16_vk_device_ready(device) {
        return None;
    }
    MATMUL_COOP_F16_VULKAN_WIDEN
        .get_or_init(|| {
            try_build(
                device,
                "mahbot-rlx-wgpu matmul_coop_f16_vulkan_widen",
                MATMUL_COOP_F16_VULKAN_WIDEN_WGSL,
                "matmul_coop_f16_vulkan_widen",
                build_kernel_coop_f16_vk,
            )
        })
        .as_ref()
}

pub fn coop_f16_vk_f32acc_available(device: &wgpu::Device) -> bool {
    matmul_coop_f16_vulkan_f32acc_kernel(device).is_some()
}

pub fn matmul_coop_f32_active_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    match crate::device::wgpu_device().map(|d| d.backend) {
        Some(wgpu::Backend::Metal) => matmul_coop_f32_kernel(device),
        Some(wgpu::Backend::Vulkan) | Some(wgpu::Backend::Dx12) => {
            matmul_coop_f32_portable_kernel(device)
        }
        _ => None,
    }
}

/// Wide f32 matmul kernel for the active backend. The kernel and the dispatch grid MUST be derived
/// from this one function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WideVariant {
    Std,
    Nv,
    Vec4,
}

pub const WIDE_TAIL_M: u32 = 32;

impl WideVariant {
    pub fn tile_m(self) -> u32 {
        match self {
            WideVariant::Std => 32,
            WideVariant::Nv | WideVariant::Vec4 => 64,
        }
    }

    fn remainder(self) -> Option<(u32, fn(&wgpu::Device) -> &'static Kernel)> {
        match self {
            WideVariant::Vec4 => Some((WIDE_TAIL_M, matmul_wide_vec4_tail_kernel)),
            WideVariant::Std | WideVariant::Nv => None,
        }
    }
}

pub fn wide_variant() -> WideVariant {
    if mahbot_rlx_ir::env::flag("RLX_WGPU_WIDE_STD") {
        return WideVariant::Std;
    }
    if mahbot_rlx_ir::env::flag("RLX_WGPU_WIDE_NV") {
        return WideVariant::Nv;
    }
    WideVariant::Vec4
}

pub fn matmul_wide_active_kernel(device: &wgpu::Device) -> &'static Kernel {
    match wide_variant() {
        WideVariant::Std => matmul_wide_kernel(device),
        WideVariant::Nv => matmul_wide_nv_kernel(device),
        WideVariant::Vec4 => matmul_wide_vec4_kernel(device),
    }
}

pub fn matmul_wide_tail_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    wide_variant().remainder().map(|(_, build)| build(device))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WideGrid {
    pub gx: u32,
    pub full: u32,
    pub tail: u32,
}

/// The dispatch grid of the wide path, derived from the variant alone so the kernel pick and the
/// grid cannot disagree (see [`WideVariant`]'s note). The rows `full` and `tail` cover add up to at
/// least `m_s` and never to more than the single rounded-up grid `m_s.div_ceil(tile_m) * tile_m`,
/// so the split removes padded rows and can never add one.
pub fn wide_grid(variant: WideVariant, m_s: u32, n: u32) -> WideGrid {
    let tile_m = variant.tile_m();
    let gx = n.div_ceil(64);
    match variant.remainder() {
        Some((tail_m, _))
            if m_s >= tile_m && !m_s.is_multiple_of(tile_m) && m_s % tile_m <= tail_m =>
        {
            WideGrid {
                gx,
                full: m_s / tile_m,
                tail: 1,
            }
        }
        _ => WideGrid {
            gx,
            full: m_s.div_ceil(tile_m),
            tail: 0,
        },
    }
}

/// Mirrors a region of the f32 arena into the f16 shadow buffer. Used before `matmul_coop16` for
/// the matmul's activation operand (intermediate activations don't go through `set_param` /
/// `write_f32`, so they aren't in the f16 buffer otherwise).
pub fn cast_f32_to_f16_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !device.features().contains(wgpu::Features::SHADER_F16) {
        return None;
    }
    Some(CAST_F32_TO_F16.get_or_init(|| {
        build_kernel_cast_f32_to_f16(
            device,
            "mahbot-rlx-wgpu cast_f32_to_f16",
            CAST_F32_TO_F16_WGSL,
            "cast_f32_to_f16",
        )
    }))
}

/// The in-arena half cast: one arena bound once, a f32 slot on one side and a half slot on the other.
/// `None` where the adapter cannot hold halves at all — the product builds no such graph there.
pub fn cast_arena_half_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !crate::device::half_storage_supported() {
        return None;
    }
    Some(CAST_ARENA_HALF.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu cast_arena_half",
            CAST_ARENA_HALF_WGSL,
            "cast_arena_half",
        )
    }))
}

pub fn binary_kernel(device: &wgpu::Device) -> &'static Kernel {
    BINARY.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu binary", BINARY_WGSL, "binary"))
}

pub fn snake_beta_kernel(device: &wgpu::Device) -> &'static Kernel {
    SNAKE_BETA.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu snake_beta",
            SNAKE_BETA_WGSL,
            "snake_beta",
        )
    })
}

pub fn binary_c64_kernel(device: &wgpu::Device) -> &'static Kernel {
    BINARY_C64.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu binary_c64",
            BINARY_C64_WGSL,
            "binary_c64_main",
        )
    })
}

pub fn complex_cast_kernel(device: &wgpu::Device) -> &'static Kernel {
    COMPLEX_CAST.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu complex_cast",
            COMPLEX_CAST_WGSL,
            "complex_cast_main",
        )
    })
}

pub fn complex_norm_sq_kernel(device: &wgpu::Device) -> &'static Kernel {
    COMPLEX_NORM_SQ.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu complex_norm_sq",
            COMPLEX_WIRINGER_WGSL,
            "complex_norm_sq",
        )
    })
}

pub fn conjugate_c64_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONJUGATE_C64.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu conjugate_c64",
            COMPLEX_WIRINGER_WGSL,
            "conjugate_c64",
        )
    })
}

pub fn fft_butterfly_stage_kernel(device: &wgpu::Device) -> &'static Kernel {
    FFT_BUTTERFLY_STAGE.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu fft_butterfly_stage",
            FFT_BUTTERFLY_STAGE_WGSL,
            "fft_butterfly_stage",
        )
    })
}

pub fn unary_kernel(device: &wgpu::Device) -> &'static Kernel {
    UNARY.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu unary", UNARY_WGSL, "unary"))
}

pub fn unary_f16_mirror_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !device.features().contains(wgpu::Features::SHADER_F16) {
        return None;
    }
    Some(UNARY_F16_MIRROR.get_or_init(|| {
        build_kernel_f32_rw_uniform_f16_rw(
            device,
            "mahbot-rlx-wgpu unary_f16_mirror",
            UNARY_F16_MIRROR_WGSL,
            "unary_f16_mirror",
        )
    }))
}

pub fn compare_kernel(device: &wgpu::Device) -> &'static Kernel {
    COMPARE.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu compare", COMPARE_WGSL, "compare"))
}

pub fn where_kernel(device: &wgpu::Device) -> &'static Kernel {
    WHEREK.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu where", WHERE_WGSL, "where_select"))
}

pub fn fma_kernel(device: &wgpu::Device) -> &'static Kernel {
    FMAK.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu fma", FMA_WGSL, "fma_main"))
}

pub fn reduce_kernel(device: &wgpu::Device) -> &'static Kernel {
    REDUCE.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu reduce", REDUCE_WGSL, "reduce"))
}

pub fn softmax_kernel(device: &wgpu::Device) -> &'static Kernel {
    SOFTMAX.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu softmax", SOFTMAX_WGSL, "softmax"))
}

pub fn resize_nearest2x_kernel(device: &wgpu::Device) -> &'static Kernel {
    RESIZE_NEAREST2X.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu resize_nearest2x",
            RESIZE_NEAREST2X_WGSL,
            "resize_nearest2x",
        )
    })
}

pub fn axial_rope2d_kernel(device: &wgpu::Device) -> &'static Kernel {
    AXIAL_ROPE2D.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu axial_rope2d",
            AXIAL_ROPE2D_WGSL,
            "axial_rope2d",
        )
    })
}

pub fn double_single_kernel(device: &wgpu::Device) -> &'static Kernel {
    DOUBLE_SINGLE.get_or_init(|| {
        let src = format!(
            "{}\n{DOUBLE_SINGLE_WGSL}",
            mahbot_rlxsl::dw::wgsl_fast_math_guarded()
        );
        build_kernel(
            device,
            "mahbot-rlx-wgpu double_single",
            &src,
            "double_single",
        )
    })
}

pub fn round_to_format_kernel(device: &wgpu::Device) -> &'static Kernel {
    ROUND_TO_FORMAT.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu round_to_format",
            ROUND_TO_FORMAT_WGSL,
            "round_to_format",
        )
    })
}

pub fn layernorm_kernel(device: &wgpu::Device) -> &'static Kernel {
    LAYERNORM
        .get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu layernorm", LAYERNORM_WGSL, "norm"))
}

pub const NORM_VEC4_LANES: u32 = 256;

pub fn layernorm_vec4_kernel(device: &wgpu::Device) -> &'static Kernel {
    LAYERNORM_VEC4.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu layernorm vec4",
            LAYERNORM_VEC4_WGSL,
            "norm",
        )
    })
}

pub fn narrow_split_kernel(device: &wgpu::Device) -> &'static Kernel {
    NARROW_SPLIT.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu narrow_split",
            NARROW_SPLIT_WGSL,
            "narrow_split",
        )
    })
}

pub fn concat_many_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONCAT_MANY.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu concat_many",
            CONCAT_MANY_WGSL,
            "concat_many",
        )
    })
}

pub fn norm_rope_kernel(device: &wgpu::Device) -> &'static Kernel {
    NORM_ROPE.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu norm_rope",
            NORM_ROPE_WGSL,
            "norm_rope",
        )
    })
}

pub fn two_window_kernel(device: &wgpu::Device, entry: &'static str) -> &'static Kernel {
    static KERNELS: OnceLock<
        std::sync::Mutex<std::collections::HashMap<&'static str, &'static Kernel>>,
    > = OnceLock::new();
    let map = KERNELS.get_or_init(Default::default);
    let mut map = map.lock().unwrap();
    map.entry(entry).or_insert_with(|| {
        let src = if entry == "copy" {
            COPY_TWO_WINDOW_WGSL
        } else if entry.starts_with("group_norm") {
            GROUP_NORM_SPLIT_WGSL
        } else {
            CONV3D_CTILE_SPLIT_WGSL
        };
        let module = kernel_module(device, "mahbot-rlx-wgpu two-window", src);
        let storage = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let entry_of = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mahbot-rlx-wgpu two-window"),
            entries: &[
                entry_of(0, storage),
                entry_of(
                    1,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry_of(2, storage),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mahbot-rlx-wgpu two-window"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        Box::leak(Box::new(Kernel { pipeline, bgl }))
    })
}

pub fn half_kernel(
    device: &wgpu::Device,
    entry: &'static str,
    two: bool,
    half: u32,
) -> &'static Kernel {
    type Key = (&'static str, bool, u32);
    static KERNELS: OnceLock<std::sync::Mutex<std::collections::HashMap<Key, &'static Kernel>>> =
        OnceLock::new();
    let map = KERNELS.get_or_init(Default::default);
    let mut map = map.lock().unwrap();
    map.entry((entry, two, half)).or_insert_with(|| {
        let norm = entry.starts_with("group_norm");
        let src = match (norm, two) {
            (true, true) => GROUP_NORM_SPLIT_WGSL,
            (true, false) => GROUP_NORM_WGSL,
            (false, true) => CONV3D_CTILE_SPLIT_WGSL,
            (false, false) => CONV3D_CTILE_WGSL,
        };
        let module = kernel_module(device, "mahbot-rlx-wgpu half", src);
        let storage = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let entry_of = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let entries = [
            entry_of(0, storage),
            entry_of(1, uniform),
            entry_of(2, storage),
        ];
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mahbot-rlx-wgpu half"),
            entries: if two { &entries[..] } else { &entries[..2] },
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mahbot-rlx-wgpu half"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let constants = [
            ("IN_HALF", f64::from(half & 1)),
            ("OUT_HALF", f64::from((half >> 1) & 1)),
        ];
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
            cache: None,
        });
        Box::leak(Box::new(Kernel { pipeline, bgl }))
    })
}

pub fn group_norm_kernel(device: &wgpu::Device) -> &'static Kernel {
    GROUP_NORM.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu group_norm",
            GROUP_NORM_WGSL,
            "group_norm",
        )
    })
}

pub fn layer_norm2d_kernel(device: &wgpu::Device) -> &'static Kernel {
    LAYER_NORM2D.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu layer_norm2d",
            LAYER_NORM2D_WGSL,
            "layer_norm2d",
        )
    })
}

pub fn group_norm_split_kernels(device: &wgpu::Device) -> &'static [Kernel; 3] {
    GROUP_NORM_SPLIT.get_or_init(|| {
        [
            build_kernel(
                device,
                "mahbot-rlx-wgpu group_norm_partial",
                GROUP_NORM_WGSL,
                "group_norm_partial",
            ),
            build_kernel(
                device,
                "mahbot-rlx-wgpu group_norm_apply",
                GROUP_NORM_WGSL,
                "group_norm_apply",
            ),
            build_kernel(
                device,
                "mahbot-rlx-wgpu group_norm_head",
                GROUP_NORM_WGSL,
                "group_norm_head",
            ),
        ]
    })
}

pub fn cumsum_kernel(device: &wgpu::Device) -> &'static Kernel {
    CUMSUM.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu cumsum", CUMSUM_WGSL, "cumsum"))
}

pub fn cum_scan_kernel(device: &wgpu::Device) -> &'static Kernel {
    CUM_SCAN.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu cum_scan",
            CUM_SCAN_WGSL,
            "cum_scan",
        )
    })
}

pub fn copy_kernel(device: &wgpu::Device) -> &'static Kernel {
    COPY.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu copy", COPY_WGSL, "copy"))
}

pub fn copy_vec4_kernel(device: &wgpu::Device) -> &'static Kernel {
    COPY_VEC4.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu copy vec4",
            COPY_VEC4_WGSL,
            "copy_vec4",
        )
    })
}

pub fn stream_read_kernel(device: &wgpu::Device) -> &'static Kernel {
    STREAM_READ.get_or_init(|| {
        build_kernel_ro_u_rw(
            device,
            "mahbot-rlx-wgpu stream read",
            STREAM_READ_WGSL,
            "stream_read",
        )
    })
}

pub fn copy_from_slab_kernel(device: &wgpu::Device) -> &'static Kernel {
    COPY_FROM_SLAB.get_or_init(|| {
        build_kernel_3(
            device,
            "mahbot-rlx-wgpu copy from slab",
            COPY_FROM_SLAB_WGSL,
            "copy_from_slab",
        )
    })
}

pub fn copy_from_slab_vec4_kernel(device: &wgpu::Device) -> &'static Kernel {
    COPY_FROM_SLAB_VEC4.get_or_init(|| {
        build_kernel_3(
            device,
            "mahbot-rlx-wgpu copy from slab vec4",
            COPY_FROM_SLAB_VEC4_WGSL,
            "copy_from_slab_vec4",
        )
    })
}

static RNG_NORMAL_PHILOX: OnceLock<Kernel> = OnceLock::new();
static RNG_UNIFORM_PHILOX: OnceLock<Kernel> = OnceLock::new();
static RNG_FILL_ZERO: OnceLock<Kernel> = OnceLock::new();
pub fn rng_normal_philox_kernel(device: &wgpu::Device) -> &'static Kernel {
    RNG_NORMAL_PHILOX.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu rng_normal_philox",
            RNG_PHILOX_WGSL,
            "rng_normal_philox",
        )
    })
}

pub fn rng_uniform_philox_kernel(device: &wgpu::Device) -> &'static Kernel {
    RNG_UNIFORM_PHILOX.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu rng_uniform_philox",
            RNG_PHILOX_WGSL,
            "rng_uniform_philox",
        )
    })
}

pub fn rng_fill_zero_kernel(device: &wgpu::Device) -> &'static Kernel {
    RNG_FILL_ZERO.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu rng_fill_zero",
            RNG_PHILOX_WGSL,
            "rng_fill_zero",
        )
    })
}

static FUSED_SWIGLU: OnceLock<Kernel> = OnceLock::new();
pub fn fused_swiglu_kernel(device: &wgpu::Device) -> &'static Kernel {
    FUSED_SWIGLU.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu fused_swiglu",
            FUSED_SWIGLU_WGSL,
            "fused_swiglu",
        )
    })
}

static FUSED_CONV_BIAS_ACT: OnceLock<Kernel> = OnceLock::new();
pub fn fused_conv_bias_act_kernel(device: &wgpu::Device) -> &'static Kernel {
    FUSED_CONV_BIAS_ACT.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu fused_conv_bias_act",
            FUSED_CONV_BIAS_ACT_WGSL,
            "fused_conv_bias_act",
        )
    })
}

pub fn cast_kernel(device: &wgpu::Device) -> &'static Kernel {
    CAST.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu cast", CAST_WGSL, "cast_main"))
}

pub fn elementwise_region_kernel(device: &wgpu::Device) -> &'static Kernel {
    // Region params bind as a STORAGE buffer (not uniform) — WGSL's uniform-storage spec requires
    // 16-byte stride for `array<T, N>`, which our packed `array<u32, N>` chain layout doesn't satisfy.
    // Storage allows arbitrary stride.
    ELEMENTWISE_REGION.get_or_init(|| {
        build_kernel_region(
            device,
            "mahbot-rlx-wgpu elementwise_region",
            ELEMENTWISE_REGION_WGSL,
            "elementwise_region",
        )
    })
}

pub fn elementwise_region_spatial_kernel(device: &wgpu::Device) -> &'static Kernel {
    ELEMENTWISE_REGION_SPATIAL.get_or_init(|| {
        build_kernel_region(
            device,
            "mahbot-rlx-wgpu elementwise_region_spatial",
            ELEMENTWISE_REGION_WGSL,
            "elementwise_region_spatial",
        )
    })
}

static BATCH_ELEMENTWISE_REGION: std::sync::OnceLock<Kernel> = std::sync::OnceLock::new();

pub fn batch_elementwise_region_kernel(device: &wgpu::Device) -> &'static Kernel {
    BATCH_ELEMENTWISE_REGION.get_or_init(|| {
        build_kernel_region(
            device,
            "mahbot-rlx-wgpu batch_elementwise_region",
            ELEMENTWISE_REGION_WGSL,
            "batch_elementwise_region",
        )
    })
}

fn build_kernel_region(
    device: &wgpu::Device,
    label: &'static str,
    wgsl: &str,
    entry_point: &'static str,
) -> Kernel {
    let module = kernel_module(device, label, wgsl);
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pl),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    Kernel { pipeline, bgl }
}

pub fn transpose_kernel(device: &wgpu::Device) -> &'static Kernel {
    TRANSPOSE.get_or_init(|| {
        build_kernel_3(
            device,
            "mahbot-rlx-wgpu transpose",
            TRANSPOSE_WGSL,
            "transpose",
        )
    })
}

pub fn transpose_vec4_kernel(device: &wgpu::Device) -> &'static Kernel {
    TRANSPOSE_VEC4.get_or_init(|| {
        build_kernel_4(
            device,
            "mahbot-rlx-wgpu transpose vec4",
            TRANSPOSE_VEC4_WGSL,
            "transpose_vec4",
        )
    })
}

pub fn narrow_kernel(device: &wgpu::Device) -> &'static Kernel {
    NARROW.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu narrow", NARROW_WGSL, "narrow"))
}

pub fn narrow_vec4_kernel(device: &wgpu::Device) -> &'static Kernel {
    NARROW_VEC4.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu narrow vec4",
            NARROW_VEC4_WGSL,
            "narrow_vec4",
        )
    })
}

pub fn concat_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONCAT.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu concat", CONCAT_WGSL, "concat"))
}

pub fn concat_vec4_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONCAT_VEC4.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu concat vec4",
            CONCAT_VEC4_WGSL,
            "concat_vec4",
        )
    })
}

pub fn frames_kernel(device: &wgpu::Device) -> &'static Kernel {
    FRAMES.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu frames", FRAMES_WGSL, "frames"))
}

pub fn gather_kernel(device: &wgpu::Device) -> &'static Kernel {
    GATHER.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu gather", GATHER_WGSL, "gather"))
}

/// Rows out of a packed GGUF Q8_0 table, dequantised on device — the one
/// device step behind `mahbot.gather_packed` (see `gather_packed.wgsl`).
///
/// Binding 2 is declared read_write, not read-only: an arena-resident packed
/// table makes bindings 0 and 2 the same buffer, and wgpu's usage scope treats
/// a read-only + read-write pair on one buffer as a conflict while rw+rw is
/// legal. `build_kernel_3_with(.., false)` is that access mode.
pub fn gather_packed_kernel(device: &wgpu::Device) -> &'static Kernel {
    GATHER_PACKED.get_or_init(|| {
        build_kernel_3_with(
            device,
            "mahbot-rlx-wgpu gather_packed",
            GATHER_PACKED_WGSL,
            "gather_packed",
            false,
        )
    })
}

/// Split-binding gather: table (ro) + uniform + idx (ro) + out (rw, separate buffer). For >4 GiB
/// arenas where the embedding output lies outside the table's bind window.
pub fn gather_split_kernel(device: &wgpu::Device) -> &'static Kernel {
    GATHER_SPLIT.get_or_init(|| {
        build_kernel_ro_u_ro_rw(
            device,
            "mahbot-rlx-wgpu gather_split",
            GATHER_SPLIT_WGSL,
            "gather",
            false,
        )
    })
}

pub fn gather_axis_kernel(device: &wgpu::Device) -> &'static Kernel {
    GATHER_AXIS.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu gather_axis",
            GATHER_AXIS_WGSL,
            "gather_axis",
        )
    })
}

/// The width `attention.wgsl` reads K and V at, settled when its module is built rather than carried
/// in the uniform: `Wide` reads one f32 a word, `Half` unpacks the two halves a word holds, and
/// `Packed` decodes a resident plane's codes and `f16` scales where they lie. The two numbers a
/// packed read divides by are literals in that module, so the module is cached by them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvRead {
    Wide,
    Half,
    Packed { head_dim: u32, block: u32 },
}

/// The attention module whose `%KV_AT%` token is bound to the read `kv` names. Three modules rather
/// than a branch inside one: `unpack2x16float` asks for `SHADER_F16_IN_F32` when naga validates the
/// module, so a shared module would refuse to build on an adapter without that capability even for a
/// step with no narrow plane — which is the fallback a wide run (`MAHBOT_KV_WIDTH=wide`) has to be
/// able to take.
fn attention_source(kv: KvRead) -> String {
    bind_kv_at(ATTENTION_WGSL, kv)
}

pub fn attention_kernel(device: &wgpu::Device, kv: KvRead) -> &'static Kernel {
    if let KvRead::Packed { head_dim, block } = kv {
        return packed_attention_kernel(
            &ATTENTION_PACKED,
            device,
            "mahbot-rlx-wgpu attention packed",
            "attention",
            head_dim,
            block,
        );
    }
    let (cell, label) = match kv {
        KvRead::Half => (&ATTENTION_HALF, "mahbot-rlx-wgpu attention half"),
        _ => (&ATTENTION, "mahbot-rlx-wgpu attention"),
    };
    cell.get_or_init(|| {
        build_kernel_3_with(device, label, &attention_source(kv), "attention", false)
    })
}

pub fn attention_decode_kernel(device: &wgpu::Device, kv: KvRead) -> &'static Kernel {
    if let KvRead::Packed { head_dim, block } = kv {
        return packed_attention_kernel(
            &ATTENTION_DECODE_PACKED,
            device,
            "mahbot-rlx-wgpu attention_decode packed",
            "attention_decode",
            head_dim,
            block,
        );
    }
    let (cell, label) = match kv {
        KvRead::Half => (
            &ATTENTION_DECODE_HALF,
            "mahbot-rlx-wgpu attention_decode half",
        ),
        _ => (&ATTENTION_DECODE, "mahbot-rlx-wgpu attention_decode"),
    };
    cell.get_or_init(|| {
        build_kernel_3_with(
            device,
            label,
            &attention_source(kv),
            "attention_decode",
            false,
        )
    })
}

pub fn attention_decode_online_kernel(device: &wgpu::Device, kv: KvRead) -> &'static Kernel {
    if let KvRead::Packed { head_dim, block } = kv {
        return packed_attention_kernel(
            &ATTENTION_DECODE_ONLINE_PACKED,
            device,
            "mahbot-rlx-wgpu attention_decode_online packed",
            "attention_decode_online",
            head_dim,
            block,
        );
    }
    let (cell, label) = match kv {
        KvRead::Half => (
            &ATTENTION_DECODE_ONLINE_HALF,
            "mahbot-rlx-wgpu attention_decode_online half",
        ),
        _ => (
            &ATTENTION_DECODE_ONLINE,
            "mahbot-rlx-wgpu attention_decode_online",
        ),
    };
    cell.get_or_init(|| {
        build_kernel_3_with(
            device,
            label,
            &attention_source(kv),
            "attention_decode_online",
            false,
        )
    })
}

/// One packed attention entry point at `(head_dim, block)`, built once and cached: the pair is
/// substituted into the module's source, so a second pair is a second module.
fn packed_attention_kernel(
    cache: &'static OnceLock<Mutex<HashMap<(u32, u32), &'static Kernel>>>,
    device: &wgpu::Device,
    label: &'static str,
    entry_point: &'static str,
    head_dim: u32,
    block: u32,
) -> &'static Kernel {
    let mut built = cache
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(kernel) = built.get(&(head_dim, block)) {
        return kernel;
    }
    let source = attention_source(KvRead::Packed { head_dim, block });
    let kernel: &'static Kernel = Box::leak(Box::new(build_kernel_3_with(
        device,
        label,
        &source,
        entry_point,
        false,
    )));
    built.insert((head_dim, block), kernel);
    kernel
}

/// The in-arena pack: one f32 row into the codes and `f16` scales a resident plane holds. Cached by
/// `(head_dim, block)` for the same reason the packed attention module is — both are substituted into
/// the source, and the block a byte belongs to has to be a constant divide.
pub fn kv_pack_kernel(device: &wgpu::Device, pack: mahbot_rlx_ir::op::KvPack) -> &'static Kernel {
    // Four codes to a word is the whole of the write: a block that is not a multiple of four would
    // leave its tail bytes unwritten, one that does not divide the head would straddle two heads, and
    // an odd block count would pair the last block's scale with the next head's first codes.
    if let Some(message) = pack.geometry_error() {
        panic!("mahbot-rlx-wgpu kv_pack: a pack that {message}");
    }
    let (head_dim, block) = (pack.head_dim as u32, pack.block as u32);
    let mut built = KV_PACK
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(kernel) = built.get(&(head_dim, block)) {
        return kernel;
    }
    let source = bind_kv_pack(KV_PACK_WGSL, head_dim, block);
    let kernel: &'static Kernel = Box::leak(Box::new(build_kernel(
        device,
        "mahbot-rlx-wgpu kv_pack",
        &source,
        "kv_pack",
    )));
    built.insert((head_dim, block), kernel);
    kernel
}

/// The in-arena unpack: packed resident rows back to the f32 values their codes and scales state.
pub fn kv_unpack_kernel(device: &wgpu::Device, pack: mahbot_rlx_ir::op::KvPack) -> &'static Kernel {
    if let Some(message) = pack.geometry_error() {
        panic!("mahbot-rlx-wgpu kv_unpack: a pack that {message}");
    }
    let (head_dim, block) = (pack.head_dim as u32, pack.block as u32);
    let mut built = KV_UNPACK
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(kernel) = built.get(&(head_dim, block)) {
        return kernel;
    }
    let source = bind_kv_pack(KV_UNPACK_WGSL, head_dim, block);
    let kernel: &'static Kernel = Box::leak(Box::new(build_kernel(
        device,
        "mahbot-rlx-wgpu kv_unpack",
        &source,
        "kv_unpack",
    )));
    built.insert((head_dim, block), kernel);
    kernel
}

/// Bind `kv_pack.wgsl`'s two width literals: the head the row is laid out in and the elements one
/// scale covers.
pub(crate) fn bind_kv_pack(body: &str, head_dim: u32, block: u32) -> String {
    let out = body
        .replace("%HEAD_DIM%", &head_dim.to_string())
        .replace("%BLOCK%", &block.to_string());
    assert!(
        !out.contains("%HEAD_DIM%") && !out.contains("%BLOCK%"),
        "a kv_pack marker survived its substitution"
    );
    out
}

pub fn attention_decode_merge_kernel(device: &wgpu::Device) -> &'static Kernel {
    ATTENTION_DECODE_MERGE.get_or_init(|| {
        build_kernel_3_with(
            device,
            "mahbot-rlx-wgpu attention_decode_merge",
            &attention_source(KvRead::Wide),
            "attention_decode_merge",
            false,
        )
    })
}

pub fn attention_mask_kernel(device: &wgpu::Device) -> &'static Kernel {
    ATTENTION_MASK.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu attention_mask",
            &attention_source(KvRead::Wide),
            "attention_mask",
        )
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionBandForm {
    pub chunks: u32,
    pub rows: u32,
}

/// The form [`attention_band_kernel`] is built with at `head_dim` on an adapter whose
/// [`attention_band_threads`] is `threads`, or `None` where no form of the kernel splits that width
/// into whole rows. Only a workgroup's row count moves — `rows = threads / chunks`, 128/64/32/16 at
/// the floor and 256/128/64/32 at the wide form for head widths 64/128/256/512.
pub fn attention_band_form_at(head_dim: u32, threads: u32) -> Option<AttentionBandForm> {
    if head_dim == 0 || !head_dim.is_multiple_of(ATTENTION_BAND_DIMS_PER_THREAD) {
        return None;
    }
    let chunks = head_dim / ATTENTION_BAND_DIMS_PER_THREAD;
    (chunks >= 2 && threads.is_multiple_of(chunks)).then_some(AttentionBandForm {
        chunks,
        rows: threads / chunks,
    })
}

/// [`attention_band_form_at`] at the guaranteed floor thread count, [`ATTENTION_BAND_MIN_THREADS`]:
/// the device-free answer the plan (`backend::attention_route::band_attention`) is decided on and
/// the widths a test holds the tile arithmetic to. Valid for a pipeline built at either thread
/// count, because the admitted widths are the same at both — the rows a device actually runs come
/// from [`attention_band_rows_for`] at its own [`attention_band_threads`].
pub fn attention_band_form(head_dim: u32) -> Option<AttentionBandForm> {
    attention_band_form_at(head_dim, ATTENTION_BAND_MIN_THREADS)
}

/// The module [`attention_band_kernel`] builds: the tile the adapter's workgroup storage affords
/// ([`attention_band_key_block_within`]), the constants the body names, the body with its `//
/// @unroll` blocks expanded and its staged-tile type bound, and `enable f16` ahead of them where
/// the tile is 16-bit (a global directive must lead the module).
fn attention_band_module(head_dim: u32, threads: u32, budget: u32, f16_stage: bool) -> String {
    let block =
        attention_band_key_block_within(head_dim, if f16_stage { 2 } else { 4 }, budget, threads);
    attention_band_source(head_dim, threads, block, f16_stage)
}

fn attention_band_source(head_dim: u32, threads: u32, block: u32, f16_stage: bool) -> String {
    let form = attention_band_form_at(head_dim, threads).unwrap_or_else(|| {
        panic!(
            "mahbot-rlx-wgpu: the band kernel has no form for head_dim {head_dim} at \
             {threads} threads"
        )
    });
    let body = bind_band_stage(
        ATTENTION_BAND_WGSL,
        if f16_stage { "vec4<f16>" } else { "vec4<f32>" },
    );
    let body = expand_band_loops(&body, block, ATTENTION_BAND_DIMS_PER_THREAD / 4);
    let constants = format!(
        "const BM: u32 = {rows}u;\nconst C: u32 = {chunks}u;\n\
         const DPER: u32 = {dims}u;\nconst THREADS: u32 = {threads}u;\n\
         const BK: u32 = {block}u;\n",
        rows = form.rows,
        chunks = form.chunks,
        dims = ATTENTION_BAND_DIMS_PER_THREAD,
    );
    if f16_stage {
        format!("enable f16;\n{constants}{body}")
    } else {
        format!("{constants}{body}")
    }
}

/// The band entry at `head_dim`, staged `f16` where the caller asks for it and the adapter can — the
/// env baseline and `Features::SHADER_F16` still gate it — and `f32` otherwise. A dense stand-in
/// keeps the adapter's own width; a windowed prompt pass asks for `f32`, because it replaces an f32
/// arrangement and the bound has to move the walk rather than the operands.
pub fn attention_band_kernel(device: &wgpu::Device, head_dim: u32, f16: bool) -> &'static Kernel {
    static BAND: OnceLock<Mutex<HashMap<(u32, u32, bool), &'static Kernel>>> = OnceLock::new();
    let f16_stage = f16
        && !mahbot_rlx_ir::env::flag("RLX_WGPU_ATTENTION_BAND_F32")
        && device.features().contains(wgpu::Features::SHADER_F16);
    let threads = attention_band_threads(device);
    let key = (head_dim, threads, f16_stage);
    let mut cache = BAND
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        // Poison-tolerant: a build that panicked must report its own message on the next call rather than
        // a lock error.
        .unwrap_or_else(|e| e.into_inner());
    if let Some(kernel) = cache.get(&key) {
        return kernel;
    }
    let source = attention_band_module(
        head_dim,
        threads,
        device.limits().max_compute_workgroup_storage_size,
        f16_stage,
    );
    let label = if f16_stage {
        "mahbot-rlx-wgpu attention_band"
    } else {
        "mahbot-rlx-wgpu attention_band_f32"
    };
    let kernel: &'static Kernel = Box::leak(Box::new(build_kernel_3_with(
        device,
        label,
        &source,
        "attention_band",
        false,
    )));
    cache.insert(key, kernel);
    kernel
}

/// Query rows one workgroup of [`attention_band_kernel`] takes (`BM` in the shader), for a head of
/// `head_dim`, at an explicit workgroup width: a thread owns [`ATTENTION_BAND_DIMS_PER_THREAD`]
/// dims and a row is `head_dim` wide, so the rows follow `threads / chunks`. Infallible for a width
/// the plan admitted: a width with no form is one the plan refused.
pub fn attention_band_rows_for(head_dim: u32, threads: u32) -> u32 {
    attention_band_form_at(head_dim, threads)
        .unwrap_or_else(|| {
            panic!(
                "mahbot-rlx-wgpu: the band kernel has no form for head_dim {head_dim} at \
                 {threads} threads"
            )
        })
        .rows
}

/// The plan-side row count: [`attention_band_rows_for`] at the floor thread count
/// ([`ATTENTION_BAND_MIN_THREADS`]), because the plan that admits a band step is device-free. 32 at
/// head width 256 (the model's sliding layers) and 16 at 512 (its global ones).
pub fn attention_band_rows(head_dim: u32) -> u32 {
    attention_band_rows_for(head_dim, ATTENTION_BAND_MIN_THREADS)
}

pub const ATTENTION_BAND_MAX_THREADS: u32 = 512;

/// Threads one workgroup of [`attention_band_kernel`] runs where the adapter cannot launch
/// [`ATTENTION_BAND_MAX_THREADS`]: the width every conforming WebGPU adapter can dispatch, because
/// the spec guarantees `maxComputeInvocationsPerWorkgroup >= 256`. It is also the width the
/// device-free answers are taken at ([`attention_band_form`], [`attention_band_rows`]) — the plan
/// decides a band step without a device, so it has to answer at the floor every device meets.
pub const ATTENTION_BAND_MIN_THREADS: u32 = 256;

/// The workgroup width to build [`attention_band_kernel`] with on `device`: Below the floor there
/// is nothing to fall back to: no conforming adapter reports fewer than 256, so an adapter that
/// does is refused here, naming the limit, rather than building a module its HAL would fail to
/// launch.
pub fn attention_band_threads(device: &wgpu::Device) -> u32 {
    let invocations = device.limits().max_compute_invocations_per_workgroup;
    if invocations >= ATTENTION_BAND_MAX_THREADS {
        ATTENTION_BAND_MAX_THREADS
    } else if invocations >= ATTENTION_BAND_MIN_THREADS {
        ATTENTION_BAND_MIN_THREADS
    } else {
        panic!(
            "mahbot-rlx-wgpu: the band kernel needs a workgroup of at least \
             {ATTENTION_BAND_MIN_THREADS} invocations, and this adapter reports \
             maxComputeInvocationsPerWorkgroup = {invocations}; no conforming WebGPU \
             adapter is below that floor"
        )
    }
}

/// Dims one thread of [`attention_band_kernel`] owns (`DPER` in the shader).
/// Held as `vec4` slots: Q, O and the V rows it accumulates are `DPER` f32 each,
/// all unrolled into registers, so `head_dim / this` is the chunk count — 16 at
/// head width 512, 8 at 256, 4 at 128, 2 at 64.
///
/// 32 at every width, at every thread count: the wider chunks halve the traffic
/// and lose 1.3–2.6×, because a second 32-f32 slice of Q and O a thread is what
/// halves the workgroups a core holds. [`attention_band_form_at`] carries the table.
pub const ATTENTION_BAND_DIMS_PER_THREAD: u32 = 32;

/// Head width above which no band step is served — the fused kernel's own
/// `MAX_HEAD_DIM`, and the widest head the form's chunk widths split into whole
/// rows. A width that is not a multiple of [`ATTENTION_BAND_DIMS_PER_THREAD`] is
/// refused with it: the shader's chunk is a constant, so a width it was not
/// built for would read the wrong dims rather than merely run slowly.
pub const ATTENTION_BAND_MAX_HEAD_DIM: u32 = 512;

/// A row split across a single chunk has nothing for the reduce to sum, and the pair form
/// would read the next query row's partials — so a 32-wide head is refused by name.
pub const ATTENTION_BAND_MIN_HEAD_DIM: u32 = 64;

/// Keys one block of [`attention_band_kernel`] stages: the largest power of two whose
/// per-key cost fits `budget`, less a sixteenth for driver padding. Two is the floor — a
/// 4-key block at head width 512 does not fit the 16 KiB guaranteed workgroup storage.
pub fn attention_band_key_block_within(
    head_dim: u32,
    stage_bytes: u32,
    budget: u32,
    threads: u32,
) -> u32 {
    let form = attention_band_form_at(head_dim, threads).unwrap_or_else(|| {
        panic!(
            "mahbot-rlx-wgpu: the band kernel has no form for head_dim {head_dim} at \
             {threads} threads"
        )
    });
    let chunks = form.chunks;
    let rows = form.rows;
    let per_key = head_dim * stage_bytes + rows * chunks * 4 + rows * 4;
    let limit = budget - budget / 16;
    let mut block = 32;
    while block > 2 && block * per_key > limit {
        block /= 2;
    }
    block
}

pub(crate) fn bind_band_stage(body: &str, stage: &str) -> String {
    let out = body.replace("%STAGE%", stage);
    assert!(
        !out.contains("%STAGE%"),
        "a band stage marker survived its substitution"
    );
    out
}

/// Bind `attention.wgsl`'s `%KV_AT%` token to the body that reads K/V: the f32 word, the half one,
/// whose two elements share a word, or a packed plane's code and `f16` scale. One token rather than a
/// uniform flag, because the width has to be settled when the module is validated — see
/// [`attention_source`] — and a packed read's block index has to be a constant divide.
pub(crate) fn bind_kv_at(body: &str, kv: KvRead) -> String {
    let read = match kv {
        KvRead::Wide => "return arena[base + i];".to_string(),
        KvRead::Half => "let h = base + i;\n    \
                         let pair = unpack2x16float(bitcast<u32>(arena[h >> 1u]));\n    \
                         return pair[h & 1u];"
            .to_string(),
        KvRead::Packed { head_dim, block } => format!(
            // `base` and `i` are bytes here: a code is one byte, at `base + i`, and its block's scale
            // sits `head_dim` bytes further on, one `f16` a block.
            "let byte = base + i;\n    \
             let code = (bitcast<u32>(arena[byte >> 2u]) >> ((byte & 3u) * 8u)) & 0xffu;\n    \
             let signed = f32(bitcast<i32>(code << 24u) >> 24u);\n    \
             let sb = base + {head_dim}u + (i / {block}u) * 2u;\n    \
             let scale = unpack2x16float(bitcast<u32>(arena[sb >> 2u]) >> ((sb & 3u) * 8u)).x;\n    \
             return signed * scale;"
        ),
    };
    let out = body.replace("%KV_AT%", &read);
    assert!(
        !out.contains("%KV_AT%"),
        "a kv_at marker survived its substitution"
    );
    out
}

/// Repeat the band body's `// @unroll <name>` … `// @end` blocks with the index as a literal: This
/// exists because WGSL has no way to ask for an unrolled loop and the module wgpu builds is the one
/// naga emits at dispatch: every `for` and `loop` leaves naga with a termination guard (`while
/// (true) { if (all(loop_bound == 0u)) break; … }`) that no backend can see through.
pub(crate) fn expand_band_loops(body: &str, keys: u32, slots: u32) -> String {
    let keys = expand_band_block(body, "kk", keys);
    expand_band_block(&keys, "j", slots)
}

fn expand_band_block(src: &str, name: &str, count: u32) -> String {
    let mut open: Vec<(String, Vec<String>)> = Vec::new();
    let mut out = String::with_capacity(src.len() * 2);
    fn emit(open: &mut [(String, Vec<String>)], out: &mut String, text: &str) {
        match open.last_mut() {
            Some((_, block)) => block.push(text.to_string()),
            None => {
                out.push_str(text);
                out.push('\n');
            }
        }
    }
    for line in src.lines() {
        let trimmed = line.trim_start();
        if let Some(inner) = trimmed.strip_prefix("// @unroll ") {
            let indent = &line[..line.len() - trimmed.len()];
            open.push((format!("{indent}|{}", inner.trim()), Vec::new()));
        } else if trimmed == "// @end" {
            let (stamp, block) = open.pop().expect("unbalanced // @end in a band kernel");
            let (indent, inner) = stamp.split_once('|').expect("block stamp");
            if inner == name {
                let find = format!("%{name}%");
                for n in 0..count {
                    for body_line in &block {
                        emit(
                            &mut open,
                            &mut out,
                            &body_line.replace(&find, &format!("{n}")),
                        );
                    }
                }
            } else {
                emit(&mut open, &mut out, &format!("{indent}// @unroll {inner}"));
                for body_line in &block {
                    emit(&mut open, &mut out, body_line);
                }
                emit(&mut open, &mut out, &format!("{indent}// @end"));
            }
        } else {
            emit(&mut open, &mut out, line);
        }
    }
    assert!(
        open.is_empty(),
        "unbalanced // @unroll {name} in a band kernel: {} block(s) left open",
        open.len()
    );
    assert!(
        !out.contains(&format!("%{name}%")),
        "a %{name}% marker survived its own expansion pass"
    );
    out
}

pub const ATTENTION_DECODE_MAX_HEAD_DIM: u32 = 128;

pub const ATTENTION_PARTS_DIM_CHUNK: u32 = 32;

/// Which attention kernel `Step::Attention` takes, from the extents the run actually walks
/// (`seq_q`/`seq_k` after active-extent scaling) rather than the lowered ones: every one-row step
/// whose head widths this form holds. There is deliberately **no key floor**.
pub fn attention_decode_eligible(seq_q: u32, seq_k: u32, head_dim: u32, v_head_dim: u32) -> bool {
    seq_q == 1
        // Not a floor: a step with no keys has nothing for this form to walk.
        && seq_k > 0
        && head_dim <= ATTENTION_DECODE_MAX_HEAD_DIM
        && v_head_dim <= ATTENTION_DECODE_MAX_HEAD_DIM
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionRoutes {
    pub decode: u64,
    pub decomposed: u64,
    pub serial: u64,
    pub band: u64,
}

static ATTENTION_DECODE_STEPS: AtomicU64 = AtomicU64::new(0);
static ATTENTION_SERIAL_STEPS: AtomicU64 = AtomicU64::new(0);
static ATTENTION_DECOMPOSED_STEPS: AtomicU64 = AtomicU64::new(0);
static ATTENTION_BAND_STEPS: AtomicU64 = AtomicU64::new(0);

pub fn attention_route_counts() -> AttentionRoutes {
    AttentionRoutes {
        decode: ATTENTION_DECODE_STEPS.load(Ordering::Relaxed),
        decomposed: ATTENTION_DECOMPOSED_STEPS.load(Ordering::Relaxed),
        serial: ATTENTION_SERIAL_STEPS.load(Ordering::Relaxed),
        band: ATTENTION_BAND_STEPS.load(Ordering::Relaxed),
    }
}

pub fn reset_attention_route_counts() {
    ATTENTION_DECODE_STEPS.store(0, Ordering::Relaxed);
    ATTENTION_SERIAL_STEPS.store(0, Ordering::Relaxed);
    ATTENTION_DECOMPOSED_STEPS.store(0, Ordering::Relaxed);
    ATTENTION_BAND_STEPS.store(0, Ordering::Relaxed);
}

pub(crate) fn note_attention_route(decode: bool) {
    let counter = if decode {
        &ATTENTION_DECODE_STEPS
    } else {
        &ATTENTION_SERIAL_STEPS
    };
    counter.fetch_add(1, Ordering::Relaxed);
}

/// One `Step::Attention` dispatch served by the band kernel — counted where the pipeline is chosen,
/// so it never joins `serial`'s tally.
pub(crate) fn note_attention_band_route() {
    ATTENTION_BAND_STEPS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_attention_decomposed_route() {
    ATTENTION_DECOMPOSED_STEPS.fetch_add(1, Ordering::Relaxed);
}

pub fn rope_kernel(device: &wgpu::Device) -> &'static Kernel {
    ROPE.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu rope", ROPE_WGSL, "rope"))
}

pub fn expand_kernel(device: &wgpu::Device) -> &'static Kernel {
    EXPAND.get_or_init(|| build_kernel_3(device, "mahbot-rlx-wgpu expand", EXPAND_WGSL, "expand"))
}

pub fn reverse_kernel(device: &wgpu::Device) -> &'static Kernel {
    REVERSE
        .get_or_init(|| build_kernel_3(device, "mahbot-rlx-wgpu reverse", REVERSE_WGSL, "reverse"))
}

pub fn quantize_i8_kernel(device: &wgpu::Device) -> &'static Kernel {
    QUANTIZE_I8.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu quantize_i8",
            QUANT_I8_WGSL,
            "quantize_i8",
        )
    })
}

pub fn dequantize_i8_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANTIZE_I8.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu dequantize_i8",
            QUANT_I8_WGSL,
            "dequantize_i8",
        )
    })
}

pub fn batch_norm_inference_kernel(device: &wgpu::Device) -> &'static Kernel {
    BN_INFER.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu batch_norm_inference",
            BATCH_NORM_INFERENCE_WGSL,
            "batch_norm_inference",
        )
    })
}

pub fn scaled_quant_scale_kernel(device: &wgpu::Device) -> &'static Kernel {
    SCALED_QUANT_SCALE.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu scaled_quant_scale",
            SCALED_LOWP_WGSL,
            "scaled_quant_scale",
        )
    })
}

pub fn scaled_quantize_kernel(device: &wgpu::Device) -> &'static Kernel {
    SCALED_QUANTIZE.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu scaled_quantize",
            SCALED_LOWP_WGSL,
            "scaled_quantize",
        )
    })
}

pub fn scaled_matmul_decode_kernel(device: &wgpu::Device) -> &'static Kernel {
    SCALED_MATMUL_DECODE.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu scaled_matmul_decode",
            SCALED_LOWP_WGSL,
            "scaled_matmul_decode",
        )
    })
}

pub fn gather_nd_kernel(device: &wgpu::Device) -> &'static Kernel {
    GATHER_ND.get_or_init(|| {
        build_kernel_3(
            device,
            "mahbot-rlx-wgpu gather_nd",
            INDEXING_ND_WGSL,
            "gather_nd",
        )
    })
}

pub fn gather_elements_kernel(device: &wgpu::Device) -> &'static Kernel {
    GATHER_ELEMENTS.get_or_init(|| {
        build_kernel_3(
            device,
            "mahbot-rlx-wgpu gather_elements",
            INDEXING_ND_WGSL,
            "gather_elements",
        )
    })
}

pub fn scatter_elements_kernel(device: &wgpu::Device) -> &'static Kernel {
    SCATTER_ELEMENTS.get_or_init(|| {
        build_kernel_3(
            device,
            "mahbot-rlx-wgpu scatter_elements",
            INDEXING_ND_WGSL,
            "scatter_elements",
        )
    })
}

pub fn scatter_nd_reduce_kernel(device: &wgpu::Device) -> &'static Kernel {
    SCATTER_ND_REDUCE.get_or_init(|| {
        build_kernel_3(
            device,
            "mahbot-rlx-wgpu scatter_nd_reduce",
            INDEXING_ND_WGSL,
            "scatter_nd_reduce",
        )
    })
}

pub fn copy_sanitize_kernel(device: &wgpu::Device) -> &'static Kernel {
    COPY_SANITIZE.get_or_init(|| {
        build_kernel_3(
            device,
            "mahbot-rlx-wgpu copy_sanitize",
            INDEXING_ND_WGSL,
            "copy_sanitize",
        )
    })
}

pub fn argmax_kernel(device: &wgpu::Device) -> &'static Kernel {
    ARGMAX.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu argmax", ARGMAX_WGSL, "argmax"))
}

pub fn pool2d_kernel(device: &wgpu::Device) -> &'static Kernel {
    POOL2D.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu pool2d", POOL2D_WGSL, "pool2d"))
}

pub fn conv2d_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV2D.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu conv2d", CONV2D_WGSL, "conv2d"))
}

pub fn im2col2d_kernel(device: &wgpu::Device) -> &'static Kernel {
    IM2COL2D.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu im2col2d",
            IM2COL2D_WGSL,
            "im2col2d",
        )
    })
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Conv1dImplicitParams {
    pub c_in: u32,
    pub c_out: u32,
    /// `c_in · kw` — the weight's row stride and the contraction.
    pub k_total: u32,
    pub w: u32,
    pub out_len: u32,
    pub kw: u32,
    pub dilation: u32,
    pub pad: u32,
    pub in_off: u32,
    pub w_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
    pub _p4: u32,
}

pub fn conv1d_implicit_supported(device: &wgpu::Device) -> bool {
    device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        && crate::device::wgpu_device().map(|d| d.backend) == Some(wgpu::Backend::Metal)
}

pub fn conv1d_implicit_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !conv1d_implicit_supported(device) {
        return None;
    }
    CONV1D_IMPLICIT
        .get_or_init(|| {
            try_build(
                device,
                "mahbot-rlx-wgpu conv1d_implicit",
                CONV1D_IMPLICIT_WGSL,
                "conv1d_implicit",
                build_kernel,
            )
        })
        .as_ref()
}

pub fn conv1d_tiled_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV1D_TILED.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu conv1d_tiled",
            CONV1D_TILED_WGSL,
            "conv1d_tiled",
        )
    })
}

pub fn pool1d_kernel(device: &wgpu::Device) -> &'static Kernel {
    POOL1D.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu pool1d", POOL1D_WGSL, "pool1d"))
}

pub fn pool3d_kernel(device: &wgpu::Device) -> &'static Kernel {
    POOL3D.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu pool3d", POOL3D_WGSL, "pool3d"))
}

pub fn conv1d_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV1D.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu conv1d", CONV1D_WGSL, "conv1d"))
}

pub fn conv3d_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV3D.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu conv3d", CONV3D_WGSL, "conv3d"))
}

pub fn conv3d_ctile_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV3D_CTILE.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu conv3d_ctile",
            CONV3D_CTILE_WGSL,
            "conv3d_ctile",
        )
    })
}

pub fn conv3d_ctile_w2_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV3D_CTILE_W2.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu conv3d_ctile_w2",
            CONV3D_CTILE_WGSL,
            "conv3d_ctile_w2",
        )
    })
}

pub fn conv3d_ctile_w4_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV3D_CTILE_W4.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu conv3d_ctile_w4",
            CONV3D_CTILE_WGSL,
            "conv3d_ctile_w4",
        )
    })
}

pub fn conv3d_ctile_w4c8_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV3D_CTILE_W4C8.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu conv3d_ctile_w4c8",
            CONV3D_CTILE_WGSL,
            "conv3d_ctile_w4c8",
        )
    })
}

/// A 2-D 3×3 conv (kernel `[1, 3, 3]`, stride 1, padding `[0, 1, 1]`), its weights in workgroup
/// memory; see [`Conv3dParams::is_k3`].
pub fn conv3d_k3_c8_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV3D_K3_C8.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu conv3d_k3_c8",
            CONV3D_CTILE_WGSL,
            "conv3d_k3_c8",
        )
    })
}

pub fn conv3d_topk_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV3D_TOPK.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu conv3d_topk",
            CONV3D_CTILE_WGSL,
            "conv3d_topk",
        )
    })
}

pub fn conv3d_argmax_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV3D_ARGMAX.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu conv3d_argmax",
            CONV3D_CTILE_WGSL,
            "conv3d_argmax",
        )
    })
}

pub fn conv_transpose3d_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV_TRANSPOSE3D.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu conv_transpose3d",
            CONV_TRANSPOSE3D_WGSL,
            "conv_transpose3d",
        )
    })
}

pub fn conv_transpose2d_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV_TRANSPOSE2D.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu conv_transpose2d",
            CONV_TRANSPOSE3D_WGSL,
            "conv_transpose2d",
        )
    })
}

pub fn conv_transpose2d_tiled_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV_TRANSPOSE2D_TILED.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu conv_transpose2d_tiled",
            CONV_TRANSPOSE2D_TILED_WGSL,
            "conv_transpose2d_tiled",
        )
    })
}

pub fn scatter_add_kernel(device: &wgpu::Device) -> &'static Kernel {
    SCATTER_ADD.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu scatter_add",
            SCATTER_ADD_WGSL,
            "scatter_add",
        )
    })
}

pub fn topk_kernel(device: &wgpu::Device) -> &'static Kernel {
    TOPK.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu topk", TOPK_WGSL, "topk"))
}

pub fn welch_peaks_gpu_kernel(device: &wgpu::Device) -> &'static Kernel {
    WELCH_PEAKS_GPU.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu welch_peaks_gpu",
            WELCH_PEAKS_GPU_WGSL,
            "welch_peaks_gpu",
        )
    })
}

pub fn grouped_matmul_kernel(device: &wgpu::Device) -> &'static Kernel {
    GROUPED_MATMUL.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu grouped_matmul",
            GROUPED_MATMUL_WGSL,
            "grouped_matmul",
        )
    })
}

pub fn sample_kernel(device: &wgpu::Device) -> &'static Kernel {
    SAMPLE.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu sample", SAMPLE_WGSL, "sample"))
}

pub fn selective_scan_kernel(device: &wgpu::Device) -> &'static Kernel {
    SELECTIVE_SCAN.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu selective_scan",
            SELECTIVE_SCAN_WGSL,
            "selective_scan",
        )
    })
}

pub fn gated_delta_net_kernel(device: &wgpu::Device) -> &'static Kernel {
    GATED_DELTA_NET.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu gated_delta_net",
            GATED_DELTA_NET_WGSL,
            "gated_delta_net",
        )
    })
}

pub fn mamba2_kernel(device: &wgpu::Device) -> &'static Kernel {
    MAMBA2.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu mamba2", MAMBA2_WGSL, "mamba2"))
}

pub fn gru_kernel(device: &wgpu::Device) -> &'static Kernel {
    GRU.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu gru", GRU_WGSL, "gru"))
}

pub fn rnn_kernel(device: &wgpu::Device) -> &'static Kernel {
    RNN.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu rnn", RNN_WGSL, "rnn"))
}

pub fn lstm_kernel(device: &wgpu::Device) -> &'static Kernel {
    LSTM.get_or_init(|| build_kernel(device, "mahbot-rlx-wgpu lstm", LSTM_WGSL, "lstm"))
}

pub fn dequant_matmul_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANT_MATMUL.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu dequant_matmul",
            DEQUANT_MATMUL_WGSL,
            "dequant_matmul",
        )
    })
}

pub fn dequant_matmul_mlx_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANT_MATMUL_MLX.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu dequant_matmul_mlx",
            DEQUANT_MATMUL_MLX_WGSL,
            "dequant_matmul_mlx",
        )
    })
}

pub fn dequant_gguf_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANT_GGUF.get_or_init(|| {
        build_kernel_3(
            device,
            "mahbot-rlx-wgpu dequant_gguf",
            DEQUANT_GGUF_WGSL,
            "dequant_gguf",
        )
    })
}

pub fn matmul_bt_kernel(device: &wgpu::Device) -> &'static Kernel {
    MATMUL_BT.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu matmul_bt",
            MATMUL_WGSL,
            "matmul_bt",
        )
    })
}

pub fn dequant_gemv_gguf_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANT_GEMV_GGUF.get_or_init(|| {
        let source = dequant_gemv_gguf_no_subgroup_wgsl();
        build_kernel_ro_u_ro_rw(
            device,
            "mahbot-rlx-wgpu dequant_gemv_gguf",
            &source,
            "dequant_gemv",
            true,
        )
    })
}

pub fn dequant_gemv_gguf_tiled_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANT_GEMV_GGUF_TILED.get_or_init(|| {
        let source = dequant_gemv_gguf_no_subgroup_wgsl();
        build_kernel_ro_u_ro_rw(
            device,
            "mahbot-rlx-wgpu dequant_gemv_gguf_tiled",
            &source,
            "dequant_gemv_tiled",
            true,
        )
    })
}

/// The subgroup-reduction entry of `dequant_gemv_gguf.wgsl`: each output column reduced by one
/// whole subgroup, `GEMV_WIDE_THREADS` invocations per workgroup, the lane partials combined by
/// `subgroupAdd`. Built from the whole file ([`DEQUANT_GEMV_GGUF_WIDE_WGSL`], with the f16 block
/// spliced where the adapter admits it and `cols_per_wg` spliced over the walk's bound by
/// `dequant_gemv_gguf_wide_wgsl`) rather than the prefix up to this arm's marker: only the wide
/// module names a subgroup built-in, and wgpu refuses such a module without `Features::SUBGROUP`.
pub fn dequant_gemv_gguf_wide_kernel(device: &wgpu::Device, cols_per_wg: u32) -> &'static Kernel {
    DEQUANT_GEMV_GGUF_WIDE.get_or_init(|| {
        let source = dequant_gemv_gguf_wide_wgsl(cols_per_wg);
        build_kernel_ro_u_ro_rw(
            device,
            "mahbot-rlx-wgpu dequant_gemv_gguf_wide",
            &source,
            "dequant_gemv_wide",
            true,
        )
    })
}

pub fn dequant_gemv_gguf_wide_ilp_kernel(
    device: &wgpu::Device,
    cols_per_wg: u32,
) -> &'static Kernel {
    DEQUANT_GEMV_GGUF_WIDE_ILP.get_or_init(|| {
        let source = dequant_gemv_gguf_wide_wgsl(cols_per_wg);
        build_kernel_ro_u_ro_rw(
            device,
            "mahbot-rlx-wgpu dequant_gemv_gguf_wide_ilp",
            &source,
            "dequant_gemv_wide_ilp",
            true,
        )
    })
}

pub fn gguf_subgroup_probe_kernel(device: &wgpu::Device) -> &'static Kernel {
    GGUF_SUBGROUP_PROBE.get_or_init(|| {
        let label = "mahbot-rlx-wgpu gguf subgroup probe";
        let module = kernel_module(device, label, GGUF_SUBGROUP_PROBE_WGSL);
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("gemv_subgroup_probe"),
            compilation_options: Default::default(),
            cache: None,
        });
        Kernel { pipeline, bgl }
    })
}

pub fn dequant_gemm_q1_0_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANT_GEMM_Q1_0.get_or_init(|| {
        build_kernel_ro_u_ro_rw(
            device,
            "mahbot-rlx-wgpu dequant_gemm_q1_0",
            DEQUANT_GEMM_Q1_0_WGSL,
            "dequant_gemm_q1_0",
            false,
        )
    })
}

/// Multi-row Q4_K GEMM (`m > 1`): one thread per column covers 8 rows, or — when the encoder puts
/// the dispatch on the split geometry, because it would otherwise be too small to fill the GPU —
/// half a column's contraction each, two threads to a column.
pub fn dequant_gemm_q4k_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANT_GEMM_Q4K.get_or_init(|| {
        build_kernel_ro_u_ro_rw(
            device,
            "mahbot-rlx-wgpu dequant_gemm_q4k",
            DEQUANT_GEMM_GGUF_WGSL,
            "dequant_gemm_q4k",
            false,
        )
    })
}

pub fn dequant_gemm_q6k_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANT_GEMM_Q6K.get_or_init(|| {
        build_kernel_ro_u_ro_rw(
            device,
            "mahbot-rlx-wgpu dequant_gemm_q6k",
            DEQUANT_GEMM_GGUF_WGSL,
            "dequant_gemm_q6k",
            false,
        )
    })
}

/// Multi-row Q8_0 GEMM (`m > 1`): one thread per column covers 8 rows. Same binding set as the
/// K-quant entries; its 34-byte blocks are read as the nine whole words that cover one, whatever
/// half of a word the stride puts them on.
pub fn dequant_gemm_q8_0_kernel(device: &wgpu::Device) -> &'static Kernel {
    if !mahbot_rlx_ir::env::flag_or("RLX_WGPU_Q8_0_BLOCK_WORDS", true) {
        return dequant_gemm_q8_0_reassembly_kernel(device);
    }
    DEQUANT_GEMM_Q8_0.get_or_init(|| {
        build_kernel_ro_u_ro_rw(
            device,
            "mahbot-rlx-wgpu dequant_gemm_q8_0",
            DEQUANT_GEMM_GGUF_WGSL,
            "dequant_gemm_q8_0",
            false,
        )
    })
}

pub fn dequant_gemm_q8_0_reassembly_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANT_GEMM_Q8_0_REASSEMBLY.get_or_init(|| {
        build_kernel_ro_u_ro_rw(
            device,
            "mahbot-rlx-wgpu dequant_gemm_q8_0_reassembly",
            DEQUANT_GEMM_GGUF_WGSL,
            "dequant_gemm_q8_0_reassembly",
            false,
        )
    })
}

pub(crate) const COOP_GEMM_TILE_M: u32 = 32;
pub(crate) const COOP_GEMM_TILE_N: u32 = 128;
pub(crate) const COOP_GEMM_TILE_K: u32 = 16;

pub(crate) const COOP_GEMM_TAIL_M: u32 = 16;

/// Workgroup storage `dequant_gemm_coop_gguf.wgsl` declares: two 1 KiB ping-pong A panels, a 4 KiB
/// decoded-weight stage and the 256 B of zero lanes the accumulators are seeded from. Named here
/// because the kernel getters refuse a device below it rather than letting
/// `create_compute_pipeline` fail.
const COOP_GEMM_GGUF_STORAGE: u32 =
    2 * COOP_GEMM_TILE_M * COOP_GEMM_TILE_K * 2 + COOP_GEMM_TILE_K * COOP_GEMM_TILE_N * 2 + 256;

/// The dispatch [`dequant_gemm_coop_kernel`] makes for a call: whole 32-row tiles on both axes,
/// except that the last row group may be the short one. Public because a measurement that prints
/// the grid a cell dispatched has to read it from the module that dispatches rather than restate
/// it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CoopGrid {
    pub cols: u32,
    pub tiles: u32,
    /// Whether the last row group is the short `COOP_GEMM_TAIL_M`-row form: the rows left after the
    /// whole tiles number that or fewer. It is anchored at the prompt's end rather than at a tile
    /// boundary, so it never grows the output slab; at a remainder below sixteen it re-writes the rows
    /// the group before it wrote — fifteen at a remainder of one.
    pub tail: bool,
}

pub fn coop_gemm_gguf_grid(m: u32, ncols: u32) -> CoopGrid {
    let rem = m % COOP_GEMM_TILE_M;
    CoopGrid {
        cols: ncols.div_ceil(COOP_GEMM_TILE_N),
        tiles: m.div_ceil(COOP_GEMM_TILE_M),
        tail: rem > 0 && rem <= COOP_GEMM_TAIL_M,
    }
}

/// The packed-weight GEMM through the hardware matrix units (Q4_K / Q6_K / Q8_0, the multi-row
/// form): the weight is decoded from its packed bytes into a workgroup f16 stage and multiplied
/// with an f32 cooperative accumulator. A device refusing a pipeline is a fact the route has to
/// answer with the row-grouped tile, so the refusal is `None`.
pub fn dequant_gemm_coop_kernel(scheme_id: u32, device: &wgpu::Device) -> Option<&'static Kernel> {
    let (cell, entry) = match scheme_id {
        0 => (&DEQUANT_GEMM_COOP_Q4K, "dequant_gemm_coop_q4k"),
        2 => (&DEQUANT_GEMM_COOP_Q6K, "dequant_gemm_coop_q6k"),
        20 => (&DEQUANT_GEMM_COOP_Q8_0, "dequant_gemm_coop_q8_0"),
        _ => return None,
    };
    let feats = device.features();
    if !feats.contains(wgpu::Features::SHADER_F16)
        || !feats.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        || device.limits().max_compute_workgroup_storage_size < COOP_GEMM_GGUF_STORAGE
    {
        return None;
    }
    cell.get_or_init(|| {
        refused_as_none(device, "mahbot-rlx-wgpu dequant_gemm_coop_gguf", || {
            build_kernel_ro_u_ro_rw(
                device,
                "mahbot-rlx-wgpu dequant_gemm_coop_gguf",
                DEQUANT_GEMM_COOP_GGUF_WGSL,
                entry,
                false,
            )
        })
    })
    .as_ref()
}

pub fn fused_residual_ln_kernel(device: &wgpu::Device) -> &'static Kernel {
    FUSED_RESIDUAL_LN.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu fused_residual_ln",
            FUSED_RESIDUAL_LN_WGSL,
            "fused_residual_ln",
        )
    })
}

pub fn fused_residual_ln_tee_vec4_kernel(device: &wgpu::Device) -> &'static Kernel {
    FUSED_RESIDUAL_LN_TEE_VEC4.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu fused_residual_ln_tee vec4",
            FUSED_RESIDUAL_LN_TEE_VEC4_WGSL,
            "fused_residual_ln_tee",
        )
    })
}

pub fn fused_residual_ln_tee_kernel(device: &wgpu::Device) -> &'static Kernel {
    FUSED_RESIDUAL_LN_TEE.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu fused_residual_ln_tee",
            FUSED_RESIDUAL_LN_TEE_WGSL,
            "fused_residual_ln_tee",
        )
    })
}

pub fn fused_residual_rms_norm_kernel(device: &wgpu::Device) -> &'static Kernel {
    FUSED_RESIDUAL_RMS_NORM.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu fused_residual_rms_norm",
            FUSED_RESIDUAL_RMS_NORM_WGSL,
            "fused_residual_rms_norm",
        )
    })
}

pub fn ada_layer_norm_kernel(device: &wgpu::Device) -> &'static Kernel {
    ADA_LAYER_NORM.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu ada_layer_norm",
            ADA_LAYER_NORM_WGSL,
            "ada_layer_norm",
        )
    })
}

pub fn gated_residual_kernel(device: &wgpu::Device) -> &'static Kernel {
    GATED_RESIDUAL.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu gated_residual",
            GATED_RESIDUAL_WGSL,
            "gated_residual",
        )
    })
}

pub fn matmul_qkv_kernel(device: &wgpu::Device) -> &'static Kernel {
    MATMUL_QKV.get_or_init(|| {
        build_kernel(
            device,
            "mahbot-rlx-wgpu matmul_qkv",
            MATMUL_QKV_WGSL,
            "matmul_qkv",
        )
    })
}

/// The split-QKV f32 cooperative kernel: one dispatch writing Q, K and V straight into their own
/// slots. `None` when the feature is missing or the driver refuses the build, and the caller keeps
/// the plain `matmul_qkv`.
pub fn matmul_qkv_coop_f32_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
    {
        return None;
    }
    MATMUL_QKV_COOP_F32
        .get_or_init(|| {
            try_build(
                device,
                "mahbot-rlx-wgpu matmul_qkv_coop_f32",
                MATMUL_QKV_COOP_F32_WGSL,
                "matmul_qkv_coop_f32",
                build_kernel,
            )
        })
        .as_ref()
}

pub fn matmul_qkv_coop_f16_vk_f32acc_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !coop_f16_vk_f32acc_device_ready(device) {
        return None;
    }
    MATMUL_QKV_COOP_F16_VK_F32ACC
        .get_or_init(|| {
            try_build(
                device,
                "mahbot-rlx-wgpu matmul_qkv_coop_f16_vk_f32acc",
                MATMUL_QKV_COOP_F16_VK_F32ACC_WGSL,
                "matmul_qkv_coop_f16_vk_f32acc",
                build_kernel_coop_f16_vk,
            )
        })
        .as_ref()
}

pub fn matmul_qkv_coop_f16_vk_widen_f32acc_kernel(
    device: &wgpu::Device,
) -> Option<&'static Kernel> {
    if !coop_f16_vk_f32acc_device_ready(device) {
        return None;
    }
    MATMUL_QKV_COOP_F16_VK_WIDEN_F32ACC
        .get_or_init(|| {
            try_build(
                device,
                "mahbot-rlx-wgpu matmul_qkv_coop_f16_vk_widen_f32acc",
                MATMUL_QKV_COOP_F16_VK_WIDEN_F32ACC_WGSL,
                "matmul_qkv_coop_f16_vk_widen_f32acc",
                build_kernel_coop_f16_vk,
            )
        })
        .as_ref()
}

pub fn matmul_qkv_coop_f16_vk_active_kernel(
    device: &wgpu::Device,
    n: u32,
) -> Option<&'static Kernel> {
    pick_coop_f16_vk_matmul(
        device,
        n,
        matmul_qkv_coop_f16_vk_kernel,
        matmul_qkv_coop_f16_vk_f32acc_kernel,
        matmul_qkv_coop_f16_vk_widen_kernel,
        matmul_qkv_coop_f16_vk_widen_f32acc_kernel,
    )
}

/// The split-QKV 16×16-tile Vulkan CoopF16 kernel reading B with `coopLoadT`. `None` when the
/// device is not eligible for this family, or when the driver refuses the build.
pub fn matmul_qkv_coop_f16_vk_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !coop_f16_vk_device_ready(device) {
        return None;
    }
    MATMUL_QKV_COOP_F16_VK
        .get_or_init(|| {
            try_build(
                device,
                "mahbot-rlx-wgpu matmul_qkv_coop_f16_vk",
                MATMUL_QKV_COOP_F16_VK_WGSL,
                "matmul_qkv_coop_f16_vk",
                build_kernel_coop_f16_vk,
            )
        })
        .as_ref()
}

/// The split-QKV 16×16-tile Vulkan CoopF16 kernel reading B with `coopLoad`. `None` when the device
/// is not eligible for this family, or when the driver refuses the build.
pub fn matmul_qkv_coop_f16_vk_widen_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !coop_f16_vk_device_ready(device) {
        return None;
    }
    MATMUL_QKV_COOP_F16_VK_WIDEN
        .get_or_init(|| {
            try_build(
                device,
                "mahbot-rlx-wgpu matmul_qkv_coop_f16_vk_widen",
                MATMUL_QKV_COOP_F16_VK_WIDEN_WGSL,
                "matmul_qkv_coop_f16_vk_widen",
                build_kernel_coop_f16_vk,
            )
        })
        .as_ref()
}

#[cfg(test)]
mod tests {
    use super::{
        ATTENTION_DECODE_MAX_HEAD_DIM, ATTENTION_WGSL, CONV_TRANSPOSE2D_TILED_WGSL,
        ELEMENTWISE_REGION_WGSL, FRAMES_WGSL, FRAMES_WORKGROUP, FUSED_RESIDUAL_LN_TEE_VEC4_WGSL,
        LAYERNORM_VEC4_WGSL, MATMUL_COOP_F32_DIRECT_WGSL, MATMUL_COOP_F32_EDGE_WGSL,
        MATMUL_COOP_F32_PORTABLE_WGSL, MATMUL_COOP_F32_WGSL, MATMUL_GEMV_WGSL, MATMUL_WGSL,
        MATMUL_WIDE_NV_WGSL, MATMUL_WIDE_VEC4_WGSL, MATMUL_WIDE_WGSL, NORM_VEC4_LANES,
        SAMPLE_LANES, SAMPLE_STAGE, SAMPLE_WGSL, SNAKE_BETA_WG, SNAKE_BETA_WGSL, TILED_TILE_CO,
        TILED_TILE_U, WIDE_TAIL_M, WideGrid, WideVariant, conv_transpose2d_tiled_grid, wide_grid,
    };

    const ATTENTION_DECODE_LANES: u32 = 64;

    fn parse_kernel(name: &str, src: &str) -> naga::Module {
        let src = super::with_numeric_helpers_as(src, false);
        naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{name}: {e:?}"))
    }

    #[test]
    fn the_band_admits_the_same_widths_at_the_floor_and_the_wide_form() {
        use super::{
            ATTENTION_BAND_MAX_THREADS, ATTENTION_BAND_MIN_THREADS, attention_band_form_at,
        };
        for threads in [ATTENTION_BAND_MIN_THREADS, ATTENTION_BAND_MAX_THREADS] {
            for hd in [64u32, 128, 256, 512] {
                let form = attention_band_form_at(hd, threads)
                    .unwrap_or_else(|| panic!("hd={hd} has no form at {threads} threads"));
                assert_eq!(
                    form.chunks * form.rows,
                    threads,
                    "hd={hd} at {threads} threads must split into whole rows"
                );
            }
            for hd in [
                32u32, 96, 160, 192, 224, 288, 320, 352, 384, 416, 448, 480, 544,
            ] {
                assert!(
                    attention_band_form_at(hd, threads).is_none(),
                    "hd={hd} must have no form at {threads} threads"
                );
            }
        }
    }

    #[test]
    fn frames_shader_matches_its_dispatch_geometry() {
        let module = parse_kernel("frames.wgsl", FRAMES_WGSL);
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("wgsl validate without any optional capability");
        assert_eq!(
            module
                .entry_points
                .iter()
                .map(|e| e.name.as_str())
                .collect::<Vec<_>>(),
            vec!["frames"],
            "one compute entry, and it the one `run.rs` sets as the pipeline"
        );
        assert_eq!(
            module.entry_points[0].workgroup_size,
            [FRAMES_WORKGROUP, 1, 1],
            "the shader's own workgroup size must be the Rust constant `run.rs` dispatches with"
        );
        assert!(
            FRAMES_WGSL.contains(&format!("const WG: u32 = {FRAMES_WORKGROUP}u;")),
            "the shader must declare its workgroup size from `FRAMES_WORKGROUP`: it also strides \
             its invocations by it, so two copies of that number could be two different strides"
        );
    }

    #[test]
    fn sample_shader_matches_its_dispatch_geometry() {
        let module = parse_kernel("sample.wgsl", SAMPLE_WGSL);
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("sample.wgsl validates under the WebGPU baseline");
        const BASELINE_WORKGROUP_STORAGE: u32 = 16_384;
        let mut layouter = naga::proc::Layouter::default();
        layouter
            .update(module.to_ctx())
            .expect("sample.wgsl's types lay out");
        let mut bytes = 0u32;
        for (_, var) in module.global_variables.iter() {
            if var.space == naga::AddressSpace::WorkGroup {
                bytes += layouter[var.ty].size;
            }
        }
        assert!(
            bytes < BASELINE_WORKGROUP_STORAGE,
            "sample.wgsl's workgroup storage is {bytes} B, not under the \
             {BASELINE_WORKGROUP_STORAGE} B WebGPU baseline"
        );
        assert!(
            SAMPLE_WGSL.contains(&format!("const LANES: u32 = {SAMPLE_LANES}u;")),
            "sample.wgsl must declare `LANES` from `SAMPLE_LANES` ({SAMPLE_LANES})"
        );
        assert!(
            SAMPLE_WGSL.contains(&format!("const STAGE: u32 = {SAMPLE_STAGE}u;")),
            "sample.wgsl must declare `STAGE` from `SAMPLE_STAGE` ({SAMPLE_STAGE})"
        );
    }

    #[test]
    fn snake_beta_shader_matches_its_dispatch_geometry() {
        let module = parse_kernel("snake_beta.wgsl", SNAKE_BETA_WGSL);
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("snake_beta.wgsl validates under the WebGPU baseline");
        assert!(
            SNAKE_BETA_WGSL.contains(&format!("@workgroup_size({SNAKE_BETA_WG})")),
            "snake_beta.wgsl must declare `@workgroup_size({SNAKE_BETA_WG})`: the run \
             divides a row by `SNAKE_BETA_WG`"
        );
    }

    #[test]
    fn vec4_norm_shaders_match_their_dispatch_geometry() {
        for (name, src) in [
            ("layernorm_vec4.wgsl", LAYERNORM_VEC4_WGSL),
            (
                "fused_residual_ln_tee_vec4.wgsl",
                FUSED_RESIDUAL_LN_TEE_VEC4_WGSL,
            ),
        ] {
            let module = parse_kernel(name, src);
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} must validate under the WebGPU baseline: {e:?}"));
            assert!(
                src.contains(&format!("@workgroup_size({NORM_VEC4_LANES})")),
                "{name} must declare `@workgroup_size({NORM_VEC4_LANES})`: the run \
                 dispatches `NORM_VEC4_LANES` lanes per row"
            );
            assert!(
                src.contains(&format!("const WG: u32 = {NORM_VEC4_LANES}u;")),
                "{name} must stride its invocations by `NORM_VEC4_LANES` too: the two \
                 numbers live in one file and a drift between them would leave a row's \
                 tail unread"
            );
        }
    }

    #[test]
    fn the_f32_attention_module_validates_without_half_storage() {
        // The wide fallback has to be able to build attention on an adapter without
        // `SHADER_F16_IN_F32`: the f32 rendering validates under the WebGPU baseline, and the raw
        // source is not a module at all — a build from it would ship the token as WGSL.
        assert!(
            super::ATTENTION_WGSL.contains("%KV_AT%"),
            "attention.wgsl keeps its `%KV_AT%` token, which `kernels::bind_kv_at` binds"
        );
        let src = super::attention_source(super::KvRead::Wide);
        let module = parse_kernel("attention.wgsl", &src);
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|e| {
            panic!("the f32 K/V attention module must validate under the WebGPU baseline: {e:?}")
        });
    }

    #[test]
    fn the_narrow_readers_parse_under_half_storage() {
        // `unpack2x16float` and `pack2x16float` are what a narrow plane is read and written with —
        // two halves a word, or a packed row's `f16` scale beside its codes — and naga asks for
        // `SHADER_F16_IN_F32` the moment one appears, the same downlevel flag
        // `device::half_storage_supported()` reports. The product builds no narrow graph without it.
        let attention_half = super::attention_source(super::KvRead::Half);
        let attention_packed = super::attention_source(super::KvRead::Packed {
            head_dim: 128,
            block: 32,
        });
        let kv_pack = super::bind_kv_pack(super::KV_PACK_WGSL, 128, 32);
        let kv_unpack = super::bind_kv_pack(super::KV_UNPACK_WGSL, 128, 32);
        for (name, src) in [
            ("attention.wgsl (half)", attention_half.as_str()),
            ("attention.wgsl (packed)", attention_packed.as_str()),
            ("cast_arena_half.wgsl", super::CAST_ARENA_HALF_WGSL),
            ("kv_pack.wgsl", kv_pack.as_str()),
            ("kv_unpack.wgsl", kv_unpack.as_str()),
        ] {
            let module = parse_kernel(name, src);
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} must validate under half storage: {e:?}"));
        }
    }

    #[test]
    fn coop_f16_f32acc_shader_parses_and_validates() {
        let src = super::MATMUL_COOP_F16_F32ACC_WGSL;
        let module = parse_kernel("matmul_coop_f16_f32acc.wgsl", src);
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::SHADER_FLOAT16
                | naga::valid::Capabilities::COOPERATIVE_MATRIX,
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("must validate with f16 and cooperative matrices: {e:?}"));
        assert_eq!(
            module
                .entry_points
                .iter()
                .map(|e| e.name.as_str())
                .collect::<Vec<_>>(),
            vec!["matmul_coop_f16_f32acc"],
            "one compute entry, and it the one the lowering sets as the pipeline"
        );
        assert!(
            src.contains("@workgroup_size(64)"),
            "the tile is assembled by two 32-wide subgroups from one 64-thread \
             workgroup: `coop_f16_f32acc_admits`' 64x64x32 grid and the probe's \
             single 64-thread launch both assume it"
        );
    }

    #[test]
    fn every_cooperative_matrix_shader_parses_and_validates() {
        const VALIDATED_ELSEWHERE: [&str; 2] =
            ["dequant_gemm_coop_gguf.wgsl", "matmul_coop_f16_f32acc.wgsl"];
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/kernels");
        let mut validated = 0;
        for path in std::fs::read_dir(dir)
            .expect("src/kernels")
            .map(|entry| entry.expect("a directory entry").path())
        {
            let name = path.file_name().expect("a file name").to_string_lossy();
            if path.extension().is_none_or(|x| x != "wgsl")
                || VALIDATED_ELSEWHERE.contains(&name.as_ref())
            {
                continue;
            }
            let src = std::fs::read_to_string(&path).expect("a shader source");
            if !src.contains("enable wgpu_cooperative_matrix;") {
                continue;
            }
            let f16 = src.contains("enable f16;");
            let mut caps = naga::valid::Capabilities::COOPERATIVE_MATRIX;
            if f16 {
                caps |= naga::valid::Capabilities::SHADER_FLOAT16;
            }
            let module = parse_kernel(&name, &src);
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps)
                .validate(&module)
                .unwrap_or_else(|e| {
                    panic!(
                        "{name} must validate with cooperative matrices{}: {e:?}",
                        if f16 { " and f16" } else { "" }
                    )
                });
            validated += 1;
        }
        assert!(
            validated > 0,
            "the directory walk found the cooperative shaders"
        );
    }

    #[test]
    fn every_conv_gemm_kernel_stores_c_at_the_steps_row_stride() {
        for (name, src) in [
            ("matmul.wgsl", MATMUL_WGSL),
            ("matmul_wide.wgsl", MATMUL_WIDE_WGSL),
            ("matmul_wide_nv.wgsl", MATMUL_WIDE_NV_WGSL),
            ("matmul_wide_vec4.wgsl", MATMUL_WIDE_VEC4_WGSL),
            ("matmul_gemv.wgsl", MATMUL_GEMV_WGSL),
            ("matmul_coop_f32.wgsl", MATMUL_COOP_F32_WGSL),
            ("matmul_coop_f32_direct.wgsl", MATMUL_COOP_F32_DIRECT_WGSL),
            (
                "matmul_coop_f32_portable.wgsl",
                MATMUL_COOP_F32_PORTABLE_WGSL,
            ),
            ("matmul_coop_f32_edge.wgsl", MATMUL_COOP_F32_EDGE_WGSL),
        ] {
            assert!(
                src.contains("* params.c_ld"),
                "{name} must store C at `params.c_ld`, the step's row stride"
            );
        }
    }

    #[test]
    fn a_refused_shader_is_a_value_on_a_real_device() {
        if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, crate::is_available()) {
            return;
        }
        let Some(dev) = crate::device::wgpu_device() else {
            return;
        };
        assert!(
            super::try_build(
                &dev.device,
                "mahbot-rlx-wgpu refusal probe",
                "not wgsl",
                "main",
                super::build_kernel,
            )
            .is_none(),
            "a module naga rejects must answer None"
        );
    }

    #[test]
    fn band_shader_parses_and_validates_at_both_stagings() {
        for (head_dim, threads) in [(256u32, super::ATTENTION_BAND_MIN_THREADS), (512, 512)] {
            for budget in [16 * 1024, 32 * 1024] {
                for f16_stage in [true, false] {
                    let src = super::attention_band_module(head_dim, threads, budget, f16_stage);
                    let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| {
                        panic!(
                            "attention_band d={head_dim} threads={threads} budget={budget} \
                             f16={f16_stage}: {e:?}"
                        )
                    });
                    let caps = if f16_stage {
                        naga::valid::Capabilities::SHADER_FLOAT16
                    } else {
                        naga::valid::Capabilities::empty()
                    };
                    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps)
                        .validate(&module)
                        .unwrap_or_else(|e| {
                            panic!(
                                "attention_band d={head_dim} threads={threads} budget={budget} \
                                 f16={f16_stage} must validate: {e:?}"
                            )
                        });
                    assert!(
                        src.contains("@workgroup_size(THREADS)")
                            && src.contains(&format!("const THREADS: u32 = {threads}u;")),
                        "d={head_dim}: the module's workgroup must be the count the grid is \
                         built from"
                    );
                }
            }
        }
    }

    #[test]
    fn conv_transpose2d_tiled_shader_matches_its_dispatch_geometry() {
        let module = parse_kernel("conv_transpose2d_tiled.wgsl", CONV_TRANSPOSE2D_TILED_WGSL);
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("wgsl validate without any optional capability");

        assert_eq!(
            module
                .entry_points
                .iter()
                .map(|e| e.name.as_str())
                .collect::<Vec<_>>(),
            vec!["conv_transpose2d_tiled"],
            "one compute entry, and it the one `run.rs` sets as the pipeline"
        );

        for (name, value) in [("TILE_U", TILED_TILE_U), ("TILE_CO", TILED_TILE_CO)] {
            let decl = format!("const {name}: u32 = {value}u;");
            assert!(
                CONV_TRANSPOSE2D_TILED_WGSL.contains(&decl),
                "the shader must declare `{decl}`: the dispatch grid is built from the Rust \
                 constant, and that grid is the only bound on which output elements a dispatch \
                 covers"
            );
        }

        assert_eq!(
            conv_transpose2d_tiled_grid(3 * TILED_TILE_U + 1, 1, 2 * TILED_TILE_CO + 1),
            [4, 3, 1],
        );
    }

    #[test]
    fn wide_matmul_shader_matches_its_dispatch_geometry() {
        let module = parse_kernel("matmul_wide_vec4.wgsl", MATMUL_WIDE_VEC4_WGSL);
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("wgsl validate without any optional capability");

        let mut entries = Vec::new();
        for e in &module.entry_points {
            let stmts = &*e.function.body;
            let calls = stmts
                .iter()
                .filter_map(|s| match s {
                    naga::Statement::Call { function, .. } => Some(*function),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(
                calls.len(),
                1,
                "`{}` must call exactly one function, its tile: {:?}",
                e.name,
                e.function.body
            );
            assert!(
                !stmts
                    .iter()
                    .any(|s| matches!(s, naga::Statement::Loop { .. })),
                "`{}` holds a loop of its own: the two geometries must be one body \
                 at two tiles, not a copy of the body each: {:?}",
                e.name,
                e.function.body
            );
            entries.push((e.name.as_str(), e.workgroup_size, calls[0]));
        }
        assert_eq!(
            entries
                .iter()
                .map(|(name, size, _)| (*name, *size))
                .collect::<Vec<_>>(),
            vec![
                ("matmul_wide_vec4", [16, 16, 1]),
                ("matmul_wide_vec4_tail", [16, 8, 1]),
            ],
            "the entry point `run` sets as the pipeline, then the one it records \
             for the remainder; either renamed or re-geometried is a dispatch the \
             wide path cannot make"
        );
        assert_eq!(
            entries[0].2, entries[1].2,
            "the two geometries must call one shared tile function"
        );
        assert_eq!(
            module.functions[entries[0].2].name.as_deref(),
            Some("wide_vec4_tile"),
        );

        for (name, value) in [
            ("FULL_M", WideVariant::Vec4.tile_m()),
            ("TAIL_M", WIDE_TAIL_M),
        ] {
            let decl = format!("const {name}: u32 = {value}u;");
            assert!(
                MATMUL_WIDE_VEC4_WGSL.contains(&decl),
                "the shader must declare `{decl}`: the geometry of each entry \
                 point is a Rust constant the dispatch and `wide_grid` are both \
                 built from, and WGSL cannot read it from here"
            );
        }

        assert_eq!(
            wide_grid(WideVariant::Std, 100, 64),
            WideGrid {
                gx: 1,
                full: 4,
                tail: 0,
            },
        );
        assert_eq!(
            wide_grid(WideVariant::Nv, 100, 64),
            WideGrid {
                gx: 1,
                full: 2,
                tail: 0,
            },
        );
        assert_eq!(
            wide_grid(WideVariant::Vec4, 96, 48000),
            WideGrid {
                gx: 750,
                full: 1,
                tail: 1,
            },
        );
    }

    #[test]
    fn wide_grid_covers_every_row_and_pads_no_more_than_the_single_grid() {
        for variant in [WideVariant::Std, WideVariant::Nv, WideVariant::Vec4] {
            let tile_m = variant.tile_m();
            for n in [64, 130, 48000] {
                for m_s in 1..=600 {
                    let g = wide_grid(variant, m_s, n);
                    let rows = g.full * tile_m + g.tail * WIDE_TAIL_M;
                    assert_eq!(g.gx, n.div_ceil(64), "column tiles at n={n}");
                    assert!(
                        rows >= m_s,
                        "{variant:?} m={m_s} n={n}: the grid covers {rows} rows, \
                         so {} row(s) would keep their previous value",
                        m_s - rows.min(m_s)
                    );
                    assert!(
                        rows <= m_s.div_ceil(tile_m) * tile_m,
                        "{variant:?} m={m_s} n={n}: the split must never pad more \
                         than the single rounded-up grid it replaces"
                    );
                    assert!(g.full >= 1, "{variant:?} m={m_s}: no full tile");
                    assert!(g.tail <= 1, "{variant:?} m={m_s}: at most one tail");
                }
            }
        }
    }

    fn kernel_activation_subs(src: &str) -> Vec<u32> {
        let body = src
            .split_once("fn rlx_activation_apply(")
            .expect("the generated activation dispatch in the region kernel")
            .1;
        let body = body.split("\nfn ").next().unwrap();
        let mut subs: Vec<u32> = body
            .split("case ")
            .skip(1)
            .filter_map(|rest| rest.split('u').next()?.trim().parse::<u32>().ok())
            .collect();
        subs.sort_unstable();
        subs.dedup();
        subs
    }

    #[test]
    fn declared_region_activation_codes_match_the_kernel_arms() {
        let mut declared =
            mahbot_rlx_ir::region_encode::WGSL_REGION_KERNEL_ACTIVATION_SUBS.to_vec();
        declared.sort_unstable();
        assert_eq!(
            kernel_activation_subs(ELEMENTWISE_REGION_WGSL),
            declared,
            "the declared region-kernel activation set and `apply_activation`'s arms \
             disagree: a declared code without an arm is computed as its own input \
             silently, and an arm left out of the set keeps a region the kernel could \
             have run off it"
        );
    }

    #[test]
    fn the_host_constants_are_the_shaders_own() {
        for (name, value) in [
            ("DECODE_MAX_DIM", ATTENTION_DECODE_MAX_HEAD_DIM),
            ("DECODE_LANES", ATTENTION_DECODE_LANES),
            ("DECODE_DIM_CHUNK", super::ATTENTION_PARTS_DIM_CHUNK),
        ] {
            assert!(
                ATTENTION_WGSL.contains(&format!("const {name}: u32 = {value}u;")),
                "the host's {name} and the shader's are one number: a width past the \
                 shader's leaves the entry's early return with no output"
            );
        }
        assert_eq!(
            ATTENTION_DECODE_MAX_HEAD_DIM / ATTENTION_DECODE_LANES,
            2,
            "the weighted body spells exactly two value dims per lane (`d0`/`d1`)"
        );
    }
}

#[cfg(test)]
mod fast_math_tests {
    use super::*;

    /// `set_fast_math` works by replacing the exact helper block with the fast
    /// one in `kernel_module`. That is a string match: if a shader stopped
    /// embedding the helpers verbatim, fast math would silently be a no-op for
    /// it. Every shader that calls them must carry the exact block once.
    #[test]
    fn every_helper_shader_carries_the_exact_block_once() {
        let exact = mahbot_rlxsl::exact::wgsl_numeric_helpers();
        for (name, src) in [
            ("unary", UNARY_WGSL),
            ("binary", BINARY_WGSL),
            ("elementwise_region", ELEMENTWISE_REGION_WGSL),
            ("batch_norm_inference", BATCH_NORM_INFERENCE_WGSL),
        ] {
            assert_eq!(
                src.matches(exact).count(),
                1,
                "{name} must embed the exact helpers once"
            );
            let fast = with_numeric_helpers_as(src, true);
            assert!(!fast.contains("rlxsl::exact — correctly-rounded"), "{name}");
            assert_eq!(fast.matches("fn rlx_div_rn").count(), 1, "{name}");
        }
    }

    #[test]
    fn hand_written_kernels_get_the_helpers_appended_once() {
        let exact = mahbot_rlxsl::exact::wgsl_numeric_helpers();
        let fast = mahbot_rlxsl::exact::wgsl_fast_numeric_helpers();
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/kernels");
        let mut calling = 0;
        for e in std::fs::read_dir(&dir).unwrap() {
            let p = e.unwrap().path();
            if p.extension().is_none_or(|x| x != "wgsl") {
                continue;
            }
            let src = std::fs::read_to_string(&p).unwrap();
            let name = p.file_name().unwrap().to_string_lossy();
            for h in mahbot_rlxsl::exact::WGSL_HELPER_NAMES {
                assert!(
                    !src.contains(&format!("fn {h}(")),
                    "{name} defines its own {h}"
                );
            }
            let calls = mahbot_rlxsl::exact::WGSL_HELPER_NAMES
                .iter()
                .any(|h| src.contains(&format!("{h}(")));
            let (e, f) = (
                with_numeric_helpers_as(&src, false),
                with_numeric_helpers_as(&src, true),
            );
            if calls {
                calling += 1;
                assert_eq!(e.matches(exact).count(), 1, "{name}");
                assert_eq!(f.matches(fast).count(), 1, "{name}");
            } else {
                assert_eq!(e, src.as_str(), "{name}");
                assert_eq!(f, src.as_str(), "{name}");
            }
        }
        assert!(calling >= 32, "only {calling} kernels call the helpers");
    }
}
