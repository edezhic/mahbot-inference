// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Graph lowering match + schedule emission.

use super::super::arena_binds_whole_at_zero;
use crate::buffer::{Arena, kv_row_bytes, kv_row_dst, kv_row_outer, plan_f32_uniform};
use crate::device::wgpu_device;
use crate::kernels::{
    AdaLayerNormParams, ArgmaxParams, AttentionMaskParams, AttentionParams, AxialRope2dParams,
    BatchElementwiseRegionParams, BatchNormInferenceParams, BinaryC64Params, BinaryParams,
    CastParams, ComplexCastParams, ComplexWirtingerParams, ConcatManyParams, Conv1dImplicitParams,
    Conv1dParams, Conv2dParams, Conv3dParams, CumScanParams, CumsumParams, DequantMatmulMlxParams,
    DequantMatmulParams, ElementwiseRegionParams, ExpandParams, FftButterflyStageParams, FmaParams,
    FramesParams, FusedConvBiasActParams, FusedResidualLnParams, FusedResidualLnTeeParams,
    FusedResidualRmsNormParams, FusedSwiGLUParams, GatedDeltaNetParams, GatedResidualParams,
    GatherAxisParams, GatherPackedParams, GatherParams, GroupNormParams, GroupedMatmulParams,
    GruParams, Im2Col2dParams, IndexingNdParams, KvPackParams, KvRead, KvUnpackParams,
    LayerNorm2dParams, LayerNormParams, LstmParams, Mamba2Params, MatmulParams, MatmulQkvParams,
    MatmulStridedParams, NarrowConcatParams, NarrowSplitParams, NormRopeParams, Pool1dParams,
    Pool2dParams, Pool3dParams, QUANT_I8_MAX_CHAN, QuantI8Params, ReduceParams,
    ResizeNearest2xParams, ReverseParams, RnnParams, RopeParams, RoundToFormatParams, SampleParams,
    ScaledLowpParams, ScatterAddParams, SelectiveScanParams, SnakeBetaParams, SoftmaxParams,
    TopKParams, TransposeParams, UnaryParams, WelchPeaksGpuParams, WhereParams,
    ada_layer_norm_kernel, argmax_kernel, attention_kernel, attention_mask_kernel,
    axial_rope2d_kernel, batch_elementwise_region_kernel, batch_norm_inference_kernel,
    binary_c64_kernel, binary_kernel, cast_f32_to_f16_kernel, cast_kernel, compare_kernel,
    complex_cast_kernel, complex_norm_sq_kernel, concat_kernel, concat_many_kernel,
    concat_vec4_kernel, conjugate_c64_kernel, conv_transpose2d_kernel, conv_transpose3d_kernel,
    conv1d_implicit_kernel, conv1d_kernel, conv1d_tiled_kernel, conv2d_kernel, conv3d_kernel,
    copy_sanitize_kernel, cum_scan_kernel, cumsum_kernel, dequant_matmul_kernel,
    dequant_matmul_mlx_kernel, dequantize_i8_kernel, elementwise_region_kernel,
    elementwise_region_spatial_kernel, expand_kernel, fft_butterfly_stage_kernel, fma_kernel,
    frames_kernel, fused_conv_bias_act_kernel, fused_residual_ln_kernel,
    fused_residual_ln_tee_kernel, fused_residual_ln_tee_vec4_kernel,
    fused_residual_rms_norm_kernel, fused_swiglu_kernel, gated_delta_net_kernel,
    gated_residual_kernel, gather_axis_kernel, gather_elements_kernel, gather_kernel,
    gather_nd_kernel, gather_packed_kernel, group_norm_kernel, grouped_matmul_kernel, gru_kernel,
    im2col2d_kernel, kv_pack_kernel, kv_unpack_kernel, layer_norm2d_kernel, layernorm_kernel,
    layernorm_vec4_kernel, lead_pack_uniform, lstm_kernel, mamba2_kernel, matmul_bf16w_kernel,
    matmul_coop_f32_active_kernel, matmul_coop16_kernel, matmul_f16_compute_kernel,
    matmul_f16w_kernel, matmul_kernel, matmul_qkv_coop_f16_vk_active_kernel,
    matmul_qkv_coop_f32_kernel, matmul_qkv_kernel, matmul_wide_active_kernel, matmul_wide_kernel,
    narrow_kernel, narrow_split_kernel, narrow_vec4_kernel, norm_rope_kernel, pool1d_kernel,
    pool2d_kernel, pool3d_kernel, quantize_i8_kernel, reduce_kernel, resize_nearest2x_kernel,
    reverse_kernel, rnn_kernel, rope_kernel, round_to_format_kernel, sample_kernel,
    scaled_matmul_decode_kernel, scaled_quant_scale_kernel, scaled_quantize_kernel,
    scatter_add_kernel, scatter_elements_kernel, scatter_nd_reduce_kernel, selective_scan_kernel,
    snake_beta_kernel, softmax_kernel, topk_kernel, transpose_kernel, transpose_vec4_kernel,
    unary_kernel, welch_peaks_gpu_kernel, where_kernel,
};
use mahbot_rlx_gpu_dispatch::indexing::{KernelKind as IndexKind, Reduction as IndexReduction};
use mahbot_rlx_ir::op::{Activation, AdaNormKind, ReduceOp};
use mahbot_rlx_ir::{Graph, NodeId, Op, ada_modulation_lead_pack};
use std::collections::{HashMap, HashSet};

use super::super::*;

/// f32 clamp bounds `[lo, hi]` for a float→int Cast destination (`Op::Cast` truncate+saturate on
/// the f32-uniform arena).
fn elementwise_stage_slot(arena: &Arena, base: u64) -> u64 {
    if arena.is_sharded() {
        arena.shard_stage_off(base as usize) as u64
    } else {
        arena.scratch_off as u64
    }
}

fn rebase_window_off_f32(off: u32, at: u64, base: u64) -> u32 {
    let abs = at + off as u64 * 4;
    assert!(
        abs >= base,
        "mahbot-rlx-wgpu: bind window moved past an operand placed earlier ({abs} < {base})"
    );
    ((abs - base) / 4) as u32
}

/// Can `node` use a whole-arena host step (`Step::ConvTranspose2d`, `Step::ConvTranspose3dHost`)?
/// Those copy the activation arena to the host and address that copy with `u32` byte offsets.
/// Offsets past 4 GiB truncate the same way.
fn whole_arena_host_ok(arena: &crate::buffer::Arena, node: &mahbot_rlx_ir::Node) -> bool {
    node.inputs
        .iter()
        .chain(std::iter::once(&node.id))
        .all(|&id| {
            if !arena.has(id) {
                return true;
            }
            let off = arena.offset(id);
            !crate::buffer::is_weight_off(off) && off + arena.len_of(id) <= u32::MAX as usize
        })
}

/// Ops whose lowering emits a host step holding absolute `u32` byte offsets. See the guard at the
/// top of the node loop; the ops whose own arm decides what to do with such an operand — staging it
/// or refusing it by name — are carved out by [`stages_out_of_window_operands`].
fn lowers_to_u32_offset_host_step(op: &Op) -> bool {
    crate::unfuse::group_norm_act(op).is_some()
        || matches!(
            op,
            Op::Fft { .. }
                | Op::FftQ { .. }
                | Op::WelchPeaks { .. }
                | Op::LogMel
                | Op::Im2Col { .. }
                | Op::RngNormal { .. }
                | Op::RngUniform { .. }
                | Op::Lstm { .. }
                | Op::GroupNorm { .. }
                | Op::LayerNorm2d { .. }
                | Op::ResizeNearest2x
                | Op::Reverse { .. }
                | Op::ArgMax { .. }
                | Op::ArgMin { .. }
                | Op::AxialRope2d { .. }
        )
}

/// Whether `op`'s own arm decides what becomes of an operand [`whole_arena_host_ok`] rejects — a
/// parameter parked in the weight buffer, or one past the 4 GiB a `u32` byte offset can hold —
/// rather than the generic `HostOp` the guard would emit instead: the arm stages the operand itself.
fn stages_out_of_window_operands(op: &Op, arena: &crate::buffer::Arena) -> bool {
    if crate::unfuse::group_norm_act(op).is_some() {
        return !wgpu_prefer_host_norm(arena);
    }
    match op {
        Op::LayerNorm2d { .. } | Op::Reverse { .. } => true,
        // Neither arm stages, and neither has a route that could: both refuse a parked or past-4 GiB
        // operand by name, which is the answer the caller must be left to see.
        Op::Fft { .. } | Op::FftQ { .. } => true,
        Op::ResizeNearest2x | Op::AxialRope2d { .. } => !wgpu_prefer_structure_host(arena),
        _ => false,
    }
}

/// Whether this node has to run as a generic `HostOp` — the form that stages each operand on its
/// own and resolves a parked or past-4 GiB address — instead of the step its op would otherwise
/// lower to.
fn must_run_as_generic_host_op(
    device: &wgpu::Device,
    op: &Op,
    node: &mahbot_rlx_ir::Node,
    arena: &crate::buffer::Arena,
    graph: &Graph,
) -> bool {
    let absolute_offsets_wrong =
        lowers_with_absolute_offsets(op) && !absolute_offsets_ok(device, arena, node);
    let u32_offsets_wrong = lowers_to_u32_offset_host_step(op)
        && !whole_arena_host_ok(arena, node)
        && !stages_out_of_window_operands(op, arena);
    (absolute_offsets_wrong || u32_offsets_wrong) && !two_window_ok(arena, node, graph)
}

fn lowers_with_absolute_offsets(op: &Op) -> bool {
    matches!(
        op,
        Op::Sample { .. }
            | Op::Pool { .. }
            | Op::Cumsum { .. }
            | Op::CumProd { .. }
            | Op::CumMax { .. }
            | Op::SelectiveScan { .. }
            | Op::Mamba2 { .. }
            | Op::Gru { .. }
            | Op::Rnn { .. }
            | Op::BatchNormInference { .. }
            | Op::Quantize { .. }
            | Op::ScaledQuantScale { .. }
            | Op::ScaledQuantize { .. }
            | Op::ScaledMatMul { .. }
            | Op::GroupedMatMul
            | Op::TopK { .. }
            | Op::ScatterAdd { .. }
    )
}

fn absolute_offsets_ok(
    device: &wgpu::Device,
    arena: &crate::buffer::Arena,
    node: &mahbot_rlx_ir::Node,
) -> bool {
    let ids: Vec<NodeId> = node
        .inputs
        .iter()
        .chain(std::iter::once(&node.id))
        .copied()
        .filter(|&id| arena.has(id))
        .collect();
    if ids
        .iter()
        .any(|&id| crate::buffer::is_weight_off(arena.offset(id)))
    {
        return false;
    }
    let (base, size) = arena_window_for_nodes(device, arena, &[node.id]);
    base == 0
        && ids
            .iter()
            .all(|&id| (arena.offset(id) + arena.len_of(id)) as u64 <= size)
}

fn builtin_gpu_window(
    device: &wgpu::Device,
    arena: &crate::buffer::Arena,
    ids: &[NodeId],
) -> Option<(u64, u64)> {
    if ids
        .iter()
        .any(|&id| !arena.has(id) || crate::buffer::is_weight_off(arena.offset(id)))
    {
        return None;
    }
    if arena.is_sharded() {
        let s = arena.shard_size;
        let first = arena.offset(ids[0]) / s;
        if ids.iter().any(|&id| {
            arena.offset(id) / s != first || (arena.offset(id) + arena.len_of(id) - 1) / s != first
        }) {
            return None;
        }
    }
    let lo = ids.iter().map(|&id| arena.offset(id)).min()? as u64;
    let hi = ids
        .iter()
        .map(|&id| arena.offset(id) + arena.len_of(id))
        .max()? as u64;
    if hi - lo > device.limits().max_storage_buffer_binding_size {
        return None;
    }
    let (base, size) = arena_window_for_nodes(device, arena, ids);
    ids.iter()
        .all(|&id| {
            let o = arena.offset(id) as u64;
            o >= base && o + arena.len_of(id) as u64 <= base + size && (o - base).is_multiple_of(4)
        })
        .then_some((base, size))
}

fn push_builtin_gpu_kernel(
    device: &wgpu::Device,
    arena: &crate::buffer::Arena,
    name: &str,
    params: &[u32],
    out_elems: u32,
    base: u64,
    size: u64,
    schedule: &mut Vec<Step>,
    uniforms: &mut Vec<wgpu::Buffer>,
    bind_groups: &mut Vec<wgpu::BindGroup>,
) {
    crate::builtin_gpu_kernels::ensure_registered();
    let gk = crate::wgpu_gpu_custom::lookup(name).expect("built-in kernel registered");
    let kernel = crate::wgpu_gpu_custom::get_or_build_pipeline(device, &*gk);
    let pbuf = crate::wgpu_gpu_custom::make_params_buffer(device, params);
    let bg = bind_arena_window(device, kernel.as_ref(), arena, base, size, &pbuf);
    schedule.push(Step::WgpuGpuKernel {
        name: name.to_string(),
        workgroups: gk.workgroups(out_elems),
    });
    uniforms.push(pbuf);
    bind_groups.push(bg);
}

fn int_range_f32(dt: mahbot_rlx_ir::DType) -> (f32, f32) {
    match dt {
        mahbot_rlx_ir::DType::I8 => (i8::MIN as f32, i8::MAX as f32),
        mahbot_rlx_ir::DType::I16 => (i16::MIN as f32, i16::MAX as f32),
        mahbot_rlx_ir::DType::I32 => (i32::MIN as f32, i32::MAX as f32),
        mahbot_rlx_ir::DType::I64 => (i64::MIN as f32, i64::MAX as f32),
        mahbot_rlx_ir::DType::U8 => (0.0, u8::MAX as f32),
        mahbot_rlx_ir::DType::U32 => (0.0, u32::MAX as f32),
        // Non-int dst never reaches here (guarded by is_int at the call site).
        _ => (f32::NEG_INFINITY, f32::INFINITY),
    }
}

fn vec4_axes_fit(span: u32, axis: u32, outer: u32, max_wg: u32) -> bool {
    let gx = move_workgroups(span);
    gx >= 1 && axis >= 1 && outer >= 1 && gx <= max_wg && axis <= max_wg && outer <= max_wg
}

#[derive(Debug, Clone, Copy)]
struct Vec4Transpose {
    mode: u32,
    inner: u32,
    grid_y: u32,
    grid_z: u32,
}

/// Pick the vector transpose mode for `(out_dims, perm)`, or `None`. The innermost axis must be
/// contiguous on both sides for a vector copy: that is the trailing self-mapped run (mode 1), the
/// head-major swap's last axis (mode 2), or — for `[0,2,1]`, where the input's contiguous axis
/// lands mid-output — the read side of a strided component write (mode 3).
fn transpose_vec4_plan(
    out_dims: &[u32],
    perm: &[usize],
    in_off: u32,
    out_off: u32,
    max_wg: u32,
) -> Option<Vec4Transpose> {
    let rank = out_dims.len();
    if rank < 2 {
        return None;
    }
    let plan = |mode: u32, inner: u32, grid_y: u32, grid_z: u64| -> Option<Vec4Transpose> {
        let gz = u32::try_from(grid_z).ok()?;
        let ok = vec4_move_ok(inner, in_off, out_off) && vec4_axes_fit(inner, grid_y, gz, max_wg);
        ok.then_some(Vec4Transpose {
            mode,
            inner,
            grid_y,
            grid_z: gz,
        })
    };

    if rank >= 4 && perm[0] == 0 && perm[1] == 2 && perm[2] == 1 && (3..rank).all(|i| perm[i] == i)
    {
        let inner: u32 = out_dims[3..].iter().product();
        let gy = out_dims[1];
        let gz = out_dims[2] as u64;
        if let Some(p) = plan(2, inner, gy, gz) {
            return Some(p);
        }
    }

    if rank == 3 && perm == [0, 2, 1] {
        let inner = out_dims[1];
        if let Some(p) = plan(3, inner, out_dims[2], out_dims[0] as u64) {
            return Some(p);
        }
    }

    if perm[rank - 1] == rank - 1 {
        let inner = out_dims[rank - 1];
        let outer: u64 = out_dims[..rank - 1].iter().map(|&d| d as u64).product();
        let gy = outer.min(max_wg as u64).max(1) as u32;
        let gz = outer.div_ceil(gy as u64);
        if let Some(p) = plan(1, inner, gy, gz) {
            return Some(p);
        }
    }
    None
}

fn cast_region_sub(dt: mahbot_rlx_ir::DType) -> u32 {
    match dt {
        mahbot_rlx_ir::DType::Bool => 1,
        mahbot_rlx_ir::DType::I8 => 2,
        mahbot_rlx_ir::DType::I16 => 3,
        mahbot_rlx_ir::DType::I32 => 4,
        mahbot_rlx_ir::DType::I64 => 5,
        mahbot_rlx_ir::DType::U8 => 6,
        mahbot_rlx_ir::DType::U32 => 7,
        _ => 0,
    }
}

fn patch_region_cast_subs(chain: &[mahbot_rlx_ir::op::ChainStep], chain_enc: &mut [u32]) {
    for (k, step) in chain.iter().enumerate() {
        if let mahbot_rlx_ir::op::ChainStep::Cast(to, _) = step {
            if matches!(to, mahbot_rlx_ir::DType::F64) {
                panic!(
                    "mahbot-rlx-wgpu fused Cast->{to:?}: the f32-uniform arena has no \
                     F64 storage — run this cast on CPU/Metal"
                );
            }
            // Complex casts must never reach a fused region: Reaching here means the exclusion regressed —
            // panic loudly rather than emit a silently-wrong lane-move.
            if to.is_complex() {
                panic!(
                    "mahbot-rlx-wgpu fused Cast->{to:?}: complex casts must be excluded \
                     from region fusion (mark_elementwise) and lowered as a \
                     standalone complex_cast pass — this is a fusion-exclusion bug"
                );
            }
            let idx = k * 4 + 1;
            if idx < chain_enc.len() {
                chain_enc[idx] = cast_region_sub(*to);
            }
        }
    }
}

/// True when SPIR-V paths should host-fallback.
fn wgpu_prefer_host_fallback(arena: &crate::buffer::Arena) -> bool {
    if mahbot_rlx_ir::env::flag("RLX_WGPU_FORCE_HOST") {
        return true;
    }
    if mahbot_rlx_ir::env::flag("RLX_WGPU_SHARD_GPU") {
        return false;
    }
    if arena.is_sharded() {
        return true;
    }
    mahbot_rlx_ir::env::flag("RLX_WGPU_DISCRETE_HOST") && crate::device::coop_discrete_backend()
}

/// [`wgpu_prefer_host_fallback`] without its adapter-kind term. Written out rather than derived
/// from [`wgpu_prefer_host_fallback`]: there `RLX_WGPU_FORCE_HOST` is asked before
/// `RLX_WGPU_SHARD_GPU`, and that precedence is observable (`FORCE_HOST=1 SHARD_GPU=1` hosts), so
/// the two cannot share one expression without changing an existing route.
fn wgpu_prefer_host_fallback_agnostic(arena: &crate::buffer::Arena) -> bool {
    if mahbot_rlx_ir::env::flag("RLX_WGPU_FORCE_HOST") {
        return true;
    }
    if mahbot_rlx_ir::env::flag("RLX_WGPU_SHARD_GPU") {
        return false;
    }
    arena.is_sharded()
}

fn is_resize_nearest2x(op: &Op) -> bool {
    match op {
        Op::ResizeNearest2x => true,
        Op::TransformRegion { steps, .. } => {
            steps.len() == 1
                && matches!(
                    steps[0],
                    mahbot_rlx_ir::op::TransformStep::ResizeNearest2x(
                        mahbot_rlx_ir::op::ChainOperand::Input(0)
                    )
                )
        }
        _ => false,
    }
}

fn wgpu_prefer_structure_host(arena: &crate::buffer::Arena) -> bool {
    if mahbot_rlx_ir::env::flag("RLX_WGPU_SHARD_GPU") {
        return false;
    }
    wgpu_prefer_host_fallback(arena) || crate::device::discrete_hosts_ops()
}

/// Whether a lever named a host route outright, as opposed to the route being merely preferred by
/// the arena's geometry (a sharded arena, a discrete adapter). The distinction decides what an
/// operand the host route cannot address does: a route preferred by geometry yields to the device
/// route, which stages such an operand into its bind window, while a route a lever named is obeyed
/// — the host step's own refusal is then the honest answer, because the caller asked for a route
/// that cannot serve it.
fn host_route_forced(levers: &[&str]) -> bool {
    levers.iter().any(|name| mahbot_rlx_ir::env::flag(name))
}

fn op_straddles_shards(
    arena: &crate::buffer::Arena,
    node: &mahbot_rlx_ir::Node,
    graph: &Graph,
) -> bool {
    let span = |id: mahbot_rlx_ir::NodeId| -> Option<(usize, usize)> {
        if !arena.has(id) {
            return None;
        }
        let n = graph.node(id);
        let bytes = n
            .shape
            .num_elements()
            .unwrap_or(0)
            .saturating_mul(n.shape.dtype().size_bytes());
        Some((arena.offset(id), bytes))
    };
    let mut spans: Vec<(usize, usize)> = node.inputs.iter().filter_map(|&i| span(i)).collect();
    if let Some(o) = span(node.id) {
        spans.push(o);
    }
    let Some(bad) = arena.straddles_shards(&spans) else {
        return false;
    };
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if mahbot_rlx_ir::env::flag("RLX_WGPU_STRIPE_VERBOSE") {
        eprintln!(
            "[mahbot-rlx-wgpu] straddles: {:?} node {} ({} spans)",
            node.op.kind(),
            node.id.0,
            bad.len()
        );
    }
    if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!(
            "[mahbot-rlx-wgpu] note: hosting {:?} — its operands span more than one arena \
             stripe ({} spans, e.g. {:?}), which a single-stripe binding would read \
             as zeros. Reported once per process.",
            node.op.kind(),
            bad.len(),
            &bad[..bad.len().min(3)]
        );
    }
    true
}

fn two_window_ok(arena: &crate::buffer::Arena, node: &mahbot_rlx_ir::Node, graph: &Graph) -> bool {
    if !arena.is_sharded() || mahbot_rlx_ir::env::flag("RLX_WGPU_NO_TWO_WINDOW") {
        return false;
    }
    // the weights are staged into the input stripe's reserve: there must be a stripe beyond it (a
    // reserve as large as the stripe overlaps the tensors — 3% of labels wrong in
    // `folds_on_striped_arena`)
    if crate::buffer::shard_stage_reserve() >= arena.shard_size {
        return false;
    }
    let conv = crate::unfuse::conv3d_geometry(&node.op).is_some_and(|g| g.3 <= 1)
        && node.inputs.len() >= 2;
    let norm = crate::unfuse::group_norm_act(&node.op).is_some();
    let one_stripe = |id: NodeId| {
        let o = arena.offset(id);
        crate::buffer::is_weight_off(o)
            || arena
                .straddles_shards(&[(o, 1), (o + arena.len_of(id).max(1) - 1, 1)])
                .is_none()
    };
    let f32 = |id: NodeId| {
        graph.node(id).shape.dtype() == mahbot_rlx_ir::DType::F32
            || crate::unfuse::is_half(graph.node(id))
    };
    let clear_of_reserve = |id: NodeId| {
        let o = arena.offset(id);
        if crate::buffer::is_weight_off(o) {
            return true;
        }
        let end = o + arena.len_of(id).max(1);
        end <= arena.shard_stage_off(o) || o >= arena.shard_stage_end(o)
    };
    (conv || norm)
        && f32(node.id)
        && one_stripe(node.id)
        && node
            .inputs
            .iter()
            .all(|&i| f32(i) && one_stripe(i) && clear_of_reserve(i))
}

fn should_pack_host_op(
    arena: &crate::buffer::Arena,
    op: &Op,
    node: &mahbot_rlx_ir::Node,
    graph: &Graph,
) -> bool {
    // COMPLEX NEVER HOSTS. The host fallback packs the arena as plain f32 and replays the op through
    // mahbot-rlx-cpu's real-valued kernel.
    if node.shape.dtype().is_complex()
        || node
            .inputs
            .iter()
            .any(|&i| graph.node(i).shape.dtype().is_complex())
    {
        return false;
    }
    if arena.is_sharded()
        && !two_window_ok(arena, node, graph)
        && op_straddles_shards(arena, node, graph)
    {
        return true;
    }
    if mahbot_rlx_ir::env::flag("RLX_WGPU_SHARD_GPU") {
        return false;
    }
    if matches!(op, Op::MatMul) {
        return mahbot_rlx_ir::env::flag("RLX_WGPU_HOST_MATMUL");
    }
    if matches!(
        op,
        Op::Softmax { .. }
            | Op::LayerNorm { .. }
            | Op::RmsNorm { .. }
            | Op::FusedResidualLN { .. }
            | Op::FusedResidualRmsNorm { .. }
    ) {
        if mahbot_rlx_ir::env::flag("RLX_WGPU_GPU_NORM") {
            return false;
        }
        return wgpu_prefer_host_fallback(arena)
            || crate::device::discrete_hosts_ops()
            || mahbot_rlx_ir::env::flag("RLX_WGPU_HOST_NORM");
    }
    if matches!(
        op,
        Op::Binary(_) | Op::Where | Op::Fma | Op::Activation(_) | Op::GatedResidual
    ) {
        return wgpu_prefer_host_fallback(arena) || crate::device::discrete_hosts_ops();
    }
    false
}

/// Refuse a region carrying an activation the wgsl region kernel has no arm for
/// (`mahbot_rlx_ir::region_encode::WGSL_REGION_KERNEL_ACTIVATION_SUBS`). Called from the region arm
/// that can still reach it, on purpose *after* the stripe-straddling rule (`should_pack_host_op`) —
/// the only route that carries a region off the kernel onto the host step, whose region interpreter
/// is exhaustive over the activation set, so a plain region diverted there is computed correctly
/// and must not be refused.
fn assert_region_activations_implemented(
    node: &mahbot_rlx_ir::Node,
    chain: &[mahbot_rlx_ir::op::ChainStep],
) {
    let Some(act) = mahbot_rlx_ir::region_encode::first_unimplemented_activation(
        mahbot_rlx_ir::region_encode::WGSL_REGION_KERNEL_ACTIVATION_SUBS,
        chain,
    ) else {
        return;
    };
    panic!(
        "mahbot-rlx-wgpu: node {id} is an elementwise region whose chain carries `{act:?}` (region \
         activation code {sub}), and the region kernel this device runs has no arm for that \
         code — it falls through to `return x`, so the activation would be computed as its \
         own input. `crate::unfuse::expand_unimplemented_regions` is the expansion that \
         covers this, so reaching this arm means it could not; there is no switch on this \
         backend that makes such a region run — the graph has to be built without it.",
        id = node.id,
        sub = mahbot_rlx_ir::region_encode::activation_sub(act),
    );
}

/// Refuse a region whose stored `input_modulus` cannot express one of its operands. The rule itself
/// lives in `mahbot_rlx_ir::region_encode::region_modulus_refusals`, which the verifier calls too,
/// so what verifies clean is what lowers and the two cannot drift.
fn assert_region_modulus_expressible(graph: &Graph, node: &mahbot_rlx_ir::Node) {
    if let Some(reason) = mahbot_rlx_ir::region_encode::region_modulus_refusals(graph, node).first()
    {
        panic!("mahbot-rlx-wgpu: region refused: {reason}");
    }
}

/// The per-binding-ceiling rule: one rule, decided at plan time. The host route addresses memory by
/// absolute byte range (resolving weight-buffer tags) and is window-agnostic, so the answer is
/// right and only these ops pay — except a carry-bearing `Lstm`/`Gru`/`Rnn`, which
/// `supported_ops::carry_lowering` splits in two: the narrow kernel's variant is refused (the host
/// step carries a single output offset and cannot write state back into an input), and the wider
/// one keeps its own whole-arena host step, which the rule leaves alone only while no operand is
/// parked and the arena stays inside that step's 32-bit byte offsets.
fn should_host_at_ceiling(
    dev: &wgpu::Device,
    arena: &Arena,
    graph: &Graph,
    node: &mahbot_rlx_ir::Node,
) -> bool {
    let limit = dev.limits().max_storage_buffer_binding_size;
    let parked_operand = any_parked_operand(arena, node);
    if !parked_operand && arena.binds_whole_at_base_zero(limit) {
        return false;
    }
    let unbindable = || {
        if parked_operand {
            parked_operand_report(arena)
        } else {
            geometry_report(arena, limit)
        }
    };
    let op = &node.op;
    if !crate::supported_ops::addresses_arena_by_absolute_offset(op) {
        return false;
    }
    match crate::supported_ops::carry_lowering(op) {
        crate::supported_ops::CarryLowering::WindowedKernel => panic!(
            "mahbot-rlx-wgpu: REFUSED (carry state): {:?} writes its final state back into a state input \
             buffer, but the host route carries only one output offset, so the state would silently \
             never advance; this op's own kernel addresses the arena by absolute offset, so it cannot \
             be computed correctly here ({}). Avoid striping this graph, or move it to a backend that \
             can.",
            op.kind(),
            unbindable()
        ),
        // Wider than the narrow kernel's bound: the op keeps its own whole-arena host step. That step
        // mirrors the ACTIVATION arena only and carries 32-bit byte offsets, so a parked operand (whose
        // weight-buffer tag is truncated away in the cast, leaving it read from the mirror) and an arena
        // past `u32::MAX` bytes (which truncates every offset) both compute the recurrence silently wrong
        // — and the generic host route cannot take over, because it cannot write the state back into an
        // input.
        crate::supported_ops::CarryLowering::WholeArenaHostStep => {
            assert!(
                !parked_operand && arena.size <= u32::MAX as usize,
                "mahbot-rlx-wgpu: REFUSED (wide carry RNN): {:?} keeps its own whole-arena host step, \
                 which mirrors the activation arena with 32-bit byte offsets — neither a \
                 parameter parked in the weight buffer nor an arena over 2^32 bytes can be \
                 computed through it, and the generic host route cannot write its state back \
                 into an input ({}). Avoid parking this operand or shrinking the arena, or move \
                 the graph to a backend that can.",
                op.kind(),
                unbindable()
            );
            return false;
        }
        crate::supported_ops::CarryLowering::NotCarrying => {}
    }
    if crate::supported_ops::has_generic_cpu_route(op.kind()) {
        assert_host_route_stageable(graph, arena, node);
        if mahbot_rlx_ir::env::flag("RLX_WGPU_STRIPE_VERBOSE") {
            eprintln!(
                "[mahbot-rlx-wgpu] ceiling: hosting {:?} ({})",
                op.kind(),
                unbindable()
            );
        }
        // Reported once per process, like the stripe-straddle note: this is the safe route, but a caller
        // comparing timings must be able to see that some of the graph left the GPU because of the ceiling
        // rather than guess it.
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!(
                "[mahbot-rlx-wgpu] note: hosting {:?} — the memory it addresses cannot be bound whole \
                 at base zero, or lives in the parked weight buffer ({}), so a kernel whose \
                 offsets are ABSOLUTE would read the wrong slots; it is computed on the host \
                 instead. Reported once per process; `ceiling_hosted_steps()` counts every case.",
                op.kind(),
                unbindable()
            );
        }
        return true;
    }
    panic!(
        "mahbot-rlx-wgpu: REFUSED (per-binding ceiling): {:?} addresses memory by absolute offset that \
         cannot be bound whole at base zero ({}), and no host route is known to compute it — it \
         cannot be computed correctly here. Avoid striping this graph, or move it to a backend \
         that can.",
        op.kind(),
        unbindable()
    );
}

fn any_parked_operand(arena: &Arena, node: &mahbot_rlx_ir::Node) -> bool {
    node.inputs
        .iter()
        .any(|&i| crate::buffer::is_weight_off(arena.offset(i)))
}

fn param_lane_readable(dt: mahbot_rlx_ir::DType, elems: usize, slot_bytes: usize) -> bool {
    use mahbot_rlx_ir::DType::*;
    match dt {
        F32 | F16 | F64 | I32 | I64 | U32 | Bool => {}
        U8 | I8 | BF16 => return false,
        // No arm in the typed upload at all: the parameter never reaches the arena.
        I16 | C64 | C128 => return false,
    }
    slot_bytes >= 4 * elems
}

/// Can every parameter operand of `node` be read as one f32 lane per element? Only an operand the
/// graph says is a parameter's storage is judged: the typed upload widens a parameter to one f32
/// lane and `compile_static_inner` records the payload as `elems * 4` bytes for anything that is not
/// complex. An activation's width is its own slot's — the arena is f32-uniform by default, and a
/// plane the graph declares half keeps a 2-byte slot — so it is not this predicate's question; an
/// arena with no record for a parameter is refused ([`param_lane_readable`] never sees a slot).
/// [`crate::buffer::unstageable_reason`] answers a neighbouring question for the *generic* host
/// route, whose staged read is wider than a lane for a declared `F64`/`I64`; its verdict on those is
/// deliberately not mirrored here, because they really are one f32 lane per element in an
/// eight-byte slot.
fn param_operands_are_lane_readable(
    graph: &Graph,
    arena: &Arena,
    node: &mahbot_rlx_ir::Node,
) -> bool {
    node.inputs.iter().all(|&id| {
        if !crate::buffer::is_parameter_storage(graph, id) {
            return true;
        }
        let shape = &graph.node(id).shape;
        arena
            .param_storage_at(arena.offset(id))
            .is_some_and(|storage| {
                param_lane_readable(
                    shape.dtype(),
                    shape.num_elements().unwrap_or(0),
                    storage.bytes,
                )
            })
    })
}

/// Refuse a parameter operand neither route can read, naming the geometry.
fn assert_param_operands_are_lane_readable(
    graph: &Graph,
    arena: &Arena,
    node: &mahbot_rlx_ir::Node,
) {
    // Only ever read on the refusal path, where the predicate found a parameter operand; the
    // `unwrap_or` keeps the message from naming a subexpression.
    let offender = node
        .inputs
        .iter()
        .copied()
        .find(|&id| crate::buffer::is_parameter_storage(graph, id))
        .unwrap_or(node.inputs[0]);
    assert!(
        param_operands_are_lane_readable(graph, arena, node),
        "mahbot-rlx-wgpu: REFUSED (parameter not readable as f32 lanes): {:?} reads {offender:?}, a \
         parameter whose stored form is not one f32 lane per element (a packed U8/I8/BF16 upload, \
         or a non-F32 parameter the flat plan sized at its native width, whose widened upload does \
         not fit its own slot; or a parameter the arena holds no storage record for). Both this \
         op's routes read lanes, so neither can compute it. \
         Widen the parameter, or move the op to a backend that honours its declared width.",
        node.op.kind(),
    );
}

/// Refuse a listed op whose *parameter* operand the generic host route cannot stage. That route
/// reads every operand as one f32 lane per element, so a parameter is stageable only where its
/// storage and the slot it was given really are that ([`crate::buffer::unstageable_reason`] is the
/// condition, [`crate::buffer::refuse_unstageable_operand`] the message).
fn assert_host_route_stageable(graph: &Graph, arena: &Arena, node: &mahbot_rlx_ir::Node) {
    let operands = node.inputs.iter().map(|&id| {
        let shape = &graph.node(id).shape;
        (
            id,
            arena.offset(id),
            shape.dtype(),
            shape.num_elements().unwrap_or(0),
        )
    });
    if let Some((id, off, dtype, reason)) =
        crate::buffer::first_unstageable_parameter_operand(graph, &arena.param_slots, operands)
    {
        crate::buffer::refuse_unstageable_operand(
            node.op.kind(),
            &format!("{id:?} {}", crate::buffer::operand_location(off)),
            Some(dtype),
            reason,
        );
    }
    // A parameter operand the arena holds no record for cannot be judged at all — its silence reads as
    // "activation". Refusing is the safe default for a decision the arena cannot answer: the graph is
    // here and the arena's record is not, which is the one combination `Arena::param_storage_at`
    // documents as an obligation of the builder.
    let operands: Vec<_> = node
        .inputs
        .iter()
        .map(|&id| (id, arena.offset(id)))
        .collect();
    if let Some((id, off)) =
        crate::buffer::first_unrecorded_parameter(graph, &arena.param_slots, &operands)
    {
        crate::buffer::refuse_unstageable_operand(
            node.op.kind(),
            &format!("{id:?} {}", crate::buffer::operand_location(off)),
            Some(graph.node(id).shape.dtype()),
            crate::buffer::Unstageable::NoRecord,
        );
    }
}

/// Refuse an `Op::Custom` operand or output whose arena slot the generic host bridge would misread.
/// The bridge stages each operand at [`mahbot_rlx_gpu_host::host_slot_bytes`] bytes per element: an
/// activation's slot width is the arena's record ([`Arena::elem_bytes`]), while a parameter's is the
/// typed upload's storage record ([`Arena::param_storage_at`]) — a parameter keeps its own width
/// outside the narrow sets, so `elem_bytes` cannot answer for it. A U8/I8 activation is four bytes a
/// lane, not the packed byte the bridge reads, and a half plane is two; both are refused here rather
/// than read at the wrong stride.
fn assert_custom_host_slots(graph: &Graph, arena: &Arena, node: &mahbot_rlx_ir::Node, name: &str) {
    let operands = node
        .inputs
        .iter()
        .map(|&id| (id, "input"))
        .chain(std::iter::once((node.id, "output")));
    for (id, role) in operands {
        let Some(detail) = custom_host_slot_refusal(graph, arena, id) else {
            continue;
        };
        let shape = &graph.node(id).shape;
        panic!(
            "mahbot-rlx-wgpu: REFUSED (custom-op '{name}' host slot): {role} {id:?} is {:?} with \
             {} elements — {detail}. The generic host bridge stages U8/I8 as one packed byte per \
             element and every other real dtype as one f32 lane per element; avoid this operand \
             shape, or move the op to a backend that honours its declared width.",
            shape.dtype(),
            shape.num_elements().unwrap_or(0),
        );
    }
}

fn custom_host_slot_refusal(graph: &Graph, arena: &Arena, id: NodeId) -> Option<String> {
    use mahbot_rlx_ir::DType;
    let shape = &graph.node(id).shape;
    let dt = shape.dtype();
    let ne = shape.num_elements().unwrap_or(0);
    if ne == 0 {
        return None;
    }
    if dt.is_complex() {
        return Some("complex tensors have no f32-lane slot the bridge can stage".into());
    }
    let width = mahbot_rlx_gpu_host::host_slot_bytes(dt);
    if crate::buffer::is_parameter_storage(graph, id) {
        let stored_as_staged = matches!(
            dt,
            DType::F32
                | DType::F16
                | DType::F64
                | DType::I64
                | DType::I32
                | DType::U32
                | DType::Bool
                | DType::U8
                | DType::I8
        );
        if !stored_as_staged {
            return Some(format!(
                "the typed upload stores {dt:?} raw (or not at all), not at the {width}-byte \
                 element the bridge stages"
            ));
        }
        let Some(storage) = arena.param_storage_at(arena.offset(id)) else {
            return Some(
                "the arena holds no record of its parameter storage, so the staged read cannot \
                 be bounded"
                    .into(),
            );
        };
        let need = ne * width;
        return (storage.bytes < need).then(|| {
            format!(
                "its parameter storage holds {} bytes, short of the {need} the staged read touches",
                storage.bytes
            )
        });
    }
    let got = arena.elem_bytes(id);
    (got != width).then(|| {
        format!(
            "its arena slot is {got} bytes per element, not the {width} the staged read assumes"
        )
    })
}

/// The guards a host step addressed by 32-bit arena byte offsets needs, whichever op keeps one:
/// refuse loudly rather than write through an offset the arena cannot address.
fn assert_byte_offset_host_route(
    graph: &Graph,
    arena: &Arena,
    node: &mahbot_rlx_ir::Node,
    escape_hint: &str,
) {
    assert_param_operands_are_lane_readable(graph, arena, node);
    assert!(
        !any_parked_operand(arena, node),
        "mahbot-rlx-wgpu: REFUSED (parked {:?} operand): the host step addresses its operands by 32-bit \
         byte offsets into the activation arena, which drop the weight-buffer tag ({}). Avoid \
         parking this operand, or {escape_hint}.",
        node.op.kind(),
        parked_operand_report(arena),
    );
    if arena.size > u32::MAX as usize {
        crate::refuse_capacity(format!(
            "mahbot-rlx-wgpu: REFUSED ({:?} arena too large): the host step addresses its operands by 32-bit \
             byte offsets into the activation arena and this arena is {} bytes, so its offsets would \
             truncate. Shrink the arena, or {escape_hint}.",
            node.op.kind(),
            arena.size,
        ));
    }
}

/// The refusal `arena_off_in_window_or_stage` makes about an operand of `Op::ConvTranspose2d`'s
/// device step: one above the reserve the step would have to copy it into. The guard is
/// deliberately the weaker of the two: an operand it lets through still reaches the shared refusal,
/// which keeps the last word.
fn assert_conv_transpose_operands_addressable(
    arena: &Arena,
    device: &wgpu::Device,
    id: mahbot_rlx_ir::NodeId,
    base: u64,
    size: u64,
) {
    let max_binding = device.limits().max_storage_buffer_binding_size;
    // The window `arena_off_in_bind_window` will judge the operand against: the whole arena when that
    // one binds (it is judged against that window, not the caller's), the caller's window otherwise.
    let (base, size) = arena_whole_arena_bind(arena, max_binding).unwrap_or((base, size));
    if arena_tensor_in_window(arena, id, base, size) {
        return;
    }
    let len = arena.len_of(id) as u64;
    let cap = arena_stage_ceiling(arena, id, base);
    // A parked operand is refused by the host route too (it stages through the same reserves), so
    // sending it there would be advice that does not work.
    let escape = if crate::buffer::is_weight_off(arena.offset(id)) {
        "Keep the operand in the activation arena — parking is what RLX_WGPU_ALL_PARAMS_WEIGHT \
         forces and what a split plan does when the arena cannot hold the weights. \
         RLX_WGPU_SHARD_STAGE_MIB only lowers the reserve a parked operand has to fit, so it is \
         not a lever for making room, and the host route cannot take a parked operand either."
    } else {
        "Run this op on the host route (RLX_WGPU_CONV_HOST=1, or RLX_WGPU_FORCE_HOST=1), which \
         reads its operands straight out of the arena instead of staging them."
    };
    assert!(
        len <= cap,
        "mahbot-rlx-wgpu: REFUSED (Op::ConvTranspose2d operand too large to stage): node {id:?} is {len} \
         bytes and the device step must copy it into a {cap}-byte staging reserve. {escape}"
    );
}

fn conv_transpose2d_tiled_fits(p: &Conv3dParams) -> bool {
    if p.sw < 1
        || p.n != 1
        || p.h != 1
        || p.h_out != 1
        || p.kh != 1
        || p.ph != 0
        || p.dw != 1
        || p.groups != 1
    {
        return false;
    }
    let grid = crate::kernels::conv_transpose2d_tiled_grid(p.w_out, p.sw, p.c_out);
    if grid.iter().any(|g| *g > MAX_WORKGROUPS_PER_DIM) {
        return false;
    }
    p.sw <= p.kw && p.kw <= 2 * p.sw
}

/// Resolve `ids` into the bind window a device step will read them from, and return each one's
/// f32-lane offset inside it. A single binding may not cover every operand, so
/// `arena_multi_op_window` anchors on what fits and stages the rest into the arena's scratch tail
/// (emitting `Step::BufferCopy`); because staging an operand relocates or widens `base`, every
/// offset is then re-resolved against the final window rather than trusted from before the staging.
fn window_offsets(
    device: &wgpu::Device,
    arena: &Arena,
    graph: &Graph,
    param_offsets: &HashMap<String, NodeId>,
    schedule: &mut Vec<Step>,
    win: &[NodeId],
    ids: &[NodeId],
) -> (u64, u64, Vec<u32>) {
    let fits = arena_span_bytes(arena, win) <= device.limits().max_storage_buffer_binding_size;
    let mut scratch = arena.scratch_off as u64;
    let (mut base, mut size, param_anchor) = arena_multi_op_window(
        device,
        arena,
        graph,
        param_offsets,
        schedule,
        &mut scratch,
        win,
    );
    if !fits && !param_anchor {
        base = arena_bind_window_covering_scratch_if_needed(arena, base, size, scratch);
    }
    let mut offsets = Vec::with_capacity(ids.len());
    for &id in ids {
        offsets.push(arena_off_in_bind_window(
            graph,
            param_offsets,
            device,
            arena,
            schedule,
            &mut scratch,
            id,
            &mut base,
            &mut size,
        ));
    }
    for (&id, off) in ids.iter().zip(offsets.iter_mut()) {
        if arena_tensor_in_window(arena, id, base, size) {
            *off = arena_local_off_elems(arena, id, base);
        }
    }
    (base, size, offsets)
}

fn write_backs(arena: &Arena, base: u64, size: u64, written: &[(NodeId, u32)]) -> Vec<Step> {
    written
        .iter()
        .filter(|(id, _)| !arena_tensor_in_window(arena, *id, base, size))
        .map(|(id, off)| Step::BufferCopy {
            src_byte_off: base + (*off as u64) * 4,
            dst_byte_off: arena.offset(*id) as u64,
            bytes: arena.len_of(*id) as u32,
        })
        .collect()
}

fn geometry_report(arena: &Arena, limit: u64) -> String {
    if arena.is_sharded() {
        format!(
            "activation arena {} B is striped, per-binding limit {limit} B",
            arena.size
        )
    } else {
        format!(
            "activation arena {} B vs storage binding limit {limit} B",
            arena.size
        )
    }
}

/// [`geometry_report`]'s other half, for the arms that refuse because a *parameter operand* is
/// parked: the separate region is what they cannot address, whatever the activation arena's own
/// geometry.
fn parked_operand_report(arena: &Arena) -> String {
    format!(
        "a parameter operand is parked in the weight buffer (activation arena {} B)",
        arena.size
    )
}

fn group_norm_chunks(span: u32, in_byte: usize, out_byte: usize, out_bytes: usize) -> u32 {
    let overlap = in_byte < out_byte + out_bytes && out_byte < in_byte + out_bytes;
    if overlap || mahbot_rlx_ir::env::flag("RLX_WGPU_GROUP_NORM_ONE_WG") {
        return 1;
    }
    span.div_ceil(16 << 10).clamp(1, 256)
}

/// Whether `Op::GroupNorm` must fall back to the whole-arena host step. Mirrors the
/// LayerNorm/RmsNorm policy in [`wgpu_prefer_host_fallback`]: virtually-sharded arenas keep the
/// host path (the native kernel binds a single arena window).
fn wgpu_prefer_host_norm(arena: &crate::buffer::Arena) -> bool {
    if mahbot_rlx_ir::env::flag("RLX_WGPU_GPU_NORM") {
        return false;
    }
    wgpu_prefer_host_fallback(arena) || mahbot_rlx_ir::env::flag("RLX_WGPU_HOST_NORM")
}

/// Whether `Op::LayerNorm2d` must fall back to the whole-arena host step.
fn wgpu_prefer_host_norm2d(arena: &crate::buffer::Arena) -> bool {
    if mahbot_rlx_ir::env::flag("RLX_WGPU_GPU_NORM") {
        return false;
    }
    wgpu_prefer_host_fallback_agnostic(arena) || mahbot_rlx_ir::env::flag("RLX_WGPU_HOST_NORM")
}

fn wgpu_prefer_conv_host(arena: &crate::buffer::Arena) -> bool {
    wgpu_prefer_structure_host(arena) || mahbot_rlx_ir::env::flag("RLX_WGPU_CONV_HOST")
}

thread_local! {
    static FOLDED_HOSTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn host_op_step(graph: &Graph, node: &mahbot_rlx_ir::Node, arena: &Arena) -> Step {
    note_host_reads(graph, node);
    Step::HostOp {
        desc: mahbot_rlx_cpu::rlx_host_op_desc!(graph, node, |id| arena.offset(id)),
        param_operands: node
            .inputs
            .iter()
            .map(|&id| crate::buffer::is_parameter_storage(graph, id))
            .collect(),
    }
}

/// One `Op::Concat{axis: 0}` recognised as the mel front-end's framing: its rows are
/// `narrow`(+`reshape`) frames sliced at a uniform `hop` out of one source, which is one strided
/// read of that source and needs no index table to say so.
#[derive(Debug, Clone, Copy)]
struct FramesPlan {
    src: NodeId,
    /// The source's last-axis length, the stride between one frame and the next inside a leading-dims
    /// slice.
    t: u32,
    frame_len: u32,
    hop: u32,
    n_frames: u32,
    outer: u32,
}

/// Recognise per-frame framing (`narrow` per frame + one `concat`), returning the narrow/reshape
/// nodes to elide and, per `concat`, the geometry the single `Step::Frames` dispatch needs. The
/// fold is worth it because the per-frame form is one step per frame on both sides of the copy
/// (`Step::Narrow` and one `Step::Concat` input each): 200 dispatches for 100 frames of 400
/// samples, where one strided read of the same source does it in one.
fn detect_frames_pattern(
    graph: &Graph,
    arena: &Arena,
    dev: &crate::device::WgpuDevice,
    node_pos: &HashMap<NodeId, usize>,
    last_use: &HashMap<NodeId, usize>,
    split_qkv_parents: &HashSet<NodeId>,
    static_weight_memo: &mut HashMap<NodeId, bool>,
) -> (HashSet<NodeId>, HashMap<NodeId, FramesPlan>) {
    let mut skip: HashSet<NodeId> = HashSet::new();
    let mut plans: HashMap<NodeId, FramesPlan> = HashMap::new();

    let mut users: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for node in graph.nodes() {
        for &input in &node.inputs {
            users.entry(input).or_default().push(node.id);
        }
    }
    let sole_user = |id: NodeId, user: NodeId| -> bool {
        matches!(users.get(&id).map(Vec::as_slice), Some([only]) if *only == user)
    };

    // The kernel addresses the activation arena by ABSOLUTE word offset, so the whole arena has to be
    // bound at base zero (`bind_op_output_window` refuses anything else outright) and the source has
    // to live in that arena: a source parked in the weight buffer is a different binding, and the tag
    // is dropped on the way into the uniform.
    let max_binding = dev.device.limits().max_storage_buffer_binding_size;
    if arena.is_sharded()
        || !arena.binds_whole_at_base_zero(max_binding)
        || wgpu_prefer_structure_host(arena)
        || mahbot_rlx_ir::env::flag("RLX_WGPU_CONCAT_HOST")
    {
        return (skip, plans);
    }

    'concat: for node in graph.nodes() {
        let Op::Concat { axis: 0 } = &node.op else {
            continue;
        };
        if node.inputs.len() < 2 {
            continue;
        }
        let mut rows: Vec<u32> = Vec::with_capacity(node.inputs.len());
        let mut elide: Vec<NodeId> = Vec::with_capacity(node.inputs.len());
        let mut src: Option<NodeId> = None;
        let mut frame_len: Option<u32> = None;
        for &row in &node.inputs {
            let reshaped = match &graph.node(row).op {
                Op::Narrow { .. } => None,
                Op::Reshape { .. } if graph.node(row).inputs.len() == 1 => Some(row),
                _ => continue 'concat,
            };
            let narrow = match reshaped {
                Some(r) => graph.node(r).inputs[0],
                None => row,
            };
            let Op::Narrow { axis, start, len } = &graph.node(narrow).op else {
                continue 'concat;
            };
            let in_id = graph.node(narrow).inputs[0];
            if graph.outputs.contains(&narrow)
                || reshaped.is_some_and(|r| graph.outputs.contains(&r))
            {
                continue 'concat;
            }
            // The narrow must slice the source's LAST axis: that is what makes a frame's words one contiguous
            // run of the source, which is the whole reason this is a strided read rather than a gather.
            if *axis + 1 != graph.node(in_id).shape.rank() {
                continue 'concat;
            }
            if let Some(r) = reshaped {
                let reshaped_shape = &graph.node(r).shape;
                let last = reshaped_shape
                    .dims()
                    .last()
                    .filter(|d| d.is_static())
                    .map(|d| d.unwrap_static());
                if last != Some(*len)
                    || reshaped_shape.num_elements() != graph.node(narrow).shape.num_elements()
                {
                    continue 'concat;
                }
                if !sole_user(narrow, r) || !sole_user(r, node.id) {
                    continue 'concat;
                }
            } else if !sole_user(narrow, node.id) {
                continue 'concat;
            }
            if src.is_some_and(|s| s != in_id) || frame_len.is_some_and(|fl| fl != *len as u32) {
                continue 'concat;
            }
            src = Some(in_id);
            frame_len = Some(*len as u32);
            rows.push(*start as u32);
            elide.push(narrow);
            if let Some(r) = reshaped {
                elide.push(r);
            }
        }
        let (Some(src), Some(frame_len)) = (src, frame_len) else {
            continue;
        };
        if rows[0] != 0 {
            continue;
        }
        let hop = rows[1] - rows[0];
        if hop == 0 || rows.iter().enumerate().any(|(f, &s)| s != f as u32 * hop) {
            continue;
        }
        // The source's own step may not exist any more. The split-QKV fold elides an
        // `FusedMatMulBiasAct`'s step (replacing it with `MatmulQkv`) and writes Q/K/V into the *narrow*
        // slots, never the parent's own slot — and three last-axis narrows of a parent, re-joined by a
        // concat, are exactly this fold's pattern.
        if split_qkv_parents.contains(&src) {
            continue;
        }
        if !graph.node(src).shape.is_static() {
            continue;
        }
        let src_dims = graph.node(src).shape.dims();
        let t = src_dims[src_dims.len() - 1].unwrap_static() as u32;
        let n_frames = node.inputs.len() as u32;
        if (n_frames - 1) * hop + frame_len > t
            || !arena.has(src)
            || !arena.has(node.id)
            || crate::buffer::is_weight_off(arena.offset(src))
        {
            continue;
        }
        // `frames.wgsl` moves one arena word per element, which is what the narrow/concat steps it
        // replaces do for every non-complex dtype — and is wrong for a complex one, whose elements are 2
        // or 4 contiguous lanes. Complex framing would be half-written rather than refused, so refuse.
        if graph.node(src).shape.dtype().is_complex() || node.shape.dtype().is_complex() {
            continue;
        }
        // A framing the concat arm bakes as a static weight tensor (`once` / `slot_is_exclusive`, at
        // `Op::Concat` below) is dispatched once ever there; the folded step has no such bake, so it would
        // dispatch that matrix once per call instead. Leaving those concats to the arm that knows how to
        // bake them needs both of its conditions, so this refusal stands on the destination's provenance
        // alone and is strictly wider than that arm's decision — conservative on purpose.
        if is_static_weight_tensor(graph, node.id, static_weight_memo) {
            continue;
        }
        // The fold reads the source at the concat's step, while the plan's liveness for it ends at its
        // last reader (`last_use`, above). Reached by a source of one row whose last-axis narrows are
        // copies — an inner-axis narrow never aliases its source, whatever the hop; only axis-0 narrows
        // are views — so the source dies at its last narrow while the fold still reads it.
        let last_read = last_use.get(&src).copied().unwrap_or(0);
        let concat_pos = node_pos[&node.id];
        if graph.nodes().iter().any(|n| {
            node_pos[&n.id] > last_read
                && node_pos[&n.id] <= concat_pos
                && !elide.contains(&n.id)
                && arena.has(n.id)
                && arena_tensors_overlap(arena, src, n.id)
        }) {
            continue;
        }

        // The mode's trim is a row axis, and the only rows this step presents are the frames — so the fold
        // is taken only where the source has no row axis of its own to compete with them. With a leading
        // dim of its own (`outer` > 1) the per-frame steps this fold replaces trimmed the *source's* rows,
        // so a caller bucketing those rows must keep them: the fold stands down and leaves those steps —
        // and the mode, which scales them correctly — in place.
        let outer = src_dims[..src_dims.len() - 1]
            .iter()
            .map(|d| d.unwrap_static() as u32)
            .product::<u32>();
        if outer != 1 {
            continue;
        }
        skip.extend(elide);
        plans.insert(
            node.id,
            FramesPlan {
                src,
                t,
                frame_len,
                hop,
                n_frames,
                outer,
            },
        );
    }

    (skip, plans)
}

fn note_host_reads(graph: &Graph, node: &mahbot_rlx_ir::Node) {
    let half = crate::unfuse::is_half(node)
        || node
            .inputs
            .iter()
            .any(|&i| crate::unfuse::is_half(graph.node(i)));
    if half {
        if mahbot_rlx_ir::env::flag("RLX_WGPU_STRIPE_VERBOSE") {
            eprintln!(
                "[mahbot-rlx-wgpu] half-packed {:?} node {} would host",
                node.op.kind(),
                node.id.0
            );
        }
        FOLDED_HOSTED.with(|f| f.set(true));
    }
    if crate::unfuse::is_folded(node) {
        if mahbot_rlx_ir::env::flag("RLX_WGPU_STRIPE_VERBOSE") {
            eprintln!(
                "[mahbot-rlx-wgpu] folded {:?} node {} would host",
                node.op.kind(),
                node.id.0
            );
        }
        FOLDED_HOSTED.with(|f| f.set(true));
    }
}

pub(crate) fn compile_static_inner(
    graph: Graph,
    rng: std::sync::Arc<std::sync::RwLock<mahbot_rlx_ir::RngOptions>>,
    gemm_coop: bool,
) -> crate::backend::WgpuExecutable {
    let _bracket = crate::compile_report::Bracket::open();
    FOLDED_HOSTED.with(|f| f.set(false));
    let exe = compile_static_with(graph.clone(), rng.clone(), gemm_coop, true);
    if FOLDED_HOSTED.with(|f| f.replace(false)) {
        if mahbot_rlx_ir::env::flag("RLX_WGPU_STRIPE_VERBOSE") {
            eprintln!(
                "[mahbot-rlx-wgpu] a folded activation would run on the host: compiling without folds"
            );
        }
        crate::compile_report::restart();
        drop(exe);
        compile_static_with(graph, rng, gemm_coop, false)
    } else {
        exe
    }
}

fn compile_static_with(
    graph: Graph,
    rng: std::sync::Arc<std::sync::RwLock<mahbot_rlx_ir::RngOptions>>,
    gemm_coop: bool,
    folds: bool,
) -> crate::backend::WgpuExecutable {
    let dev = wgpu_device().expect("mahbot-rlx-wgpu: no compatible adapter found");

    // The one-row packed multiply's subgroup width is read by a one-shot dispatch and fence. Read it
    // here, where the graph already says a one-row packed multiply will run, so it never lands inside
    // the first run's submission bracket — a run that counts its own submits would otherwise read one
    // high.
    if graph
        .nodes()
        .iter()
        .any(|n| matches!(n.op, Op::DequantMatMul { .. }))
    {
        crate::gguf_gpu::prime_gemv_subgroup_probe(&dev.device);
    }
    let mut mark = crate::compile_report::Phase::start("unfuse");

    let graph = crate::unfuse::unfuse_with(graph, folds);
    let graph = crate::unfuse::expand_unimplemented_regions(graph);
    let graph = crate::unfuse::collapse_reshapes(graph);
    let graph = crate::unfuse::fold_expand_into_binary(graph);
    // Multi-head attention matmuls read Q / Kᵀ / V through strided views of the qkv projection instead
    // of narrow + transpose copies (Metal coop only).
    let graph = if matches!(dev.backend, wgpu::Backend::Metal)
        && crate::kernels::matmul_coop_f32_strided_kernel(&dev.device).is_some()
        && !mahbot_rlx_ir::env::flag("RLX_WGPU_NO_STRIDED_BMM")
    {
        crate::unfuse::fold_strided_bmm(graph)
    } else {
        graph
    };
    drop(mark);
    mark = crate::compile_report::Phase::start("plan");

    if mahbot_rlx_ir::env::flag("RLX_WGPU_DEBUG_OP_HIST") {
        let mut hist: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for node in graph.nodes() {
            *hist.entry(format!("{:?}", node.op.kind())).or_insert(0) += 1;
        }
        let mut sorted: Vec<_> = hist.into_iter().collect();
        sorted.sort_by_key(|a| std::cmp::Reverse(a.1));
        eprintln!("mahbot-rlx-wgpu op histogram: {sorted:?}");
    }

    let graph = if folds {
        crate::unfuse::maybe_pack_half(graph)
    } else {
        crate::unfuse::set_half_packed(false);
        graph
    };
    let max_bind = dev.device.limits().max_storage_buffer_binding_size;
    let shares_params = crate::buffer::param_sharing_declared()
        && graph
            .nodes()
            .iter()
            .any(|node| matches!(&node.op, mahbot_rlx_ir::Op::DequantMatMul { .. }));
    let split_at = max_bind.min(crate::buffer::WEIGHT_BUF_TAG as u64);
    let dequant_scratch = crate::gguf_gpu::dequant_gguf_scratch_bytes(&graph);
    // Ephemeral GatedDeltaNet state (`carry_state=false`) — shared across layers. Host fallback
    // allocates on the CPU heap.
    let gdn_scratch = gdn_ephemeral_state_bytes(&graph);
    let rnn_gru_scratch = rnn_gru_scratch_bytes(&graph);
    let packed_in_place = !mahbot_rlx_ir::env::flag("RLX_WGPU_PACKED_IN_ARENA")
        && dequant_scratch == 0
        && gdn_scratch == 0
        && rnn_gru_scratch == 0
        && crate::gguf_gpu::packed_weights_bind_in_place(&graph);
    let split_shared = mahbot_rlx_ir::env::flag("RLX_WGPU_ALL_PARAMS_WEIGHT") || shares_params;
    let flag_split = split_shared || packed_in_place;
    let mut plan = if flag_split {
        crate::buffer::compact_plan(&graph)
    } else if crate::unfuse::half_packed() {
        crate::buffer::plan_hybrid(&graph, 16)
    } else {
        plan_f32_uniform(&graph, 16)
    };
    // The shared planner only allocates a slot when its byte size is non-zero
    // (`mahbot_rlx_compile::memory`), so a tensor with a zero-length dimension gets no entry at all —
    // LuxTTS's flow decoder builds an `Expand [0,1,512]`. `arena_span_bytes` skips zero-length ids so
    // these never anchor a bind window.
    for node in graph.nodes() {
        if node.shape.num_elements() == Some(0) {
            plan.assignments
                .entry(node.id)
                .or_insert(mahbot_rlx_compile::memory::BufferSlot { offset: 0, size: 0 });
        }
    }
    if mahbot_rlx_ir::env::flag("RLX_WGPU_HAZARD_REPORT") {
        report_slot_hazards(&graph, &plan);
    }
    // `RLX_WGPU_ARENA_REPORT=1` says where the arena went. Striping is refused outright, so when a
    // graph is too big the only useful question is which tensors made it that way.
    if mahbot_rlx_ir::env::flag("RLX_WGPU_ARENA_REPORT") {
        let mut by_op: std::collections::HashMap<String, (usize, usize)> =
            std::collections::HashMap::new();
        let mut slots: Vec<(usize, String)> = Vec::new();
        for (id, slot) in &plan.assignments {
            let name = graph
                .nodes()
                .iter()
                .find(|n| n.id == *id)
                .map(|n| format!("{:?}", n.op.kind()))
                .unwrap_or_else(|| "?".into());
            let e = by_op.entry(name.clone()).or_insert((0, 0));
            e.0 += 1;
            e.1 += slot.size;
            slots.push((slot.size, name));
        }
        slots.sort_by_key(|s| std::cmp::Reverse(s.0));
        let mut agg: Vec<_> = by_op.into_iter().collect();
        agg.sort_by_key(|(_, (_, b))| std::cmp::Reverse(*b));
        let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
        eprintln!(
            "[mahbot-rlx-wgpu] arena {:.2} GiB over {} slots; distinct-slot sum {:.2} GiB",
            gib(plan.arena_size),
            plan.assignments.len(),
            gib(slots.iter().map(|s| s.0).sum::<usize>()),
        );
        for (op, (n, bytes)) in agg.iter().take(8) {
            eprintln!("    {op:<22} {n:>4} slots  {:.2} GiB", gib(*bytes));
        }
    }
    // The three tail zones. A flat arena carries them past the plan's own slots, so the plan grows by
    // each in turn and the offsets are the addresses the run writes them at; a split arena has no
    // tail, so two of the zones are refused there and the third is booked without an address (both
    // below).
    let mut tail = plan.arena_size;
    let mut tail_zone = |bytes: usize| {
        if bytes == 0 {
            return 0;
        }
        let aligned = tail.div_ceil(16) * 16;
        let new_size = aligned + bytes.div_ceil(16) * 16;
        if (new_size as u64) <= dev.device.limits().max_buffer_size {
            tail = new_size;
            aligned
        } else {
            0
        }
    };
    let slab_off = tail_zone(dequant_scratch);
    let gdn_scratch_off = tail_zone(gdn_scratch);
    let rnn_gru_scratch_off = tail_zone(rnn_gru_scratch);
    if !flag_split {
        plan.arena_size = tail;
    }
    let base_scratch_bytes = compute_scratch_bytes(&graph);
    let conv_col_scratch = if crate::backend::conv_routes_enabled() {
        // `plan.arena_size` is the activation arena either way — compact when the flags already split, the
        // full plan's when they did not — and the panel lands in the activation window, so the figure is
        // the right one for this gate. A split graph may therefore reserve a panel on a small-bind adapter
        // where the full plan's figure used to refuse it: the panel is appended to the arena it was judged
        // against, and the route it enables is the faster one.
        conv_im2col_scratch_bytes(
            &graph,
            plan.arena_size,
            max_bind,
            crate::backend::conv_implicit_live,
        )
    } else {
        0
    };
    let claimed = base_scratch_bytes.max(conv_col_scratch);
    drop(mark);
    mark = crate::compile_report::Phase::start("arena");
    let plan_arena_size = plan.arena_size;
    let split = split_shared || (plan_arena_size + claimed) as u64 > split_at;
    let slab = if dequant_scratch == 0 {
        crate::gguf_gpu::DequantSlab::None
    } else if split || slab_off == 0 {
        crate::gguf_gpu::DequantSlab::Wanted
    } else {
        crate::gguf_gpu::DequantSlab::At(
            std::num::NonZeroUsize::new(slab_off).expect("tail_zone booked a non-zero address"),
        )
    };
    let mut arena = if split {
        // A stated residual: no in-tree graph reaches this refusal, and such a graph has no way to keep a
        // sharing scope.
        if gdn_scratch > 0 || rnn_gru_scratch > 0 {
            panic!(
                "mahbot-rlx-wgpu: this graph needs {gdn_scratch} B of gated-delta state and \
                 {rnn_gru_scratch} B of GRU/RNN ping-pong scratch in the arena tail, and a \
                 split arena has none — the run would write past the buffer. Such a graph \
                 needs the flat arena: keep it out of a parameter sharing scope and off \
                 RLX_WGPU_ALL_PARAMS_WEIGHT, and small enough for one storage-buffer binding."
            );
        }
        let base = if flag_split {
            plan
        } else {
            crate::buffer::compact_plan(&graph)
        };
        Arena::from_compact_plan_split(&dev.device, &graph, base, claimed, true)
    } else if packed_in_place {
        Arena::from_compact_plan_split(&dev.device, &graph, plan, claimed, false)
    } else {
        // This one's record is taken here: one recording per arena, both plans covered.
        let mut flat = Arena::from_plan(&dev.device, &graph, &plan, claimed);
        flat.record_param_storage(&graph);
        flat
    };
    let kv_in_place = arena.finish_plan(&graph, max_bind);
    if kv_in_place > 0 && mahbot_rlx_ir::env::flag("RLX_WGPU_SCHEDULE") {
        eprintln!("[mahbot-rlx-wgpu] kv rows written in place (copy elided): {kv_in_place}");
    }
    if mahbot_rlx_ir::env::flag("RLX_WGPU_ARENA_REPORT") {
        eprintln!(
            "[mahbot-rlx-wgpu] arena build: plan {} + scratch {} vs split_at {} -> size {} sharded {}",
            plan_arena_size,
            arena.scratch_bytes,
            split_at,
            arena.size,
            arena.is_sharded()
        );
    }
    // Override slot lengths with the actual byte counts so readback returns the right element count
    // (slots may be padded for alignment). A half or packed slot's length is its own elements at its
    // own width exactly, as `finish_plan` records it: rounding it to a word would decode one element
    // past an odd count instead of letting the readback refuse the region by name.
    for node in graph.nodes() {
        let actual = if arena.is_half(node.id) || arena.is_packed(node.id) {
            node.shape.num_elements().unwrap_or(0) * arena.elem_bytes(node.id)
        } else {
            crate::buffer::actual_slot_bytes(node, 4)
        };
        arena.set_actual_len(node.id, actual);
    }
    // A slot's width is the arena's, not the op's: a kernel indexes it as f32 words unless its op
    // reads the width, so a half slot (two bytes per element) or a packed one (one) reaching any
    // other one is read as words — garbage rather than a refusal. The ops that read the width are the
    // pure views (which share their root's bytes), `Cast` (a row's narrow or widen), `KvAppend` (the
    // row feed), `KvPack` (a row packed into its codes and scales), `Concat` (packed rows at word
    // granularity), `Attention` (K/V through `kv_at`), and the graph's own inputs and outputs. The
    // unfuse half-activation pack is the one path whose ops read halves without saying so here, and
    // it declares itself (`crate::unfuse::half_packed`).
    if !crate::unfuse::half_packed() {
        for node in graph.nodes() {
            let narrow = arena.is_half(node.id)
                || arena.is_packed(node.id)
                || node
                    .inputs
                    .iter()
                    .any(|&id| arena.is_half(id) || arena.is_packed(id));
            if !narrow
                || mahbot_rlx_compile::memory::is_pure_view(&graph, node)
                || matches!(
                    node.op,
                    Op::Cast { .. }
                        | Op::KvAppend { .. }
                        | Op::KvPack { .. }
                        | Op::KvUnpack { .. }
                        | Op::Concat { .. }
                        | Op::Attention { .. }
                        | Op::Input { .. }
                )
                || graph.outputs.contains(&node.id)
            {
                continue;
            }
            panic!(
                "mahbot-rlx-wgpu {:?} node={:?}: a narrow slot holds two bytes per element for a \
                 half plane and one for a packed one, and this op reads and writes f32 words — only \
                 the pure views, `Cast`, `KvAppend`, `KvPack`, `KvUnpack`, `Concat`, `Attention`, \
                 `Input` and the graph's outputs may touch one",
                node.op.kind(),
                node.id,
            );
        }
    }
    drop(mark);
    mark = crate::compile_report::Phase::start("init");

    // Initialize Constants directly into the arena. The arena is f32-uniform by default and a plane
    // the graph declares half keeps a 2-byte slot; a constant is neither, so integer and bool
    // constants must be converted to f32 here too — writing their raw bytes would corrupt them (e.g.
    // the VITS sequence-mask `arange` i64 const, 8 bytes/elem, read back as f32 garbage → all-zero
    // mask → dead encoder).
    for node in graph.nodes() {
        if let Op::Constant { data } = &node.op
            && arena.has(node.id)
            && !data.is_empty()
        {
            let widened: Option<Vec<u8>> = match node.shape.dtype() {
                mahbot_rlx_ir::DType::I64 => Some(
                    data.as_chunks::<8>()
                        .0
                        .iter()
                        .flat_map(|c| (i64::from_le_bytes(*c) as f32).to_le_bytes())
                        .collect(),
                ),
                mahbot_rlx_ir::DType::I32 => Some(
                    data.as_chunks::<4>()
                        .0
                        .iter()
                        .flat_map(|c| (i32::from_le_bytes(*c) as f32).to_le_bytes())
                        .collect(),
                ),
                mahbot_rlx_ir::DType::U32 => Some(
                    data.as_chunks::<4>()
                        .0
                        .iter()
                        .flat_map(|c| (u32::from_le_bytes(*c) as f32).to_le_bytes())
                        .collect(),
                ),
                mahbot_rlx_ir::DType::Bool | mahbot_rlx_ir::DType::U8 => Some(
                    data.iter()
                        .flat_map(|&b| (b as f32).to_le_bytes())
                        .collect(),
                ),
                mahbot_rlx_ir::DType::I8 => Some(
                    data.iter()
                        .flat_map(|&b| ((b as i8) as f32).to_le_bytes())
                        .collect(),
                ),
                _ => None,
            };
            let bytes: &[u8] = widened.as_deref().unwrap_or(data);
            let bytes_to_write = bytes.len().min(arena.len_of(node.id));
            arena.write_bytes_range(&dev.queue, arena.offset(node.id), &bytes[..bytes_to_write]);
        }
    }
    drop(mark);
    mark = crate::compile_report::Phase::start("steps");

    let mut input_offsets = HashMap::new();
    let mut param_offsets = HashMap::new();
    for node in graph.nodes() {
        match &node.op {
            Op::Input { name } => {
                input_offsets.insert(name.clone(), node.id);
            }
            Op::Param { name } => {
                param_offsets.insert(name.clone(), node.id);
            }
            _ => {}
        }
    }

    let mm_k = matmul_kernel(&dev.device);
    let mm_w = matmul_wide_kernel(&dev.device);
    let _mm_w_active = matmul_wide_active_kernel(&dev.device);
    let mm_f16w = matmul_f16w_kernel(&dev.device);
    let mm_bf16w = matmul_bf16w_kernel(&dev.device);
    let mm_f16c = matmul_f16_compute_kernel(&dev.device);
    let mm_coop = matmul_coop16_kernel(&dev.device);
    let mm_coop_f32 = matmul_coop_f32_active_kernel(&dev.device);
    let mm_cast = cast_f32_to_f16_kernel(&dev.device);
    let bk = binary_kernel(&dev.device);
    let uk = unary_kernel(&dev.device);
    let ck = compare_kernel(&dev.device);
    let wk = where_kernel(&dev.device);
    let fk = fma_kernel(&dev.device);

    let mut schedule = Vec::new();
    let mut uniforms = Vec::new();
    let mut bind_groups = Vec::new();
    let mut coop_f16_b_param: HashMap<u32, String> = HashMap::new();
    let mut coop_f16_vk_wide_bind_groups: HashMap<usize, wgpu::BindGroup> = HashMap::new();
    let mut coop_f16_vk_a_off: HashMap<usize, u32> = HashMap::new();
    let mm_w_active_compile = matmul_wide_active_kernel(&dev.device);

    let coop_f16_vk_mirror_acts = collect_coop_f16_vk_mirror_activations(&graph, &dev.device);

    let node_pos: HashMap<NodeId, usize> = graph
        .nodes()
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id, i))
        .collect();
    let last_use: HashMap<NodeId, usize> = {
        let mut m: HashMap<NodeId, usize> = HashMap::new();
        for (i, n) in graph.nodes().iter().enumerate() {
            for &inp in &n.inputs {
                let e = m.entry(inp).or_insert(0);
                *e = (*e).max(i);
            }
        }
        for &o in &graph.outputs {
            m.insert(o, graph.nodes().len());
        }
        m
    };
    let mut qkv_split: HashMap<NodeId, (NodeId, NodeId, NodeId)> = HashMap::new();
    for (parent_id, qkv) in detect_split_qkv_pattern(&graph) {
        let parent = graph.node(parent_id);
        let a_id = parent.inputs[0];
        let b_id = parent.inputs[1];
        let a_dims = graph.node(a_id).shape.dims();
        let b_dims = graph.node(b_id).shape.dims();
        let out_dims = parent.shape.dims();
        let (m, k, n) = if a_dims.len() >= 2 && b_dims.len() == 2 && out_dims.len() == a_dims.len()
        {
            let leading: usize = a_dims[..a_dims.len() - 2]
                .iter()
                .map(|d| d.unwrap_static())
                .product();
            let m_inner = a_dims[a_dims.len() - 2].unwrap_static();
            let k_inner = a_dims[a_dims.len() - 1].unwrap_static();
            let n_inner = b_dims[1].unwrap_static();
            ((leading * m_inner) as u32, k_inner as u32, n_inner as u32)
        } else if a_dims.len() == 2 && b_dims.len() == 2 {
            (
                a_dims[0].unwrap_static() as u32,
                a_dims[1].unwrap_static() as u32,
                b_dims[1].unwrap_static() as u32,
            )
        } else {
            continue; // unusual shape — let the regular FMB path handle
        };
        let cp = derive_matmul_compute(
            &dev.device,
            &graph,
            &coop_f16_vk_mirror_acts,
            a_id,
            b_id,
            m,
            k,
            n,
        );
        if cp == MatmulCompute::F32 || cp == MatmulCompute::CoopF32 {
            // Slot-safety: the fused kernel writes Q/K/V into the narrow slots *during the same dispatch that
            // reads the matmul inputs* (A activation, weight, bias). Only elide the narrows when no Q/K/V
            // output aliases any matmul input; otherwise fall back to the standard FMB (writes its own slot) +
            // real Narrow steps, which read the materialized parent after A is dead — always safe.
            let (q, k, v) = qkv;
            let live_across = |t: NodeId| -> bool {
                graph.nodes().iter().any(|n| {
                    if n.id == t || n.id == parent_id || n.id == q || n.id == k || n.id == v {
                        return false;
                    }
                    let Some(&npos) = node_pos.get(&n.id) else {
                        return false;
                    };
                    let Some(&ppos) = node_pos.get(&parent_id) else {
                        return false;
                    };
                    if npos >= ppos || last_use.get(&n.id).copied().unwrap_or(0) < ppos {
                        return false;
                    }
                    arena_tensors_overlap(&arena, n.id, t)
                })
            };
            // The three sinks must also be disjoint from EACH OTHER, which `live_across` cannot see: it
            // excludes q, k and v from its scan by construction, so an aliasing *among* them reads as safe.
            let sinks_alias = arena_tensors_overlap(&arena, q, k)
                || arena_tensors_overlap(&arena, q, v)
                || arena_tensors_overlap(&arena, k, v);
            let unsafe_slot = sinks_alias || live_across(q) || live_across(k) || live_across(v);
            if !unsafe_slot {
                qkv_split.insert(parent_id, qkv);
            }
        }
    }
    let qkv_skip_narrows: HashSet<NodeId> = qkv_split
        .values()
        .flat_map(|&(q, k, v)| [q, k, v])
        .collect();

    // Mel front-end framing: one `narrow`(+`reshape`) per frame, stacked by one `concat`. On device
    // that is two steps per frame for a single strided read of the source, so the whole matrix is
    // folded into one `Step::Frames`.
    let split_qkv_parents: HashSet<NodeId> = qkv_split.keys().copied().collect();
    let mut static_weight_memo: HashMap<NodeId, bool> = HashMap::new();
    let (frames_skip, frames_plans) = detect_frames_pattern(
        &graph,
        &arena,
        dev,
        &node_pos,
        &last_use,
        &split_qkv_parents,
        &mut static_weight_memo,
    );

    // EEG-DINO / packed QKV: Match CPU `compile_thunks` fused_strided_attn: read Q/K/V from the packed
    // parent with seq stride 3·H·D instead of materializing narrows.
    let mut packed_bshd_skip_narrows: HashSet<NodeId> = HashSet::new();
    if !mahbot_rlx_ir::env::flag("RLX_WGPU_NO_PACKED_BSHD_ATTN") {
        for node in graph.nodes() {
            let Op::Attention { .. } = &node.op else {
                continue;
            };
            if node.inputs.len() < 3 {
                continue;
            }
            if let Some((_parent, _head_width, narrows)) =
                mahbot_rlx_ir::detect_packed_bshd_qkv_attention(
                    &graph,
                    node.inputs[0],
                    node.inputs[1],
                    node.inputs[2],
                )
            {
                for narrow in narrows {
                    if mahbot_rlx_ir::packed_bshd_narrow_elidable(&graph, narrow, node.id) {
                        packed_bshd_skip_narrows.insert(narrow);
                    }
                }
            }
        }
    }

    let (mut ln_to_tee, mut skip_adds) = if mahbot_rlx_ir::env::flag("RLX_WGPU_NO_LN_TEE") {
        (HashMap::new(), HashSet::new())
    } else {
        detect_residual_ln_tee_pattern(&graph)
    };

    // ── Arena-safety veto for the tee ──────────────────────────────── The tee moves the Add's work
    // to the NORM's step, so `h` and `delta` are read at `ln_pos` rather than at `add_pos`. The memory
    // planner never sees that edge — this fold happens here, after planning, so as far as liveness is
    // concerned both operands died at the Add.
    {
        let order: HashMap<NodeId, usize> = graph
            .nodes()
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id, i))
            .collect();
        let span = |id: NodeId| -> Option<(usize, usize)> {
            arena
                .has(id)
                .then(|| (arena.offset(id), arena.offset(id) + arena.len_of(id)))
        };
        let unsafe_tees: Vec<NodeId> = ln_to_tee
            .iter()
            .filter(|(ln_id, (h_id, delta_id, _, _, sum_id))| {
                let (Some(ln_pos), Some(add_pos)) =
                    (order.get(ln_id).copied(), order.get(sum_id).copied())
                else {
                    return true;
                };
                let operands: Vec<(usize, usize)> =
                    [*h_id, *delta_id].iter().filter_map(|&o| span(o)).collect();
                if operands.len() != 2 {
                    return true;
                }
                graph.nodes().iter().any(|n| {
                    let pos = order.get(&n.id).copied().unwrap_or(usize::MAX);
                    if pos <= add_pos || pos > ln_pos {
                        return false;
                    }
                    if mahbot_rlx_compile::memory::is_pure_view(&graph, n) {
                        return false;
                    }
                    let Some((ws, we)) = span(n.id) else {
                        return false;
                    };
                    // The tee is one workgroup per row, and every pass in it strides over the same lanes (the scalar
                    // module gives lane `t` the elements `i ≡ t (mod 64)`, the vector module the groups `4t .. 4t+3`
                    // then `+ 4·256`), so an arena element is only read and written by the lane that owns it — the
                    // reduction is the one cross-lane exchange and it goes through barrier-ordered workgroup memory.
                    let hit = operands.iter().any(|&(os, oe)| {
                        let overlaps = ws < oe && we > os;
                        let exact_self_alias = n.id == **ln_id && ws == os && we == oe;
                        overlaps && !exact_self_alias
                    });
                    if hit && mahbot_rlx_ir::env::flag("RLX_WGPU_TEE_VETO_LOG") {
                        eprintln!(
                            "[tee-veto]   ln={:?} add={:?} h={:?}{:?} delta={:?}{:?} clobbered by {:?} {:?} [{},{})",
                            ln_id, sum_id, h_id, span(*h_id), delta_id, span(*delta_id),
                            n.id, n.op, ws, we
                        );
                    }
                    hit
                })
            })
            .map(|(ln_id, _)| *ln_id)
            .collect();
        if mahbot_rlx_ir::env::flag("RLX_WGPU_TEE_VETO_LOG") {
            eprintln!(
                "[tee-veto] {} tee(s) detected, {} vetoed as arena-unsafe",
                ln_to_tee.len(),
                unsafe_tees.len()
            );
        }
        for ln_id in unsafe_tees {
            if let Some((_, _, _, _, sum_id)) = ln_to_tee.remove(&ln_id) {
                // The Add must emit its own step again now that nothing else computes it.
                skip_adds.remove(&sum_id);
            }
        }
    }

    // The sound half's snake: `x + beta·sin²(alpha·x)` arrives as five element-wise nodes and the
    // REGION pass declines the chain (a `[1, C, 1, L]` output against `[1, C, 1, 1]` operands is the
    // mid-axis singleton `region_input_modulus` refuses), so it would be five dispatches over the same
    // tensor.
    let on_device = |id: NodeId| {
        let n = graph.node(id);
        !should_pack_host_op(&arena, &n.op, n, &graph)
    };
    let fold_graph = FoldGraph::new(&graph);
    let (snake_beta, snake_skip) = if mahbot_rlx_ir::env::flag("RLX_WGPU_NO_SNAKE_BETA") {
        (HashMap::new(), HashSet::new())
    } else {
        detect_snake_beta_pattern(&fold_graph, &arena, &on_device)
    };

    let (gather_index_bias, gather_index_bias_skip) =
        if mahbot_rlx_ir::env::flag("RLX_WGPU_NO_GATHER_INDEX_BIAS") {
            (HashMap::new(), HashSet::new())
        } else {
            detect_gather_index_bias(&fold_graph, &arena, &on_device)
        };

    let (mut narrow_split, mut narrow_split_skip) =
        detect_narrow_split_pattern(&graph, &arena, !wgpu_prefer_structure_host(&arena));

    let (norm_rope, norm_rope_skip) = if mahbot_rlx_ir::env::flag("RLX_WGPU_NO_NORM_ROPE") {
        (HashMap::new(), HashSet::new())
    } else {
        detect_norm_rope_pattern(
            &graph,
            &arena,
            &on_device,
            &mut narrow_split,
            &mut narrow_split_skip,
        )
    };

    let fold_writes: Vec<(NodeId, Vec<NodeId>, &'static str)> = qkv_split
        .iter()
        .map(|(&parent, &(q, k, v))| (parent, vec![q, k, v], "split-QKV elision"))
        .chain(
            ln_to_tee
                .iter()
                .map(|(&ln, &(_, _, _, _, sum))| (ln, vec![sum], "residual-LN tee")),
        )
        .collect();
    report_fold_write_hazards(&graph, &arena, &fold_writes);

    let mut coop_f16_host_activations: Vec<(NodeId, Activation, String)> = Vec::new();
    let mut static_once_steps: HashSet<usize> = HashSet::new();

    // Slot-safety for `static_once`: a static-weight pack may only skip recompute on a graph re-run if
    // it OWNS its arena slot exclusively.
    let mut offset_owner_count: HashMap<usize, usize> = HashMap::new();
    for n in graph.nodes() {
        if mahbot_rlx_compile::memory::is_pure_view(&graph, n) || !arena.has(n.id) {
            continue;
        }
        *offset_owner_count.entry(arena.offset(n.id)).or_insert(0) += 1;
    }
    let slot_is_exclusive = |arena: &crate::buffer::Arena, id: NodeId| -> bool {
        arena.has(id) && offset_owner_count.get(&arena.offset(id)).copied() == Some(1)
    };

    let max_wg = dev.device.limits().max_compute_workgroups_per_dimension;

    let emit_uniform = |size: usize| -> wgpu::Buffer {
        dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mahbot-rlx-wgpu uniform"),
            size: size as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    };

    // One permutation step, shared by the `Op::Transpose` arm and the many-row attention route's
    // operand compactions: `out_dims` are the output extents and `in_strides` the source's stride for
    // each output axis, so the kernel's dense write lands where the caller asked.
    let emit_transpose = |schedule: &mut Vec<Step>,
                          uniforms: &mut Vec<wgpu::Buffer>,
                          bind_groups: &mut Vec<wgpu::BindGroup>,
                          arena: &Arena,
                          label: &str,
                          base: u64,
                          size: u64,
                          out_dims: &[u32],
                          in_strides: &[u32],
                          bucket_outermost: u32,
                          in_off: u32,
                          out_off: u32,
                          vec4: Option<Vec4Transpose>| {
        let rank = out_dims.len();
        let mut meta_data: Vec<u32> = Vec::with_capacity(rank * 2);
        meta_data.extend_from_slice(out_dims);
        meta_data.extend_from_slice(in_strides);
        let meta_buf = dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (meta_data.len() * 4).max(4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        dev.queue
            .write_buffer(&meta_buf, 0, bytemuck::cast_slice(&meta_data));
        let p = TransposeParams {
            rank: rank as u32,
            out_total: out_dims.iter().product(),
            in_off,
            out_off,
            bucket_outermost,
            out_dim_0: out_dims[0],
            mode: vec4.map_or(0, |v| v.mode),
            grid_y: vec4.map_or(1, |v| v.grid_y),
            grid_z: vec4.map_or(1, |v| v.grid_z),
            inner: vec4.map_or(0, |v| v.inner),
        };
        schedule.push(Step::Transpose { params: p });
        let tk = if vec4.is_some() {
            transpose_vec4_kernel(&dev.device)
        } else {
            transpose_kernel(&dev.device)
        };
        let u = emit_uniform(std::mem::size_of::<TransposeParams>());
        let (bind_buf, bind_local) = arena_bind_buf(arena, base);
        let window = || wgpu::BufferBinding {
            buffer: bind_buf,
            offset: bind_local,
            size: aligned_bind_size(size, bind_local, bind_buf.size()),
        };
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(window()),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: u.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: meta_buf.as_entire_binding(),
            },
        ];
        if vec4.is_some() {
            entries.push(wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Buffer(window()),
            });
        }
        let bg = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mahbot-rlx-wgpu transpose bg"),
            layout: &tk.bgl,
            entries: &entries,
        });
        uniforms.push(u);
        bind_groups.push(bg);
    };

    let mut step_nodes: Vec<NodeId> = Vec::new();
    let mut ceiling_hosted: usize = 0;
    let mut im2col_fallbacks: usize = 0;
    // Convs whose shape qualified for the cooperative implicit-GEMM route but which the route's own
    // terms turned away — `RLX_WGPU_CONV_IMPLICIT=0`, or a self-check that refused the kernel on this
    // adapter.
    let mut conv1d_implicit_declines: usize = 0;
    let mut attention_window_declines: usize = 0;
    // Dense square and causal-window attention steps the band kernel's admission refused where the
    // cooperative form was not booked for them, which therefore kept the arrangement below. The
    // refusal is the graph's own shapes (see `attention_route::band_attention`), so this is a count of
    // the geometry the band route could not take, not of an adapter term;
    let mut attention_band_declines: usize = 0;
    let mut attention_dense_coop_declines: usize = 0;
    // The dense attention route's own f16 operand buffer (Kᵀ then V′, in f16 elements), one allocation
    // per compile for every attention node that takes the cooperative square form. See the route's arm
    // for the layout; the bind groups it is bound into keep it alive for the executable's lifetime.
    let mut attn_f16: Option<wgpu::Buffer> = None;
    let mut prev_node: Option<NodeId> = None;
    for node in graph.nodes() {
        if let Some(prev) = prev_node {
            while step_nodes.len() < schedule.len() {
                step_nodes.push(prev);
            }
        }
        prev_node = Some(node.id);
        // ── The per-binding-ceiling rule (one rule, closed by default) ──────── Before every other
        // routing rule, for the reason its own doc gives; see `should_host_at_ceiling` and
        // `supported_ops::addresses_arena_by_absolute_offset`. Each must emit nothing at all, and each was
        // only taken where the elementwise host rules would have kept those nodes on the device — every
        // detector answers with the same `on_device` term this walk routes by.
        if snake_skip.contains(&node.id)
            || norm_rope_skip.contains(&node.id)
            || gather_index_bias_skip.contains(&node.id)
        {
            continue;
        }
        if let Some(plan) = snake_beta.get(&node.id) {
            let out_dims = node.shape.dims();
            let outer = out_dims[1].unwrap_static() as u32;
            let inner = out_dims[3].unwrap_static() as u32;
            let mut win_ids = vec![node.id, plan.x, plan.alpha, plan.beta];
            win_ids.extend(plan.bias);
            let max_binding = dev.device.limits().max_storage_buffer_binding_size;
            let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
            let mut scratch = arena.scratch_off as u64;
            let (mut base, mut size, param_anchor) = arena_multi_op_window(
                &dev.device,
                &arena,
                &graph,
                &param_offsets,
                &mut schedule,
                &mut scratch,
                &win_ids,
            );
            if !fits && !param_anchor {
                base = arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
            }
            let mut off = |id: NodeId, base: &mut u64, size: &mut u64| {
                arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    id,
                    base,
                    size,
                )
            };
            let x_off = off(plan.x, &mut base, &mut size);
            let alpha_off = off(plan.alpha, &mut base, &mut size);
            let beta_off = off(plan.beta, &mut base, &mut size);
            let bias_off = match plan.bias {
                Some(b) => off(b, &mut base, &mut size),
                None => 0,
            };
            let out_off = off(node.id, &mut base, &mut size);
            let rebase = |id: NodeId, had: u32| -> u32 {
                if arena_tensor_in_window(&arena, id, base, size) {
                    arena_local_off_elems(&arena, id, base)
                } else {
                    had
                }
            };
            let x_off = rebase(plan.x, x_off);
            let alpha_off = rebase(plan.alpha, alpha_off);
            let beta_off = rebase(plan.beta, beta_off);
            let bias_off = plan.bias.map_or(0, |b| rebase(b, bias_off));
            let out_off = rebase(node.id, out_off);
            let p = SnakeBetaParams {
                outer,
                inner,
                x_off,
                alpha_off,
                beta_off,
                bias_off,
                out_off,
                has_bias: u32::from(plan.bias.is_some()),
            };
            schedule.push(Step::SnakeBeta { params: p });
            schedule.extend(write_backs(&arena, base, size, &[(node.id, out_off)]));
            let u = emit_uniform(std::mem::size_of::<SnakeBetaParams>());
            let bg = bind_arena_window(
                &dev.device,
                snake_beta_kernel(&dev.device),
                &arena,
                base,
                size,
                &u,
            );
            uniforms.push(u);
            bind_groups.push(bg);
            continue;
        }
        if should_host_at_ceiling(&dev.device, &arena, &graph, node) {
            ceiling_hosted += 1;
            schedule.push(host_op_step(&graph, node, &arena));
            continue;
        }
        let elems = node.shape.num_elements().unwrap_or(0) as u32;
        // A parked param's offset carries `WEIGHT_BUF_TAG` (bit 62) and a past-4 GiB activation's does not
        // fit a `u32` either, so a step that keeps the offset as a word drops the high bits and reads
        // whatever sits at the remainder.
        if must_run_as_generic_host_op(&dev.device, &node.op, node, &arena, &graph) {
            schedule.push(host_op_step(&graph, node, &arena));
            continue;
        }
        match &node.op {
            Op::Input { .. } | Op::Param { .. } | Op::Constant { .. } => continue,
            op if should_pack_host_op(&arena, op, node, &graph) => {
                schedule.push(host_op_step(&graph, node, &arena));
                continue;
            }
            Op::MatMul => {
                let a_id = node.inputs[0];
                let b_id = node.inputs[1];
                let a_shape = graph.node(a_id).shape.dims();
                let b_shape = graph.node(b_id).shape.dims();
                let out_shape = node.shape.dims();
                // Three patterns: • 2D×2D → batch=1 • [..,M,K] × [K,N] (broadcast rhs) → batch=1, flatten leading
                // into M • [..,M,K] × [..,K,N] (matched batch)→ batch=prod(leading), per-batch strides
                let (m, k, n, batch, a_bs, b_bs, c_bs) = if a_shape.len() == 2
                    && b_shape.len() == 2
                    && out_shape.len() == 2
                {
                    (
                        a_shape[0].unwrap_static() as u32,
                        a_shape[1].unwrap_static() as u32,
                        b_shape[1].unwrap_static() as u32,
                        1u32,
                        0u32,
                        0u32,
                        0u32,
                    )
                } else if a_shape.len() >= 2
                    && b_shape.len() == 2
                    && out_shape.len() == a_shape.len()
                {
                    let leading: usize = a_shape[..a_shape.len() - 2]
                        .iter()
                        .map(|d| d.unwrap_static())
                        .product();
                    let m_inner = a_shape[a_shape.len() - 2].unwrap_static();
                    let k_inner = a_shape[a_shape.len() - 1].unwrap_static();
                    let n_inner = b_shape[1].unwrap_static();
                    (
                        (leading * m_inner) as u32,
                        k_inner as u32,
                        n_inner as u32,
                        1u32,
                        0u32,
                        0u32,
                        0u32,
                    )
                } else if (a_shape.len() >= 3 || b_shape.len() >= 3)
                    && a_shape.len() >= 2
                    && b_shape.len() >= 2
                    && out_shape.len() == a_shape.len().max(b_shape.len())
                {
                    // Batched: leading PRODUCTS match the output, OR are 1 and BROADCAST across the batch (per-matrix
                    // stride 0 — reuse matrix 0).
                    let lead_a: usize = a_shape[..a_shape.len() - 2]
                        .iter()
                        .map(|d| d.unwrap_static())
                        .product();
                    let lead_b: usize = b_shape[..b_shape.len() - 2]
                        .iter()
                        .map(|d| d.unwrap_static())
                        .product();
                    let lead_out: usize = out_shape[..out_shape.len() - 2]
                        .iter()
                        .map(|d| d.unwrap_static())
                        .product();
                    let ok = (lead_a == lead_out || lead_a == 1)
                        && (lead_b == lead_out || lead_b == 1)
                        && lead_out == lead_a.max(lead_b);
                    if !ok {
                        panic!(
                            "mahbot-rlx-wgpu MatMul: batched leading-product mismatch \
                                a={a_shape:?} b={b_shape:?} out={out_shape:?}"
                        );
                    }
                    let b_count: usize = lead_out;
                    let m_inner = a_shape[a_shape.len() - 2].unwrap_static();
                    let k_inner = a_shape[a_shape.len() - 1].unwrap_static();
                    let n_inner = b_shape[b_shape.len() - 1].unwrap_static();
                    let a_str = if lead_a == 1 && lead_out > 1 {
                        0
                    } else {
                        m_inner * k_inner
                    };
                    let b_str = if lead_b == 1 && lead_out > 1 {
                        0
                    } else {
                        k_inner * n_inner
                    };
                    (
                        m_inner as u32,
                        k_inner as u32,
                        n_inner as u32,
                        b_count as u32,
                        a_str as u32,
                        b_str as u32,
                        (m_inner * n_inner) as u32,
                    )
                } else if a_shape.len() == 2
                    && b_shape.len() == 1
                    && out_shape.len() == 2
                    && b_shape[0].unwrap_static()
                        == a_shape[1].unwrap_static() * out_shape[1].unwrap_static()
                {
                    (
                        a_shape[0].unwrap_static() as u32,   // M
                        a_shape[1].unwrap_static() as u32,   // K
                        out_shape[1].unwrap_static() as u32, // N
                        1u32,
                        0u32,
                        0u32,
                        0u32,
                    )
                } else {
                    panic!(
                        "mahbot-rlx-wgpu MatMul: unsupported shapes a={a_shape:?} b={b_shape:?} \
                            out={out_shape:?} (supported: 2D×2D, [..,M,K]×[K,N], [..,M,K]×[..,K,N], [M,K]×[K*N])"
                    );
                };
                let b_is_param = tensor_is_graph_param(&graph, &param_offsets, b_id);
                let b_bytes = arena.len_of(b_id) as u64;
                let mut compute_precision = derive_matmul_compute(
                    &dev.device,
                    &graph,
                    &coop_f16_vk_mirror_acts,
                    a_id,
                    b_id,
                    m,
                    k,
                    n,
                );
                if b_is_param
                    && b_bytes > arena_stage_cap()
                    && arena.param_fits_f16_mirror(b_id)
                    && !mahbot_rlx_ir::env::flag("RLX_WGPU_NO_F16_MIRROR")
                    && f16_mirror_needed(&dev.device, &arena, &[node.id, a_id, b_id])
                    // A genuine BF16 weight is stored f32 in the arena and must stay bit-exact — reading it from the
                    // f16 shadow would drop bf16's exponent range.
                    && !matches!(graph.node(b_id).shape.dtype(), mahbot_rlx_ir::DType::BF16)
                {
                    compute_precision = MatmulCompute::F16;
                }
                if b_is_param
                    && compute_precision == MatmulCompute::F32
                    && matches!(graph.node(b_id).shape.dtype(), mahbot_rlx_ir::DType::BF16)
                    && arena.bf16_packed_eligible(&dev.device, b_id)
                {
                    arena.register_bf16_packed(&dev.device, b_id);
                    compute_precision = MatmulCompute::Bf16Packed;
                }
                let b_in_arena = !matmul_b_from_f16(compute_precision, b_is_param)
                    && !matmul_b_from_packed_bf16(compute_precision, b_is_param);
                let (mut base, mut size, param_anchor) = arena_matmul_bind_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    node.id,
                    a_id,
                    b_id,
                    b_in_arena,
                );
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let expand_ids: &[NodeId] = if b_in_arena {
                    &[node.id, a_id, b_id]
                } else {
                    &[node.id, a_id]
                };
                arena_expand_bind_window(&arena, expand_ids, &mut base, &mut size, max_binding);
                let mut scratch = arena.scratch_off as u64;
                if param_anchor {
                    arena_ensure_scratch_for_window(&arena, &mut scratch, base, size);
                }
                let a_off_f32 = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    a_id,
                    &mut base,
                    &mut size,
                );
                let b_off_f32 = if !b_in_arena {
                    // B is read from the f16 shadow buffer (separate binding); never bind/stage it through the arena
                    // window.
                    (arena.offset(b_id) / 4) as u32
                } else if b_is_param
                    && b_bytes > arena_stage_cap()
                    && arena_tensor_in_window(&arena, b_id, base, size)
                {
                    arena_local_off_elems(&arena, b_id, base)
                } else {
                    arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        b_id,
                        &mut base,
                        &mut size,
                    )
                };
                let a_off_f32 = if arena_tensor_in_window(&arena, a_id, base, size) {
                    arena_local_off_elems(&arena, a_id, base)
                } else {
                    a_off_f32
                };
                let b_off_f32 = if b_in_arena && arena_tensor_in_window(&arena, b_id, base, size) {
                    arena_local_off_elems(&arena, b_id, base)
                } else {
                    b_off_f32
                };
                maybe_push_coop_f16_vk_casts(
                    &graph,
                    a_id,
                    b_id,
                    &coop_f16_vk_mirror_acts,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut uniforms,
                    &mut bind_groups,
                    &mm_cast,
                    compute_precision,
                    m,
                    k,
                    batch,
                    n,
                );
                schedule.push(Step::Matmul {
                    m,
                    k,
                    n,
                    n_geometry: 0,
                    batch,
                    a_batch_stride: a_bs,
                    b_batch_stride: b_bs,
                    c_batch_stride: c_bs,
                    a_off_f32,
                    b_off_f32,
                    c_off_f32: arena_local_off_elems(&arena, node.id, base),
                    has_bias: 0,
                    bias_off_f32: 0,
                    act_id: 0xFFFF,
                    b_is_param,
                    from_conv1x1: false,
                    compute_precision,
                });
                let b_off_global = (arena.offset(b_id) / 4) as u32;
                let b_off_bind = if b_is_param && compute_precision == MatmulCompute::Bf16Packed {
                    (arena.offset(b_id) / 2) as u32
                } else if b_is_param
                    && matches!(
                        compute_precision,
                        MatmulCompute::Coop16 | MatmulCompute::CoopF16Vk | MatmulCompute::F16
                    )
                {
                    b_off_global
                } else {
                    b_off_f32
                };
                register_coop_f16_vk_b_param(
                    &mut coop_f16_b_param,
                    &param_offsets,
                    b_id,
                    b_off_bind,
                    compute_precision,
                );
                let u = emit_uniform(std::mem::size_of::<MatmulParams>());
                let a_f16 = (
                    arena.offset(a_id) as u64 / 4,
                    (batch.max(1) as u64 - 1) * a_bs as u64 + m as u64 * k as u64,
                );
                let mut a_off_f16 = 0u32;
                let (bg, b_off_adj) = build_matmul_bind_group(
                    &dev.device,
                    mm_k,
                    mm_w,
                    &mm_f16w,
                    mm_bf16w,
                    &mm_f16c,
                    &mm_coop,
                    &mm_coop_f32,
                    None,
                    &arena,
                    base,
                    size,
                    &u,
                    b_is_param,
                    compute_precision,
                    k,
                    n,
                    batch,
                    b_off_bind,
                    b_bs,
                    a_f16,
                    &mut a_off_f16,
                );
                if let Some(Step::Matmul { b_off_f32, .. }) = schedule.last_mut() {
                    *b_off_f32 = b_off_adj;
                }
                uniforms.push(u);
                bind_groups.push(bg);
                if compute_precision == MatmulCompute::CoopF16Vk {
                    coop_f16_vk_a_off.insert(schedule.len() - 1, a_off_f16);
                    coop_f16_vk_wide_bind_groups.insert(
                        schedule.len() - 1,
                        bind_arena_window(
                            &dev.device,
                            mm_w_active_compile,
                            &arena,
                            base,
                            size,
                            &uniforms[uniforms.len() - 1],
                        ),
                    );
                }
            }
            Op::Binary(bop) => {
                if skip_adds.contains(&node.id) {
                    continue;
                }
                let out_dt = node.shape.dtype();
                if out_dt.is_complex() {
                    if out_dt == mahbot_rlx_ir::DType::C128 {
                        panic!(
                            "mahbot-rlx-wgpu Binary on C128: complex-f64 arithmetic is \
                             unsupported (mahbot-rlx-cpu has none either) — only C64 \
                             add/sub/mul/div are wired"
                        );
                    }
                    let op_code = binary_op_id(*bop);
                    if op_code > 3 {
                        panic!(
                            "mahbot-rlx-wgpu C64 Binary: {bop:?} is undefined for complex \
                             (only Add/Sub/Mul/Div); matches mahbot-rlx-cpu rejection"
                        );
                    }
                    let a_id = node.inputs[0];
                    let b_id = node.inputs[1];
                    let win_ids = [node.id, a_id, b_id];
                    let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                    let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                    let mut scratch = arena.scratch_off as u64;
                    let (mut base, mut size, param_anchor) = arena_multi_op_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &mut scratch,
                        &win_ids,
                    );
                    if !fits && !param_anchor {
                        base = arena_bind_window_covering_scratch_if_needed(
                            &arena, base, size, scratch,
                        );
                    }
                    let a_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        a_id,
                        &mut base,
                        &mut size,
                    );
                    let b_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        b_id,
                        &mut base,
                        &mut size,
                    );
                    let c_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        node.id,
                        &mut base,
                        &mut size,
                    );
                    let a_off = if arena_tensor_in_window(&arena, a_id, base, size) {
                        arena_local_off_elems(&arena, a_id, base)
                    } else {
                        a_off
                    };
                    let b_off = if arena_tensor_in_window(&arena, b_id, base, size) {
                        arena_local_off_elems(&arena, b_id, base)
                    } else {
                        b_off
                    };
                    let c_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                        arena_local_off_elems(&arena, node.id, base)
                    } else {
                        c_off
                    };
                    let n_a = graph.node(a_id).shape.num_elements().unwrap_or(0) as u32;
                    let n_b = graph.node(b_id).shape.num_elements().unwrap_or(0) as u32;
                    let p = BinaryC64Params {
                        n: elems,
                        a_off,
                        b_off,
                        c_off,
                        op: op_code,
                        n_a: n_a.max(1),
                        n_b: n_b.max(1),
                        _p0: 0,
                    };
                    schedule.push(Step::BinaryC64 { params: p });
                    let out_src = arena.offset(node.id) as u64;
                    if !arena_tensor_in_window(&arena, node.id, base, size) {
                        let staged_dst = base + (c_off as u64) * 4;
                        schedule.push(Step::BufferCopy {
                            src_byte_off: staged_dst,
                            dst_byte_off: out_src,
                            bytes: arena.len_of(node.id) as u32,
                        });
                    }
                    let u = emit_uniform(std::mem::size_of::<BinaryC64Params>());
                    let bg = bind_arena_window(
                        &dev.device,
                        binary_c64_kernel(&dev.device),
                        &arena,
                        base,
                        size,
                        &u,
                    );
                    uniforms.push(u);
                    bind_groups.push(bg);
                    continue;
                }
                for &id in &node.inputs {
                    let src = &graph.node(id).shape;
                    assert!(
                        src.num_elements() == node.shape.num_elements()
                            || mahbot_rlx_unfuse::simple_broadcast(&node.shape, src).is_some(),
                        "mahbot-rlx-wgpu Binary: operand {:?} broadcasts to {:?} in a way \
                         `(i/rep)%len` cannot express and no Expand prologue was \
                         inserted",
                        src.dims(),
                        node.shape.dims(),
                    );
                }
                let a_id = node.inputs[0];
                let b_id = node.inputs[1];
                let win_ids = [node.id, a_id, b_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let a_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    a_id,
                    &mut base,
                    &mut size,
                );
                let b_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    b_id,
                    &mut base,
                    &mut size,
                );
                let c_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                let a_off = if arena_tensor_in_window(&arena, a_id, base, size) {
                    arena_local_off_elems(&arena, a_id, base)
                } else {
                    a_off
                };
                let b_off = if arena_tensor_in_window(&arena, b_id, base, size) {
                    arena_local_off_elems(&arena, b_id, base)
                } else {
                    b_off
                };
                let c_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                    arena_local_off_elems(&arena, node.id, base)
                } else {
                    c_off
                };
                let bcast = |id: mahbot_rlx_ir::NodeId| -> (u32, u32) {
                    let src = &graph.node(id).shape;
                    if src.num_elements() == node.shape.num_elements() {
                        return (1, 0); // dense
                    }
                    mahbot_rlx_unfuse::simple_broadcast(&node.shape, src).unwrap_or((1, 0))
                };
                let (a_rep, a_len) = bcast(a_id);
                let (b_rep, b_len) = bcast(b_id);
                let p = BinaryParams {
                    n: elems,
                    a_off,
                    b_off,
                    c_off,
                    op: binary_op_id(*bop),
                    a_rep,
                    a_len,
                    b_rep,
                    b_len,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::Binary { params: p });
                let out_src = arena.offset(node.id) as u64;
                if !arena_tensor_in_window(&arena, node.id, base, size) {
                    let staged_dst = base + (c_off as u64) * 4;
                    schedule.push(Step::BufferCopy {
                        src_byte_off: staged_dst,
                        dst_byte_off: out_src,
                        bytes: arena.len_of(node.id) as u32,
                    });
                }
                let u = emit_uniform(std::mem::size_of::<BinaryParams>());
                let bg = bind_arena_window(&dev.device, bk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::Compare(cop) => {
                require_equal_shapes(&graph, &node.inputs, "Compare");
                let (mut base, size) = arena_window_for_nodes(&dev.device, &arena, &[node.id]);
                let a_id = node.inputs[0];
                let b_id = node.inputs[1];
                let a_src = arena.offset(a_id) as u64;
                let b_src = arena.offset(b_id) as u64;
                let a_len = arena.len_of(a_id) as u64;
                let b_len = arena.len_of(b_id) as u64;
                let a_in = a_src >= base && a_src + a_len <= base + size;
                let b_in = b_src >= base && b_src + b_len <= base + size;
                let a_dst = elementwise_stage_slot(&arena, base);
                let a_aligned = a_len.div_ceil(256) * 256;
                let b_dst = a_dst + a_aligned;
                if (!a_in || !b_in)
                    && !arena.is_sharded()
                    && (a_dst < base || b_dst + b_len > base + size)
                {
                    base = (arena.size as u64).saturating_sub(size);
                    base = (base / 256) * 256;
                }
                if (!a_in || !b_in) && arena.is_sharded() {
                    assert!(
                        b_dst + b_len <= arena.shard_stage_end(base as usize) as u64,
                        "mahbot-rlx-wgpu: Compare staging overruns the stripe's stage reserve"
                    );
                }
                let a_off = if a_in {
                    arena_local_off_elems(&arena, a_id, base)
                } else {
                    if a_len > crate::buffer::STAGED_OPERAND_MAX as u64 {
                        panic!(
                            "mahbot-rlx-wgpu: Compare staging operand A too large ({a_len} bytes)"
                        );
                    }
                    schedule.push(Step::BufferCopy {
                        src_byte_off: a_src,
                        dst_byte_off: a_dst,
                        bytes: a_len as u32,
                    });
                    ((a_dst.saturating_sub(base)) / 4) as u32
                };
                let b_off = if b_in {
                    arena_local_off_elems(&arena, b_id, base)
                } else {
                    if b_len > crate::buffer::STAGED_OPERAND_MAX as u64 {
                        panic!(
                            "mahbot-rlx-wgpu: Compare staging operand B too large ({b_len} bytes)"
                        );
                    }
                    schedule.push(Step::BufferCopy {
                        src_byte_off: b_src,
                        dst_byte_off: b_dst,
                        bytes: b_len as u32,
                    });
                    ((b_dst.saturating_sub(base)) / 4) as u32
                };
                let p = BinaryParams {
                    n: elems,
                    a_off,
                    b_off,
                    c_off: arena_local_off_elems(&arena, node.id, base),
                    op: compare_op_id(*cop),
                    a_rep: 1,
                    a_len: 0,
                    b_rep: 1,
                    b_len: 0,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::Compare { params: p });
                let u = emit_uniform(std::mem::size_of::<BinaryParams>());
                let bg = bind_arena_window(&dev.device, ck, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::Activation(act) => {
                if coop_f16_vk_mirror_acts.contains(&node.id) {
                    let src_name = tensor_host_name(&input_offsets, &param_offsets, node.inputs[0]);
                    coop_f16_host_activations.push((node.id, *act, src_name));
                    continue;
                }
                let in_id = node.inputs[0];
                let win_ids = [node.id, in_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let p = UnaryParams {
                    n: elems,
                    in_off,
                    out_off: arena_local_off_elems(&arena, node.id, base),
                    op: activation_op_id(*act),
                };
                schedule.push(Step::Unary {
                    params: p,
                    f16_mirror: false,
                });
                let u = emit_uniform(std::mem::size_of::<UnaryParams>());
                let bg = bind_arena_window(&dev.device, uk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::Where => {
                let (mut base, size) = arena_window_for_nodes(&dev.device, &arena, &[node.id]);
                let cond_id = node.inputs[0];
                let x_id = node.inputs[1];
                let y_id = node.inputs[2];
                let cond_src = arena.offset(cond_id) as u64;
                let x_src = arena.offset(x_id) as u64;
                let y_src = arena.offset(y_id) as u64;
                let cond_len = arena.len_of(cond_id) as u64;
                let x_len = arena.len_of(x_id) as u64;
                let y_len = arena.len_of(y_id) as u64;
                let cond_in = cond_src >= base && cond_src + cond_len <= base + size;
                let x_in = x_src >= base && x_src + x_len <= base + size;
                let y_in = y_src >= base && y_src + y_len <= base + size;
                let cond_dst = elementwise_stage_slot(&arena, base);
                let cond_aligned = cond_len.div_ceil(256) * 256;
                let x_dst = cond_dst + cond_aligned;
                let x_aligned = x_len.div_ceil(256) * 256;
                let y_dst = x_dst + x_aligned;
                if (!cond_in || !x_in || !y_in)
                    && !arena.is_sharded()
                    && (cond_dst < base || y_dst + y_len > base + size)
                {
                    base = (arena.size as u64).saturating_sub(size);
                    base = (base / 256) * 256;
                }
                if (!cond_in || !x_in || !y_in) && arena.is_sharded() {
                    assert!(
                        y_dst + y_len <= arena.shard_stage_end(base as usize) as u64,
                        "mahbot-rlx-wgpu: Where staging overruns the stripe's stage reserve"
                    );
                }
                let cond_off = if cond_in {
                    arena_local_off_elems(&arena, cond_id, base)
                } else {
                    if cond_len > crate::buffer::STAGED_OPERAND_MAX as u64 {
                        panic!("mahbot-rlx-wgpu: Where staging cond too large ({cond_len} bytes)");
                    }
                    schedule.push(Step::BufferCopy {
                        src_byte_off: cond_src,
                        dst_byte_off: cond_dst,
                        bytes: cond_len as u32,
                    });
                    ((cond_dst.saturating_sub(base)) / 4) as u32
                };
                let x_off = if x_in {
                    arena_local_off_elems(&arena, x_id, base)
                } else {
                    if x_len > crate::buffer::STAGED_OPERAND_MAX as u64 {
                        panic!("mahbot-rlx-wgpu: Where staging x too large ({x_len} bytes)");
                    }
                    schedule.push(Step::BufferCopy {
                        src_byte_off: x_src,
                        dst_byte_off: x_dst,
                        bytes: x_len as u32,
                    });
                    ((x_dst.saturating_sub(base)) / 4) as u32
                };
                let y_off = if y_in {
                    arena_local_off_elems(&arena, y_id, base)
                } else {
                    if y_len > crate::buffer::STAGED_OPERAND_MAX as u64 {
                        panic!("mahbot-rlx-wgpu: Where staging y too large ({y_len} bytes)");
                    }
                    schedule.push(Step::BufferCopy {
                        src_byte_off: y_src,
                        dst_byte_off: y_dst,
                        bytes: y_len as u32,
                    });
                    ((y_dst.saturating_sub(base)) / 4) as u32
                };
                let p = WhereParams {
                    n: elems,
                    cond_off,
                    x_off,
                    y_off,
                    out_off: arena_local_off_elems(&arena, node.id, base),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::Where { params: p });
                let u = emit_uniform(std::mem::size_of::<WhereParams>());
                let bg = bind_arena_window(&dev.device, wk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::Fma => {
                let (mut base, size) = arena_window_for_nodes(&dev.device, &arena, &[node.id]);
                let a_id = node.inputs[0];
                let b_id = node.inputs[1];
                let c_id = node.inputs[2];
                let a_src = arena.offset(a_id) as u64;
                let b_src = arena.offset(b_id) as u64;
                let c_src = arena.offset(c_id) as u64;
                let a_len = arena.len_of(a_id) as u64;
                let b_len = arena.len_of(b_id) as u64;
                let c_len = arena.len_of(c_id) as u64;
                let a_in = a_src >= base && a_src + a_len <= base + size;
                let b_in = b_src >= base && b_src + b_len <= base + size;
                let c_in = c_src >= base && c_src + c_len <= base + size;
                let a_dst = elementwise_stage_slot(&arena, base);
                let a_aligned = a_len.div_ceil(256) * 256;
                let b_dst = a_dst + a_aligned;
                let b_aligned = b_len.div_ceil(256) * 256;
                let c_dst = b_dst + b_aligned;
                if (!a_in || !b_in || !c_in)
                    && !arena.is_sharded()
                    && (a_dst < base || c_dst + c_len > base + size)
                {
                    base = (arena.size as u64).saturating_sub(size);
                    base = (base / 256) * 256;
                }
                if (!a_in || !b_in || !c_in) && arena.is_sharded() {
                    assert!(
                        c_dst + c_len <= arena.shard_stage_end(base as usize) as u64,
                        "mahbot-rlx-wgpu: Fma staging overruns the stripe's stage reserve"
                    );
                }
                let a_off = if a_in {
                    arena_local_off_elems(&arena, a_id, base)
                } else {
                    if a_len > crate::buffer::STAGED_OPERAND_MAX as u64 {
                        panic!("mahbot-rlx-wgpu: Fma staging a too large ({a_len} bytes)");
                    }
                    schedule.push(Step::BufferCopy {
                        src_byte_off: a_src,
                        dst_byte_off: a_dst,
                        bytes: a_len as u32,
                    });
                    ((a_dst.saturating_sub(base)) / 4) as u32
                };
                let b_off = if b_in {
                    arena_local_off_elems(&arena, b_id, base)
                } else {
                    if b_len > crate::buffer::STAGED_OPERAND_MAX as u64 {
                        panic!("mahbot-rlx-wgpu: Fma staging b too large ({b_len} bytes)");
                    }
                    schedule.push(Step::BufferCopy {
                        src_byte_off: b_src,
                        dst_byte_off: b_dst,
                        bytes: b_len as u32,
                    });
                    ((b_dst.saturating_sub(base)) / 4) as u32
                };
                let c_off = if c_in {
                    arena_local_off_elems(&arena, c_id, base)
                } else {
                    if c_len > crate::buffer::STAGED_OPERAND_MAX as u64 {
                        panic!("mahbot-rlx-wgpu: Fma staging c too large ({c_len} bytes)");
                    }
                    schedule.push(Step::BufferCopy {
                        src_byte_off: c_src,
                        dst_byte_off: c_dst,
                        bytes: c_len as u32,
                    });
                    ((c_dst.saturating_sub(base)) / 4) as u32
                };
                let p = FmaParams {
                    n: elems,
                    a_off,
                    b_off,
                    c_off,
                    out_off: arena_local_off_elems(&arena, node.id, base),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::Fma { params: p });
                let u = emit_uniform(std::mem::size_of::<FmaParams>());
                let bg = bind_arena_window(&dev.device, fk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::BatchElementwiseRegion {
                chain,
                num_batch_inputs,
                scalar_input_mask,
                input_modulus,
                prologue,
                prologue_input,
            } => {
                assert_region_activations_implemented(node, chain);
                let n = *num_batch_inputs as usize;
                if n == 0 || chain.len() > 32 {
                    panic!(
                        "mahbot-rlx-wgpu BatchElementwiseRegion: num_batch_inputs={n} steps={}",
                        chain.len()
                    );
                }
                // The arm below stages one operand per slice, so a declared slice count above the node's real
                // operand count would index past `node.inputs` — an index panic, which is not a refusal.
                assert!(
                    n <= node.inputs.len(),
                    "mahbot-rlx-wgpu: REFUSED (batch region operand count): {id:?} declares \
                     num_batch_inputs={n} but has {operands} operand(s) — this arm stages one \
                     input per slice and slice {last} has none to stage. A well-formed region \
                     is expanded before it reaches this arm, so this one cannot be, and there \
                     is no switch on this backend that makes it run: the graph has to be \
                     built with one operand per slice.",
                    id = node.id,
                    operands = node.inputs.len(),
                    last = n - 1,
                );
                let slice_shape = mahbot_rlx_ir::batch_region_slice_shape(&node.shape);
                assert_region_modulus_expressible(&graph, node);
                let slice_elems = mahbot_rlx_ir::batch_region_slice_elems(&node.shape, n)
                    .expect("batch region static shape");
                let mut win_ids: Vec<NodeId> = vec![node.id];
                win_ids.extend(node.inputs.iter().copied());
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let mut chain_enc = mahbot_rlx_ir::encode_chain_steps(chain);
                patch_region_cast_subs(chain, &mut chain_enc);
                let tail =
                    mahbot_rlx_ir::encode_prologue_tail(*prologue, &slice_shape, *prologue_input);
                let base_dst = arena_local_off_elems(&arena, node.id, base);
                let use_single = mahbot_rlx_ir::fk_batch_use_single_launch(n, *prologue);
                if use_single {
                    let mut batch_input_offs = [0u32; 64];
                    for i in 0..n {
                        batch_input_offs[i] = arena_off_in_bind_window(
                            &graph,
                            &param_offsets,
                            &dev.device,
                            &arena,
                            &mut schedule,
                            &mut scratch,
                            node.inputs[i],
                            &mut base,
                            &mut size,
                        );
                    }
                    let p = BatchElementwiseRegionParams {
                        slice_len: slice_elems,
                        num_batch: n as u32,
                        num_steps: chain.len() as u32,
                        base_dst_off: base_dst,
                        slice_elems,
                        batch_input_offs,
                        chain: chain_enc,
                        scalar_input_mask: *scalar_input_mask,
                        input_modulus: *input_modulus,
                    };
                    schedule.push(Step::BatchElementwiseRegion { params: p });
                    let ek = batch_elementwise_region_kernel(&dev.device);
                    let u = dev.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("mahbot-rlx-wgpu batch region params"),
                        size: std::mem::size_of::<BatchElementwiseRegionParams>() as u64,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let bg = bind_arena_window(&dev.device, ek, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                } else {
                    let spatial = tail[0] == mahbot_rlx_ir::REGION_PROLOGUE_RESIZE_NEAREST_2X_NCHW;
                    let ek = if spatial {
                        elementwise_region_spatial_kernel(&dev.device)
                    } else {
                        elementwise_region_kernel(&dev.device)
                    };
                    for i in 0..n {
                        let mut input_offs = [0u32; 16];
                        input_offs[0] = arena_off_in_bind_window(
                            &graph,
                            &param_offsets,
                            &dev.device,
                            &arena,
                            &mut schedule,
                            &mut scratch,
                            node.inputs[i],
                            &mut base,
                            &mut size,
                        );
                        let p = ElementwiseRegionParams {
                            len: slice_elems,
                            num_inputs: 1,
                            num_steps: chain.len() as u32,
                            dst_off: mahbot_rlx_ir::batch_region_slice_dst_off_f32(
                                base_dst,
                                slice_elems,
                                i,
                            ),
                            input_offs,
                            chain: chain_enc,
                            scalar_input_mask: *scalar_input_mask,
                            prologue: tail[0],
                            out_n: tail[1],
                            out_c: tail[2],
                            out_h: tail[3],
                            out_w: tail[4],
                            prologue_input: tail[5],
                            input_modulus: *input_modulus,
                        };
                        schedule.push(Step::ElementwiseRegion { params: p });
                        let u = dev.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("mahbot-rlx-wgpu batch region params"),
                            size: std::mem::size_of::<ElementwiseRegionParams>() as u64,
                            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        });
                        let bg = bind_arena_window(&dev.device, ek, &arena, base, size, &u);
                        uniforms.push(u);
                        bind_groups.push(bg);
                    }
                }
            }
            Op::ElementwiseRegion {
                chain,
                num_inputs,
                scalar_input_mask,
                input_modulus,
                prologue,
                prologue_input,
            } => {
                let n = *num_inputs as usize;
                if n > 16 || chain.len() > 32 {
                    panic!(
                        "mahbot-rlx-wgpu ElementwiseRegion: chain too large \
                            (inputs={n}, steps={}). Caps: 16 / 32. \
                            Use UnfuseElementwiseRegions to fall back.",
                        chain.len()
                    );
                }
                assert_region_modulus_expressible(&graph, node);
                let mut win_ids: Vec<NodeId> = vec![node.id];
                win_ids.extend(node.inputs.iter().copied());
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let mut input_offs = [0u32; 16];
                for (i, &id) in node.inputs.iter().enumerate() {
                    input_offs[i] = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        id,
                        &mut base,
                        &mut size,
                    );
                }
                let mut chain_enc = mahbot_rlx_ir::encode_chain_steps(chain);
                patch_region_cast_subs(chain, &mut chain_enc);
                let tail =
                    mahbot_rlx_ir::encode_prologue_tail(*prologue, &node.shape, *prologue_input);
                let p = ElementwiseRegionParams {
                    len: elems,
                    num_inputs: *num_inputs,
                    num_steps: chain.len() as u32,
                    dst_off: arena_local_off_elems(&arena, node.id, base),
                    input_offs,
                    chain: chain_enc,
                    scalar_input_mask: *scalar_input_mask,
                    prologue: tail[0],
                    out_n: tail[1],
                    out_c: tail[2],
                    out_h: tail[3],
                    out_w: tail[4],
                    prologue_input: tail[5],
                    input_modulus: *input_modulus,
                };
                schedule.push(Step::ElementwiseRegion { params: p });
                let ek = if p.prologue == mahbot_rlx_ir::REGION_PROLOGUE_RESIZE_NEAREST_2X_NCHW {
                    elementwise_region_spatial_kernel(&dev.device)
                } else {
                    elementwise_region_kernel(&dev.device)
                };
                // STORAGE (not UNIFORM) — the WGSL params struct contains `array<u32, N>` arrays whose 4-byte
                // stride violates uniform's 16-byte stride rule.
                let u = dev.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("mahbot-rlx-wgpu region params"),
                    size: std::mem::size_of::<ElementwiseRegionParams>() as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let bg = bind_arena_window(&dev.device, ek, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::Reduce {
                op: rop,
                axes,
                keep_dim: _,
            } => {
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.dims();
                let mut sorted = axes.clone();
                sorted.sort_unstable();
                let contiguous = sorted.windows(2).all(|w| w[1] == w[0] + 1);
                if !contiguous {
                    schedule.push(host_op_step(&graph, node, &arena));
                    continue;
                }
                let ax_first = sorted[0];
                let ax_last = *sorted.last().unwrap();
                let dims_u32: Vec<u32> =
                    in_shape.iter().map(|d| d.unwrap_static() as u32).collect();
                let outer: u32 = dims_u32[..ax_first].iter().product();
                let reduce_dim: u32 = dims_u32[ax_first..=ax_last].iter().product();
                let inner: u32 = dims_u32[ax_last + 1..].iter().product();
                let red_ids = [node.id, in_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let red_fits = arena_span_bytes(&arena, &red_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &red_ids,
                );
                if !red_fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let p = ReduceParams {
                    outer,
                    reduce_dim,
                    inner,
                    in_off,
                    out_off: arena_local_off_elems(&arena, node.id, base),
                    op: reduce_op_id(*rop),
                    _p0: 0,
                    _p1: 0,
                };
                schedule.push(Step::Reduce { params: p });
                let rk = reduce_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<ReduceParams>());
                let bg = bind_arena_window(&dev.device, rk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::Softmax { axis } => {
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.dims();
                let last = (in_shape.len() - 1) as i32;
                if *axis != -1 && *axis != last {
                    schedule.push(host_op_step(&graph, node, &arena));
                    continue;
                }
                let inner = in_shape[in_shape.len() - 1].unwrap_static() as u32;
                let total: u32 = in_shape.iter().map(|d| d.unwrap_static() as u32).product();
                let outer = total / inner.max(1);
                let sm_ids = [node.id, in_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let sm_fits = arena_span_bytes(&arena, &sm_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &sm_ids,
                );
                if !sm_fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let out_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                let in_off = if arena_tensor_in_window(&arena, in_id, base, size) {
                    arena_local_off_elems(&arena, in_id, base)
                } else {
                    in_off
                };
                let out_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                    arena_local_off_elems(&arena, node.id, base)
                } else {
                    out_off
                };
                let p = SoftmaxParams {
                    outer,
                    inner,
                    in_off,
                    out_off,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                };
                schedule.push(Step::Softmax { params: p });
                let sk = softmax_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<SoftmaxParams>());
                let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::LayerNorm { axis: _, eps } | Op::RmsNorm { axis: _, eps } => {
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.dims();
                let inner = in_shape[in_shape.len() - 1].unwrap_static() as u32;
                let total: u32 = in_shape.iter().map(|d| d.unwrap_static() as u32).product();
                let outer = total / inner.max(1);
                let is_layer_norm = matches!(&node.op, Op::LayerNorm { .. });

                if let Some(&(h_id, delta_id, gamma_id, beta_id, sum_id)) = ln_to_tee.get(&node.id)
                {
                    let gamma_is_param = tensor_is_graph_param(&graph, &param_offsets, gamma_id);
                    let gamma_bytes = arena.len_of(gamma_id) as u64;
                    let frlt_win: Vec<NodeId> = if gamma_is_param && gamma_bytes > arena_stage_cap()
                    {
                        vec![gamma_id, node.id, h_id, delta_id, beta_id, sum_id]
                    } else {
                        vec![node.id, h_id, delta_id, gamma_id, beta_id, sum_id]
                    };
                    let mut scratch = arena.scratch_off as u64;
                    let (mut base, mut size, param_anchor) = arena_multi_op_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &mut scratch,
                        &frlt_win,
                    );
                    if !param_anchor {
                        base = arena_bind_window_covering_scratch_if_needed(
                            &arena, base, size, scratch,
                        );
                    }
                    let in_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        h_id,
                        &mut base,
                        &mut size,
                    );
                    let residual_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        delta_id,
                        &mut base,
                        &mut size,
                    );
                    let sum_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        sum_id,
                        &mut base,
                        &mut size,
                    );
                    let gamma_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        gamma_id,
                        &mut base,
                        &mut size,
                    );
                    let beta_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        beta_id,
                        &mut base,
                        &mut size,
                    );
                    // Same stale-offset trap as FusedResidualLN: staging gamma/beta can widen `base`, leaving earlier
                    // locals pointing at the wrong stripe (zeros / wrong tensors).
                    let in_off = if arena_tensor_in_window(&arena, h_id, base, size) {
                        arena_local_off_elems(&arena, h_id, base)
                    } else {
                        in_off
                    };
                    let residual_off = if arena_tensor_in_window(&arena, delta_id, base, size) {
                        arena_local_off_elems(&arena, delta_id, base)
                    } else {
                        residual_off
                    };
                    let sum_off = if arena_tensor_in_window(&arena, sum_id, base, size) {
                        arena_local_off_elems(&arena, sum_id, base)
                    } else {
                        sum_off
                    };
                    let gamma_off = if arena_tensor_in_window(&arena, gamma_id, base, size) {
                        arena_local_off_elems(&arena, gamma_id, base)
                    } else {
                        gamma_off
                    };
                    let beta_off = if arena_tensor_in_window(&arena, beta_id, base, size) {
                        arena_local_off_elems(&arena, beta_id, base)
                    } else {
                        beta_off
                    };
                    let ln_out_off = arena_local_off_elems(&arena, node.id, base);
                    let frl_tee_vec4 = crate::backend::norm_vec4_ok(
                        inner,
                        &[
                            in_off,
                            residual_off,
                            gamma_off,
                            beta_off,
                            sum_off,
                            ln_out_off,
                        ],
                    );
                    let p = FusedResidualLnTeeParams {
                        outer,
                        inner,
                        in_off,
                        residual_off,
                        bias_off: 0, // FRLTee currently no-bias only
                        gamma_off,
                        beta_off,
                        sum_off,
                        ln_out_off,
                        eps_bits: eps.to_bits(),
                        has_bias: 0,
                        is_rms: u32::from(!is_layer_norm),
                        vec4: u32::from(frl_tee_vec4),
                    };
                    schedule.push(Step::FusedResidualLnTee { params: p });
                    let frtk = if frl_tee_vec4 {
                        fused_residual_ln_tee_vec4_kernel(&dev.device)
                    } else {
                        fused_residual_ln_tee_kernel(&dev.device)
                    };
                    let u = emit_uniform(std::mem::size_of::<FusedResidualLnTeeParams>());
                    let bg = bind_arena_window(&dev.device, frtk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                    continue;
                }

                let gamma_id = node.inputs[1];
                let beta_id = if node.inputs.len() >= 3 {
                    node.inputs[2]
                } else {
                    gamma_id
                };
                let gamma_is_param = tensor_is_graph_param(&graph, &param_offsets, gamma_id);
                let gamma_bytes = arena.len_of(gamma_id) as u64;
                let ln_win: Vec<NodeId> = if gamma_is_param && gamma_bytes > arena_stage_cap() {
                    vec![gamma_id, node.id, in_id]
                } else {
                    let mut v = vec![node.id, in_id];
                    if gamma_is_param {
                        v.push(gamma_id);
                    }
                    if is_layer_norm {
                        v.push(beta_id);
                    }
                    v
                };
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let ln_fits = arena_span_bytes(&arena, &ln_win) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &ln_win,
                );
                if !ln_fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let gamma_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    gamma_id,
                    &mut base,
                    &mut size,
                );
                let beta_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    beta_id,
                    &mut base,
                    &mut size,
                );
                // Same stale-offset trap as FusedResidualLN/FusedResidualLnTee: staging gamma/beta after `in_off`
                // was resolved can widen or relocate `base`, leaving `in_off` pointing at the wrong stripe (reads
                // zeros/garbage — this is the plain, non-tee LayerNorm/RmsNorm path used by every DiT block).
                let in_off = if arena_tensor_in_window(&arena, in_id, base, size) {
                    arena_local_off_elems(&arena, in_id, base)
                } else {
                    in_off
                };
                let gamma_off = if arena_tensor_in_window(&arena, gamma_id, base, size) {
                    arena_local_off_elems(&arena, gamma_id, base)
                } else {
                    gamma_off
                };
                let beta_off = if arena_tensor_in_window(&arena, beta_id, base, size) {
                    arena_local_off_elems(&arena, beta_id, base)
                } else {
                    beta_off
                };
                let out_off = arena_local_off_elems(&arena, node.id, base);
                let vec4 =
                    crate::backend::norm_vec4_ok(inner, &[in_off, out_off, gamma_off, beta_off]);
                let p = LayerNormParams {
                    outer,
                    inner,
                    in_off,
                    out_off,
                    gamma_off,
                    beta_off,
                    eps_bits: eps.to_bits(),
                    op: if is_layer_norm { 0 } else { 1 },
                    vec4: u32::from(vec4),
                };
                schedule.push(Step::LayerNorm { params: p });
                let lk = if vec4 {
                    layernorm_vec4_kernel(&dev.device)
                } else {
                    layernorm_kernel(&dev.device)
                };
                let u = emit_uniform(std::mem::size_of::<LayerNormParams>());
                let bg = bind_arena_window(&dev.device, lk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::FusedSwiGLU { gate_first, .. } => {
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.dims();
                let n2 = in_shape[in_shape.len() - 1].unwrap_static() as u32;
                let n_half = n2 / 2;
                let out_total: u32 = node
                    .shape
                    .dims()
                    .iter()
                    .map(|d| d.unwrap_static() as u32)
                    .product();
                let outer = out_total / n_half.max(1);
                let sg_win = vec![node.id, in_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let sg_fits = arena_span_bytes(&arena, &sg_win) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &sg_win,
                );
                if !sg_fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let out_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                // Re-resolve if staging relocated `base` (stale-offset trap).
                let out_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                    arena_local_off_elems(&arena, node.id, base)
                } else {
                    out_off
                };
                let in_off = if arena_tensor_in_window(&arena, in_id, base, size) {
                    arena_local_off_elems(&arena, in_id, base)
                } else {
                    in_off
                };
                let p = FusedSwiGLUParams {
                    n_half,
                    outer,
                    gate_first: *gate_first as u32,
                    in_off,
                    out_off,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::FusedSwiGLU { params: p });
                let k = fused_swiglu_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<FusedSwiGLUParams>());
                let bg = bind_arena_window(&dev.device, k, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::Reshape { .. } => {
                // A row of the mel front-end's framing: a view of a frame narrow whose value `Step::Frames` writes
                // into the concat's slot directly, so the row's own slot is never read.
                if frames_skip.contains(&node.id) {
                    continue;
                }
                // Normally a view-alias (planner / from_plan_split). If the output lands on a distinct slot, copy
                // like Cast — otherwise the slot stays zero and Expand/Add of Param biases die.
                let in_id = node.inputs[0];
                let src = arena.offset(in_id);
                let dst = arena.offset(node.id);
                if src != dst {
                    let bytes = arena.len_of(in_id).min(arena.len_of(node.id));
                    schedule.push(Step::BufferCopy {
                        src_byte_off: src as u64,
                        dst_byte_off: dst as u64,
                        bytes: bytes as u32,
                    });
                }
            }

            Op::Cast { to } => {
                // Every slot but a half plane holds f32 words, so a Cast there is a per-element re-encode of
                // the already-f32 value; a half plane is the one whose two sides differ in width, and it is
                // the branch below. Three regimes for the f32 ones, matching mahbot-rlx-cpu: * identity (mode
                // 0): int→float / float→float / same-kind / Bool→num — the stored f32 already holds the right
                // value, so the proven `BufferCopy` value-move suffices. * float→int (mode 1): must truncate
                // toward zero and SATURATE to the destination int range (Rust `x as iN` semantics); a plain copy
                // WRONGLY kept 3.7 as 3.7.
                let in_id = node.inputs[0];
                let src_dt = graph.node(in_id).shape.dtype();
                let dst_dt = *to;
                if matches!(src_dt, mahbot_rlx_ir::DType::F64)
                    || matches!(dst_dt, mahbot_rlx_ir::DType::F64)
                {
                    panic!(
                        "mahbot-rlx-wgpu Op::Cast {src_dt:?}->{dst_dt:?}: the f32-uniform \
                         arena has no F64 storage and this backend does not \
                         demote it to f32 — run this cast on CPU/Metal"
                    );
                }
                let src_half = arena.is_half(in_id);
                let dst_half = arena.is_half(node.id);
                assert!(
                    !arena.is_packed(in_id) && !arena.is_packed(node.id),
                    "mahbot-rlx-wgpu Op::Cast {src_dt:?}->{dst_dt:?} node={:?}: a packed plane holds \
                     codes and `f16` scales, not the elements a cast converts",
                    node.id
                );
                if src_half || dst_half {
                    // A half slot holds two bytes per element, so this is the one cast whose two
                    // sides differ in width. Half→half is a plain move; either direction between the
                    // widths is a pass over the arena itself, since a widen-into-scratch would
                    // defeat the width.
                    let src = arena.offset(in_id);
                    let dst = arena.offset(node.id);
                    if src_half && dst_half {
                        if src != dst {
                            let bytes = arena.len_of(in_id).min(arena.len_of(node.id));
                            schedule.push(Step::BufferCopy {
                                src_byte_off: src as u64,
                                dst_byte_off: dst as u64,
                                bytes: bytes as u32,
                            });
                        }
                        continue;
                    }
                    let mode = if dst_half { 1u32 } else { 2u32 };
                    // The narrow pass writes one destination word per thread, so its element count
                    // and its destination offset both have to pair up.
                    assert!(
                        mode == 2 || (elems.is_multiple_of(2) && dst.is_multiple_of(4)),
                        "mahbot-rlx-wgpu Op::Cast {src_dt:?}->{dst_dt:?} node={:?}: a narrow of \
                         {elems} elements at byte {dst} does not split into whole words",
                        node.id
                    );
                    let win_ids = [node.id, in_id];
                    let mut scratch = arena.scratch_off as u64;
                    let (mut base, mut size, _) = arena_multi_op_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &mut scratch,
                        &win_ids,
                    );
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                    let src_off = arena_off_in_bind_window_elems(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        in_id,
                        &mut base,
                        &mut size,
                    );
                    let dst_off = arena_local_off_elems(&arena, node.id, base);
                    assert!(
                        arena_tensor_in_window(&arena, node.id, base, size),
                        "mahbot-rlx-wgpu Op::Cast node={:?}: the destination slot at {} lies \
                         outside the bind window {base}+{size}",
                        node.id,
                        arena.offset(node.id),
                    );
                    let Some(kernel) = crate::kernels::cast_arena_half_kernel(&dev.device) else {
                        panic!(
                            "mahbot-rlx-wgpu Op::Cast {src_dt:?}->{dst_dt:?} node={:?}: the adapter \
                             holds no halves, so this graph's plane has nowhere to narrow to",
                            node.id
                        );
                    };
                    let p = CastF32ToF16Params {
                        src_off,
                        len: elems,
                        dst_off,
                        scale_bits: 0,
                        mode,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    };
                    schedule.push(Step::CastF32ToF16 { params: p });
                    let u = emit_uniform(std::mem::size_of::<CastF32ToF16Params>());
                    let bg = bind_arena_window(&dev.device, kernel, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                    continue;
                }
                if src_dt.is_complex() || dst_dt.is_complex() {
                    if src_dt == dst_dt {
                        let src = arena.offset(in_id);
                        let dst = arena.offset(node.id);
                        if src != dst {
                            let bytes = arena.len_of(in_id).min(arena.len_of(node.id));
                            schedule.push(Step::BufferCopy {
                                src_byte_off: src as u64,
                                dst_byte_off: dst as u64,
                                bytes: bytes as u32,
                            });
                        }
                        continue;
                    }
                    let mode: u32 = match (src_dt, dst_dt) {
                        (s, mahbot_rlx_ir::DType::C64) if !s.is_complex() => 0, // real → C64
                        (mahbot_rlx_ir::DType::C64, d) if !d.is_complex() => 1, // C64 → real
                        (s, mahbot_rlx_ir::DType::C128) if !s.is_complex() => 2, // real → C128
                        (mahbot_rlx_ir::DType::C128, d) if !d.is_complex() => 3, // C128 → real
                        (mahbot_rlx_ir::DType::C64, mahbot_rlx_ir::DType::C128) => 4,
                        (mahbot_rlx_ir::DType::C128, mahbot_rlx_ir::DType::C64) => 5,
                        _ => unreachable!("complex cast {src_dt:?}->{dst_dt:?} unclassified"),
                    };
                    let win_ids = [node.id, in_id];
                    let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                    let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                    let mut scratch = arena.scratch_off as u64;
                    let (mut base, mut size, param_anchor) = arena_multi_op_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &mut scratch,
                        &win_ids,
                    );
                    if !fits && !param_anchor {
                        base = arena_bind_window_covering_scratch_if_needed(
                            &arena, base, size, scratch,
                        );
                    }
                    let in_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        in_id,
                        &mut base,
                        &mut size,
                    );
                    let p = ComplexCastParams {
                        n: elems,
                        in_off,
                        out_off: arena_local_off_elems(&arena, node.id, base),
                        mode,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                        _p3: 0,
                    };
                    schedule.push(Step::ComplexCast { params: p });
                    let u = emit_uniform(std::mem::size_of::<ComplexCastParams>());
                    let bg = bind_arena_window(
                        &dev.device,
                        complex_cast_kernel(&dev.device),
                        &arena,
                        base,
                        size,
                        &u,
                    );
                    uniforms.push(u);
                    bind_groups.push(bg);
                    continue;
                }
                let (mode, lo, hi) = if dst_dt == mahbot_rlx_ir::DType::Bool {
                    (2u32, 0.0f32, 0.0f32)
                } else if dst_dt.is_int() && src_dt.is_float() {
                    let (lo, hi) = int_range_f32(dst_dt);
                    (1u32, lo, hi)
                } else {
                    (0u32, 0.0f32, 0.0f32)
                };
                let src = arena.offset(in_id);
                let dst = arena.offset(node.id);
                if mode == 0 {
                    // Value-preserving: same-slot alias is a no-op; distinct slots copy (handles arbitrary offsets /
                    // >4 GiB tensors).
                    if src != dst {
                        let bytes = arena.len_of(in_id).min(arena.len_of(node.id));
                        schedule.push(Step::BufferCopy {
                            src_byte_off: src as u64,
                            dst_byte_off: dst as u64,
                            bytes: bytes as u32,
                        });
                    }
                } else {
                    let win_ids = [node.id, in_id];
                    let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                    let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                    let mut scratch = arena.scratch_off as u64;
                    let (mut base, mut size, param_anchor) = arena_multi_op_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &mut scratch,
                        &win_ids,
                    );
                    if !fits && !param_anchor {
                        base = arena_bind_window_covering_scratch_if_needed(
                            &arena, base, size, scratch,
                        );
                    }
                    let in_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        in_id,
                        &mut base,
                        &mut size,
                    );
                    let p = CastParams {
                        n: elems,
                        in_off,
                        out_off: arena_local_off_elems(&arena, node.id, base),
                        mode,
                        lo_bits: lo.to_bits(),
                        hi_bits: hi.to_bits(),
                        _p0: 0,
                        _p1: 0,
                    };
                    schedule.push(Step::Cast { params: p });
                    let u = emit_uniform(std::mem::size_of::<CastParams>());
                    let bg = bind_arena_window(
                        &dev.device,
                        cast_kernel(&dev.device),
                        &arena,
                        base,
                        size,
                        &u,
                    );
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
            }

            Op::Transpose { perm } => {
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.dims();
                let out_shape = node.shape.dims();
                let base_rank = perm.len();
                if base_rank != in_shape.len() || base_rank != out_shape.len() {
                    panic!("mahbot-rlx-wgpu Transpose: rank mismatch");
                }
                let mut in_dims: Vec<u32> =
                    in_shape.iter().map(|d| d.unwrap_static() as u32).collect();
                let mut out_dims: Vec<u32> =
                    out_shape.iter().map(|d| d.unwrap_static() as u32).collect();
                // Complex tensors pack `lanes` contiguous f32 per element (C64=2 [re,im], C128=4 df64). The
                // permute kernel copies one f32 per "element" via the perm-indexed strides, so append an INNERMOST
                // lane axis that maps to ITSELF (never permuted): each thread then copies a whole complex
                // element's lanes as a contiguous group instead of shattering the [re,im] pairing. lanes=1 for
                // real/int ⇒ strict no-op (axis is elided).
                let lanes: u32 = match node.shape.dtype() {
                    mahbot_rlx_ir::DType::C64 => 2,
                    mahbot_rlx_ir::DType::C128 => 4,
                    _ => 1,
                };
                let mut perm = perm.clone();
                let rank = if lanes > 1 {
                    in_dims.push(lanes);
                    out_dims.push(lanes);
                    perm.push(base_rank); // lane axis maps to itself (innermost)
                    base_rank + 1
                } else {
                    base_rank
                };
                // Input cumulative strides (row-major) over the extended rank.
                let mut in_strides = vec![1u32; rank];
                for i in (0..rank.saturating_sub(1)).rev() {
                    in_strides[i] = in_strides[i + 1] * in_dims[i + 1];
                }
                // For each *output* axis i, the corresponding input axis is perm[i] — its stride is
                // in_strides[perm[i]].
                let strides_for_out: Vec<u32> = (0..rank).map(|i| in_strides[perm[i]]).collect();
                if wgpu_prefer_structure_host(&arena)
                    || mahbot_rlx_ir::env::flag("RLX_WGPU_TRANSPOSE_HOST")
                {
                    schedule.push(Step::TransposeHost {
                        in_byte_off: arena.offset(in_id),
                        out_byte_off: arena.offset(node.id),
                        in_dims,
                        out_dims,
                        in_strides: strides_for_out
                            .into_iter()
                            .map(|stride| stride as usize)
                            .collect(),
                        param_operand: crate::buffer::is_parameter_storage(&graph, in_id),
                    });
                    continue;
                }

                let bucket_outermost = if perm[0] == 0 { 1u32 } else { 0u32 };
                let tr_ids = [node.id, in_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                // Prefer a window that covers the *output*. Anchoring on a Param (weight buffer / far stripe) and
                // then "staging" the act output only copies zeros *into* scratch — the kernel writes the transpose
                // there and never writebacks to the real act slot.
                let (mut base, mut size) = if arena.is_sharded() {
                    if arena_span_bytes(&arena, &tr_ids) <= max_binding
                        && !arena_span_crosses_shard(&arena, &tr_ids)
                    {
                        arena_window_for_nodes(&dev.device, &arena, &tr_ids)
                    } else {
                        arena_window_for_nodes(&dev.device, &arena, &[node.id])
                    }
                } else if arena_span_bytes(&arena, &tr_ids) <= max_binding {
                    arena_window_for_nodes(&dev.device, &arena, &tr_ids)
                } else {
                    arena_window_for_nodes(&dev.device, &arena, &[node.id])
                };
                arena_expand_bind_window(&arena, &tr_ids, &mut base, &mut size, max_binding);
                let mut scratch = arena.scratch_off as u64;
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let out_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                if mahbot_rlx_ir::env::flag("RLX_WGPU_DBG_TRANSPOSE") {
                    eprintln!(
                        "[wgpu-transpose] node {} perm {:?} in_dims {:?} out_dims {:?} \
                         slot_in {} slot_out {} | base {base} size {size} in_off {in_off} \
                         out_off {out_off} out_total {} scratch {scratch}",
                        node.id.0,
                        perm,
                        in_dims,
                        out_dims,
                        arena.offset(in_id),
                        arena.offset(node.id),
                        elems * lanes,
                    );
                    let (bb, bo) = arena_bind_buf(&arena, base);
                    eprintln!(
                        "                 sharded={} max_bind={} bind_buf_size={} bind_buf_off={} \
                         out_abs_byte={}",
                        arena.is_sharded(),
                        dev.device.limits().max_storage_buffer_binding_size,
                        bb.size(),
                        bo,
                        (out_off as u64) * 4 + bo,
                    );
                }
                emit_transpose(
                    &mut schedule,
                    &mut uniforms,
                    &mut bind_groups,
                    &arena,
                    "mahbot-rlx-wgpu transpose meta",
                    base,
                    size,
                    &out_dims,
                    &strides_for_out,
                    bucket_outermost,
                    in_off,
                    out_off,
                    transpose_vec4_plan(&out_dims, &perm, in_off, out_off, max_wg),
                );
            }

            Op::Narrow { axis, start, len } => {
                if qkv_skip_narrows.contains(&node.id)
                    || packed_bshd_skip_narrows.contains(&node.id)
                    || frames_skip.contains(&node.id)
                    || narrow_split_skip.contains(&node.id)
                {
                    continue;
                }
                if let Some(g) = narrow_split.get(&node.id) {
                    let mut win_ids = vec![g.src];
                    win_ids.extend(g.pieces.iter().copied());
                    let (base, size, offs) = window_offsets(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &win_ids,
                        &win_ids,
                    );
                    let mut ends = Vec::with_capacity(g.pieces.len());
                    let mut at = 0u32;
                    for &piece in &g.pieces[..g.pieces.len() - 1] {
                        at += (arena.len_of(piece) / 4) as u32;
                        ends.push(at);
                    }
                    let dst = &offs[1..];
                    let p = NarrowSplitParams {
                        src: offs[0],
                        total: g.total,
                        end0: ends[0],
                        end1: ends.get(1).copied().unwrap_or(ends[0]),
                        dst0: dst[0],
                        dst1: dst[1],
                        dst2: dst.get(2).copied().unwrap_or(dst[1]),
                        count: g.pieces.len() as u32,
                    };
                    schedule.push(Step::NarrowSplit { params: p });
                    // Every written slot must be inside the bind window; a destination the resolve staged is copied
                    // back to its own.
                    let written: Vec<(NodeId, u32)> =
                        g.pieces.iter().copied().zip(dst.iter().copied()).collect();
                    schedule.extend(write_backs(&arena, base, size, &written));
                    let nsk = narrow_split_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<NarrowSplitParams>());
                    let bg = bind_arena_window(&dev.device, nsk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                    continue;
                }
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.dims();
                let outer: u32 = in_shape[..*axis]
                    .iter()
                    .map(|d| d.unwrap_static() as u32)
                    .product::<u32>()
                    .max(1);
                let inner: u32 = in_shape[*axis + 1..]
                    .iter()
                    .map(|d| d.unwrap_static() as u32)
                    .product::<u32>()
                    .max(1);
                let axis_in = in_shape[*axis].unwrap_static() as u32;
                if outer == 1
                    && !node.shape.dtype().is_complex()
                    && mahbot_rlx_compile::memory::is_pure_view(&graph, node)
                    && arena.has(node.id)
                    && arena.has(in_id)
                    && arena.offset(node.id) == arena.offset(in_id) + *start * inner as usize * 4
                {
                    continue;
                }
                if wgpu_prefer_structure_host(&arena) {
                    let lanes = match node.shape.dtype() {
                        mahbot_rlx_ir::DType::C64 => 2,
                        mahbot_rlx_ir::DType::C128 => 4,
                        _ => 1,
                    };
                    schedule.push(Step::NarrowHost {
                        in_byte_off: arena.offset(in_id),
                        out_byte_off: arena.offset(node.id),
                        outer,
                        inner: inner * lanes,
                        axis_in_size: axis_in,
                        start: *start as u32,
                        axis_out_size: *len as u32,
                        param_operand: crate::buffer::is_parameter_storage(&graph, in_id),
                    });
                    continue;
                }
                let win_ids = [node.id, in_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let out_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                let in_off = if arena_tensor_in_window(&arena, in_id, base, size) {
                    arena_local_off_elems(&arena, in_id, base)
                } else {
                    in_off
                };
                let out_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                    arena_local_off_elems(&arena, node.id, base)
                } else {
                    out_off
                };
                let lanes: u32 = match node.shape.dtype() {
                    mahbot_rlx_ir::DType::C64 => 2,
                    mahbot_rlx_ir::DType::C128 => 4,
                    _ => 1,
                };
                // Vector move when the copy is whole vectors and both window ends are 16 B aligned; the grid also
                // has to fit the adapter's per-dimension cap. Otherwise the scalar kernel.
                let inner_lanes = inner * lanes;
                let vec4 = if inner_lanes == 1 {
                    (*len as u32).is_multiple_of(4)
                        && (*start as u32).is_multiple_of(4)
                        && axis_in.is_multiple_of(4)
                        && in_off.is_multiple_of(4)
                        && out_off.is_multiple_of(4)
                        && vec4_axes_fit(*len as u32, 1, outer, max_wg)
                } else {
                    vec4_move_ok(inner_lanes, in_off, out_off)
                        && vec4_axes_fit(inner_lanes, *len as u32, outer, max_wg)
                };
                let p = NarrowConcatParams {
                    total: elems * lanes,
                    outer,
                    inner: inner_lanes,
                    axis_in_size: axis_in,
                    axis_out_size: *len as u32,
                    start: *start as u32,
                    in_off,
                    out_off,
                    vec4: u32::from(vec4),
                };
                schedule.push(Step::Narrow { params: p });
                let nk = if vec4 {
                    narrow_vec4_kernel(&dev.device)
                } else {
                    narrow_kernel(&dev.device)
                };
                let u = emit_uniform(std::mem::size_of::<NarrowConcatParams>());
                let bg = bind_arena_window(&dev.device, nk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::KvAppend { axis, pos } => {
                let cache = graph.node(node.inputs[0]);
                let inner_bytes = kv_row_bytes(&arena, node.inputs[0], &cache.shape, *axis);
                let outer = kv_row_outer(&cache.shape, *axis);
                let stride = cache.shape.dim(*axis).unwrap_static() * inner_bytes;
                let base = arena.offset(node.id);
                let src = arena.offset(node.inputs[1]);
                let dst = kv_row_dst(base, *pos, inner_bytes);
                // One row move per append when the outer extent and one row's grid each fit a grid
                // dimension and the strides fit the step's `u32` fields. The single-row append (the
                // planner may place it on the cache's own scratch row, emitting nothing) and the
                // census baseline (`RLX_WGPU_PER_ROW_KV_APPEND=1`) keep the per-row form.
                let words = (inner_bytes / 4) as u64;
                if outer > 1
                    && outer <= max_wg as usize
                    && words <= u64::from(MOVE_WORKGROUP) * u64::from(max_wg)
                    && stride <= u32::MAX as usize
                    && !mahbot_rlx_ir::env::flag("RLX_WGPU_PER_ROW_KV_APPEND")
                {
                    // Rows `inner_bytes` apart into rows `stride` apart, so the move is a no-op only
                    // when the two geometries agree and it starts where it lands.
                    if src != dst || inner_bytes != stride {
                        schedule.push(Step::BufferCopyRows {
                            src_byte_off: src as u64,
                            dst_byte_off: dst as u64,
                            bytes: inner_bytes as u32,
                            rows: outer as u32,
                            src_stride: inner_bytes as u32,
                            dst_stride: stride as u32,
                        });
                    }
                } else {
                    for j in 0..outer {
                        let dst = kv_row_dst(base + j * stride, *pos, inner_bytes);
                        let src_off = src + j * inner_bytes;
                        if src_off != dst {
                            schedule.push(Step::BufferCopy {
                                src_byte_off: src_off as u64,
                                dst_byte_off: dst as u64,
                                bytes: inner_bytes as u32,
                            });
                        }
                    }
                }
            }
            Op::KvPack { pack } => {
                // The row is f32 and the plane's row is one code a byte with an `f16` scale a block,
                // so the two sides are in one window and the kernel reads and writes the arena it
                // already holds. One invocation a block, each writing whole words it owns.
                let in_id = node.inputs[0];
                assert!(
                    graph.node(in_id).shape.dtype() == mahbot_rlx_ir::DType::F32
                        && !arena.is_packed(in_id)
                        && !arena.is_half(in_id),
                    "mahbot-rlx-wgpu Op::KvPack node={:?}: the pack reads an f32 row, and a narrow \
                     slot is not one",
                    node.id,
                );
                if let Some(message) = pack.geometry_error() {
                    panic!("mahbot-rlx-wgpu Op::KvPack node={:?}: {message}", node.id);
                }
                let total = pack.kv_heads * (pack.head_dim / pack.block);
                let elems = node.shape.num_elements().unwrap_or(0);
                let row_bytes = pack.row_bytes();
                let rows = elems / row_bytes;
                assert!(
                    rows >= 1 && elems == rows * row_bytes,
                    "mahbot-rlx-wgpu Op::KvPack node={:?}: {elems} elements are not a whole number \
                     of {row_bytes}-byte rows",
                    node.id,
                );
                let in_elems = graph.node(in_id).shape.num_elements().unwrap_or(0);
                assert_eq!(
                    in_elems,
                    rows * pack.head_dim * pack.kv_heads,
                    "mahbot-rlx-wgpu Op::KvPack node={:?}: the source holds {in_elems} elements, \
                     not the {} the {rows} rows of {}-element heads state",
                    node.id,
                    rows * pack.head_dim * pack.kv_heads,
                    pack.head_dim,
                );
                let win_ids = [node.id, in_id];
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, _) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                base = arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                let src_off = arena_off_in_bind_window_elems(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let dst_off = arena_local_off_elems(&arena, node.id, base);
                assert!(
                    arena_tensor_in_window(&arena, node.id, base, size),
                    "mahbot-rlx-wgpu Op::KvPack node={:?}: the packed row at {} lies outside the \
                     bind window {base}+{size}",
                    node.id,
                    arena.offset(node.id),
                );
                let p = KvPackParams {
                    src_off,
                    dst_off,
                    total: total as u32,
                    rows: rows as u32,
                };
                schedule.push(Step::KvPack {
                    params: p,
                    pack: *pack,
                });
                let kernel = kv_pack_kernel(&dev.device, *pack);
                let u = emit_uniform(std::mem::size_of::<KvPackParams>());
                let bg = bind_arena_window(&dev.device, kernel, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::KvUnpack { pack } => {
                let in_id = node.inputs[0];
                assert!(
                    graph.node(in_id).shape.dtype() == mahbot_rlx_ir::DType::U8
                        && arena.is_packed(in_id),
                    "mahbot-rlx-wgpu Op::KvUnpack node={:?}: the unpack reads a packed row, and a \
                     wide slot is not one",
                    node.id,
                );
                if let Some(message) = pack.geometry_error() {
                    panic!("mahbot-rlx-wgpu Op::KvUnpack node={:?}: {message}", node.id);
                }
                let row_bytes = pack.row_bytes();
                let row_elems = pack.head_dim * pack.kv_heads;
                let elems = node.shape.num_elements().unwrap_or(0);
                let rows = elems / row_elems;
                assert!(
                    rows >= 1 && elems == rows * row_elems,
                    "mahbot-rlx-wgpu Op::KvUnpack node={:?}: {elems} elements are not a whole \
                     number of {row_elems}-element rows",
                    node.id,
                );
                let in_elems = graph.node(in_id).shape.num_elements().unwrap_or(0);
                assert_eq!(
                    in_elems,
                    rows * row_bytes,
                    "mahbot-rlx-wgpu Op::KvUnpack node={:?}: the source holds {in_elems} bytes, \
                     not the {} the {rows} rows state",
                    node.id,
                    rows * row_bytes,
                );
                let win_ids = [node.id, in_id];
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, _) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                base = arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                let src_off = arena_off_in_bind_window_elems(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let dst_off = arena_off_in_bind_window_elems(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                assert!(
                    arena_tensor_in_window(&arena, node.id, base, size),
                    "mahbot-rlx-wgpu Op::KvUnpack node={:?}: the unpacked rows at {} lie outside \
                     the bind window {base}+{size}",
                    node.id,
                    arena.offset(node.id),
                );
                let p = KvUnpackParams {
                    src_off,
                    dst_off,
                    total: elems as u32,
                    row_bytes: row_bytes as u32,
                    row_elems: row_elems as u32,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::KvUnpack {
                    params: p,
                    pack: *pack,
                });
                let kernel = kv_unpack_kernel(&dev.device, *pack);
                let u = emit_uniform(std::mem::size_of::<KvUnpackParams>());
                let bg = bind_arena_window(&dev.device, kernel, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::Concat { axis } => {
                // Mel front-end framing: every input is a frame narrow (or a view of one) sliced out of one source
                // at a uniform hop, so the whole concat is one strided read of that source.
                if let Some(plan) = frames_plans.get(&node.id) {
                    let p = FramesParams {
                        src_off: (arena.offset(plan.src) / 4) as u32,
                        dst_off: (arena.offset(node.id) / 4) as u32,
                        t: plan.t,
                        outer: plan.outer,
                        frame_len: plan.frame_len,
                        hop: plan.hop,
                        total: plan.outer * plan.n_frames * plan.frame_len,
                        _p0: 0,
                    };
                    schedule.push(Step::Frames { params: p });
                    let fk = frames_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<FramesParams>());
                    // Whole-arena bind: `detect_frames_pattern` refuses a sharded arena or one past the binding
                    // ceiling precisely so these absolute word offsets address the arena they were taken in.
                    let bg = bind_op_output_window(&dev.device, fk, &arena, node.id, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                    continue;
                }
                let out_shape = node.shape.dims();
                let outer: u32 = out_shape[..*axis]
                    .iter()
                    .map(|d| d.unwrap_static() as u32)
                    .product::<u32>()
                    .max(1);
                let inner: u32 = out_shape[*axis + 1..]
                    .iter()
                    .map(|d| d.unwrap_static() as u32)
                    .product::<u32>()
                    .max(1);
                let axis_out = out_shape[*axis].unwrap_static() as u32;
                // Complex packs `lanes` contiguous f32 per element (C64=2, C128=4). The host fallbacks
                // (ConcatHost/Pieces) keep the element-unit `inner`.
                let lanes: u32 = match node.shape.dtype() {
                    mahbot_rlx_ir::DType::C64 => 2,
                    mahbot_rlx_ir::DType::C128 => 4,
                    _ => 1,
                };
                let packed = node.shape.dtype() == mahbot_rlx_ir::DType::U8;
                if packed {
                    assert!(
                        node.inputs.iter().all(|&id| {
                            graph.node(id).shape.dtype() == mahbot_rlx_ir::DType::U8
                                && arena.is_packed(id)
                        }) && arena.is_packed(node.id),
                        "mahbot-rlx-wgpu Op::Concat node={:?}: a packed concat has U8 packed inputs \
                         and output",
                        node.id,
                    );
                }
                // Packed rows are moved at f32-word granularity: one word holds four bytes, so the
                // kernel's inner extent and offsets are in words while the axis sizes stay rows.
                let inner_lanes = if packed {
                    assert!(
                        inner.is_multiple_of(4),
                        "mahbot-rlx-wgpu Op::Concat node={:?}: a packed inner row of {inner} bytes \
                         is not a whole number of f32 words",
                        node.id,
                    );
                    inner / 4
                } else {
                    inner * lanes
                };
                let word_off = |off: u32| -> u32 {
                    if packed {
                        assert!(
                            off.is_multiple_of(4),
                            "mahbot-rlx-wgpu Op::Concat node={:?}: packed offset {off} is not \
                             word aligned",
                            node.id,
                        );
                        off / 4
                    } else {
                        off
                    }
                };
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let once = is_static_weight_tensor(&graph, node.id, &mut static_weight_memo);
                let sched_before = schedule.len();

                let pair_ok = |in_id: NodeId| {
                    if wgpu_prefer_structure_host(&arena)
                        || mahbot_rlx_ir::env::flag("RLX_WGPU_CONCAT_HOST")
                    {
                        return false;
                    }
                    if crate::buffer::is_weight_off(arena.offset(in_id)) {
                        return false;
                    }
                    let pair = [node.id, in_id];
                    arena_span_bytes(&arena, &pair) <= max_binding
                        && !arena_span_crosses_shard(&arena, &pair)
                };
                let out_byte = arena.offset(node.id) as u64;
                let all_ids: Vec<NodeId> = std::iter::once(node.id)
                    .chain(node.inputs.iter().copied())
                    .collect();
                let one_row = node.inputs.len() >= 2
                    && node.inputs.len() <= crate::kernels::CONCAT_MANY_MAX
                    && lanes == 1
                    && outer == 1
                    && !arena.is_sharded()
                    && !crate::buffer::is_weight_off(arena.offset(node.id))
                    && node.inputs.iter().all(|&id| pair_ok(id))
                    && arena_span_bytes(&arena, &all_ids) <= max_binding;
                if one_row {
                    let axis_in: Vec<u32> = node
                        .inputs
                        .iter()
                        .map(|&id| graph.node(id).shape.dims()[*axis].unwrap_static() as u32)
                        .collect();
                    let (base, size, offs) = window_offsets(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &all_ids,
                        &all_ids,
                    );
                    let mut ins = [[0u32; 4]; crate::kernels::CONCAT_MANY_MAX];
                    let mut start = 0u32;
                    for (i, &axis_n) in axis_in.iter().enumerate() {
                        ins[i] = [word_off(offs[1 + i]), axis_n, start, 0];
                        start += axis_n;
                    }
                    let p = ConcatManyParams {
                        inner: inner_lanes,
                        out_off: word_off(offs[0]),
                        count: axis_in.len() as u32,
                        _pad: 0,
                        ins,
                    };
                    schedule.push(Step::ConcatMany { params: p });
                    let cmk = concat_many_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<ConcatManyParams>());
                    let bg = bind_arena_window(&dev.device, cmk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                    if once && slot_is_exclusive(&arena, node.id) {
                        for i in sched_before..schedule.len() {
                            static_once_steps.insert(i);
                        }
                    }
                    continue;
                }
                let mut scratch = if arena.is_sharded() {
                    arena.shard_stage_off(out_byte as usize) as u64
                } else {
                    arena.scratch_off as u64
                };
                let stage_end = if arena.is_sharded() {
                    scratch + crate::buffer::shard_stage_reserve() as u64
                } else {
                    (arena.size as u64).saturating_add(1)
                };
                let mut start_pos: u32 = 0;
                let mut host_inputs: Vec<(usize, u32, u32)> = Vec::new();
                let mut host_starts: Vec<u32> = Vec::new();
                let mut host_param_operands: Vec<bool> = Vec::new();
                for &in_id in &node.inputs {
                    let in_shape = graph.node(in_id).shape.dims();
                    let axis_in = in_shape[*axis].unwrap_static() as u32;
                    let in_total: u32 = in_shape.iter().map(|d| d.unwrap_static() as u32).product();
                    let numel = graph.node(in_id).shape.num_elements().unwrap_or(0) as u32;
                    let in_bytes = arena.len_of(in_id) as u64;
                    let total_units = if packed {
                        assert!(
                            in_total.is_multiple_of(4),
                            "mahbot-rlx-wgpu Op::Concat node={:?}: packed input {in_id:?} holds \
                             {in_total} bytes, not whole f32 words",
                            node.id,
                        );
                        in_total / 4
                    } else {
                        in_total * lanes
                    };
                    if pair_ok(in_id) {
                        let (base, size) =
                            arena_window_for_nodes(&dev.device, &arena, &[node.id, in_id]);
                        let in_off = word_off(arena_local_off_elems(&arena, in_id, base));
                        let out_off = word_off(arena_local_off_elems(&arena, node.id, base));
                        let vec4 = vec4_move_ok(inner_lanes, in_off, out_off)
                            && vec4_axes_fit(inner_lanes, axis_in, outer, max_wg);
                        let p = NarrowConcatParams {
                            total: total_units,
                            outer,
                            inner: inner_lanes,
                            axis_in_size: axis_in,
                            axis_out_size: axis_out,
                            start: start_pos,
                            in_off,
                            out_off,
                            vec4: u32::from(vec4),
                        };
                        schedule.push(Step::Concat { params: p });
                        let cck = if vec4 {
                            concat_vec4_kernel(&dev.device)
                        } else {
                            concat_kernel(&dev.device)
                        };
                        let u = emit_uniform(std::mem::size_of::<NarrowConcatParams>());
                        let bg = bind_arena_window(&dev.device, cck, &arena, base, size, &u);
                        uniforms.push(u);
                        bind_groups.push(bg);
                    } else if !wgpu_prefer_structure_host(&arena)
                        && in_bytes > 0
                        && in_bytes <= crate::buffer::shard_stage_reserve() as u64
                        && scratch.saturating_add(in_bytes.div_ceil(256) * 256) <= stage_end
                    {
                        let aligned = in_bytes.div_ceil(256) * 256;
                        let dst = scratch;
                        scratch = scratch.saturating_add(aligned);
                        schedule.push(Step::BufferCopy {
                            src_byte_off: arena.offset(in_id) as u64,
                            dst_byte_off: dst,
                            bytes: in_bytes as u32,
                        });
                        let (base, size) = arena_window_for_nodes(&dev.device, &arena, &[node.id]);
                        let in_off = ((dst.saturating_sub(base)) / 4) as u32;
                        let out_off = word_off(arena_local_off_elems(&arena, node.id, base));
                        let vec4 = vec4_move_ok(inner_lanes, in_off, out_off)
                            && vec4_axes_fit(inner_lanes, axis_in, outer, max_wg);
                        let p = NarrowConcatParams {
                            total: total_units,
                            outer,
                            inner: inner_lanes,
                            axis_in_size: axis_in,
                            axis_out_size: axis_out,
                            start: start_pos,
                            in_off,
                            out_off,
                            vec4: u32::from(vec4),
                        };
                        schedule.push(Step::Concat { params: p });
                        let cck = if vec4 {
                            concat_vec4_kernel(&dev.device)
                        } else {
                            concat_kernel(&dev.device)
                        };
                        let u = emit_uniform(std::mem::size_of::<NarrowConcatParams>());
                        let bg = bind_arena_window(&dev.device, cck, &arena, base, size, &u);
                        uniforms.push(u);
                        bind_groups.push(bg);
                    } else if packed {
                        // Packed rows are raw bytes: copy each input's contiguous row span directly,
                        // since the f32 host concat would read `numel` words at four times the size.
                        let src_base = arena.offset(in_id);
                        let dst_base = arena.offset(node.id);
                        let row_bytes = (axis_in as usize).saturating_mul(inner as usize);
                        assert!(
                            row_bytes <= u32::MAX as usize,
                            "mahbot-rlx-wgpu Op::Concat node={:?}: packed row span {row_bytes} bytes \
                             does not fit a copy step",
                            node.id,
                        );
                        for o in 0..outer as usize {
                            let src = src_base + o.saturating_mul(row_bytes);
                            let dst = dst_base
                                + (o.saturating_mul(axis_out as usize) + start_pos as usize)
                                    .saturating_mul(inner as usize);
                            if src != dst && row_bytes > 0 {
                                schedule.push(Step::BufferCopy {
                                    src_byte_off: src as u64,
                                    dst_byte_off: dst as u64,
                                    bytes: row_bytes as u32,
                                });
                            }
                        }
                    } else {
                        // Complex: the sharded host fallback copies f32 LANES, so each input's element count scales by
                        // `lanes` (C64=2/ C128=4).
                        host_inputs.push((arena.offset(in_id), axis_in, numel * lanes));
                        host_starts.push(start_pos);
                        host_param_operands
                            .push(crate::buffer::is_parameter_storage(&graph, in_id));
                    }
                    start_pos += axis_in;
                }
                if !host_inputs.is_empty() {
                    if host_inputs.len() == node.inputs.len() {
                        schedule.push(Step::ConcatHost {
                            dst_byte_off: arena.offset(node.id),
                            outer,
                            inner: inner_lanes,
                            total_axis: axis_out,
                            inputs: host_inputs,
                            param_operands: host_param_operands,
                        });
                    } else {
                        schedule.push(Step::ConcatHostPieces {
                            dst_byte_off: arena.offset(node.id),
                            outer,
                            inner: inner_lanes,
                            total_axis: axis_out,
                            inputs: host_inputs,
                            starts: host_starts,
                            param_operands: host_param_operands,
                        });
                    }
                }
                if once && slot_is_exclusive(&arena, node.id) {
                    for i in sched_before..schedule.len() {
                        static_once_steps.insert(i);
                    }
                }
            }

            Op::Attention {
                score_scale,
                attn_logit_softcap,
                ..
            } => {
                let q_id = node.inputs[0];
                let k_id = node.inputs[1];
                let v_id = node.inputs[2];
                // One derivation of this step's geometry, shared with the scratch reserve
                // (`backend::compute_scratch_bytes`). A shape it cannot size is one the fused path below cannot
                // index either — except the over-ceiling head width, which that path sizes and its kernel would
                // then return from unwritten — and the refusal names the operator and the dim that was wrong.
                let plan = match attention_route::plan_attention(&graph, node) {
                    Ok(plan) => plan,
                    Err(refusal) => panic!("{refusal}"),
                };
                let attention_route::AttentionPlan {
                    batch,
                    heads,
                    seq_q,
                    seq_k,
                    head_dim: hd,
                    v_head_dim: hd_v,
                    nkv,
                    pack,
                    packed_parent,
                    q_b,
                    q_h,
                    q_s,
                    k_b,
                    k_h,
                    k_s,
                    v_b,
                    v_h,
                    v_s,
                    o_b,
                    o_h,
                    o_s,
                    mask_kind_id,
                    window,
                    m_b,
                    m_h,
                    m_q,
                    m_k,
                    q_dense,
                    v_dense,
                    out_dense,
                    decompose,
                    band,
                    band_declined,
                    dense_coop,
                    coop_chunk,
                    ..
                } = plan;
                let scale = score_scale.unwrap_or(1.0_f32 / (hd as f32).sqrt());
                let cap_bits = attn_logit_softcap.unwrap_or(0.0_f32).to_bits();
                // A plane the graph declared narrow is read at its own width inside the arena — f16
                // elements two to a word, or a packed row's one code a byte — and the fused entries
                // reach it through `kv_at`. Every other arrangement below hands K/V to an f32 kernel,
                // so it refuses one rather than reading halves or codes as words.
                let kv_half = arena.is_half(k_id) || arena.is_half(v_id);
                let kv_packed = arena.is_packed(k_id) || arena.is_packed(v_id);
                assert!(
                    !kv_half || arena.is_half(k_id) == arena.is_half(v_id),
                    "mahbot-rlx-wgpu Attention node={:?}: K and V are one plane's halves, so they \
                     share a width (k={:?} v={:?})",
                    node.id,
                    k_id,
                    v_id,
                );
                assert!(
                    pack.is_some() == kv_packed
                        && (!kv_packed
                            || (arena.is_packed(k_id)
                                && arena.is_packed(v_id)
                                && arena.elem_bytes(k_id) == arena.elem_bytes(v_id))),
                    "mahbot-rlx-wgpu Attention node={:?}: K and V are one cache's rows, so they \
                     share one representation — both packed exactly when the step states a pack, at \
                     one width (k={:?} v={:?})",
                    node.id,
                    k_id,
                    v_id,
                );
                assert!(
                    [k_id, v_id].iter().all(|&id| (graph.node(id).shape.dtype()
                        == mahbot_rlx_ir::DType::U8)
                        == arena.is_packed(id)),
                    "mahbot-rlx-wgpu Attention node={:?}: codes and words are not \
                     interchangeable — a u8 plane is a packed plane (k={:?} v={:?})",
                    node.id,
                    k_id,
                    v_id,
                );
                assert!(
                    !(kv_half || kv_packed) || packed_parent.is_none(),
                    "mahbot-rlx-wgpu Attention node={:?}: the fused QKV parent is an f32 operand and \
                     cannot be the narrow plane",
                    node.id
                );
                // A packed plane's byte geometry is the plan's — it derives every stride of it from
                // the pack, and asserts the row shape, head width and head grouping it rests on — so
                // the only thing left to take from the pack here is the width the kernel reads.
                let kv_read = match pack {
                    Some(pack) => KvRead::Packed {
                        head_dim: pack.head_dim as u32,
                        block: pack.block as u32,
                    },
                    None => {
                        if kv_half {
                            KvRead::Half
                        } else {
                            KvRead::Wide
                        }
                    }
                };

                let mask_id = if mask_kind_id == 2 || mask_kind_id == 4 {
                    Some(node.inputs[3])
                } else {
                    None
                };
                let mut attn_ids = if let Some((parent, _)) = packed_parent {
                    vec![node.id, parent]
                } else {
                    vec![node.id, q_id, k_id, v_id]
                };
                if let Some(mid) = mask_id {
                    attn_ids.push(mid);
                }
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &attn_ids,
                );
                if !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let rebase = |base: u64, size: u64, prev: (u32, u32, u32, u32, u32)| {
                    // An operand's offset is in its own element units: f32 words, or a half plane's
                    // two-byte elements, which is what `kv_at` indexes.
                    let read = |id: NodeId, off: u32| {
                        if arena_tensor_in_window(&arena, id, base, size) {
                            arena_local_off_elems(&arena, id, base)
                        } else {
                            off
                        }
                    };
                    let (q, k, v, out, mask) = prev;
                    let (q, k, v) = if let Some((parent, head_width)) = packed_parent {
                        let p = if arena_tensor_in_window(&arena, parent, base, size) {
                            arena_local_off_elems(&arena, parent, base)
                        } else {
                            q
                        };
                        (
                            p,
                            p.saturating_add(head_width),
                            p.saturating_add(head_width * 2),
                        )
                    } else {
                        (read(q_id, q), read(k_id, k), read(v_id, v))
                    };
                    let out = read(node.id, out);
                    let mask = match mask_id {
                        Some(mid) => read(mid, mask),
                        None => mask,
                    };
                    (q, k, v, out, mask)
                };
                let resolve_operands = |base: &mut u64,
                                        size: &mut u64,
                                        scratch: &mut u64,
                                        schedule: &mut Vec<Step>|
                 -> (u32, u32, u32, u32, u32) {
                    let id_off = |id: NodeId,
                                  schedule: &mut Vec<Step>,
                                  scratch: &mut u64,
                                  base: &mut u64,
                                  size: &mut u64| {
                        arena_off_in_bind_window_elems(
                            &graph,
                            &param_offsets,
                            &dev.device,
                            &arena,
                            schedule,
                            scratch,
                            id,
                            base,
                            size,
                        )
                    };
                    let (q, k, v) = if let Some((parent, head_width)) = packed_parent {
                        let p = id_off(parent, schedule, scratch, base, size);
                        (
                            p,
                            p.saturating_add(head_width),
                            p.saturating_add(head_width * 2),
                        )
                    } else {
                        (
                            id_off(q_id, schedule, scratch, base, size),
                            id_off(k_id, schedule, scratch, base, size),
                            id_off(v_id, schedule, scratch, base, size),
                        )
                    };
                    let out = id_off(node.id, schedule, scratch, base, size);
                    let mask = match mask_id {
                        Some(mid) => id_off(mid, schedule, scratch, base, size),
                        None => 0,
                    };
                    rebase(*base, *size, (q, k, v, out, mask))
                };
                let out_byte = arena.offset(node.id) as u64;
                let out_len = arena.len_of(node.id) as u64;
                let (mut q_off, mut k_off, mut v_off, mut out_off, mut mask_off) =
                    resolve_operands(&mut base, &mut size, &mut scratch, &mut schedule);
                let out_aliases_qkv = arena_tensors_overlap(&arena, node.id, q_id)
                    || arena_tensors_overlap(&arena, node.id, k_id)
                    || arena_tensors_overlap(&arena, node.id, v_id)
                    || packed_parent
                        .is_some_and(|(parent, _)| arena_tensors_overlap(&arena, node.id, parent));
                let v_dense = v_dense && !arena_tensors_overlap(&arena, node.id, v_id);

                // ── Many-row attention: the dense arrangement ──────────────── Above the measured query-row
                // floor, the fused kernel below — one thread per (batch, head, query row), each walking the whole
                // key sequence on its own — is behind what the same work reaches as a dense multiply of the
                // scores, a masked scale over them and a dense multiply by V (`attention_route` carries the
                // measurements, the fork's two-row decode cell among them). That arrangement is emitted here as
                // steps rather than as a graph decomposition because on a discrete adapter the corresponding *ops*
                // would be hosted; as steps, every part of it stays on the device.
                let offsets = plan.scratch_offsets(!v_dense);
                let route_start = scratch.div_ceil(256) * 256;
                let route_end = route_start + offsets.end;
                // The window the operands were resolved against has to reach the regions too, since the route's
                // steps bind their operands and their scratch as one range. True whenever the arena binds whole,
                // which is the case the route is measured in, and otherwise only where that window already reaches
                // the tail.
                let route_fits = !arena.is_sharded()
                    && route_start >= base
                    && route_end <= base.saturating_add(size);
                if decompose && !route_fits {
                    attention_window_declines += 1;
                }
                let coop_ok = dense_coop
                    && !mahbot_rlx_ir::env::flag("RLX_WGPU_MATMUL_F32_ONLY")
                    && !mahbot_rlx_ir::env::flag("RLX_WGPU_NO_DENSE_COOP")
                    && !(q_dense && arena_tensors_overlap(&arena, node.id, q_id))
                    && crate::kernels::matmul_coop_f16_f32acc_kernel(&dev.device).is_some()
                    && crate::coop_probe::verified(
                        &dev.device,
                        &dev.queue,
                        crate::coop_probe::CoopKernel::F16F32Acc,
                    );
                let coop_taken = coop_ok && route_fits;
                if dense_coop && !coop_taken {
                    attention_dense_coop_declines += 1;
                }
                // Only the fused entries read a plane through `kv_at`; every other arrangement below
                // hands K/V to an f32 kernel, so one it cannot read is refused here rather than
                // silently read as words.
                if kv_half || kv_packed {
                    let route = if coop_taken {
                        Some("the dense cooperative route")
                    } else if decompose && route_fits {
                        Some("the many-row dense route")
                    } else if band {
                        Some("the band route")
                    } else {
                        None
                    };
                    if let Some(route) = route {
                        panic!(
                            "mahbot-rlx-wgpu Attention node={:?}: {route} reads K/V as f32 words \
                             and cannot serve a narrow plane (k={:?} v={:?})",
                            node.id, k_id, v_id,
                        );
                    }
                }
                // A step the band kernel's admission refused keeps the arrangement it had — the dense square's fused
                // walk, because the cooperative form was not booked for it, or the causal-window step's own route
                // below. The refusal is the graph's own shapes, so it is counted here (the schedule report prints
                // the count) and named per step under the arm's debug switch, rather than left for a timing to show.
                if band_declined {
                    attention_band_declines += 1;
                    if mahbot_rlx_ir::env::flag("RLX_WGPU_DEBUG_ATTN_MASK")
                        && let Err(attention_route::AttentionRefusal::BandGeometry {
                            reason, ..
                        }) = attention_route::band_attention(
                            seq_q,
                            seq_k,
                            hd,
                            hd_v,
                            heads,
                            nkv,
                            batch as u64 * heads as u64,
                        )
                    {
                        eprintln!(
                            "mahbot-rlx-wgpu Attention node={:?}: step not served by the band \
                             kernel — {reason}",
                            node.id
                        );
                    }
                }
                if mahbot_rlx_ir::env::flag("RLX_WGPU_DEBUG_ATTN_MASK") {
                    use attention_route::AttentionArrangement as Arrangement;
                    let route = match plan.arrangement() {
                        Arrangement::DenseCoop if coop_taken => {
                            "dense cooperative (chunked square, f16 operands / f32 accum)"
                        }
                        // A cooperative step the adapter declined keeps what the plan admitted underneath it: the band
                        // kernel where that took the shape, and the fused walk otherwise (the plan keeps `decompose` false
                        // for it — see `AttentionPlan::decompose`).
                        Arrangement::DenseCoop | Arrangement::Band if band => {
                            "band (the windowed kernel, one pass over the band's keys)"
                        }
                        Arrangement::ManyRow if arena.is_sharded() => {
                            "fused (the arena is addressed in stripes)"
                        }
                        Arrangement::ManyRow if !route_fits => {
                            "fused (the bind window does not reach the plan's regions)"
                        }
                        Arrangement::ManyRow => "decomposed",
                        Arrangement::DenseCoop | Arrangement::Band | Arrangement::Fused => "fused",
                    };
                    eprintln!(
                        "mahbot-rlx-wgpu Attention node={:?} mask_kind_id={mask_kind_id} \
                         q={:?}@{} k={:?}@{} v={:?}@{} route={route}",
                        node.id,
                        q_id,
                        arena.offset(q_id),
                        k_id,
                        arena.offset(k_id),
                        v_id,
                        arena.offset(v_id),
                    );
                }
                if coop_taken {
                    // ── The cooperative dense square form ────────────────────── The many-row arrangement's own three
                    // passes — a dense scores multiply, the operation's masked normalisation over those scores, a
                    // dense multiply by V — with both multiplies on `matmul_coop_f16_f32acc` (16-bit operands, 32-bit
                    // accumulation) and the score matrix materialised a chunk of query rows at a time. The chunk
                    // reuses one scratch region: pass `c` consumes its scores before pass `c + 1` writes them, so the
                    // row extent the plan sizes is `coop_chunk`, not `seq_q`, and the whole square never has to exist.
                    let window_f32 = |byte: u64| ((byte.saturating_sub(base)) / 4) as u32;
                    let kt_off = window_f32(route_start + offsets.kt);
                    let scores_off = window_f32(route_start + offsets.scores);
                    let q_tmp_off = window_f32(route_start + offsets.q);
                    let v_tmp_off = window_f32(route_start + offsets.v);
                    let out_tmp_off = window_f32(route_start + offsets.out);
                    let group = (heads / nkv.max(1)).max(1);
                    let batch_bh = batch * heads;
                    // ── The route's own f16 operand buffer ─────────────────────── Both multiplies take B as f16
                    // (`matmul_coop_f16_f32acc`'s B convention, and the form this route is measured in), and the
                    // step's two B operands are activations, so they are materialised once per step: Each GEMM's B
                    // tile stride is its own `k · n`, which is what the kernel reads a `[k, n]` operand with.
                    let fold_scale = mask_kind_id == 0
                        && attn_logit_softcap.unwrap_or(0.0) <= 0.0
                        && scale != 0.0;
                    let kt16_elems = (batch as u64)
                        .saturating_mul(heads as u64)
                        .saturating_mul(hd as u64)
                        .saturating_mul(seq_k as u64);
                    let v16_elems = (batch as u64)
                        .saturating_mul(heads as u64)
                        .saturating_mul(seq_k as u64)
                        .saturating_mul(hd_v as u64);
                    let need_bytes = (kt16_elems + v16_elems).saturating_mul(2);
                    if attn_f16.as_ref().is_none_or(|b| b.size() < need_bytes) {
                        attn_f16 = Some(dev.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("mahbot-rlx-wgpu attention f16 operands"),
                            size: need_bytes.max(256),
                            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        }));
                    }
                    let attn_f16_buf = attn_f16.as_ref().expect("allocated above");
                    let emit_coop_matmul =
                        |schedule: &mut Vec<Step>,
                         uniforms: &mut Vec<wgpu::Buffer>,
                         bind_groups: &mut Vec<wgpu::BindGroup>,
                         m: u32,
                         k: u32,
                         n: u32,
                         a_off: u32,
                         b_off: u32,
                         c_off: u32,
                         a_batch: u32,
                         c_batch: u32| {
                            schedule.push(Step::Matmul {
                                m,
                                k,
                                n,
                                n_geometry: 0,
                                batch: batch_bh,
                                a_batch_stride: a_batch,
                                b_batch_stride: k * n,
                                c_batch_stride: c_batch,
                                a_off_f32: a_off,
                                b_off_f32: b_off,
                                c_off_f32: c_off,
                                has_bias: 0,
                                bias_off_f32: 0,
                                act_id: 0xFFFF,
                                b_is_param: false,
                                from_conv1x1: false,
                                compute_precision: MatmulCompute::CoopF16F32AccScratch,
                            });
                            let u = emit_uniform(std::mem::size_of::<MatmulParams>());
                            let (bg, _) = build_matmul_bind_group(
                                &dev.device,
                                mm_k,
                                mm_w,
                                &mm_f16w,
                                mm_bf16w,
                                &mm_f16c,
                                &mm_coop,
                                &mm_coop_f32,
                                Some(attn_f16_buf),
                                &arena,
                                base,
                                size,
                                &u,
                                false,
                                MatmulCompute::CoopF16F32AccScratch,
                                k,
                                n,
                                batch_bh,
                                b_off,
                                k * n,
                                (0, 0),
                                &mut 0u32,
                            );
                            uniforms.push(u);
                            bind_groups.push(bg);
                        };
                    emit_transpose(
                        &mut schedule,
                        &mut uniforms,
                        &mut bind_groups,
                        &arena,
                        "mahbot-rlx-wgpu attention route transpose meta",
                        base,
                        size,
                        &[batch, nkv, group, hd, seq_k],
                        &[k_b, k_h, 0, 1, k_s],
                        0,
                        k_off,
                        kt_off,
                        None,
                    );
                    crate::backend::push_cast_f32_to_f16_step(
                        &dev.device,
                        &arena,
                        base,
                        size,
                        &mut schedule,
                        &mut uniforms,
                        &mut bind_groups,
                        &mm_cast,
                        Some((attn_f16_buf, 0)),
                        if fold_scale { scale.to_bits() } else { 0 },
                        kt_off,
                        kt16_elems as u32,
                    );
                    if !q_dense {
                        emit_transpose(
                            &mut schedule,
                            &mut uniforms,
                            &mut bind_groups,
                            &arena,
                            "mahbot-rlx-wgpu attention route transpose meta",
                            base,
                            size,
                            &[batch, heads, seq_q, hd],
                            &[q_b, q_h, q_s, 1],
                            0,
                            q_off,
                            q_tmp_off,
                            None,
                        );
                    }
                    if !v_dense {
                        emit_transpose(
                            &mut schedule,
                            &mut uniforms,
                            &mut bind_groups,
                            &arena,
                            "mahbot-rlx-wgpu attention route transpose meta",
                            base,
                            size,
                            &[batch, nkv, group, seq_k, hd_v],
                            &[v_b, v_h, 0, v_s, 1],
                            0,
                            v_off,
                            v_tmp_off,
                            None,
                        );
                    }
                    crate::backend::push_cast_f32_to_f16_step(
                        &dev.device,
                        &arena,
                        base,
                        size,
                        &mut schedule,
                        &mut uniforms,
                        &mut bind_groups,
                        &mm_cast,
                        Some((attn_f16_buf, kt16_elems as u32)),
                        0,
                        if v_dense { v_off } else { v_tmp_off },
                        v16_elems as u32,
                    );
                    // 4. Every offset below is a whole number of rows of its own operand, and the chunk is a multiple
                    // of 64 while the remainder is too (the admission), so each dispatch is a whole number of
                    // cooperative tiles and the store guard never has to mask a row.
                    let mut row = 0u32;
                    while row < seq_q {
                        let m = coop_chunk.min(seq_q - row);
                        emit_coop_matmul(
                            &mut schedule,
                            &mut uniforms,
                            &mut bind_groups,
                            m,
                            hd,
                            seq_k,
                            if q_dense { q_off } else { q_tmp_off } + row * hd,
                            0,
                            scores_off,
                            seq_q * hd,
                            m * seq_k,
                        );
                        if !fold_scale {
                            let ap = AttentionMaskParams {
                                rows: batch_bh * m,
                                cols: seq_k,
                                seq_q: m,
                                heads,
                                scale_bits: scale.to_bits(),
                                mask_kind: mask_kind_id,
                                window,
                                scores_off,
                                mask_off,
                                mask_batch_stride: m_b,
                                mask_head_stride: m_h,
                                seq_q_stride: m_q,
                                seq_k_stride: m_k,
                                logit_softcap_bits: cap_bits,
                                _p1: 0,
                                _p2: 0,
                            };
                            schedule.push(Step::AttentionMask { params: ap });
                            let u = emit_uniform(std::mem::size_of::<AttentionMaskParams>());
                            let bg = bind_arena_window(
                                &dev.device,
                                attention_mask_kernel(&dev.device),
                                &arena,
                                base,
                                size,
                                &u,
                            );
                            uniforms.push(u);
                            bind_groups.push(bg);
                        }
                        let sp = SoftmaxParams {
                            outer: batch_bh * m,
                            inner: seq_k,
                            in_off: scores_off,
                            out_off: scores_off,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                            _p3: 0,
                        };
                        schedule.push(Step::Softmax { params: sp });
                        let u = emit_uniform(std::mem::size_of::<SoftmaxParams>());
                        let bg = bind_arena_window(
                            &dev.device,
                            softmax_kernel(&dev.device),
                            &arena,
                            base,
                            size,
                            &u,
                        );
                        uniforms.push(u);
                        bind_groups.push(bg);
                        emit_coop_matmul(
                            &mut schedule,
                            &mut uniforms,
                            &mut bind_groups,
                            m,
                            seq_k,
                            hd_v,
                            scores_off,
                            kt16_elems as u32,
                            if out_dense {
                                out_off + row * hd_v
                            } else {
                                out_tmp_off
                            },
                            m * seq_k,
                            if out_dense {
                                seq_q * hd_v
                            } else {
                                coop_chunk * hd_v
                            },
                        );
                        if !out_dense {
                            let (h_chunk_dv, chunk_dv) =
                                (heads * coop_chunk * hd_v, coop_chunk * hd_v);
                            emit_transpose(
                                &mut schedule,
                                &mut uniforms,
                                &mut bind_groups,
                                &arena,
                                "mahbot-rlx-wgpu attention route transpose meta",
                                base,
                                size,
                                &[batch, m, heads, hd_v],
                                &[h_chunk_dv, hd_v, chunk_dv, 1],
                                0,
                                out_tmp_off,
                                out_off + row * heads * hd_v,
                                None,
                            );
                        }
                        row += m;
                    }
                    continue;
                }
                if decompose && route_fits {
                    // Never the fallback for a step the plan booked the cooperative form's regions for: those are
                    // sized at one chunk of query rows, while this arrangement's `scores` region holds the whole
                    // `seq_q × seq_k` square — `plan_attention` keeps `decompose` false for such a step for exactly
                    // that reason, so reaching here means the plan sized this arm's own square. Each is already a
                    // 256-byte multiple, so summing them keeps every offset aligned.
                    let window_f32 = |byte: u64| ((byte.saturating_sub(base)) / 4) as u32;
                    let kt_off = window_f32(route_start + offsets.kt);
                    let scores_off = window_f32(route_start + offsets.scores);
                    let q_tmp_off = window_f32(route_start + offsets.q);
                    let v_tmp_off = window_f32(route_start + offsets.v);
                    let out_tmp_off = window_f32(route_start + offsets.out);
                    let group = (heads / nkv.max(1)).max(1);
                    // One dense multiply over the two arena operands the step reads, `batch = B·H` tiles. Deliberately
                    // F32: the score and value multiplies are f32 and this route is not the place for
                    // `derive_matmul_compute`'s device-dependent variants (coop / f16 weights), which are keyed on a
                    // weight operand this step has none of.
                    let emit_matmul = |schedule: &mut Vec<Step>,
                                       uniforms: &mut Vec<wgpu::Buffer>,
                                       bind_groups: &mut Vec<wgpu::BindGroup>,
                                       m: u32,
                                       k: u32,
                                       n: u32,
                                       a_off: u32,
                                       b_off: u32,
                                       c_off: u32| {
                        let batch_bh = batch * heads;
                        schedule.push(Step::Matmul {
                            m,
                            k,
                            n,
                            n_geometry: 0,
                            batch: batch_bh,
                            a_batch_stride: m * k,
                            b_batch_stride: k * n,
                            c_batch_stride: m * n,
                            a_off_f32: a_off,
                            b_off_f32: b_off,
                            c_off_f32: c_off,
                            has_bias: 0,
                            bias_off_f32: 0,
                            act_id: 0xFFFF,
                            b_is_param: false,
                            from_conv1x1: false,
                            compute_precision: MatmulCompute::F32,
                        });
                        let u = emit_uniform(std::mem::size_of::<MatmulParams>());
                        let (bg, _) = build_matmul_bind_group(
                            &dev.device,
                            mm_k,
                            mm_w,
                            &mm_f16w,
                            mm_bf16w,
                            &mm_f16c,
                            &mm_coop,
                            &mm_coop_f32,
                            None,
                            &arena,
                            base,
                            size,
                            &u,
                            false,
                            MatmulCompute::F32,
                            k,
                            n,
                            batch_bh,
                            b_off,
                            k * n,
                            (0, 0),
                            &mut 0u32,
                        );
                        uniforms.push(u);
                        bind_groups.push(bg);
                    };

                    // 1. Kᵀ: the score multiply needs K as `[k=D, n=S_k]`, and this is also where a grouped KV head
                    // becomes one tile per query head — the head axis splits into (kv head, group) with the group's
                    // stride 0, which is the only form of the fused kernel's `kv_h = h / group` a stride-driven
                    // permute can express.
                    emit_transpose(
                        &mut schedule,
                        &mut uniforms,
                        &mut bind_groups,
                        &arena,
                        "mahbot-rlx-wgpu attention route transpose meta",
                        base,
                        size,
                        &[batch, nkv, group, hd, seq_k],
                        &[k_b, k_h, 0, 1, k_s],
                        // Never the active-extent bucket (`0`): the route's own steps walk the query rows, not the batch,
                        // so a folded extent could not leave exactly the rows the caller asked for — this flag is what the
                        // step's own predicate reads.
                        0,
                        k_off,
                        kt_off,
                        None,
                    );
                    if !q_dense {
                        emit_transpose(
                            &mut schedule,
                            &mut uniforms,
                            &mut bind_groups,
                            &arena,
                            "mahbot-rlx-wgpu attention route transpose meta",
                            base,
                            size,
                            &[batch, heads, seq_q, hd],
                            &[q_b, q_h, q_s, 1],
                            0,
                            q_off,
                            q_tmp_off,
                            None,
                        );
                    }
                    emit_matmul(
                        &mut schedule,
                        &mut uniforms,
                        &mut bind_groups,
                        seq_q,
                        hd,
                        seq_k,
                        if q_dense { q_off } else { q_tmp_off },
                        kt_off,
                        scores_off,
                    );
                    let ap = AttentionMaskParams {
                        rows: batch * heads * seq_q,
                        cols: seq_k,
                        seq_q,
                        heads,
                        scale_bits: scale.to_bits(),
                        mask_kind: mask_kind_id,
                        window,
                        scores_off,
                        mask_off,
                        mask_batch_stride: m_b,
                        mask_head_stride: m_h,
                        seq_q_stride: m_q,
                        seq_k_stride: m_k,
                        logit_softcap_bits: cap_bits,
                        _p1: 0,
                        _p2: 0,
                    };
                    schedule.push(Step::AttentionMask { params: ap });
                    let u = emit_uniform(std::mem::size_of::<AttentionMaskParams>());
                    let bg = bind_arena_window(
                        &dev.device,
                        attention_mask_kernel(&dev.device),
                        &arena,
                        base,
                        size,
                        &u,
                    );
                    uniforms.push(u);
                    bind_groups.push(bg);
                    let sp = SoftmaxParams {
                        outer: batch * heads * seq_q,
                        inner: seq_k,
                        in_off: scores_off,
                        out_off: scores_off,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                        _p3: 0,
                    };
                    schedule.push(Step::Softmax { params: sp });
                    let u = emit_uniform(std::mem::size_of::<SoftmaxParams>());
                    let bg = bind_arena_window(
                        &dev.device,
                        softmax_kernel(&dev.device),
                        &arena,
                        base,
                        size,
                        &u,
                    );
                    uniforms.push(u);
                    bind_groups.push(bg);
                    if !v_dense {
                        emit_transpose(
                            &mut schedule,
                            &mut uniforms,
                            &mut bind_groups,
                            &arena,
                            "mahbot-rlx-wgpu attention route transpose meta",
                            base,
                            size,
                            &[batch, nkv, group, seq_k, hd_v],
                            &[v_b, v_h, 0, v_s, 1],
                            0,
                            v_off,
                            v_tmp_off,
                            None,
                        );
                    }
                    emit_matmul(
                        &mut schedule,
                        &mut uniforms,
                        &mut bind_groups,
                        seq_q,
                        seq_k,
                        hd_v,
                        scores_off,
                        if v_dense { v_off } else { v_tmp_off },
                        if out_dense { out_off } else { out_tmp_off },
                    );
                    // 7. …and when it is not: the same permute step returns out′ to the slot. Output axes `(b, s, h,
                    // d)` with dims `(B, S_q, H, D_v)` and input strides `(H·S_q·D_v, D_v, S_q·D_v, 1)` land the
                    // kernel's dense write exactly on `out[b, s, h·D_v + d]` — the `[B, S, H·D_v]` block's own dense
                    // memory — so no scatter kernel is needed.
                    if !out_dense {
                        let (h_sq_dv, sq_dv) = (heads * seq_q * hd_v, seq_q * hd_v);
                        emit_transpose(
                            &mut schedule,
                            &mut uniforms,
                            &mut bind_groups,
                            &arena,
                            "mahbot-rlx-wgpu attention route transpose meta",
                            base,
                            size,
                            &[batch, seq_q, heads, hd_v],
                            &[h_sq_dv, hd_v, sq_dv, 1],
                            0,
                            out_tmp_off,
                            out_off,
                            None,
                        );
                    }
                    continue;
                }
                if out_aliases_qkv && mahbot_rlx_ir::env::flag("RLX_WGPU_DEBUG_ATTN_ALIAS") {
                    eprintln!(
                        "mahbot-rlx-wgpu Attention alias: out={:?}@{}+{} q={:?}@{} k={:?}@{} v={:?}@{}",
                        node.id,
                        out_byte,
                        out_len,
                        q_id,
                        arena.offset(q_id),
                        k_id,
                        arena.offset(k_id),
                        v_id,
                        arena.offset(v_id),
                    );
                }
                let mut attn_scratch_copy: Option<(u64, u32)> = None;
                if out_aliases_qkv {
                    if arena.is_sharded() {
                        let stage = arena.shard_stage_off(base as usize) as u64;
                        if scratch < stage {
                            scratch = stage;
                        }
                    }
                    let tmp_byte = scratch;
                    let tmp_aligned = out_len.div_ceil(256) * 256;
                    scratch = scratch.saturating_add(tmp_aligned);
                    if arena.is_sharded() {
                        let stage_end = arena.shard_stage_off(base as usize) as u64
                            + crate::buffer::shard_stage_reserve() as u64;
                        assert!(
                            tmp_byte >= base
                                && scratch <= stage_end
                                && tmp_byte.saturating_add(out_len) <= base.saturating_add(size),
                            "mahbot-rlx-wgpu Attention: alias scratch overflow \
                             tmp={tmp_byte} scratch={scratch} stage_end={stage_end} \
                             base={base} size={size}"
                        );
                    } else if param_anchor {
                        arena_ensure_scratch_for_window(&arena, &mut scratch, base, size);
                    } else {
                        base = arena_bind_window_covering_scratch_if_needed(
                            &arena, base, size, scratch,
                        );
                    }
                    attn_scratch_copy = Some((tmp_byte, out_len as u32));
                }
                (q_off, k_off, v_off, out_off, mask_off) =
                    rebase(base, size, (q_off, k_off, v_off, out_off, mask_off));
                let kernel_out_off = match attn_scratch_copy {
                    Some((tmp_byte, _)) => ((tmp_byte.saturating_sub(base)) / 4) as u32,
                    None => out_off,
                };
                // Key-range split: the decode form over a long key range with a grid too small to fill the machine
                // runs `splits` workgroups a head over disjoint keys, then one merge dispatch. The depth is the
                // run's own decision (`attention_decode_key_splits` at the uniform write), so the compiled value
                // is never dispatched on.
                let p = AttentionParams {
                    batch,
                    heads,
                    seq_q,
                    seq_k,
                    head_dim: hd,
                    q_off,
                    k_off,
                    v_off,
                    out_off: kernel_out_off,
                    mask_off,
                    // The band entry's own in-band test branches on the kind: `BAND_MASK_KIND` stands in
                    // only where the entry replaces a dense step, and a causal-window step passes the
                    // `3` it declares, which the entry walks with causality as its forward edge.
                    mask_kind: if band && mask_kind_id == 0 {
                        attention_route::BAND_MASK_KIND
                    } else {
                        mask_kind_id
                    },
                    scale_bits: scale.to_bits(),
                    window,
                    // Mask strides — derive from the mask's IR shape: (mb=H·S_q·S_k mh=S_q·S_k mq=S_k mk=1) Stride 0
                    // means the kernel broadcasts across that axis (reads the same element for every value of the
                    // index).
                    seq_q_stride: m_q,
                    seq_k_stride: m_k,
                    mask_batch_stride: m_b,
                    mask_head_stride: m_h,
                    kv_heads: nkv,
                    v_head_dim: hd_v,
                    logit_softcap_bits: cap_bits,
                    q_batch_stride: q_b,
                    q_head_stride: q_h,
                    q_seq_stride: q_s,
                    splits: 1,
                    k_batch_stride: k_b,
                    k_head_stride: k_h,
                    k_seq_stride: k_s,
                    skip_masked: u32::from(!mahbot_rlx_ir::env::flag("RLX_WGPU_NO_ATTN_MASK_SKIP")),
                    v_batch_stride: v_b,
                    v_head_stride: v_h,
                    v_seq_stride: v_s,
                    _pad_v: 0,
                    o_batch_stride: o_b,
                    o_head_stride: o_h,
                    o_seq_stride: o_s,
                    _pad_o: 0,
                };
                schedule.push(Step::Attention {
                    params: p,
                    band,
                    kv: kv_read,
                });
                if let Some((tmp_byte, bytes)) = attn_scratch_copy {
                    schedule.push(Step::BufferCopy {
                        src_byte_off: tmp_byte,
                        dst_byte_off: out_byte,
                        bytes,
                    });
                }
                let ak = attention_kernel(&dev.device, kv_read);
                let u = emit_uniform(std::mem::size_of::<AttentionParams>());
                let split_rows = batch.saturating_mul(heads);
                let parts_bytes = attention_route::attention_parts_bytes_for_grid(split_rows, hd_v);
                let parts = dev.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("mahbot-rlx-wgpu attention decode partials"),
                    size: parts_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let bg = bind_arena_window_parts(&dev.device, ak, &arena, base, size, &u, &parts);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::Rope {
                head_dim,
                n_rot,
                style,
            } => {
                if let Some(g) = norm_rope.get(&node.id) {
                    let split = g.split.as_ref();
                    let mut win_ids: Vec<NodeId> = Vec::with_capacity(g.members.len() * 3 + 3);
                    for m in &g.members {
                        win_ids.extend([m.rope, m.gamma, m.beta]);
                    }
                    match split {
                        Some(s) => {
                            win_ids.push(s.src);
                            win_ids.extend(s.copy.map(|(p, _, _)| p));
                        }
                        None => win_ids.extend(g.members.iter().map(|m| m.input)),
                    }
                    win_ids.extend([g.cos, g.sin]);
                    let (base, size, offs) = window_offsets(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &win_ids,
                        &win_ids,
                    );
                    let off_of = |id: NodeId| -> u32 {
                        let i = win_ids
                            .iter()
                            .position(|w| *w == id)
                            .expect("norm_rope operand resolved");
                        offs[i]
                    };
                    let a = &g.members[0];
                    let b = g.members.get(1);
                    let src_off = split.map_or(0, |s| off_of(s.src));
                    let in_a = split.map_or_else(|| off_of(a.input), |s| src_off + s.starts[0]);
                    let in_b = match (b, split) {
                        (Some(_), Some(s)) => src_off + s.starts[1],
                        (Some(m), None) => off_of(m.input),
                        (None, _) => 0,
                    };
                    let (copy_in, copy_out, copy_len) = match split.and_then(|s| s.copy) {
                        Some((piece, start, len)) => (src_off + start, off_of(piece), len),
                        None => (0, 0, 0),
                    };
                    let p = NormRopeParams {
                        seq: g.seq,
                        heads_a: a.heads,
                        heads_b: b.map_or(0, |m| m.heads),
                        inner: g.inner,
                        cos_row_stride: g.cos_row_stride,
                        eps_bits: g.eps_bits,
                        copy_in,
                        copy_out,
                        copy_len,
                        in_a,
                        out_a: off_of(a.rope),
                        gamma_a: off_of(a.gamma),
                        beta_a: off_of(a.beta),
                        in_b,
                        out_b: b.map_or(0, |m| off_of(m.rope)),
                        gamma_b: b.map_or(0, |m| off_of(m.gamma)),
                        beta_b: b.map_or(0, |m| off_of(m.beta)),
                        cos_off: off_of(g.cos),
                        sin_off: off_of(g.sin),
                    };
                    schedule.push(Step::NormRope { params: p });
                    // Every written slot must be inside the bind window; a destination the resolve staged is copied
                    // back to its own.
                    let mut written: Vec<(NodeId, u32)> =
                        g.members.iter().map(|m| (m.rope, off_of(m.rope))).collect();
                    if let Some((piece, _, _)) = split.and_then(|s| s.copy) {
                        written.push((piece, off_of(piece)));
                    }
                    schedule.extend(write_backs(&arena, base, size, &written));
                    let nrk = norm_rope_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<NormRopeParams>());
                    let bg = bind_arena_window(&dev.device, nrk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                    continue;
                }
                let x_id = node.inputs[0];
                let cos_id = node.inputs[1];
                let sin_id = node.inputs[2];
                let x_shape = graph.node(x_id).shape.dims();
                let last = x_shape.last().map(|d| d.unwrap_static()).unwrap_or(0);
                if !last.is_multiple_of(*head_dim) {
                    panic!(
                        "mahbot-rlx-wgpu Rope: last_dim ({last}) must be a multiple \
                            of head_dim ({head_dim})"
                    );
                }
                if head_dim % 2 != 0 {
                    panic!("mahbot-rlx-wgpu Rope: head_dim must be even");
                }
                let total: u32 = x_shape.iter().map(|d| d.unwrap_static() as u32).product();
                let seq = x_shape[x_shape.len() - 2].unwrap_static() as u32;
                // PLAN L1: derive batch from total / seq / last_dim (= product of leading dims). `seq_stride`
                // stays at full seq for buffer offset math;
                let batch = total / (seq * last as u32).max(1);
                let cos_is_param = tensor_is_graph_param(&graph, &param_offsets, cos_id);
                let cos_bytes = arena.len_of(cos_id) as u64;
                let rope_win: Vec<NodeId> = if cos_is_param && cos_bytes > arena_stage_cap() {
                    vec![cos_id, sin_id, node.id, x_id]
                } else {
                    vec![node.id, x_id, cos_id, sin_id]
                };
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &rope_win,
                );
                if !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    x_id,
                    &mut base,
                    &mut size,
                );
                let cos_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    cos_id,
                    &mut base,
                    &mut size,
                );
                let sin_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    sin_id,
                    &mut base,
                    &mut size,
                );
                let p = RopeParams {
                    n_total: total,
                    seq,
                    head_dim: *head_dim as u32,
                    half: (*head_dim / 2) as u32,
                    in_off,
                    cos_off,
                    sin_off,
                    out_off: arena_local_off_elems(&arena, node.id, base),
                    last_dim: last as u32,
                    batch,
                    seq_stride: seq,
                    style: match style {
                        mahbot_rlx_ir::op::RopeStyle::NeoX => 0,
                        mahbot_rlx_ir::op::RopeStyle::GptJ => 1,
                    },
                    rot_half: (*n_rot / 2) as u32,
                    cos_row_stride: mahbot_rlx_ir::shape::rope_table_stride(
                        &graph.node(cos_id).shape,
                        *n_rot,
                    ) as u32,
                };
                schedule.push(Step::Rope { params: p });
                let rk = rope_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<RopeParams>());
                let bg = bind_arena_window(&dev.device, rk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::Expand { target_shape } => {
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.dims();
                let in_rank = in_shape.len();
                let rank = target_shape.len();
                if in_rank > rank {
                    panic!(
                        "mahbot-rlx-wgpu Expand: rank mismatch \
                            (in_rank={in_rank}, target_rank={rank})"
                    );
                }
                let pad = rank.saturating_sub(in_rank);
                let out_dims: Vec<u32> = target_shape.iter().map(|&d| d as u32).collect();
                let in_dims: Vec<u32> = (0..rank)
                    .map(|i| {
                        if i < pad {
                            1
                        } else {
                            in_shape[i - pad].unwrap_static() as u32
                        }
                    })
                    .collect();
                // Prefer GPU Expand with shard-local staging over ExpandHost on Metal (unsharded): Host there —
                // and whenever `RLX_WGPU_EXPAND_HOST=1`. ...but COMPLEX NEVER HOSTS, here too.
                let complex_expand =
                    node.shape.dtype().is_complex() || graph.node(in_id).shape.dtype().is_complex();
                let force_expand_host = !complex_expand
                    && (wgpu_prefer_structure_host(&arena)
                        || mahbot_rlx_ir::env::flag("RLX_WGPU_EXPAND_HOST"));
                if force_expand_host {
                    schedule.push(Step::ExpandHost {
                        in_byte_off: arena.offset(in_id),
                        out_byte_off: arena.offset(node.id),
                        in_dims,
                        out_dims,
                        param_operand: crate::buffer::is_parameter_storage(&graph, in_id),
                    });
                    continue;
                }
                // Complex tensors pack `lanes` contiguous f32 per element (C64=2 [re,im], C128=4 df64). The expand
                // kernel copies one f32 per "element", so append an innermost lane axis (in==out, never a
                // broadcast) — each thread then copies a whole complex element's lanes as a contiguous group
                // instead of shattering the [re,im] pairing. lanes=1 for real/int ⇒ strict no-op (axis is elided).
                let lanes: u32 = match node.shape.dtype() {
                    mahbot_rlx_ir::DType::C64 => 2,
                    mahbot_rlx_ir::DType::C128 => 4,
                    _ => 1,
                };
                let (rank, out_dims, in_dims) = if lanes > 1 {
                    let mut od = out_dims;
                    let mut idm = in_dims;
                    od.push(lanes);
                    idm.push(lanes);
                    (rank + 1, od, idm)
                } else {
                    (rank, out_dims, in_dims)
                };
                // Cumulative input strides (row-major). When the input dim is 1 but target dim > 1, that axis
                // broadcasts → stride = 0.
                let mut in_strides_row = vec![1u32; rank];
                for i in (0..rank.saturating_sub(1)).rev() {
                    in_strides_row[i] = in_strides_row[i + 1] * in_dims[i + 1];
                }
                let strides_for_out: Vec<u32> = (0..rank)
                    .map(|i| {
                        if in_dims[i] == 1 && out_dims[i] != 1 {
                            0
                        } else {
                            in_strides_row[i]
                        }
                    })
                    .collect();
                let mut meta_data: Vec<u32> = Vec::with_capacity(rank * 2);
                meta_data.extend_from_slice(&out_dims);
                meta_data.extend_from_slice(&strides_for_out);
                let meta_buf = dev.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("mahbot-rlx-wgpu expand meta"),
                    size: (meta_data.len() * 4).max(4) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                dev.queue
                    .write_buffer(&meta_buf, 0, bytemuck::cast_slice(&meta_data));
                let bucket_outermost = if in_dims[0] == out_dims[0] {
                    1u32
                } else {
                    0u32
                };
                let exp_ids = [node.id, in_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let exp_fits = arena_span_bytes(&arena, &exp_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &exp_ids,
                );
                if !exp_fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let out_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                let in_off = if arena_tensor_in_window(&arena, in_id, base, size) {
                    arena_local_off_elems(&arena, in_id, base)
                } else {
                    in_off
                };
                let out_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                    arena_local_off_elems(&arena, node.id, base)
                } else {
                    out_off
                };
                let p = ExpandParams {
                    rank: rank as u32,
                    out_total: elems * lanes,
                    in_off,
                    out_off,
                    bucket_outermost,
                    out_dim_0: out_dims[0],
                    _p2: 0,
                    _p3: 0,
                };
                schedule.push(Step::Expand { params: p });
                // Do NOT mark Expand as run-once: planner lifetimes often reuse Expand outputs as activation
                // scratch.
                let ek = expand_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<ExpandParams>());
                let bg = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mahbot-rlx-wgpu expand bg"),
                    layout: &ek.bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: arena_bind_buf(&arena, base).0,
                                offset: arena_bind_buf(&arena, base).1,
                                size: {
                                    let (b, l) = arena_bind_buf(&arena, base);
                                    aligned_bind_size(size, l, b.size())
                                },
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: u.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: meta_buf.as_entire_binding(),
                        },
                    ],
                });
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::Gather { axis } => {
                let table_id = node.inputs[0];
                let idx_fold = gather_index_bias.get(&node.id);
                let idx_id = idx_fold.map_or(node.inputs[1], |p| p.idx);
                let idx_bias = idx_fold.map_or(0.0, |p| p.bias);
                let table_is_param = tensor_is_graph_param(&graph, &param_offsets, table_id);
                let table_bytes = arena.len_of(table_id) as u64;
                // Split-binding path: on >4 GiB arenas the embedding output and its index can lie more than one ≤4
                // GiB binding window away from the (multi-GiB) table. A single arena binding then can't cover both
                // — the kernel writes the output OUTSIDE the bound window (the write is dropped/clamped) and
                // idx-staging would even overwrite part of the table.
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                // `RLX_WGPU_GATHER_SPLIT` forces the >4 GiB split-binding path on a small table so it's testable
                // (mirrors `RLX_WGPU_CONCAT_HOST`).
                let gather_needs_split = *axis == 0
                    && (arena.is_sharded()
                        || mahbot_rlx_ir::env::flag("RLX_WGPU_GATHER_SPLIT")
                        || (arena_whole_arena_bind(&arena, max_binding).is_none()
                            && arena_span_bytes(&arena, &[table_id, idx_id, node.id])
                                > max_binding));
                if gather_needs_split {
                    let table_shape = graph.node(table_id).shape.dims();
                    let idx_shape = graph.node(idx_id).shape.dims();
                    let vocab = table_shape[0].unwrap_static() as u32;
                    let dim: u32 = table_shape[1..]
                        .iter()
                        .map(|d| d.unwrap_static() as u32)
                        .product::<u32>()
                        .max(1);
                    let n_idx: u32 = idx_shape.iter().map(|d| d.unwrap_static() as u32).product();
                    let table_w = arena.len_of(table_id) as u64;
                    assert!(
                        table_w <= max_binding,
                        "mahbot-rlx-wgpu gather_split: embedding table {table_w} bytes exceeds \
                         max_storage_buffer_binding_size {max_binding}"
                    );
                    let lanes: u32 = match node.shape.dtype() {
                        mahbot_rlx_ir::DType::C64 => 2,
                        mahbot_rlx_ir::DType::C128 => 4,
                        _ => 1,
                    };
                    schedule.push(Step::GatherSplit {
                        n_out: elems * lanes,
                        n_idx,
                        dim: dim * lanes,
                        vocab,
                        idx_bias,
                        table_byte_off: arena.offset(table_id) as u64,
                        idx_byte_off: arena.offset(idx_id) as u64,
                        out_byte_off: arena.offset(node.id) as u64,
                    });
                    continue;
                }
                let lanes: u32 = match node.shape.dtype() {
                    mahbot_rlx_ir::DType::C64 => 2,
                    mahbot_rlx_ir::DType::C128 => 4,
                    _ => 1,
                };
                let gather_win: Vec<NodeId> = if table_is_param && table_bytes > arena_stage_cap() {
                    vec![table_id, node.id, idx_id]
                } else {
                    vec![node.id, idx_id, table_id]
                };
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, table_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &gather_win,
                );
                if !table_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = if table_anchor && arena_tensor_in_window(&arena, table_id, base, size)
                {
                    arena_local_off_elems(&arena, table_id, base)
                } else {
                    arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        table_id,
                        &mut base,
                        &mut size,
                    )
                };
                let idx_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    idx_id,
                    &mut base,
                    &mut size,
                );
                let out_off = arena_local_off_elems(&arena, node.id, base);
                if *axis == 0 {
                    let table_shape = graph.node(table_id).shape.dims();
                    let idx_shape = graph.node(idx_id).shape.dims();
                    let vocab = table_shape[0].unwrap_static() as u32;
                    let dim: u32 = table_shape[1..]
                        .iter()
                        .map(|d| d.unwrap_static() as u32)
                        .product::<u32>()
                        .max(1);
                    let n_idx: u32 = idx_shape.iter().map(|d| d.unwrap_static() as u32).product();
                    let p = GatherParams {
                        n_out: elems * lanes,
                        n_idx,
                        dim: dim * lanes,
                        vocab,
                        in_off,
                        idx_off,
                        out_off,
                        idx_bias,
                    };
                    schedule.push(Step::Gather { params: p });
                    let gk = gather_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<GatherParams>());
                    let bg = bind_arena_window(&dev.device, gk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                } else {
                    let table_shape = graph.node(table_id).shape.dims();
                    let idx_shape = graph.node(idx_id).shape.dims();
                    let outer: u32 = table_shape[..*axis]
                        .iter()
                        .map(|d| d.unwrap_static() as u32)
                        .product::<u32>()
                        .max(1);
                    let trailing: u32 = table_shape[*axis + 1..]
                        .iter()
                        .map(|d| d.unwrap_static() as u32)
                        .product::<u32>()
                        .max(1);
                    let axis_dim = table_shape[*axis].unwrap_static() as u32;
                    let num_idx: u32 = idx_shape.iter().map(|d| d.unwrap_static() as u32).product();
                    let total = outer * num_idx * trailing;
                    let p = GatherAxisParams {
                        total: total * lanes,
                        outer,
                        axis_dim,
                        num_idx,
                        trailing: trailing * lanes,
                        table_off: in_off,
                        idx_off,
                        out_off,
                    };
                    schedule.push(Step::GatherAxis { params: p });
                    let gk = gather_axis_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<GatherAxisParams>());
                    let bg = bind_arena_window(&dev.device, gk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
            }

            Op::FusedMatMulBiasAct { activation } => {
                let a_id = node.inputs[0];
                let b_id = node.inputs[1];
                let bias_id = node.inputs[2];
                if !super::super::parked_operands_reachable(
                    &dev.device,
                    &arena,
                    &[node.id, a_id],
                    &[b_id, bias_id],
                ) {
                    schedule.push(host_op_step(&graph, node, &arena));
                    continue;
                }
                let a_shape = graph.node(a_id).shape.dims();
                let b_shape = graph.node(b_id).shape.dims();
                let out_shape = node.shape.dims();
                let (m, k, n) = if a_shape.len() == 2 && b_shape.len() == 2 && out_shape.len() == 2
                {
                    (
                        a_shape[0].unwrap_static() as u32,
                        a_shape[1].unwrap_static() as u32,
                        b_shape[1].unwrap_static() as u32,
                    )
                } else if a_shape.len() >= 2
                    && b_shape.len() == 2
                    && out_shape.len() == a_shape.len()
                {
                    let leading: usize = a_shape[..a_shape.len() - 2]
                        .iter()
                        .map(|d| d.unwrap_static())
                        .product();
                    let m_inner = a_shape[a_shape.len() - 2].unwrap_static();
                    let k_inner = a_shape[a_shape.len() - 1].unwrap_static();
                    let n_inner = b_shape[1].unwrap_static();
                    ((leading * m_inner) as u32, k_inner as u32, n_inner as u32)
                } else {
                    panic!(
                        "mahbot-rlx-wgpu FusedMatMulBiasAct: unsupported shapes \
                            a={a_shape:?} b={b_shape:?}"
                    );
                };
                let act_id = match activation {
                    None => 0xFFFFu32,
                    Some(a) => activation_op_id(*a),
                };
                let b_is_param = tensor_is_graph_param(&graph, &param_offsets, b_id);
                let b_bytes = arena.len_of(b_id) as u64;
                let mut compute_precision = derive_matmul_compute(
                    &dev.device,
                    &graph,
                    &coop_f16_vk_mirror_acts,
                    a_id,
                    b_id,
                    m,
                    k,
                    n,
                );
                if b_is_param
                    && b_bytes > arena_stage_cap()
                    && arena.param_fits_f16_mirror(b_id)
                    && !mahbot_rlx_ir::env::flag("RLX_WGPU_NO_F16_MIRROR")
                    && f16_mirror_needed(&dev.device, &arena, &[node.id, a_id, b_id])
                    // A genuine BF16 weight is stored f32 in the arena and must stay bit-exact — reading it from the
                    // f16 shadow would drop bf16's exponent range.
                    && !matches!(graph.node(b_id).shape.dtype(), mahbot_rlx_ir::DType::BF16)
                {
                    compute_precision = MatmulCompute::F16;
                }

                // Split-QKV pattern: matmul writes Q/K/V directly into 3 separate output buffers, eliminating the
                // 3 Narrow dispatches that would otherwise follow.
                let mqk_eligible = act_id == 0xFFFFu32
                    && matches!(
                        compute_precision,
                        MatmulCompute::F32 | MatmulCompute::CoopF32 | MatmulCompute::CoopF16Vk
                    );
                if mqk_eligible && let Some(&(q_id, k_id_n, v_id)) = qkv_split.get(&node.id) {
                    let head_width = n / 3;
                    let qkv_coop_f32_ok = b_is_param
                        && (!matches!(
                            crate::device::wgpu_device().map(|d| d.backend),
                            Some(wgpu::Backend::Metal)
                        ) || crate::kernels::coop_f32_metal_aligned(k, n));
                    // The dispatch's own resolution for this `n`, so a refusal falls back to the f32 split instead of
                    // binding a variant the dispatch did not take.
                    let qkv_f16_vk = match compute_precision {
                        MatmulCompute::CoopF16Vk => {
                            matmul_qkv_coop_f16_vk_active_kernel(&dev.device, n)
                        }
                        _ => None,
                    };
                    let qkv_kind = match compute_precision {
                        MatmulCompute::CoopF16Vk if qkv_f16_vk.is_some() => {
                            MatmulQkvKind::CoopF16Vk
                        }
                        MatmulCompute::CoopF32
                            if qkv_coop_f32_ok
                                && crate::kernels::matmul_qkv_coop_f32_kernel(&dev.device)
                                    .is_some() =>
                        {
                            MatmulQkvKind::CoopF32
                        }
                        _ => MatmulQkvKind::F32,
                    };
                    if compute_precision == MatmulCompute::CoopF16Vk
                        && qkv_kind != MatmulQkvKind::CoopF16Vk
                    {
                        compute_precision = MatmulCompute::F32;
                    }
                    let b_in_arena = !matmul_b_from_f16(compute_precision, b_is_param);
                    let (mut base, mut size, param_anchor) = arena_matmul_bind_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        q_id,
                        a_id,
                        b_id,
                        b_in_arena,
                    );
                    let mut scratch = arena.scratch_off as u64;
                    if param_anchor {
                        arena_ensure_scratch_for_window(&arena, &mut scratch, base, size);
                    }
                    if b_is_param && b_bytes > arena_stage_cap() && b_in_arena {
                        let _ = arena.offset(b_id);
                    }
                    let a_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        a_id,
                        &mut base,
                        &mut size,
                    );
                    let q_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        q_id,
                        &mut base,
                        &mut size,
                    );
                    let k_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        k_id_n,
                        &mut base,
                        &mut size,
                    );
                    let v_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        v_id,
                        &mut base,
                        &mut size,
                    );
                    let bias_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        bias_id,
                        &mut base,
                        &mut size,
                    );
                    let b_off_f32 = if !b_in_arena {
                        (arena.offset(b_id) / 4) as u32
                    } else if b_is_param
                        && b_bytes > arena_stage_cap()
                        && arena_tensor_in_window(&arena, b_id, base, size)
                    {
                        arena_local_off_elems(&arena, b_id, base)
                    } else {
                        arena_off_in_bind_window(
                            &graph,
                            &param_offsets,
                            &dev.device,
                            &arena,
                            &mut schedule,
                            &mut scratch,
                            b_id,
                            &mut base,
                            &mut size,
                        )
                    };
                    let b_off_global = (arena.offset(b_id) / 4) as u32;
                    maybe_push_coop_f16_vk_casts(
                        &graph,
                        a_id,
                        b_id,
                        &coop_f16_vk_mirror_acts,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut uniforms,
                        &mut bind_groups,
                        &mm_cast,
                        compute_precision,
                        m,
                        k,
                        1,
                        n,
                    );
                    let p = MatmulQkvParams {
                        m,
                        k,
                        n,
                        a_off,
                        b_off: if qkv_kind == MatmulQkvKind::CoopF16Vk {
                            b_off_global
                        } else {
                            b_off_f32
                        },
                        q_off,
                        k_off,
                        v_off,
                        head_width,
                        has_bias: 1,
                        bias_off,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                        _p3: 0,
                        _p4: 0,
                    };
                    schedule.push(Step::MatmulQkv {
                        params: p,
                        kind: qkv_kind,
                    });
                    register_coop_f16_vk_b_param(
                        &mut coop_f16_b_param,
                        &param_offsets,
                        b_id,
                        p.b_off,
                        compute_precision,
                    );
                    let u = emit_uniform(std::mem::size_of::<MatmulQkvParams>());
                    let bg = match qkv_kind {
                        MatmulQkvKind::CoopF16Vk => {
                            let mqk = qkv_f16_vk
                                .expect("coop f16 matmul_qkv kernel: admitted by qkv_kind above");
                            let (bg, b_off_adj, a_off_f16) =
                                build_matmul_qkv_coop_f16_vk_bind_group(
                                    &dev.device,
                                    mqk,
                                    &arena,
                                    base,
                                    size,
                                    &u,
                                    k,
                                    n,
                                    p.b_off,
                                    (arena.offset(a_id) as u64 / 4, m as u64 * k as u64),
                                );
                            if let Some(Step::MatmulQkv { params, .. }) = schedule.last_mut() {
                                params.b_off = b_off_adj;
                                // A's offset in the f16 window (`a_off` stays the f32 window's, for the wide f32 fallback).
                                params._p0 = a_off_f16;
                            }
                            bg
                        }
                        MatmulQkvKind::CoopF32 => bind_arena_window(
                            &dev.device,
                            matmul_qkv_coop_f32_kernel(&dev.device)
                                .expect("coop f32 matmul_qkv kernel: admitted by qkv_kind above"),
                            &arena,
                            base,
                            size,
                            &u,
                        ),
                        MatmulQkvKind::F32 => bind_arena_window(
                            &dev.device,
                            matmul_qkv_kernel(&dev.device),
                            &arena,
                            base,
                            size,
                            &u,
                        ),
                    };
                    uniforms.push(u);
                    bind_groups.push(bg);
                    if qkv_kind == MatmulQkvKind::CoopF16Vk {
                        coop_f16_vk_wide_bind_groups.insert(
                            schedule.len() - 1,
                            bind_arena_window(
                                &dev.device,
                                matmul_qkv_kernel(&dev.device),
                                &arena,
                                base,
                                size,
                                &uniforms[uniforms.len() - 1],
                            ),
                        );
                    }
                } else {
                    let b_in_arena = !matmul_b_from_f16(compute_precision, b_is_param);
                    let (mut base, mut size, param_anchor) = arena_matmul_bind_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        node.id,
                        a_id,
                        b_id,
                        b_in_arena,
                    );
                    let mut scratch = arena.scratch_off as u64;
                    if param_anchor {
                        arena_ensure_scratch_for_window(&arena, &mut scratch, base, size);
                    }
                    if b_is_param && b_bytes > arena_stage_cap() && b_in_arena {
                        let _ = arena.offset(b_id);
                    }
                    let a_off_f32 = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        a_id,
                        &mut base,
                        &mut size,
                    );
                    let a_at = base;
                    let b_off_f32 = if !b_in_arena {
                        (arena.offset(b_id) / 4) as u32
                    } else if b_is_param
                        && b_bytes > arena_stage_cap()
                        && arena_tensor_in_window(&arena, b_id, base, size)
                    {
                        arena_local_off_elems(&arena, b_id, base)
                    } else {
                        arena_off_in_bind_window(
                            &graph,
                            &param_offsets,
                            &dev.device,
                            &arena,
                            &mut schedule,
                            &mut scratch,
                            b_id,
                            &mut base,
                            &mut size,
                        )
                    };
                    let b_at = base;
                    let bias_off_f32 = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        bias_id,
                        &mut base,
                        &mut size,
                    );
                    let a_off_f32 = rebase_window_off_f32(a_off_f32, a_at, base);
                    let b_off_f32 = if b_in_arena {
                        rebase_window_off_f32(b_off_f32, b_at, base)
                    } else {
                        b_off_f32
                    };
                    let b_off_global = (arena.offset(b_id) / 4) as u32;
                    let b_off_bind = if b_is_param
                        && matches!(
                            compute_precision,
                            MatmulCompute::Coop16 | MatmulCompute::CoopF16Vk | MatmulCompute::F16
                        ) {
                        b_off_global
                    } else {
                        b_off_f32
                    };
                    maybe_push_coop_f16_vk_casts(
                        &graph,
                        a_id,
                        b_id,
                        &coop_f16_vk_mirror_acts,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut uniforms,
                        &mut bind_groups,
                        &mm_cast,
                        compute_precision,
                        m,
                        k,
                        1,
                        n,
                    );
                    schedule.push(Step::Matmul {
                        m,
                        k,
                        n,
                        n_geometry: 0,
                        batch: 1,
                        a_batch_stride: 0,
                        b_batch_stride: 0,
                        c_batch_stride: 0,
                        a_off_f32,
                        b_off_f32,
                        c_off_f32: arena_local_off_elems(&arena, node.id, base),
                        has_bias: 1,
                        bias_off_f32,
                        act_id,
                        b_is_param,
                        from_conv1x1: false,
                        compute_precision,
                    });
                    register_coop_f16_vk_b_param(
                        &mut coop_f16_b_param,
                        &param_offsets,
                        b_id,
                        b_off_bind,
                        compute_precision,
                    );
                    let u = emit_uniform(std::mem::size_of::<MatmulParams>());
                    let a_f16 = (arena.offset(a_id) as u64 / 4, m as u64 * k as u64);
                    let mut a_off_f16 = 0u32;
                    let (bg, b_off_adj) = build_matmul_bind_group(
                        &dev.device,
                        mm_k,
                        mm_w,
                        &mm_f16w,
                        mm_bf16w,
                        &mm_f16c,
                        &mm_coop,
                        &mm_coop_f32,
                        None,
                        &arena,
                        base,
                        size,
                        &u,
                        b_is_param,
                        compute_precision,
                        k,
                        n,
                        1,
                        b_off_bind,
                        0,
                        a_f16,
                        &mut a_off_f16,
                    );
                    if let Some(Step::Matmul { b_off_f32, .. }) = schedule.last_mut() {
                        *b_off_f32 = b_off_adj;
                    }
                    uniforms.push(u);
                    bind_groups.push(bg);
                    if compute_precision == MatmulCompute::CoopF16Vk {
                        coop_f16_vk_a_off.insert(schedule.len() - 1, a_off_f16);
                        coop_f16_vk_wide_bind_groups.insert(
                            schedule.len() - 1,
                            bind_arena_window(
                                &dev.device,
                                mm_w_active_compile,
                                &arena,
                                base,
                                size,
                                &uniforms[uniforms.len() - 1],
                            ),
                        );
                    }
                }
            }

            Op::DotGeneral { .. } => {
                panic!(
                    "mahbot-rlx-wgpu DotGeneral: leaked past unfusion pass — \
                        check unfuse.rs::expand_dot_general for missing patterns"
                );
            }

            Op::Sample {
                top_k,
                top_p,
                temperature,
                seed,
            } => {
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.dims();
                let inner = in_shape[in_shape.len() - 1].unwrap_static() as u32;
                let total: u32 = in_shape.iter().map(|d| d.unwrap_static() as u32).product();
                let outer = total / inner.max(1);
                let is_greedy = mahbot_rlx_ir::sample_is_greedy(*top_k, *temperature);
                // Reached only when the whole arena binds at base zero: this arm indexes the arena with absolute
                // offsets (logits, scratch, output) but binds only its output window, so `should_host_at_ceiling`
                // has already routed the op to the host route otherwise.
                if is_greedy {
                    let p = ArgmaxParams {
                        outer,
                        inner,
                        in_off: arena_local_off_elems(&arena, in_id, 0),
                        out_off: (arena.offset(node.id) / 4) as u32,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                        _p3: 0,
                    };
                    schedule.push(Step::Argmax { params: p });
                    let amk = argmax_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<ArgmaxParams>());
                    let bg = bind_op_output_window(&dev.device, amk, &arena, node.id, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                } else {
                    let p = SampleParams {
                        outer,
                        inner,
                        in_off: arena_local_off_elems(&arena, in_id, 0),
                        out_off: (arena.offset(node.id) / 4) as u32,
                        top_k: *top_k as u32,
                        top_p_bits: top_p.to_bits(),
                        temp_bits: temperature.to_bits(),
                        seed_lo: *seed as u32,
                        seed_hi: (*seed >> 32) as u32,
                        scratch_off: (arena.scratch_off / 4) as u32,
                        _p1: 0,
                        _p2: 0,
                    };
                    schedule.push(Step::Sample { params: p });
                    let sk = sample_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<SampleParams>());
                    let bg = bind_op_output_window(&dev.device, sk, &arena, node.id, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
            }

            Op::Pool {
                kind,
                kernel_size,
                stride,
                padding,
            } => {
                let in_shape = graph.node(node.inputs[0]).shape.dims();
                let out_shape = node.shape.dims();
                let op_id: u32 = match kind {
                    ReduceOp::Sum => 0,
                    ReduceOp::Mean => 1,
                    ReduceOp::Max => 2,
                    ReduceOp::Min => 3,
                    ReduceOp::Prod => 4,
                };
                match (kernel_size.len(), in_shape.len(), out_shape.len()) {
                    (1, 3, 3) => {
                        let p = Pool1dParams {
                            n: in_shape[0].unwrap_static() as u32,
                            c: in_shape[1].unwrap_static() as u32,
                            l: in_shape[2].unwrap_static() as u32,
                            l_out: out_shape[2].unwrap_static() as u32,
                            kl: kernel_size[0] as u32,
                            sl: stride.first().copied().unwrap_or(1) as u32,
                            pl: padding.first().copied().unwrap_or(0) as u32,
                            op: op_id,
                            in_off: (arena.offset(node.inputs[0]) / 4) as u32,
                            out_off: (arena.offset(node.id) / 4) as u32,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                            _p3: 0,
                            _p4: 0,
                            _p5: 0,
                        };
                        schedule.push(Step::Pool1d { params: p });
                        let pk = pool1d_kernel(&dev.device);
                        let u = emit_uniform(std::mem::size_of::<Pool1dParams>());
                        let bg = bind_op_output_window(&dev.device, pk, &arena, node.id, &u);
                        uniforms.push(u);
                        bind_groups.push(bg);
                    }
                    (2, 4, 4) => {
                        let p = Pool2dParams {
                            n: in_shape[0].unwrap_static() as u32,
                            c: in_shape[1].unwrap_static() as u32,
                            h: in_shape[2].unwrap_static() as u32,
                            w: in_shape[3].unwrap_static() as u32,
                            h_out: out_shape[2].unwrap_static() as u32,
                            w_out: out_shape[3].unwrap_static() as u32,
                            kh: kernel_size[0] as u32,
                            kw: kernel_size[1] as u32,
                            sh: stride.first().copied().unwrap_or(1) as u32,
                            sw: stride.get(1).copied().unwrap_or(1) as u32,
                            ph: padding.first().copied().unwrap_or(0) as u32,
                            pw: padding.get(1).copied().unwrap_or(0) as u32,
                            op: op_id,
                            in_off: (arena.offset(node.inputs[0]) / 4) as u32,
                            out_off: (arena.offset(node.id) / 4) as u32,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        };
                        schedule.push(Step::Pool2d { params: p });
                        let pk = pool2d_kernel(&dev.device);
                        let u = emit_uniform(std::mem::size_of::<Pool2dParams>());
                        let bg = bind_op_output_window(&dev.device, pk, &arena, node.id, &u);
                        uniforms.push(u);
                        bind_groups.push(bg);
                    }
                    (3, 5, 5) => {
                        let p = Pool3dParams {
                            n: in_shape[0].unwrap_static() as u32,
                            c: in_shape[1].unwrap_static() as u32,
                            d: in_shape[2].unwrap_static() as u32,
                            h: in_shape[3].unwrap_static() as u32,
                            w: in_shape[4].unwrap_static() as u32,
                            d_out: out_shape[2].unwrap_static() as u32,
                            h_out: out_shape[3].unwrap_static() as u32,
                            w_out: out_shape[4].unwrap_static() as u32,
                            kd: kernel_size[0] as u32,
                            kh: kernel_size[1] as u32,
                            kw: kernel_size[2] as u32,
                            sd: stride.first().copied().unwrap_or(1) as u32,
                            sh: stride.get(1).copied().unwrap_or(1) as u32,
                            sw: stride.get(2).copied().unwrap_or(1) as u32,
                            pd: padding.first().copied().unwrap_or(0) as u32,
                            ph: padding.get(1).copied().unwrap_or(0) as u32,
                            pw: padding.get(2).copied().unwrap_or(0) as u32,
                            op: op_id,
                            in_off: (arena.offset(node.inputs[0]) / 4) as u32,
                            out_off: (arena.offset(node.id) / 4) as u32,
                            _p0: 0,
                            _p1: 0,
                        };
                        schedule.push(Step::Pool3d { params: p });
                        let pk = pool3d_kernel(&dev.device);
                        let u = emit_uniform(std::mem::size_of::<Pool3dParams>());
                        let bg = bind_op_output_window(&dev.device, pk, &arena, node.id, &u);
                        uniforms.push(u);
                        bind_groups.push(bg);
                    }
                    (k, n, m) => panic!(
                        "mahbot-rlx-wgpu Pool: kernel-rank {k} with input rank {n} / \
                         output rank {m} not supported (use 1D/2D/3D NCHW)"
                    ),
                }
            }

            Op::Conv {
                kernel_size,
                stride,
                padding,
                dilation,
                groups,
            } => {
                let in_id = node.inputs[0];
                let w_id = node.inputs[1];
                let win_ids = [node.id, in_id, w_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                arena_expand_bind_window(&arena, &win_ids, &mut base, &mut size, max_binding);
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let w_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    w_id,
                    &mut base,
                    &mut size,
                );
                let out_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                let in_shape = graph.node(in_id).shape.dims();
                let w_shape = graph.node(w_id).shape.dims();
                let out_shape = node.shape.dims();
                let s = |i: usize| stride.get(i).copied().unwrap_or(1) as u32;
                let p = |i: usize| padding.get(i).copied().unwrap_or(0) as u32;
                let d = |i: usize| dilation.get(i).copied().unwrap_or(1) as u32;
                match (
                    kernel_size.len(),
                    in_shape.len(),
                    w_shape.len(),
                    out_shape.len(),
                ) {
                    (1, 3, 3, 3) => {
                        let p1 = Conv1dParams {
                            n: in_shape[0].unwrap_static() as u32,
                            c_in: in_shape[1].unwrap_static() as u32,
                            c_out: out_shape[1].unwrap_static() as u32,
                            l: in_shape[2].unwrap_static() as u32,
                            l_out: out_shape[2].unwrap_static() as u32,
                            kl: kernel_size[0] as u32,
                            sl: s(0),
                            pl: p(0),
                            dl: d(0),
                            groups: *groups as u32,
                            in_off,
                            w_off,
                            out_off,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        };
                        schedule.push(Step::Conv1d { params: p1 });
                        let ck = conv1d_kernel(&dev.device);
                        let u = emit_uniform(std::mem::size_of::<Conv1dParams>());
                        let bg = bind_arena_window(&dev.device, ck, &arena, base, size, &u);
                        uniforms.push(u);
                        bind_groups.push(bg);
                    }
                    (2, 4, 4, 4) => {
                        let h_in = in_shape[2].unwrap_static() as u32;
                        let w_in = in_shape[3].unwrap_static() as u32;
                        // rlx lowers ONNX 1D convs as 2D NCHW with a unit H axis and the length in W (`[N,C,1,L]`, kernel
                        // `[k,1]`). The 2D conv kernel would run the k-tap kernel over the singleton H axis.
                        let one_d = h_in == 1
                            && w_in > 1
                            && kernel_size[0] > 1
                            && kernel_size.get(1).copied().unwrap_or(1) == 1;
                        let mirror_eligible = h_in == 1
                            && w_in > 1
                            && out_shape[2].unwrap_static() == 1
                            && kernel_size[0] == 1
                            && kernel_size.get(1).copied().unwrap_or(1) > 1
                            && p(0) == 0
                            && *groups == 1
                            && in_shape[0].unwrap_static() == 1;
                        let (h, w, h_out, w_out, kh, kw, sh, sw, ph, pw, dh, dw) = if one_d {
                            (
                                w_in,
                                1,
                                out_shape[3].unwrap_static() as u32,
                                1,
                                kernel_size[0] as u32,
                                1,
                                s(0),
                                1,
                                p(0),
                                0,
                                d(0),
                                1,
                            )
                        } else {
                            (
                                h_in,
                                w_in,
                                out_shape[2].unwrap_static() as u32,
                                out_shape[3].unwrap_static() as u32,
                                kernel_size[0] as u32,
                                kernel_size[1] as u32,
                                s(0),
                                s(1),
                                p(0),
                                p(1),
                                d(0),
                                d(1),
                            )
                        };
                        let mut p2 = Conv2dParams {
                            n: in_shape[0].unwrap_static() as u32,
                            c_in: in_shape[1].unwrap_static() as u32,
                            c_out: out_shape[1].unwrap_static() as u32,
                            h,
                            w,
                            h_out,
                            w_out,
                            kh,
                            kw,
                            sh,
                            sw,
                            ph,
                            pw,
                            dh,
                            dw,
                            groups: *groups as u32,
                            in_off,
                            w_off,
                            out_off,
                        };
                        if wgpu_prefer_conv_host(&arena) {
                            schedule.push(Step::Conv2dHost {
                                n: p2.n,
                                c_in: p2.c_in,
                                c_out: p2.c_out,
                                h: p2.h,
                                w: p2.w,
                                h_out: p2.h_out,
                                w_out: p2.w_out,
                                kh: p2.kh,
                                kw: p2.kw,
                                sh: p2.sh,
                                sw: p2.sw,
                                ph: p2.ph,
                                pw: p2.pw,
                                dh: p2.dh,
                                dw: p2.dw,
                                groups: p2.groups,
                                in_byte_off: arena.offset(in_id) as u64,
                                w_byte_off: arena.offset(w_id) as u64,
                                out_byte_off: arena.offset(node.id) as u64,
                            });
                        } else {
                            // Four accelerated conv paths, all under the one switch (`RLX_WGPU_CONV_IM2COL`, on by default): •
                            // im2col + GEMM: a GEMM-friendly shape (the floors below) materialized into the reserved scratch;
                            // needs the whole arena bound. • cooperative implicit GEMM: the same multiply with B gathered
                            // through the taps instead of a panel, on its own shape gate (and its own switch). • 1×1 pointwise
                            // GEMM: a `Step::Matmul` straight off the activation, no gather needed. • conv1d_tiled (the
                            // `one_d` shape's default, independent of the switch): register-blocked direct conv, drop-in for
                            // the direct one.
                            let accel = crate::backend::conv_routes_enabled();
                            let parked = crate::buffer::is_weight_off(arena.offset(w_id));
                            let spatial = (p2.h_out as u64) * (p2.w_out as u64);
                            let k_total = (p2.c_in as u64) * (p2.kh as u64) * (p2.kw as u64);
                            let images = (p2.n as u64).max(1);
                            let panel = ConvColPanel {
                                k_total,
                                images,
                                spatial,
                            };
                            let chunk_cols = panel.chunk_cols();
                            let chunk_bytes = panel.chunk_bytes();
                            let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                            let whole = arena_whole_arena_bind(&arena, max_binding);
                            // The cooperative implicit-GEMM conv: the direct entry's 32×32 f32 cooperative tile with B
                            // gathered through the conv's taps into workgroup memory, so the im2col panel is never
                            // materialised (`conv1d_implicit.wgsl`).
                            let implicit_shape = ConvImplicitShape {
                                c_in: p2.c_in as u64,
                                c_out: p2.c_out as u64,
                                kh: p2.kh as u64,
                                kw: p2.kw as u64,
                                h: p2.h as u64,
                                h_out: p2.h_out as u64,
                                sw: p2.sw as u64,
                                ph: p2.ph as u64,
                                groups: p2.groups as u64,
                                n: p2.n as u64,
                                spatial,
                            };
                            let implicit_class = implicit_shape.admits();
                            let use_implicit = accel
                                && implicit_class
                                && !parked
                                && whole.is_some()
                                && crate::backend::conv_implicit_live();
                            if implicit_class && !use_implicit {
                                conv1d_implicit_declines += 1;
                            }
                            // What a conv has to be for the route, all of it decided without reading the adapter: one group,
                            // real spatial taps, the shape floors `conv_im2col_panel` mirrors, and the panel's own admission
                            // ([`ConvColPanel::admitted`] — the hard col cap and the binding window the planner booked it
                            // under, from the planner's own `plan_arena_size` and `max_bind`), so the col reservation and the
                            // lowering agree on which convs the route could take, on this adapter or any other.
                            let im2col_candidate = accel
                                && p2.groups == 1
                                && (p2.kh as u64) * (p2.kw as u64) >= 2
                                && spatial >= im2col_min_spatial()
                                && k_total >= im2col_min_k()
                                && (p2.c_out as u64) >= im2col_min_cout()
                                && panel.admitted(plan_arena_size as u64, max_bind);
                            // …and the three terms the shapes alone do not settle, which keep a candidate conv on the
                            // direct/tiled route: a parked weight the route's raw word offset cannot address, a col panel past
                            // the tail reserved for it (the planner drops a panel that would push the arena over the binding
                            // limit), and an arena — tail included — that does not bind in one storage binding. The panel term
                            // is not a threshold: the tail holds the largest *chunk* `conv_im2col_scratch_bytes` books,
                            // 256-aligned, and every chunk of every conv is dispatched on it — at equality where the chunk is
                            // already aligned.
                            let use_im2col = im2col_candidate
                                && !use_implicit
                                && !parked
                                && chunk_bytes <= arena.scratch_bytes as u64
                                && whole.is_some();
                            if im2col_candidate && !use_im2col && !use_implicit {
                                im2col_fallbacks += 1;
                            }
                            // 1×1 conv: Admitted at its own frozen bar (`pointwise_admitted` — a 1×1 kernel's col *is* the
                            // activation) and the shared channel floor, capped so the step's own dispatch grid stays inside
                            // the per-dimension workgroup limit.
                            let pointwise = accel
                                && !parked
                                && p2.kh == 1
                                && p2.kw == 1
                                && p2.sh == 1
                                && p2.sw == 1
                                && p2.ph == 0
                                && p2.pw == 0
                                && p2.dh == 1
                                && p2.dw == 1
                                && p2.groups == 1
                                && p2.n == 1
                                && (p2.c_out as u64) >= im2col_min_cout()
                                && pointwise_admitted(k_total, spatial)
                                && spatial <= POINTWISE_MAX_SPATIAL;
                            // The relabel exists only to unlock the tiled route for a unit-height lift the im2col route does
                            // not take: it leaves `spatial` and `k_total` alone, so no other route's criterion moves. It must
                            // not run on a conv the implicit route took: the relabel moves the taps from slot 1 onto H, and
                            // that entry reads them along W.
                            let mirror = accel
                                && !parked
                                && !use_im2col
                                && !use_implicit
                                && mirror_eligible
                                && spatial >= conv_tiled_min_spatial()
                                && !mahbot_rlx_ir::env::flag("RLX_WGPU_NO_TILED_CONV");
                            if mirror {
                                // The relabel, in place: the length axis onto H and the taps/stride/padding/dilation from slot 1.
                                (p2.h, p2.w, p2.h_out, p2.w_out) =
                                    (w_in, 1, out_shape[3].unwrap_static() as u32, 1);
                                (p2.kh, p2.kw) = (kernel_size[1] as u32, 1);
                                (p2.sh, p2.sw) = (s(1), 1);
                                (p2.ph, p2.pw) = (p(1), 0);
                                (p2.dh, p2.dw) = (d(1), 1);
                            }
                            let use_tiled = mirror
                                || (!use_im2col
                                    && one_d
                                    && p2.kw == 1
                                    && p2.w == 1
                                    && p2.w_out == 1
                                    && p2.groups == 1
                                    && p2.n == 1
                                    && spatial >= conv_tiled_min_spatial()
                                    && !mahbot_rlx_ir::env::flag("RLX_WGPU_NO_TILED_CONV"));
                            if pointwise {
                                let (compute_precision, mm) = conv_gemm(
                                    &dev.device,
                                    mm_k,
                                    mm_coop_f32,
                                    p2.c_out,
                                    p2.c_in,
                                    spatial as u32,
                                );
                                schedule.push(Step::Matmul {
                                    m: p2.c_out,
                                    k: p2.c_in,
                                    n: spatial as u32,
                                    n_geometry: 0,
                                    batch: 1,
                                    a_batch_stride: p2.c_out.saturating_mul(p2.c_in),
                                    b_batch_stride: p2.c_in.saturating_mul(spatial as u32),
                                    c_batch_stride: p2.c_out.saturating_mul(spatial as u32),
                                    a_off_f32: w_off,
                                    b_off_f32: in_off,
                                    c_off_f32: out_off,
                                    has_bias: 0,
                                    bias_off_f32: 0,
                                    act_id: 0xFFFF,
                                    b_is_param: false,
                                    compute_precision,
                                    from_conv1x1: true,
                                });
                                let u_mm = emit_uniform(std::mem::size_of::<MatmulParams>());
                                let bg_mm =
                                    bind_arena_window(&dev.device, mm, &arena, base, size, &u_mm);
                                uniforms.push(u_mm);
                                bind_groups.push(bg_mm);
                            } else if use_implicit {
                                let (base_w, size_w) = whole.expect("whole-arena bind");
                                let im_params = Conv1dImplicitParams {
                                    c_in: p2.c_in,
                                    c_out: p2.c_out,
                                    k_total: k_total as u32,
                                    w: p2.w,
                                    out_len: spatial as u32,
                                    kw: p2.kw,
                                    dilation: p2.dw,
                                    pad: p2.pw,
                                    in_off: (arena.offset(in_id) / 4) as u32,
                                    w_off: (arena.offset(w_id) / 4) as u32,
                                    out_off: (arena.offset(node.id) / 4) as u32,
                                    _p0: 0,
                                    _p1: 0,
                                    _p2: 0,
                                    _p3: 0,
                                    _p4: 0,
                                };
                                schedule.push(Step::Conv1dImplicit { params: im_params });
                                let ck = conv1d_implicit_kernel(&dev.device)
                                    .expect("conv1d_implicit admission");
                                let u = emit_uniform(std::mem::size_of::<Conv1dImplicitParams>());
                                dev.queue
                                    .write_buffer(&u, 0, bytemuck::bytes_of(&im_params));
                                let bg =
                                    bind_arena_window(&dev.device, ck, &arena, base_w, size_w, &u);
                                uniforms.push(u);
                                bind_groups.push(bg);
                            } else if use_im2col {
                                let (base_w, size_w) = whole.expect("whole-arena bind");
                                let col_word_off = (arena.scratch_off / 4) as u32;
                                let m = p2.c_out;
                                let kk = k_total as u32;
                                let nn2 = spatial as u32;
                                let out_word_off = (arena.offset(node.id) / 4) as u32;
                                // GEMM: weight[c_out, K] @ col[K, cols] → out[c_out, s0..s0+cols], one image per z (NCHW). The
                                // weight is the same for every image, so its batch stride is zero: the pass reads it once per
                                // image from the same address, which is the L2 hit the second image of a pair gets.
                                let (compute_precision, mm) =
                                    conv_gemm(&dev.device, mm_k, mm_coop_f32, m, kk, nn2);
                                let mut s0: u64 = 0;
                                while s0 < spatial {
                                    let cols = chunk_cols.min(spatial - s0);
                                    let im_params = Im2Col2dParams {
                                        c_in: p2.c_in,
                                        h: p2.h,
                                        w: p2.w,
                                        h_out: p2.h_out,
                                        w_out: p2.w_out,
                                        kh: p2.kh,
                                        kw: p2.kw,
                                        sh: p2.sh,
                                        sw: p2.sw,
                                        ph: p2.ph,
                                        pw: p2.pw,
                                        dh: p2.dh,
                                        dw: p2.dw,
                                        in_off: (arena.offset(in_id) / 4) as u32,
                                        col_off: col_word_off,
                                        k_total: kk,
                                        cols: cols as u32,
                                        s0: s0 as u32,
                                        _p1: 0,
                                        _p2: 0,
                                    };
                                    schedule.push(Step::Im2ColGpu {
                                        params: im_params,
                                        images: images as u32,
                                    });
                                    let imk = im2col2d_kernel(&dev.device);
                                    let u_im = emit_uniform(std::mem::size_of::<Im2Col2dParams>());
                                    dev.queue.write_buffer(
                                        &u_im,
                                        0,
                                        bytemuck::bytes_of(&im_params),
                                    );
                                    let bg_im = bind_arena_window(
                                        &dev.device,
                                        imk,
                                        &arena,
                                        base_w,
                                        size_w,
                                        &u_im,
                                    );
                                    uniforms.push(u_im);
                                    bind_groups.push(bg_im);
                                    let cols32 = cols as u32;
                                    schedule.push(Step::Matmul {
                                        m,
                                        k: kk,
                                        n: cols32,
                                        n_geometry: nn2,
                                        batch: images as u32,
                                        a_batch_stride: 0,
                                        b_batch_stride: kk.saturating_mul(cols32),
                                        c_batch_stride: m.saturating_mul(nn2),
                                        a_off_f32: (arena.offset(w_id) / 4) as u32,
                                        b_off_f32: col_word_off,
                                        c_off_f32: out_word_off + s0 as u32,
                                        has_bias: 0,
                                        bias_off_f32: 0,
                                        act_id: 0xFFFF,
                                        b_is_param: false,
                                        from_conv1x1: false,
                                        compute_precision,
                                    });
                                    let u_mm = emit_uniform(std::mem::size_of::<MatmulParams>());
                                    let bg_mm = bind_arena_window(
                                        &dev.device,
                                        mm,
                                        &arena,
                                        base_w,
                                        size_w,
                                        &u_mm,
                                    );
                                    uniforms.push(u_mm);
                                    bind_groups.push(bg_mm);
                                    s0 += cols;
                                }
                            } else {
                                schedule.push(if use_tiled {
                                    Step::Conv2dTiled { params: p2 }
                                } else {
                                    Step::Conv2d { params: p2 }
                                });
                                let ck = if use_tiled {
                                    conv1d_tiled_kernel(&dev.device)
                                } else {
                                    conv2d_kernel(&dev.device)
                                };
                                let u = emit_uniform(std::mem::size_of::<Conv2dParams>());
                                let bg = bind_arena_window(&dev.device, ck, &arena, base, size, &u);
                                uniforms.push(u);
                                bind_groups.push(bg);
                            }
                        }
                    }
                    (3, 5, 5, 5) => {
                        let (bias_off, has_bias) = match node.inputs.get(2) {
                            Some(&b) => (
                                arena_off_in_bind_window(
                                    &graph,
                                    &param_offsets,
                                    &dev.device,
                                    &arena,
                                    &mut schedule,
                                    &mut scratch,
                                    b,
                                    &mut base,
                                    &mut size,
                                ),
                                1u32,
                            ),
                            None => (0u32, 0u32),
                        };
                        let p3 = Conv3dParams {
                            n: in_shape[0].unwrap_static() as u32,
                            c_in: in_shape[1].unwrap_static() as u32,
                            c_out: out_shape[1].unwrap_static() as u32,
                            d: in_shape[2].unwrap_static() as u32,
                            h: in_shape[3].unwrap_static() as u32,
                            w: in_shape[4].unwrap_static() as u32,
                            d_out: out_shape[2].unwrap_static() as u32,
                            h_out: out_shape[3].unwrap_static() as u32,
                            w_out: out_shape[4].unwrap_static() as u32,
                            kd: kernel_size[0] as u32,
                            kh: kernel_size[1] as u32,
                            kw: kernel_size[2] as u32,
                            sd: s(0),
                            sh: s(1),
                            sw: s(2),
                            pd: p(0),
                            ph: p(1),
                            pw: p(2),
                            dd: d(0),
                            dh: d(1),
                            dw: d(2),
                            groups: *groups as u32,
                            in_off,
                            w_off,
                            out_off,
                            bias_off,
                            has_bias,
                            act: 0,
                            alpha: 0,
                            split: 0,
                            half: 0,
                            res_max: 0,
                            res_off: 0,
                        };
                        schedule.push(Step::Conv3d { params: p3 });
                        let ck = conv3d_kernel(&dev.device);
                        let u = emit_uniform(std::mem::size_of::<Conv3dParams>());
                        let bg = bind_arena_window(&dev.device, ck, &arena, base, size, &u);
                        uniforms.push(u);
                        bind_groups.push(bg);
                    }
                    (k, ni, wi, mi) => panic!(
                        "mahbot-rlx-wgpu Conv: rank kernel={k} in={ni} weight={wi} out={mi} \
                         not supported (use 1D/2D/3D NCHW)"
                    ),
                }
            }

            Op::FusedConvBiasAct {
                kernel_size,
                stride,
                padding,
                dilation,
                groups,
                activation,
                has_residual,
            } if kernel_size.len() != 3 => {
                let in_id = node.inputs[0];
                let w_id = node.inputs[1];
                let bias_id = node.inputs[2];
                let res_id = if *has_residual {
                    Some(node.inputs[3])
                } else {
                    None
                };
                assert_eq!(
                    kernel_size.len(),
                    2,
                    "mahbot-rlx-wgpu FusedConvBiasAct: only 2D NCHW convs are fused"
                );

                let mut win_ids = vec![node.id, in_id, w_id, bias_id];
                if let Some(r) = res_id {
                    win_ids.push(r);
                }
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                arena_expand_bind_window(&arena, &win_ids, &mut base, &mut size, max_binding);
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let off = |id: mahbot_rlx_ir::NodeId,
                           base: &mut u64,
                           size: &mut u64,
                           schedule: &mut Vec<Step>,
                           scratch: &mut u64| {
                    arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        schedule,
                        scratch,
                        id,
                        base,
                        size,
                    )
                };
                let in_off = off(in_id, &mut base, &mut size, &mut schedule, &mut scratch);
                let w_off = off(w_id, &mut base, &mut size, &mut schedule, &mut scratch);
                let bias_off = off(bias_id, &mut base, &mut size, &mut schedule, &mut scratch);
                let residual_off = match res_id {
                    Some(r) => off(r, &mut base, &mut size, &mut schedule, &mut scratch),
                    None => 0,
                };
                let out_off = off(node.id, &mut base, &mut size, &mut schedule, &mut scratch);

                let in_shape = graph.node(in_id).shape.dims();
                let out_shape = node.shape.dims();
                let s = |i: usize| stride.get(i).copied().unwrap_or(1) as u32;
                let p = |i: usize| padding.get(i).copied().unwrap_or(0) as u32;
                let d = |i: usize| dilation.get(i).copied().unwrap_or(1) as u32;
                let act_id = match activation {
                    Some(a) => activation_op_id(*a),
                    None => 0xFFFF,
                };
                let params = FusedConvBiasActParams {
                    n: in_shape[0].unwrap_static() as u32,
                    c_in: in_shape[1].unwrap_static() as u32,
                    c_out: out_shape[1].unwrap_static() as u32,
                    h: in_shape[2].unwrap_static() as u32,
                    w: in_shape[3].unwrap_static() as u32,
                    h_out: out_shape[2].unwrap_static() as u32,
                    w_out: out_shape[3].unwrap_static() as u32,
                    kh: kernel_size[0] as u32,
                    kw: kernel_size[1] as u32,
                    sh: s(0),
                    sw: s(1),
                    ph: p(0),
                    pw: p(1),
                    dh: d(0),
                    dw: d(1),
                    groups: *groups as u32,
                    in_off,
                    w_off,
                    out_off,
                    has_bias: 1,
                    bias_off,
                    act_id,
                    has_residual: *has_residual as u32,
                    residual_off,
                };
                schedule.push(Step::FusedConvBiasAct { params });
                let k = fused_conv_bias_act_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<FusedConvBiasActParams>());
                let bg = bind_arena_window(&dev.device, k, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::Im2Col {
                kernel_size,
                stride,
                padding,
                dilation,
            } => {
                let x_shape = &graph.node(node.inputs[0]).shape;
                if kernel_size.len() != 2 || x_shape.rank() != 4 {
                    panic!("mahbot-rlx-wgpu Im2Col: 2D NCHW only");
                }
                let n = match x_shape.dim(0) {
                    mahbot_rlx_ir::shape::Dim::Static(v) => v as u32,
                    _ => 0,
                };
                let c_in = x_shape.dim(1).unwrap_static() as u32;
                let h = x_shape.dim(2).unwrap_static() as u32;
                let w = x_shape.dim(3).unwrap_static() as u32;
                let kh = kernel_size[0] as u32;
                let kw = kernel_size[1] as u32;
                let sh = stride.first().copied().unwrap_or(1) as u32;
                let sw = stride.get(1).copied().unwrap_or(1) as u32;
                let ph = padding.first().copied().unwrap_or(0) as u32;
                let pw = padding.get(1).copied().unwrap_or(0) as u32;
                let dh = dilation.first().copied().unwrap_or(1) as u32;
                let dw_dil = dilation.get(1).copied().unwrap_or(1) as u32;
                let h_out = mahbot_rlx_ir::shape::conv2d_spatial_output(
                    h as usize,
                    kh as usize,
                    sh as usize,
                    ph as usize,
                    dh as usize,
                ) as u32;
                let w_out = mahbot_rlx_ir::shape::conv2d_spatial_output(
                    w as usize,
                    kw as usize,
                    sw as usize,
                    pw as usize,
                    dw_dil as usize,
                ) as u32;
                schedule.push(Step::Im2ColHost {
                    x_byte_off: arena.offset(node.inputs[0]) as u32,
                    col_byte_off: arena.offset(node.id) as u32,
                    n,
                    c_in,
                    h,
                    w,
                    h_out,
                    w_out,
                    kh,
                    kw,
                    sh,
                    sw,
                    ph,
                    pw,
                    dh,
                    dw_dil,
                });
            }

            Op::Cumsum { axis, exclusive } => {
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.dims();
                let last = (in_shape.len() - 1) as i32;
                if *axis != -1 && *axis != last {
                    schedule.push(host_op_step(&graph, node, &arena));
                    continue;
                }
                let inner = in_shape[in_shape.len() - 1].unwrap_static() as u32;
                let total: u32 = in_shape.iter().map(|d| d.unwrap_static() as u32).product();
                let outer = total / inner.max(1);
                let p = CumsumParams {
                    outer,
                    inner,
                    in_off: (arena.offset(in_id) / 4) as u32,
                    out_off: (arena.offset(node.id) / 4) as u32,
                    exclusive: if *exclusive { 1 } else { 0 },
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::Cumsum { params: p });
                let ck2 = cumsum_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<CumsumParams>());
                let bg = bind_op_output_window(&dev.device, ck2, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::CumProd { axis, exclusive } | Op::CumMax { axis, exclusive } => {
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.dims();
                let last = (in_shape.len() - 1) as i32;
                if *axis != -1 && *axis != last {
                    schedule.push(host_op_step(&graph, node, &arena));
                    continue;
                }
                let inner = in_shape[in_shape.len() - 1].unwrap_static() as u32;
                let total: u32 = in_shape.iter().map(|d| d.unwrap_static() as u32).product();
                let outer = total / inner.max(1);
                let p = CumScanParams {
                    outer,
                    inner,
                    in_off: (arena.offset(in_id) / 4) as u32,
                    out_off: (arena.offset(node.id) / 4) as u32,
                    exclusive: if *exclusive { 1 } else { 0 },
                    is_max: matches!(node.op, Op::CumMax { .. }) as u32,
                    _p0: 0,
                    _p1: 0,
                };
                schedule.push(Step::CumScan { params: p });
                let ck2 = cum_scan_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<CumScanParams>());
                let bg = bind_op_output_window(&dev.device, ck2, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::Fft { inverse, norm, .. } => {
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.clone();
                let meta = mahbot_rlx_ir::fft::fft_meta(&in_shape);
                let dtype = in_shape.dtype();
                // The wgpu arena is f32-uniform (4 bytes/elem — see the Constant upload path). f64/c64 tensors get
                // half-sized slots and are silently truncated to garbage; the FFT-host fallback can't read them
                // back either.
                assert!(
                    matches!(dtype, mahbot_rlx_ir::DType::F32),
                    "mahbot-rlx-wgpu Op::Fft: only f32 is supported on the wgpu backend \
                     (the arena is f32-uniform); got {dtype:?}. Run f64/c64 FFT on CPU."
                );
                // A parameter operand parked in the separate weight buffer cannot be addressed here at all: No
                // in-tree graph feeds `Fft` a parameter — this is structural — so refuse loudly rather than leave
                // a route that would read the wrong buffer silently.
                assert!(
                    !any_parked_operand(&arena, node),
                    "mahbot-rlx-wgpu: REFUSED (parked FFT operand): Op::Fft reads {in_id:?} parked in the \
                     weight buffer ({}); its host step carries offsets that drop the parked tag. \
                     Avoid parking this operand, or move the graph to a backend that can address it.",
                    parked_operand_report(&arena)
                );
                assert!(
                    arena.size <= u32::MAX as usize,
                    "mahbot-rlx-wgpu: REFUSED (FFT arena too large): Op::Fft's host step carries 32-bit \
                     byte offsets and this arena is {} bytes, so its offsets would truncate. \
                     Shrink the arena, or run the transform on a backend that can address it.",
                    arena.size
                );
                schedule.push(Step::FftHost {
                    src_byte_off: arena.offset(in_id) as u32,
                    dst_byte_off: arena.offset(node.id) as u32,
                    outer: meta.outer as u32,
                    n_complex: meta.n_complex as u32,
                    inverse: *inverse,
                    norm_tag: norm.tag(),
                    dtype_tag: fft_dtype_tag(dtype),
                });
            }
            Op::FftQ {
                inverse,
                norm,
                scale,
            } => {
                // Host fallback. `Step::FftQHost` carries those byte offsets in `u32` and resolves no
                // weight-buffer tag, so it is the same class of geometry the `Op::Fft` arm above refuses: a
                // parameter parked in the weight buffer (its tag dropped by the cast) or an arena past the 32-bit
                // byte range (every offset truncated) reads and writes the wrong slots.
                let in_id = node.inputs[0];
                assert!(
                    !any_parked_operand(&arena, node) && arena.size <= u32::MAX as usize,
                    "mahbot-rlx-wgpu: REFUSED (FftQ geometry): Op::FftQ's only route carries 32-bit byte \
                     offsets and resolves no parked tag, so a parameter parked in the weight \
                     buffer or an arena over 2^32 bytes (arena {} B, parked={}) would read the \
                     wrong slots. Avoid parking this operand or shrink the arena.",
                    arena.size,
                    any_parked_operand(&arena, node)
                );
                let in_shape = graph.node(in_id).shape.clone();
                let meta = mahbot_rlx_ir::fft::fft_meta(&in_shape);
                schedule.push(Step::FftQHost {
                    src_byte_off: arena.offset(in_id) as u32,
                    dst_byte_off: arena.offset(node.id) as u32,
                    outer: meta.outer as u32,
                    n_complex: meta.n_complex as u32,
                    inverse: *inverse,
                    norm_tag: norm.tag(),
                    scale_tag: scale.tag(),
                });
            }
            Op::WelchPeaks { k, n_segments } => {
                let spec_shape = graph.node(node.inputs[0]).shape.clone();
                let meta = mahbot_rlx_ir::audio::welch_peaks_meta(&spec_shape, *k, *n_segments)
                    .unwrap_or_else(|e| panic!("Op::WelchPeaks: {e}"));
                let use_gpu = mahbot_rlx_ir::audio::welch_peaks_gpu_native_eligible(
                    &spec_shape,
                    *k,
                    *n_segments,
                )
                .unwrap_or(false);
                if use_gpu {
                    let p = WelchPeaksGpuParams {
                        spec_off: (arena.offset(node.inputs[0]) / 4) as u32,
                        dst_off: (arena.offset(node.id) / 4) as u32,
                        welch_batch: meta.welch_batch as u32,
                        n_fft: meta.n_fft as u32,
                        n_segments: meta.n_segments as u32,
                        k: meta.k as u32,
                        n_bins: meta.n_bins as u32,
                        _p0: 0,
                        _p1: 0,
                    };
                    schedule.push(Step::WelchPeaksGpu { params: p });
                    let wk = welch_peaks_gpu_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<WelchPeaksGpuParams>());
                    let bg = bind_op_output_window(&dev.device, wk, &arena, node.id, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                } else {
                    schedule.push(Step::WelchPeaksHost {
                        spec_byte_off: arena.offset(node.inputs[0]) as u32,
                        dst_byte_off: arena.offset(node.id) as u32,
                        welch_batch: meta.welch_batch as u32,
                        n_fft: meta.n_fft as u32,
                        n_segments: meta.n_segments as u32,
                        k: meta.k as u32,
                    });
                }
            }
            Op::LogMel => {
                let spec_shape = graph.node(node.inputs[0]).shape.clone();
                let filt_shape = graph.node(node.inputs[1]).shape.clone();
                let meta = mahbot_rlx_ir::audio::log_mel_meta(&spec_shape, &filt_shape)
                    .unwrap_or_else(|e| panic!("Op::LogMel: {e}"));
                schedule.push(Step::LogMelHost {
                    spec_byte_off: arena.offset(node.inputs[0]) as u32,
                    filt_byte_off: arena.offset(node.inputs[1]) as u32,
                    dst_byte_off: arena.offset(node.id) as u32,
                    outer: meta.outer as u32,
                    n_fft: meta.n_fft as u32,
                    n_bins: meta.n_bins as u32,
                    n_mels: meta.n_mels as u32,
                });
            }
            Op::SelectiveScan { state_size } => {
                if *state_size > 256 {
                    panic!(
                        "mahbot-rlx-wgpu SelectiveScan: state_size {} exceeds compile-time \
                            cap of 256 (kernel uses fixed-size private array)",
                        state_size
                    );
                }
                let x_id = node.inputs[0];
                let dt_id = node.inputs[1];
                let a_id = node.inputs[2];
                let b_id = node.inputs[3];
                let c_id = node.inputs[4];
                let in_dims = graph.node(x_id).shape.dims();
                let seq = in_dims[1].unwrap_static() as u32;
                let p = SelectiveScanParams {
                    batch: in_dims[0].unwrap_static() as u32,
                    seq,
                    hidden: in_dims[2].unwrap_static() as u32,
                    state_size: *state_size as u32,
                    x_off: (arena.offset(x_id) / 4) as u32,
                    delta_off: (arena.offset(dt_id) / 4) as u32,
                    a_off: (arena.offset(a_id) / 4) as u32,
                    b_off: (arena.offset(b_id) / 4) as u32,
                    c_off: (arena.offset(c_id) / 4) as u32,
                    out_off: (arena.offset(node.id) / 4) as u32,
                    // PLAN L1: full-extent stride; safe under active-extent scaling of params.seq.
                    seq_stride: seq,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                    _p4: 0,
                    _p5: 0,
                };
                schedule.push(Step::SelectiveScan { params: p });
                let ssk = selective_scan_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<SelectiveScanParams>());
                let bg = bind_op_output_window(&dev.device, ssk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::Mamba2 {
                head_dim,
                state_size,
            } => {
                if *state_size > 256 {
                    panic!(
                        "mahbot-rlx-wgpu Mamba2: state_size {} exceeds compile-time cap of 256",
                        state_size
                    );
                }
                let x_id = node.inputs[0];
                let in_dims = graph.node(x_id).shape.dims(); // [B,S,H,P]
                let seq = in_dims[1].unwrap_static() as u32;
                let p = Mamba2Params {
                    batch: in_dims[0].unwrap_static() as u32,
                    seq,
                    heads: in_dims[2].unwrap_static() as u32,
                    head_dim: *head_dim as u32,
                    state_size: *state_size as u32,
                    x_off: (arena.offset(x_id) / 4) as u32,
                    dt_off: (arena.offset(node.inputs[1]) / 4) as u32,
                    a_off: (arena.offset(node.inputs[2]) / 4) as u32,
                    b_off: (arena.offset(node.inputs[3]) / 4) as u32,
                    c_off: (arena.offset(node.inputs[4]) / 4) as u32,
                    out_off: (arena.offset(node.id) / 4) as u32,
                    seq_stride: seq,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                    _p4: 0,
                };
                schedule.push(Step::Mamba2 { params: p });
                let mk = mamba2_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<Mamba2Params>());
                let bg = bind_op_output_window(&dev.device, mk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::Gru {
                hidden_size,
                num_layers,
                bidirectional,
                carry,
            } => {
                let x_id = node.inputs[0];
                let in_dims = graph.node(x_id).shape.dims(); // [B,S,In]
                let batch = in_dims[0].unwrap_static() as u32;
                let seq = in_dims[1].unwrap_static() as u32;
                let input_size = in_dims[2].unwrap_static() as u32;
                let hidden = *hidden_size as u32;
                if hidden <= crate::supported_ops::NARROW_RNN_HIDDEN_MAX {
                    let dirs = if *bidirectional { 2u32 } else { 1u32 };
                    let three_h = 3 * hidden;
                    let out_width = dirs * hidden;
                    let layer_elems = batch * seq * out_width;
                    let scratch_w = (rnn_gru_scratch_off / 4) as u32;
                    let dst_w = (arena.offset(node.id) / 4) as u32;
                    let wih_w = (arena.offset(node.inputs[1]) / 4) as u32;
                    let whh_w = (arena.offset(node.inputs[2]) / 4) as u32;
                    let bih_w = (arena.offset(node.inputs[3]) / 4) as u32;
                    let bhh_w = (arena.offset(node.inputs[4]) / 4) as u32;
                    let h0_w = if *carry {
                        (arena.offset(node.inputs[5]) / 4) as u32
                    } else {
                        0
                    };

                    let mut in_l = input_size;
                    let mut wih_cursor = 0u32;
                    let mut in_off = (arena.offset(x_id) / 4) as u32;
                    for l in 0..*num_layers as u32 {
                        let last = l + 1 == *num_layers as u32;
                        let out_off = if last {
                            dst_w
                        } else {
                            scratch_w + (l % 2) * layer_elems
                        };
                        let wih_block = three_h * in_l;
                        for dir in 0..dirs {
                            let ld = l * dirs + dir;
                            let p = GruParams {
                                batch,
                                seq,
                                input_size: in_l,
                                hidden,
                                x_off: in_off,
                                wih_off: wih_w + wih_cursor + dir * wih_block,
                                whh_off: whh_w + ld * three_h * hidden,
                                bih_off: bih_w + ld * three_h,
                                bhh_off: bhh_w + ld * three_h,
                                out_off,
                                seq_stride: seq,
                                h0_off: if *carry {
                                    h0_w + ld * batch * hidden
                                } else {
                                    0
                                },
                                out_width,
                                dir_off: dir * hidden,
                                reverse: u32::from(dir == 1),
                                _p5: 0,
                            };
                            schedule.push(Step::Gru { params: p });
                            let gk = gru_kernel(&dev.device);
                            let u = emit_uniform(std::mem::size_of::<GruParams>());
                            let bg = bind_op_output_window(&dev.device, gk, &arena, node.id, &u);
                            uniforms.push(u);
                            bind_groups.push(bg);
                        }
                        wih_cursor += dirs * wih_block;
                        in_l = out_width;
                        in_off = scratch_w + (l % 2) * layer_elems;
                    }
                } else {
                    let h0 = if *carry {
                        arena.offset(node.inputs[5]) as u32
                    } else {
                        0
                    };
                    schedule.push(Step::GruHost {
                        x: arena.offset(x_id) as u32,
                        w_ih: arena.offset(node.inputs[1]) as u32,
                        w_hh: arena.offset(node.inputs[2]) as u32,
                        b_ih: arena.offset(node.inputs[3]) as u32,
                        b_hh: arena.offset(node.inputs[4]) as u32,
                        h0,
                        dst: arena.offset(node.id) as u32,
                        batch,
                        seq,
                        input_size,
                        hidden,
                        num_layers: *num_layers as u32,
                        bidirectional: *bidirectional,
                        carry: *carry,
                    });
                }
            }
            Op::Rnn {
                hidden_size,
                num_layers,
                bidirectional,
                carry,
                relu,
            } => {
                let x_id = node.inputs[0];
                let in_dims = graph.node(x_id).shape.dims();
                let batch = in_dims[0].unwrap_static() as u32;
                let seq = in_dims[1].unwrap_static() as u32;
                let input_size = in_dims[2].unwrap_static() as u32;
                let hidden = *hidden_size as u32;
                if hidden <= crate::supported_ops::NARROW_RNN_HIDDEN_MAX {
                    let dirs = if *bidirectional { 2u32 } else { 1u32 };
                    let out_width = dirs * hidden;
                    let layer_elems = batch * seq * out_width;
                    let scratch_w = (rnn_gru_scratch_off / 4) as u32;
                    let dst_w = (arena.offset(node.id) / 4) as u32;
                    let wih_w = (arena.offset(node.inputs[1]) / 4) as u32;
                    let whh_w = (arena.offset(node.inputs[2]) / 4) as u32;
                    let bias_w = (arena.offset(node.inputs[3]) / 4) as u32;
                    let h0_w = if *carry {
                        (arena.offset(node.inputs[4]) / 4) as u32
                    } else {
                        0
                    };

                    let mut in_l = input_size;
                    let mut wih_cursor = 0u32;
                    let mut in_off = (arena.offset(x_id) / 4) as u32;
                    for l in 0..*num_layers as u32 {
                        let last = l + 1 == *num_layers as u32;
                        let out_off = if last {
                            dst_w
                        } else {
                            scratch_w + (l % 2) * layer_elems
                        };
                        let wih_block = hidden * in_l;
                        for dir in 0..dirs {
                            let ld = l * dirs + dir;
                            let p = RnnParams {
                                batch,
                                seq,
                                input_size: in_l,
                                hidden,
                                x_off: in_off,
                                wih_off: wih_w + wih_cursor + dir * wih_block,
                                whh_off: whh_w + ld * hidden * hidden,
                                bias_off: bias_w + ld * hidden,
                                out_off,
                                seq_stride: seq,
                                relu: u32::from(*relu),
                                h0_off: if *carry {
                                    h0_w + ld * batch * hidden
                                } else {
                                    0
                                },
                                out_width,
                                dir_off: dir * hidden,
                                reverse: u32::from(dir == 1),
                            };
                            schedule.push(Step::Rnn { params: p });
                            let rk = rnn_kernel(&dev.device);
                            let u = emit_uniform(std::mem::size_of::<RnnParams>());
                            let bg = bind_op_output_window(&dev.device, rk, &arena, node.id, &u);
                            uniforms.push(u);
                            bind_groups.push(bg);
                        }
                        wih_cursor += dirs * wih_block;
                        in_l = out_width;
                        in_off = scratch_w + (l % 2) * layer_elems;
                    }
                } else {
                    let h0 = if *carry {
                        arena.offset(node.inputs[4]) as u32
                    } else {
                        0
                    };
                    schedule.push(Step::RnnHost {
                        x: arena.offset(x_id) as u32,
                        w_ih: arena.offset(node.inputs[1]) as u32,
                        w_hh: arena.offset(node.inputs[2]) as u32,
                        bias: arena.offset(node.inputs[3]) as u32,
                        h0,
                        dst: arena.offset(node.id) as u32,
                        batch,
                        seq,
                        input_size,
                        hidden,
                        num_layers: *num_layers as u32,
                        bidirectional: *bidirectional,
                        carry: *carry,
                        relu: *relu,
                    });
                }
            }
            Op::GatedDeltaNet {
                state_size,
                carry_state,
                gate_per_channel,
            } => {
                if *state_size > mahbot_rlx_cpu::gdn::GDN_MAX_STATE {
                    panic!(
                        "mahbot-rlx-wgpu GatedDeltaNet: state_size {state_size} > {}",
                        mahbot_rlx_cpu::gdn::GDN_MAX_STATE
                    );
                }
                let q_id = node.inputs[0];
                let k_id = node.inputs[1];
                let v_id = node.inputs[2];
                let g_id = node.inputs[3];
                let beta_id = node.inputs[4];
                let q_shape = &graph.node(q_id).shape;
                let batch = q_shape.dim(0).unwrap_static() as u32;
                let seq = q_shape.dim(1).unwrap_static() as u32;
                let heads = q_shape.dim(2).unwrap_static() as u32;
                let n = *state_size as u32;
                let q_byte = arena.offset(q_id) as u64;
                let k_byte = arena.offset(k_id) as u64;
                let v_byte = arena.offset(v_id) as u64;
                let g_byte = arena.offset(g_id) as u64;
                let beta_byte = arena.offset(beta_id) as u64;
                let dst_byte = arena.offset(node.id) as u64;
                let q_len = arena.len_of(q_id) as u64;
                let k_len = arena.len_of(k_id) as u64;
                let v_len = arena.len_of(v_id) as u64;
                let g_len = arena.len_of(g_id) as u64;
                let beta_len = arena.len_of(beta_id) as u64;
                let dst_len = arena.len_of(node.id) as u64;
                let state_len = (batch as u64) * (heads as u64) * (n as u64) * (n as u64) * 4;
                let mut gdn_ids = vec![q_id, k_id, v_id, g_id, beta_id, node.id];
                let carry_id = if *carry_state {
                    gdn_ids.push(node.inputs[5]);
                    Some(node.inputs[5])
                } else {
                    None
                };
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let colocated = arena_span_bytes(&arena, &gdn_ids) <= max_binding
                    && !arena_span_crosses_shard(&arena, &gdn_ids);
                // Pack working set into the output stripe's stage reserve when Q/K/V/… are split across shards
                // (common on >4 GiB arenas).
                let pack_bytes = q_len
                    + k_len
                    + v_len
                    + g_len
                    + beta_len
                    + dst_len
                    + if *carry_state {
                        arena.len_of(node.inputs[5]) as u64
                    } else {
                        state_len
                    };
                let can_pack = arena.is_sharded()
                    && !colocated
                    && pack_bytes <= crate::buffer::shard_stage_reserve() as u64;
                let use_gpu = !mahbot_rlx_ir::env::flag("RLX_WGPU_GDN_HOST")
                    && (colocated || can_pack)
                    && (*carry_state || gdn_scratch_off > 0 || arena.is_sharded() || can_pack);

                let (
                    bind_base,
                    bind_size,
                    q_off_w,
                    k_off_w,
                    v_off_w,
                    g_off_w,
                    beta_off_w,
                    state_off_w,
                    out_off_w,
                    packed_out_byte,
                    packed_state_byte,
                ) = if use_gpu && colocated {
                    let (base, size) = arena_window_for_nodes(&dev.device, &arena, &gdn_ids);
                    let reb = base / 4;
                    let state_byte = if let Some(sid) = carry_id {
                        arena.offset(sid) as u64
                    } else if arena.is_sharded() {
                        arena.shard_stage_off(arena.offset(q_id)) as u64
                    } else {
                        gdn_scratch_off as u64
                    };
                    (
                        base,
                        size,
                        (q_byte / 4) - reb,
                        (k_byte / 4) - reb,
                        (v_byte / 4) - reb,
                        (g_byte / 4) - reb,
                        (beta_byte / 4) - reb,
                        (state_byte / 4) - reb,
                        (dst_byte / 4) - reb,
                        None,
                        None,
                    )
                } else if use_gpu && can_pack {
                    let stage = arena.shard_stage_off(arena.offset(node.id)) as u64;
                    let (bind_base, bind_size) =
                        arena_window_for_nodes(&dev.device, &arena, &[node.id]);
                    let mut cur = stage;
                    let align = |c: u64| c.div_ceil(256) * 256;
                    let mut place = |cur: &mut u64, src: u64, len: u64| {
                        *cur = align(*cur);
                        let dst = *cur;
                        schedule.push(Step::BufferCopy {
                            src_byte_off: src,
                            dst_byte_off: dst,
                            bytes: len as u32,
                        });
                        *cur = dst + len;
                        dst
                    };
                    let q_s = place(&mut cur, q_byte, q_len);
                    let k_s = place(&mut cur, k_byte, k_len);
                    let v_s = place(&mut cur, v_byte, v_len);
                    let g_s = place(&mut cur, g_byte, g_len);
                    let beta_s = place(&mut cur, beta_byte, beta_len);
                    let out_s = {
                        cur = align(cur);
                        let d = cur;
                        cur = d + dst_len;
                        d
                    };
                    let (state_s, packed_state) = if let Some(sid) = carry_id {
                        let s = place(&mut cur, arena.offset(sid) as u64, arena.len_of(sid) as u64);
                        (s, Some(s))
                    } else {
                        cur = align(cur);
                        let d = cur;
                        cur = d + state_len;
                        (d, None)
                    };
                    assert!(
                        cur <= stage + crate::buffer::shard_stage_reserve() as u64,
                        "mahbot-rlx-wgpu GDN pack overflowed shard stage reserve"
                    );
                    let reb = bind_base / 4;
                    (
                        bind_base,
                        bind_size,
                        (q_s / 4) - reb,
                        (k_s / 4) - reb,
                        (v_s / 4) - reb,
                        (g_s / 4) - reb,
                        (beta_s / 4) - reb,
                        (state_s / 4) - reb,
                        (out_s / 4) - reb,
                        Some(out_s),
                        packed_state,
                    )
                } else {
                    (0u64, 0u64, 0, 0, 0, 0, 0, 0, 0, None, None)
                };

                let p = GatedDeltaNetParams {
                    batch,
                    seq,
                    heads,
                    state_size: n,
                    q_off: q_off_w as u32,
                    k_off: k_off_w as u32,
                    v_off: v_off_w as u32,
                    g_off: g_off_w as u32,
                    beta_off: beta_off_w as u32,
                    state_off: state_off_w as u32,
                    out_off: out_off_w as u32,
                    use_carry: if *carry_state { 1 } else { 0 },
                    seq_stride: seq,
                    gate_per_channel: if *gate_per_channel { 1 } else { 0 },
                    _p2: 0,
                    _p3: 0,
                };
                schedule.push(Step::GatedDeltaNet {
                    params: p,
                    q_byte_off: q_byte,
                    k_byte_off: k_byte,
                    v_byte_off: v_byte,
                    g_byte_off: g_byte,
                    beta_byte_off: beta_byte,
                    state_byte_off: if *carry_state {
                        arena.offset(node.inputs[5]) as u64
                    } else {
                        0
                    },
                    dst_byte_off: dst_byte,
                    use_gpu,
                });
                if use_gpu {
                    let gk = gated_delta_net_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<GatedDeltaNetParams>());
                    let bg = bind_arena_window(&dev.device, gk, &arena, bind_base, bind_size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                    if let Some(packed_out) = packed_out_byte {
                        schedule.push(Step::BufferCopy {
                            src_byte_off: packed_out,
                            dst_byte_off: dst_byte,
                            bytes: dst_len as u32,
                        });
                    }
                    if let (Some(sid), Some(state_src)) = (carry_id, packed_state_byte) {
                        schedule.push(Step::BufferCopy {
                            src_byte_off: state_src,
                            dst_byte_off: arena.offset(sid) as u64,
                            bytes: arena.len_of(sid) as u32,
                        });
                    }
                }
                // Schedule-only (no uniform/bind_group): gpu_ui/gpu_bi are indexed by GPU-step
                // count, so pushing here would shift every later GPU op's lane.
            }
            Op::Lstm {
                hidden_size,
                num_layers,
                bidirectional,
                carry,
            } => {
                let x_shape = &graph.node(node.inputs[0]).shape;
                let batch = x_shape.dim(0).unwrap_static() as u32;
                let seq = x_shape.dim(1).unwrap_static() as u32;
                let input_size = x_shape.dim(2).unwrap_static() as u32;
                let hidden = *hidden_size as u32;
                // `hidden <= 256` is the workgroup-size bound; wider goes to the
                // host `Step::Lstm` below.
                //
                // This was briefly clamped to 32 on Apple adapters: Metal's fast
                // `exp`/`tanh` are not accurate enough for this recurrence, and
                // past hidden 32 the error compounded through the cell state
                // until units collapsed to exactly 0.0. The kernel now uses its
                // own range-reduced `rlx_exp_precise` (see `lstm.wgsl`) instead
                // of relying on the backend's fast transcendentals, so the bound
                // is back to the real limit on every adapter.
                if hidden <= crate::supported_ops::NARROW_RNN_HIDDEN_MAX {
                    // One dispatch per (layer, direction); intermediate layer
                    // outputs ping-pong through the in-arena scratch pair. Bit-
                    // for-bit mirror of `execute_lstm_f32` (gate order i,f,g,o;
                    // single merged bias).
                    let dirs = if *bidirectional { 2u32 } else { 1u32 };
                    let four_h = 4 * hidden;
                    let out_width = dirs * hidden;
                    let layer_elems = batch * seq * out_width;
                    let scratch_w = (rnn_gru_scratch_off / 4) as u32;
                    let dst_w = (arena.offset(node.id) / 4) as u32;
                    let wih_w = (arena.offset(node.inputs[1]) / 4) as u32;
                    let whh_w = (arena.offset(node.inputs[2]) / 4) as u32;
                    let bias_w = (arena.offset(node.inputs[3]) / 4) as u32;
                    let (h0_w, c0_w) = if *carry {
                        (
                            (arena.offset(node.inputs[4]) / 4) as u32,
                            (arena.offset(node.inputs[5]) / 4) as u32,
                        )
                    } else {
                        (0, 0)
                    };

                    let mut in_l = input_size;
                    let mut wih_cursor = 0u32;
                    let mut in_off = (arena.offset(node.inputs[0]) / 4) as u32;
                    for l in 0..*num_layers as u32 {
                        let last = l + 1 == *num_layers as u32;
                        let out_off = if last {
                            dst_w
                        } else {
                            scratch_w + (l % 2) * layer_elems
                        };
                        let wih_block = four_h * in_l;
                        for dir in 0..dirs {
                            let ld = l * dirs + dir;
                            let p = LstmParams {
                                batch,
                                seq,
                                input_size: in_l,
                                hidden,
                                x_off: in_off,
                                wih_off: wih_w + wih_cursor + dir * wih_block,
                                whh_off: whh_w + ld * four_h * hidden,
                                bias_off: bias_w + ld * four_h,
                                out_off,
                                seq_stride: seq,
                                h0_off: if *carry {
                                    h0_w + ld * batch * hidden
                                } else {
                                    0
                                },
                                c0_off: if *carry {
                                    c0_w + ld * batch * hidden
                                } else {
                                    0
                                },
                                out_width,
                                dir_off: dir * hidden,
                                reverse: u32::from(dir == 1),
                                carry: u32::from(*carry),
                            };
                            schedule.push(Step::LstmGpu { params: p });
                            let lk = lstm_kernel(&dev.device);
                            let u = emit_uniform(std::mem::size_of::<LstmParams>());
                            let bg = bind_op_output_window(&dev.device, lk, &arena, node.id, &u);
                            uniforms.push(u);
                            bind_groups.push(bg);
                        }
                        wih_cursor += dirs * wih_block;
                        in_l = out_width;
                        in_off = scratch_w + (l % 2) * layer_elems;
                    }
                } else {
                    let (h0, c0) = if *carry {
                        (
                            arena.offset(node.inputs[4]) as u32,
                            arena.offset(node.inputs[5]) as u32,
                        )
                    } else {
                        (0u32, 0u32)
                    };
                    schedule.push(Step::Lstm {
                        x_byte_off: arena.offset(node.inputs[0]) as u32,
                        w_ih_byte_off: arena.offset(node.inputs[1]) as u32,
                        w_hh_byte_off: arena.offset(node.inputs[2]) as u32,
                        bias_byte_off: arena.offset(node.inputs[3]) as u32,
                        h0_byte_off: h0,
                        c0_byte_off: c0,
                        dst_byte_off: arena.offset(node.id) as u32,
                        batch,
                        seq,
                        input_size,
                        hidden,
                        num_layers: *num_layers as u32,
                        bidirectional: *bidirectional,
                        carry: *carry,
                    });
                    // `Step::Lstm` is a host step: BOTH run loops skip it (the
                    // uniform pre-pass `continue`s, the compute pass `break`s), so
                    // it must push NEITHER a uniform NOR a bind_group — otherwise
                    // every later GPU step's `gpu_ui`/`gpu_bi` index is off by one
                    // and a downstream matmul reads a wrong-sized uniform.
                }
            }
            Op::ConvTranspose2d {
                kernel_size,
                stride,
                padding,
                dilation,
                output_padding: _,
                groups,
            } => {
                let in_shape = &graph.node(node.inputs[0]).shape;
                let out_shape = &node.shape;
                // A preference for the host route is a preference among routes that
                // work. Its 32-bit arena offsets cannot serve a parked parameter or an
                // arena past `u32::MAX` (the refusal below), while the device step
                // stages such an operand into its bind window — so those geometries
                // take the device route even where the host route is preferred, which
                // is the plan that parks every parameter on a sharded arena.
                let host_unaddressable = (any_parked_operand(&arena, node)
                    || arena.size > u32::MAX as usize)
                    && !host_route_forced(&[
                        "RLX_WGPU_CONV_HOST",
                        "RLX_WGPU_FORCE_HOST",
                        "RLX_WGPU_DISCRETE_HOST",
                    ]);
                if wgpu_prefer_conv_host(&arena) && !host_unaddressable {
                    // Host route: the compact BLAS-backed staging, forced here by the lever or the structure-host
                    // preference — and the one route whose 32-bit arena byte offsets cannot serve a parked parameter
                    // or an arena past u32::MAX, which is what the refusal below is about. The device step this op
                    // takes otherwise stages a parked operand instead.
                    assert_byte_offset_host_route(
                        &graph,
                        &arena,
                        node,
                        "let the op take its device step instead — drop RLX_WGPU_CONV_HOST and the \
                         structure-host preference (RLX_WGPU_FORCE_HOST, a discrete adapter, a \
                         sharded arena), which reads its operands through the bind window rather \
                         than as 32-bit arena offsets",
                    );
                    schedule.push(Step::ConvTranspose2dHost {
                        src_byte_off: arena.offset(node.inputs[0]) as u32,
                        weight_byte_off: arena.offset(node.inputs[1]) as u32,
                        dst_byte_off: arena.offset(node.id) as u32,
                        n: in_shape.dim(0).unwrap_static() as u32,
                        c_in: in_shape.dim(1).unwrap_static() as u32,
                        h: in_shape.dim(2).unwrap_static() as u32,
                        w_in: in_shape.dim(3).unwrap_static() as u32,
                        c_out: out_shape.dim(1).unwrap_static() as u32,
                        h_out: out_shape.dim(2).unwrap_static() as u32,
                        w_out: out_shape.dim(3).unwrap_static() as u32,
                        kh: kernel_size[0] as u32,
                        kw: kernel_size[1] as u32,
                        sh: stride[0] as u32,
                        sw: stride[1] as u32,
                        ph: padding[0] as u32,
                        pw: padding[1] as u32,
                        dh: dilation[0] as u32,
                        dw: dilation[1] as u32,
                        groups: *groups as u32,
                    });
                // Host step: schedule-only. The uniform/bind_group lanes are indexed by GPU-step count (`gpu_ui`),
                // so host steps must NOT push to them.
                } else {
                    // Device route: two forms. The device step reads its operands as one f32 lane per element off the
                    // arena, so a parameter the arena does not store that way (packed U8, resized BF16) is refused
                    // rather than misread.
                    assert_param_operands_are_lane_readable(&graph, &arena, node);
                    // The gather groups on `c_in / groups` and divides the output channel by `c_out / groups`, so a
                    // group count that does not partition the input channels is refused rather than run as a different
                    // operator.
                    let c_in = in_shape.dim(1).unwrap_static() as u32;
                    assert!(
                        *groups >= 1,
                        "mahbot-rlx-wgpu: REFUSED (degenerate Op::ConvTranspose2d grouping): groups=0 \
                         would make the device gather — the step every grouped form keeps — divide \
                         by a zero group size. There is no route to fall back to here — the host \
                         step divides by it too — so use a positive group count."
                    );
                    if !c_in.is_multiple_of(*groups as u32) {
                        if (c_in as usize) < *groups {
                            panic!(
                                "mahbot-rlx-wgpu: REFUSED (degenerate Op::ConvTranspose2d grouping): \
                                 groups={} exceeds the {c_in} input channels, so no group is ever \
                                 complete and the gather would leave its output zero. The host route \
                                 zeroes it the same way (RLX_WGPU_CONV_HOST=1, or \
                                 RLX_WGPU_FORCE_HOST=1) — that is where this geometry's previous \
                                 behaviour lives — or use a group count that divides the input \
                                 channel count.",
                                groups
                            );
                        }
                        panic!(
                            "mahbot-rlx-wgpu: REFUSED (degenerate Op::ConvTranspose2d grouping): groups={} \
                             does not divide {c_in} input channels, so the gather would accumulate \
                             only the channels inside the whole groups it can form and silently \
                             drop the rest. No route computes this geometry: the host route's own \
                             scatter walks its channel indices past its output and traps there. \
                             Use a group count that divides the input channel count.",
                            groups
                        );
                    }
                    let in_id = node.inputs[0];
                    let w_id = node.inputs[1];
                    let w_shape = &graph.node(w_id).shape;
                    let (wkh, wkw) = (
                        w_shape.dim(2).unwrap_static(),
                        w_shape.dim(3).unwrap_static(),
                    );
                    assert!(
                        kernel_size[0] == wkh && kernel_size[1] == wkw,
                        "mahbot-rlx-wgpu: REFUSED (Op::ConvTranspose2d kernel size): the op declares \
                         {}x{} taps and the weight is {wkh}x{wkw} per channel, so the device route \
                         would read across its operand. Declare the kernel size the weight really \
                         has.",
                        kernel_size[0],
                        kernel_size[1]
                    );
                    let ct_win = vec![node.id, in_id, w_id];
                    let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                    let ct_fits = arena_span_bytes(&arena, &ct_win) <= max_binding;
                    let mut scratch = arena.scratch_off as u64;
                    let (mut base, mut size, param_anchor) = arena_multi_op_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &mut scratch,
                        &ct_win,
                    );
                    if !ct_fits && !param_anchor {
                        base = arena_bind_window_covering_scratch_if_needed(
                            &arena, base, size, scratch,
                        );
                    }
                    assert_conv_transpose_operands_addressable(
                        &arena,
                        &dev.device,
                        in_id,
                        base,
                        size,
                    );
                    let in_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        in_id,
                        &mut base,
                        &mut size,
                    );
                    assert_conv_transpose_operands_addressable(
                        &arena,
                        &dev.device,
                        w_id,
                        base,
                        size,
                    );
                    let w_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        w_id,
                        &mut base,
                        &mut size,
                    );
                    let p2 = Conv3dParams {
                        n: in_shape.dim(0).unwrap_static() as u32,
                        c_in,
                        c_out: out_shape.dim(1).unwrap_static() as u32,
                        d: 1,
                        h: in_shape.dim(2).unwrap_static() as u32,
                        w: in_shape.dim(3).unwrap_static() as u32,
                        d_out: 1,
                        h_out: out_shape.dim(2).unwrap_static() as u32,
                        w_out: out_shape.dim(3).unwrap_static() as u32,
                        kd: 1,
                        kh: kernel_size[0] as u32,
                        kw: kernel_size[1] as u32,
                        sd: 1,
                        sh: stride[0] as u32,
                        sw: stride[1] as u32,
                        pd: 0,
                        ph: padding[0] as u32,
                        pw: padding[1] as u32,
                        dd: 1,
                        dh: dilation[0] as u32,
                        dw: dilation[1] as u32,
                        groups: *groups as u32,
                        in_off,
                        w_off,
                        out_off: arena_local_off_elems(&arena, node.id, base),
                        bias_off: 0,
                        has_bias: 0,
                        act: 0,
                        alpha: 0,
                        split: 0,
                        half: 0,
                        res_max: 0,
                        res_off: 0,
                    };
                    let tiled = conv_transpose2d_tiled_fits(&p2);
                    schedule.push(if tiled {
                        Step::ConvTranspose2dTiled { params: p2 }
                    } else {
                        Step::ConvTranspose2d { params: p2 }
                    });
                    let ck = if tiled {
                        crate::kernels::conv_transpose2d_tiled_kernel(&dev.device)
                    } else {
                        conv_transpose2d_kernel(&dev.device)
                    };
                    let u = emit_uniform(std::mem::size_of::<Conv3dParams>());
                    let bg = bind_arena_window(&dev.device, ck, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
            }
            op @ (Op::Conv3d { .. } | Op::FusedConvBiasAct { .. } | Op::Custom { .. })
                if crate::unfuse::conv3d_geometry(op).is_some() =>
            {
                let (stride, padding, dilation, groups, act, alpha) =
                    crate::unfuse::conv3d_geometry(op).unwrap();
                let res_id = crate::unfuse::conv3d_max_residual(op).then(|| node.inputs[3]);
                let (stride, padding, dilation, groups) = (&stride, &padding, &dilation, &groups);
                let in_id = node.inputs[0];
                let w_id = node.inputs[1];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let span: Vec<NodeId> = [node.id, in_id, w_id].into_iter().chain(res_id).collect();
                let acts: Vec<NodeId> = [node.id, in_id].into_iter().chain(res_id).collect();
                let fits = arena_span_bytes(&arena, &span) <= max_binding
                    && !arena_span_crosses_shard(&arena, &acts);
                if res_id.is_some() && !fits {
                    FOLDED_HOSTED.with(|f| f.set(true));
                    continue;
                }
                let two = !fits && res_id.is_none() && two_window_ok(&arena, node, &graph);
                if mahbot_rlx_ir::env::flag("RLX_WGPU_STRIPE_VERBOSE") {
                    eprintln!(
                        "[mahbot-rlx-wgpu] conv3d node {}: fits {fits} two {two} in@{} out@{} sharded {}",
                        node.id.0,
                        arena.offset(in_id),
                        arena.offset(node.id),
                        arena.is_sharded()
                    );
                }
                let win_ids: Vec<NodeId> = if two { vec![in_id, w_id] } else { span.clone() };
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if two {
                    (base, size) = arena_window_for_nodes(&dev.device, &arena, &[in_id]);
                    arena_ensure_scratch_for_window(&arena, &mut scratch, base, size);
                } else {
                    arena_expand_bind_window(&arena, &win_ids, &mut base, &mut size, max_binding);
                }
                if !fits && !param_anchor && !two {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let w_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    w_id,
                    &mut base,
                    &mut size,
                );
                let out_win = two.then(|| arena_window_for_nodes(&dev.device, &arena, &[node.id]));
                let in_shape = graph.node(in_id).shape.dims();
                let w_shape = graph.node(w_id).shape.dims();
                let out_shape = node.shape.dims();
                let argmax = act == crate::unfuse::ARGMAX_ACT;
                let topk = act == crate::unfuse::TOPK_ACT;
                let (c_out, out_sp) = if argmax {
                    (w_shape[0], &out_shape[1..4])
                } else if topk {
                    (w_shape[0], &out_shape[2..5])
                } else {
                    (out_shape[1], &out_shape[2..5])
                };
                let (bias_off, has_bias) = match node.inputs.get(2) {
                    Some(&b) => (
                        arena_off_in_bind_window(
                            &graph,
                            &param_offsets,
                            &dev.device,
                            &arena,
                            &mut schedule,
                            &mut scratch,
                            b,
                            &mut base,
                            &mut size,
                        ),
                        1u32,
                    ),
                    None => (0u32, 0u32),
                };
                let in_off = if two && arena_tensor_in_window(&arena, in_id, base, size) {
                    arena_local_off_elems(&arena, in_id, base)
                } else {
                    in_off
                };
                let res_off = res_id.map(|r| {
                    arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        r,
                        &mut base,
                        &mut size,
                    )
                });
                let out_off = match out_win {
                    Some((b1, _)) => arena_local_off_elems(&arena, node.id, b1),
                    None => arena_local_off_elems(&arena, node.id, base),
                };
                let p3 = Conv3dParams {
                    n: in_shape[0].unwrap_static() as u32,
                    c_in: in_shape[1].unwrap_static() as u32,
                    c_out: c_out.unwrap_static() as u32,
                    d: in_shape[2].unwrap_static() as u32,
                    h: in_shape[3].unwrap_static() as u32,
                    w: in_shape[4].unwrap_static() as u32,
                    d_out: out_sp[0].unwrap_static() as u32,
                    h_out: out_sp[1].unwrap_static() as u32,
                    w_out: out_sp[2].unwrap_static() as u32,
                    kd: w_shape[2].unwrap_static() as u32,
                    kh: w_shape[3].unwrap_static() as u32,
                    kw: w_shape[4].unwrap_static() as u32,
                    sd: stride[0] as u32,
                    sh: stride[1] as u32,
                    sw: stride[2] as u32,
                    pd: padding[0] as u32,
                    ph: padding[1] as u32,
                    pw: padding[2] as u32,
                    dd: dilation[0] as u32,
                    dh: dilation[1] as u32,
                    dw: dilation[2] as u32,
                    groups: (*groups).max(1) as u32,
                    in_off,
                    w_off,
                    out_off,
                    bias_off,
                    has_bias,
                    act,
                    alpha: alpha.to_bits(),
                    split: two as u32,
                    half: crate::unfuse::is_half(graph.node(in_id)) as u32
                        | (crate::unfuse::is_half(node) as u32) << 1,
                    res_max: res_off.is_some() as u32,
                    res_off: res_off.unwrap_or(0),
                };
                schedule.push(Step::Conv3d { params: p3 });
                let u = emit_uniform(std::mem::size_of::<Conv3dParams>());
                let bg = match out_win {
                    Some((b1, s1)) => {
                        let k = crate::kernels::two_window_kernel(&dev.device, "conv3d_ctile_w4");
                        bind_two_windows(&dev.device, k, &arena, (base, size), (b1, s1), &u)
                    }
                    None => {
                        let ck = conv3d_kernel(&dev.device);
                        bind_arena_window(&dev.device, ck, &arena, base, size, &u)
                    }
                };
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::ConvTranspose3d {
                stride,
                padding,
                dilation,
                output_padding: _,
                groups,
            } => {
                let in_id = node.inputs[0];
                let w_id = node.inputs[1];
                let in_shape = &graph.node(in_id).shape;
                let w_shape = &graph.node(w_id).shape;
                let out_shape = &node.shape;
                let n = in_shape.dim(0).unwrap_static() as u32;
                let c_in = in_shape.dim(1).unwrap_static() as u32;
                let d = in_shape.dim(2).unwrap_static() as u32;
                let h = in_shape.dim(3).unwrap_static() as u32;
                let w_in = in_shape.dim(4).unwrap_static() as u32;
                let c_out = out_shape.dim(1).unwrap_static() as u32;
                let d_out = out_shape.dim(2).unwrap_static() as u32;
                let h_out = out_shape.dim(3).unwrap_static() as u32;
                let w_out = out_shape.dim(4).unwrap_static() as u32;
                let kd = w_shape.dim(2).unwrap_static() as u32;
                let kh = w_shape.dim(3).unwrap_static() as u32;
                let kw = w_shape.dim(4).unwrap_static() as u32;
                let sd = stride[0] as u32;
                let sh = stride[1] as u32;
                let sw = stride[2] as u32;
                let pd = padding[0] as u32;
                let ph = padding[1] as u32;
                let pw = padding[2] as u32;
                let dd = dilation[0] as u32;
                let dh = dilation[1] as u32;
                let dw = dilation[2] as u32;
                let groups_u = (*groups).max(1) as u32;

                if wgpu_prefer_conv_host(&arena) && !whole_arena_host_ok(&arena, node) {
                    schedule.push(host_op_step(&graph, node, &arena));
                } else if wgpu_prefer_conv_host(&arena) {
                    schedule.push(Step::ConvTranspose3dHost {
                        src_byte_off: arena.offset(in_id) as u32,
                        weight_byte_off: arena.offset(w_id) as u32,
                        dst_byte_off: arena.offset(node.id) as u32,
                        n,
                        c_in,
                        d,
                        h,
                        w_in,
                        c_out,
                        d_out,
                        h_out,
                        w_out,
                        kd,
                        kh,
                        kw,
                        sd,
                        sh,
                        sw,
                        pd,
                        ph,
                        pw,
                        dd,
                        dh,
                        dw,
                        groups: groups_u,
                    });
                } else {
                    let ct_win = vec![node.id, in_id, w_id];
                    let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                    let ct_fits = arena_span_bytes(&arena, &ct_win) <= max_binding;
                    let mut scratch = arena.scratch_off as u64;
                    let (mut base, mut size, param_anchor) = arena_multi_op_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &mut scratch,
                        &ct_win,
                    );
                    if !ct_fits && !param_anchor {
                        base = arena_bind_window_covering_scratch_if_needed(
                            &arena, base, size, scratch,
                        );
                    }
                    let in_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        in_id,
                        &mut base,
                        &mut size,
                    );
                    let w_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        w_id,
                        &mut base,
                        &mut size,
                    );
                    let p3 = Conv3dParams {
                        n,
                        c_in,
                        c_out,
                        d,
                        h,
                        w: w_in,
                        d_out,
                        h_out,
                        w_out,
                        kd,
                        kh,
                        kw,
                        sd,
                        sh,
                        sw,
                        pd,
                        ph,
                        pw,
                        dd,
                        dh,
                        dw,
                        groups: groups_u,
                        in_off,
                        w_off,
                        out_off: arena_local_off_elems(&arena, node.id, base),
                        bias_off: 0,
                        has_bias: 0,
                        act: 0,
                        alpha: 0,
                        split: 0,
                        half: 0,
                        res_max: 0,
                        res_off: 0,
                    };
                    schedule.push(Step::ConvTranspose3d { params: p3 });
                    let sk = conv_transpose3d_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<Conv3dParams>());
                    let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
            }
            op @ (Op::GroupNorm { .. } | Op::Custom { .. })
                if crate::unfuse::group_norm_act(op).is_some()
                    && (!wgpu_prefer_host_norm(&arena) || two_window_ok(&arena, node, &graph)) =>
            {
                let (num_groups, eps, act) = crate::unfuse::group_norm_act(op).unwrap();
                let (num_groups, eps) = (&num_groups, &eps);
                let in_id = node.inputs[0];
                let gamma_id = node.inputs[1];
                let beta_id = node.inputs[2];
                let dims = graph.node(in_id).shape.dims();
                let n = dims[0].unwrap_static() as u32;
                let c = dims[1].unwrap_static() as u32;
                let h = dims[2].unwrap_static() as u32;
                let w = dims[3].unwrap_static() as u32;
                let g = (*num_groups).max(1) as u32;

                let gamma_is_param = tensor_is_graph_param(&graph, &param_offsets, gamma_id);
                let gamma_bytes = arena.len_of(gamma_id) as u64;
                let gn_win: Vec<NodeId> = if gamma_is_param && gamma_bytes > arena_stage_cap() {
                    vec![gamma_id, node.id, in_id]
                } else {
                    let mut v = vec![node.id, in_id];
                    if gamma_is_param {
                        v.push(gamma_id);
                        v.push(beta_id);
                    }
                    v
                };
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let gn_fits = arena_span_bytes(&arena, &gn_win) <= max_binding
                    && !arena_span_crosses_shard(&arena, &[node.id, in_id]);
                let two = !gn_fits && two_window_ok(&arena, node, &graph);
                let gn_win: Vec<NodeId> = if two {
                    gn_win.into_iter().filter(|&i| i != node.id).collect()
                } else {
                    gn_win
                };
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &gn_win,
                );
                if two {
                    (base, size) = arena_window_for_nodes(&dev.device, &arena, &[in_id]);
                    arena_ensure_scratch_for_window(&arena, &mut scratch, base, size);
                }
                if !gn_fits && !param_anchor && !two {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let gamma_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    gamma_id,
                    &mut base,
                    &mut size,
                );
                let beta_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    beta_id,
                    &mut base,
                    &mut size,
                );
                // Same stale-offset trap as LayerNorm: staging gamma/beta can relocate or widen `base` after
                // `in_off` was resolved, leaving it pointing into the wrong stripe.
                let in_off = if arena_tensor_in_window(&arena, in_id, base, size) {
                    arena_local_off_elems(&arena, in_id, base)
                } else {
                    in_off
                };
                let gamma_off = if arena_tensor_in_window(&arena, gamma_id, base, size) {
                    arena_local_off_elems(&arena, gamma_id, base)
                } else {
                    gamma_off
                };
                let beta_off = if arena_tensor_in_window(&arena, beta_id, base, size) {
                    arena_local_off_elems(&arena, beta_id, base)
                } else {
                    beta_off
                };
                let out_win = two.then(|| arena_window_for_nodes(&dev.device, &arena, &[node.id]));
                let p = GroupNormParams {
                    groups_total: n * g,
                    group_elems: (c / g) * h * w,
                    in_off,
                    out_off: arena_local_off_elems(&arena, node.id, out_win.map_or(base, |w| w.0)),
                    gamma_off,
                    beta_off,
                    eps_bits: eps.to_bits(),
                    num_groups: g,
                    c,
                    hw: h * w,
                    act: act.map_or(0, |a| activation_op_id(a) + 1),
                    chunks: group_norm_chunks(
                        (c / g) * h * w,
                        arena.offset(in_id),
                        arena.offset(node.id),
                        arena.len_of(node.id),
                    ),
                    split: two as u32,
                    half: crate::unfuse::is_half(graph.node(in_id)) as u32
                        | (crate::unfuse::is_half(node) as u32) << 1,
                };
                schedule.push(Step::GroupNorm { params: p });
                let u = emit_uniform(std::mem::size_of::<GroupNormParams>());
                let bg = match out_win {
                    Some(w1) => {
                        let k = crate::kernels::two_window_kernel(&dev.device, "group_norm");
                        bind_two_windows(&dev.device, k, &arena, (base, size), w1, &u)
                    }
                    None => {
                        let gk = group_norm_kernel(&dev.device);
                        bind_arena_window(&dev.device, gk, &arena, base, size, &u)
                    }
                };
                uniforms.push(u);
                bind_groups.push(bg);
            }
            op @ (Op::GroupNorm { .. } | Op::Custom { .. })
                if crate::unfuse::group_norm_act(op).is_some() =>
            {
                let (num_groups, eps, act) = crate::unfuse::group_norm_act(op).unwrap();
                let (num_groups, eps) = (&num_groups, &eps);
                note_host_reads(&graph, node);
                let in_shape = &graph.node(node.inputs[0]).shape;
                schedule.push(Step::GroupNormHost {
                    src_byte_off: arena.offset(node.inputs[0]) as u32,
                    gamma_byte_off: arena.offset(node.inputs[1]) as u32,
                    beta_byte_off: arena.offset(node.inputs[2]) as u32,
                    dst_byte_off: arena.offset(node.id) as u32,
                    n: in_shape.dim(0).unwrap_static() as u32,
                    c: in_shape.dim(1).unwrap_static() as u32,
                    h: in_shape.dim(2).unwrap_static() as u32,
                    w: in_shape.dim(3).unwrap_static() as u32,
                    num_groups: *num_groups as u32,
                    eps: *eps,
                });
                if let Some(a) = act {
                    let (base, size) = arena_window_for_nodes(&dev.device, &arena, &[node.id]);
                    let off = arena_local_off_elems(&arena, node.id, base);
                    schedule.push(Step::Unary {
                        params: UnaryParams {
                            n: elems,
                            in_off: off,
                            out_off: off,
                            op: activation_op_id(a),
                        },
                        f16_mirror: false,
                    });
                    let u = emit_uniform(std::mem::size_of::<UnaryParams>());
                    let bg = bind_arena_window(&dev.device, uk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
            }
            Op::LayerNorm2d { eps } => {
                let in_id = node.inputs[0];
                let gamma_id = node.inputs[1];
                let beta_id = node.inputs[2];
                let in_shape = &graph.node(in_id).shape;
                // Eligibility first, loudest first: this op is NCHW, and both of this backend's routes read
                // `h`/`w` from axes 2 and 3, so any other rank would be normalised over the wrong axes — silently,
                // for the ranks a shape can still be read at. `mahbot-rlx-cpu` also takes rank 3 as `[N, C, 1,
                // W]`; neither step here implements that form, so it is refused too.
                assert!(
                    matches!(in_shape.rank(), 4),
                    "mahbot-rlx-wgpu: REFUSED (LayerNorm2d rank): Op::LayerNorm2d is NCHW-shaped and both \
                     of this backend's routes read h/w from axes 2 and 3, so rank {} would \
                     normalise over the wrong axes. Reshape to rank 4, or run the norm on a \
                     backend that accepts this rank.",
                    in_shape.rank()
                );
                // Complex packs several lanes per element (C64 = 2, C128 = 4) while both routes read an operand as
                // one f32 lane per element — the whole-arena host step would lose half of every C64 element. It is
                // `should_pack_host_op`'s "COMPLEX NEVER HOSTS" verdict.
                for &id in &[in_id, gamma_id, beta_id, node.id] {
                    let dt = graph.node(id).shape.dtype();
                    assert!(
                        !dt.is_complex(),
                        "mahbot-rlx-wgpu: REFUSED (LayerNorm2d encoding): {id:?} is {dt:?}, which packs \
                         several lanes per element, while both of this op's routes read an operand \
                         as one f32 lane per element. Cast the operand to a real dtype, or run \
                         the norm on a backend that reads its declared encoding."
                    );
                }
                // Native kernel: one workgroup per (batch, spatial) position, tree reduction over the channel
                // axis. A preference for the host route is a preference among routes that work, not a reason to
                // refuse: the host step cannot address a parked operand or an arena past `u32::MAX`
                // (`assert_byte_offset_host_route` refuses both), while this step stages such an operand into its
                // window.
                let host_unaddressable = (any_parked_operand(&arena, node)
                    || arena.size > u32::MAX as usize)
                    && !host_route_forced(&["RLX_WGPU_HOST_NORM", "RLX_WGPU_FORCE_HOST"]);
                if (!wgpu_prefer_host_norm2d(&arena) || host_unaddressable)
                    && param_operands_are_lane_readable(&graph, &arena, node)
                {
                    let n = in_shape.dim(0).unwrap_static() as u32;
                    let c = in_shape.dim(1).unwrap_static() as u32;
                    let h = in_shape.dim(2).unwrap_static() as u32;
                    let w = in_shape.dim(3).unwrap_static() as u32;

                    let gamma_is_param = tensor_is_graph_param(&graph, &param_offsets, gamma_id);
                    let gamma_bytes = arena.len_of(gamma_id) as u64;
                    let win: Vec<NodeId> =
                        if gamma_is_param && gamma_bytes > crate::backend::arena_stage_cap() {
                            vec![gamma_id, node.id, in_id]
                        } else {
                            let mut v = vec![node.id, in_id];
                            if gamma_is_param {
                                v.push(gamma_id);
                                v.push(beta_id);
                            }
                            v
                        };
                    let (base, size, offsets) = window_offsets(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &win,
                        &[in_id, gamma_id, beta_id],
                    );
                    let [in_off, gamma_off, beta_off] = offsets[..] else {
                        unreachable!("one offset per operand")
                    };
                    let p = LayerNorm2dParams {
                        positions: n * h * w,
                        c,
                        hw: h * w,
                        in_off,
                        out_off: arena_local_off_elems(&arena, node.id, base),
                        gamma_off,
                        beta_off,
                        eps_bits: eps.to_bits(),
                    };
                    schedule.push(Step::LayerNorm2d { params: p });
                    let lk = layer_norm2d_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<LayerNorm2dParams>());
                    let bg = bind_arena_window(&dev.device, lk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                    continue;
                }
                assert_byte_offset_host_route(
                    &graph,
                    &arena,
                    node,
                    "run the norm on the device route",
                );
                let in_shape = &graph.node(in_id).shape;
                schedule.push(Step::LayerNorm2dHost {
                    src_byte_off: arena.offset(in_id) as u32,
                    gamma_byte_off: arena.offset(gamma_id) as u32,
                    beta_byte_off: arena.offset(beta_id) as u32,
                    dst_byte_off: arena.offset(node.id) as u32,
                    n: in_shape.dim(0).unwrap_static() as u32,
                    c: in_shape.dim(1).unwrap_static() as u32,
                    h: in_shape.dim(2).unwrap_static() as u32,
                    w: in_shape.dim(3).unwrap_static() as u32,
                    eps: *eps,
                });
            }
            Op::ResizeNearest2x | Op::TransformRegion { .. } if is_resize_nearest2x(&node.op) => {
                let in_id = node.inputs[0];
                let in_shape = &graph.node(in_id).shape;
                let n = in_shape.dim(0).unwrap_static() as u32;
                let c = in_shape.dim(1).unwrap_static() as u32;
                let h = in_shape.dim(2).unwrap_static() as u32;
                let w = in_shape.dim(3).unwrap_static() as u32;
                if wgpu_prefer_structure_host(&arena) {
                    schedule.push(Step::ResizeNearest2xHost {
                        src_byte_off: arena.offset(in_id) as u32,
                        dst_byte_off: arena.offset(node.id) as u32,
                        n,
                        c,
                        h,
                        w,
                    });
                } else {
                    let win = vec![node.id, in_id];
                    let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                    let fits = arena_span_bytes(&arena, &win) <= max_binding;
                    let mut scratch = arena.scratch_off as u64;
                    let (mut base, mut size, param_anchor) = arena_multi_op_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &mut scratch,
                        &win,
                    );
                    if !fits && !param_anchor {
                        base = arena_bind_window_covering_scratch_if_needed(
                            &arena, base, size, scratch,
                        );
                    }
                    let in_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        in_id,
                        &mut base,
                        &mut size,
                    );
                    let p = ResizeNearest2xParams {
                        n_total: n * c * 4 * h * w,
                        planes: n * c,
                        h,
                        w,
                        in_off,
                        out_off: arena_local_off_elems(&arena, node.id, base),
                        _p0: 0,
                        _p1: 0,
                    };
                    schedule.push(Step::ResizeNearest2x { params: p });
                    let sk = resize_nearest2x_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<ResizeNearest2xParams>());
                    let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
            }
            Op::Reverse { axes } => {
                let in_id = node.inputs[0];
                let in_shape = &graph.node(in_id).shape;
                let rank = in_shape.rank();
                let dims: Vec<u32> = (0..rank)
                    .map(|i| in_shape.dim(i).unwrap_static() as u32)
                    .collect();
                let mut rev_mask = vec![false; rank];
                for &a in axes {
                    if a < rank {
                        rev_mask[a] = true;
                    }
                }
                let total: u64 = dims.iter().map(|&d| d as u64).product();
                let host_unaddressable = (any_parked_operand(&arena, node)
                    || arena.size > u32::MAX as usize)
                    && !host_route_forced(&["RLX_WGPU_FORCE_HOST", "RLX_WGPU_DISCRETE_HOST"]);
                if !in_shape.dtype().is_complex()
                    && !node.shape.dtype().is_complex()
                    && total > 0
                    && total <= u32::MAX as u64
                    && (!wgpu_prefer_host_fallback_agnostic(&arena) || host_unaddressable)
                    && param_operands_are_lane_readable(&graph, &arena, node)
                {
                    // Source strides over the full shape (the output has the same dims). A reversed axis keeps its own
                    // stride; only the index within it flips.
                    let mut strides = vec![1u32; rank];
                    for i in (0..rank.saturating_sub(1)).rev() {
                        strides[i] = strides[i + 1] * dims[i + 1];
                    }
                    // meta = dims (rank) ++ strides (rank) ++ rev flags (rank).
                    let mut meta_data: Vec<u32> = Vec::with_capacity(rank * 3);
                    meta_data.extend_from_slice(&dims);
                    meta_data.extend_from_slice(&strides);
                    meta_data.extend(rev_mask.iter().map(|&r| r as u32));
                    let meta_buf = dev.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("mahbot-rlx-wgpu reverse meta"),
                        size: (meta_data.len() * 4).max(4) as u64,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    dev.queue
                        .write_buffer(&meta_buf, 0, bytemuck::cast_slice(&meta_data));
                    let scale_leading = if rev_mask.first().copied().unwrap_or(false) {
                        0u32
                    } else {
                        1u32
                    };
                    let rev_ids = [node.id, in_id];
                    let (base, size, offsets) = window_offsets(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &rev_ids,
                        &[in_id, node.id],
                    );
                    let [in_off, out_off] = offsets[..] else {
                        unreachable!("one offset per operand")
                    };
                    let p = ReverseParams {
                        rank: rank as u32,
                        total: total as u32,
                        in_off,
                        out_off,
                        scale_leading,
                        dim_0: dims.first().copied().unwrap_or(1),
                        _p0: 0,
                        _p1: 0,
                    };
                    schedule.push(Step::Reverse { params: p });
                    let rk = reverse_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<ReverseParams>());
                    let bg = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("mahbot-rlx-wgpu reverse bg"),
                        layout: &rk.bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: arena_bind_buf(&arena, base).0,
                                    offset: arena_bind_buf(&arena, base).1,
                                    size: {
                                        let (b, l) = arena_bind_buf(&arena, base);
                                        aligned_bind_size(size, l, b.size())
                                    },
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: u.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: meta_buf.as_entire_binding(),
                            },
                        ],
                    });
                    uniforms.push(u);
                    bind_groups.push(bg);
                    continue;
                }
                // Host route. `Step::ReverseHost` derives its element width from the declared dtype, so it is
                // correct only for a tensor the arena really stores at that width: complex (its slot is `elems *
                // size_bytes` of interleaved lanes) and the four-byte reals keep this route; every other width is
                // refused loudly.
                let host_dtype = in_shape.dtype();
                assert_byte_offset_host_route(
                    &graph,
                    &arena,
                    node,
                    "move the flip to the device route",
                );
                assert!(
                    host_dtype.is_complex() || host_dtype.size_bytes() == 4,
                    "mahbot-rlx-wgpu: REFUSED (Reverse element width): the whole-arena host step moves \
                     `size_bytes` per element of a {host_dtype:?} tensor, but the arena stores \
                     real dtypes as one f32 lane per element, so the flip would move a different \
                     number of bytes than it permutes. Either widen the operand or move the flip \
                     to the device route."
                );
                schedule.push(Step::ReverseHost {
                    src_byte_off: arena.offset(in_id) as u32,
                    dst_byte_off: arena.offset(node.id) as u32,
                    dims,
                    rev_mask,
                    elem_bytes: host_dtype.size_bytes() as u32,
                });
            }
            Op::ArgMax { axis, keep_dim: _ } | Op::ArgMin { axis, keep_dim: _ } => {
                let in_shape = &graph.node(node.inputs[0]).shape;
                let rank = in_shape.rank();
                let outer: usize = (0..*axis)
                    .map(|i| in_shape.dim(i).unwrap_static())
                    .product::<usize>()
                    .max(1);
                let reduced = in_shape.dim(*axis).unwrap_static();
                let inner: usize = (*axis + 1..rank)
                    .map(|i| in_shape.dim(i).unwrap_static())
                    .product::<usize>()
                    .max(1);
                if let Some((base, size)) =
                    builtin_gpu_window(&dev.device, &arena, &[node.id, node.inputs[0]])
                {
                    let rel = |id: NodeId| ((arena.offset(id) as u64 - base) / 4) as u32;
                    let n = (outer * inner) as u32;
                    let is_max = matches!(node.op, Op::ArgMax { .. }) as u32;
                    let params = [
                        rel(node.id),
                        n,
                        1,
                        0,
                        rel(node.inputs[0]),
                        (outer * reduced * inner) as u32,
                        outer as u32,
                        reduced as u32,
                        inner as u32,
                        is_max,
                    ];
                    push_builtin_gpu_kernel(
                        &dev.device,
                        &arena,
                        crate::builtin_gpu_kernels::ARGREDUCE,
                        &params,
                        n,
                        base,
                        size,
                        &mut schedule,
                        &mut uniforms,
                        &mut bind_groups,
                    );
                    continue;
                }
                schedule.push(Step::ArgReduceHost {
                    src_byte_off: arena.offset(node.inputs[0]) as u32,
                    dst_byte_off: arena.offset(node.id) as u32,
                    outer: outer as u32,
                    reduced: reduced as u32,
                    inner: inner as u32,
                    is_max: matches!(node.op, Op::ArgMax { .. }),
                });
            }
            Op::AxialRope2d {
                end_x,
                end_y,
                head_dim,
                num_heads,
                theta,
                repeat_factor,
            } => {
                let in_id = node.inputs[0];
                let in_shape = &graph.node(in_id).shape;
                let batch = in_shape.dim(0).unwrap_static() as u32;
                let seq = in_shape.dim(1).unwrap_static() as u32;
                let hidden = in_shape.dim(2).unwrap_static() as u32;
                if wgpu_prefer_structure_host(&arena) {
                    schedule.push(Step::AxialRope2dHost {
                        src_byte_off: arena.offset(in_id) as u32,
                        dst_byte_off: arena.offset(node.id) as u32,
                        batch,
                        seq,
                        hidden,
                        end_x: *end_x as u32,
                        end_y: *end_y as u32,
                        head_dim: *head_dim as u32,
                        num_heads: *num_heads as u32,
                        theta: *theta,
                        repeat_factor: *repeat_factor as u32,
                    });
                } else {
                    let win = vec![node.id, in_id];
                    let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                    let fits = arena_span_bytes(&arena, &win) <= max_binding;
                    let mut scratch = arena.scratch_off as u64;
                    let (mut base, mut size, param_anchor) = arena_multi_op_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &mut scratch,
                        &win,
                    );
                    if !fits && !param_anchor {
                        base = arena_bind_window_covering_scratch_if_needed(
                            &arena, base, size, scratch,
                        );
                    }
                    let in_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        in_id,
                        &mut base,
                        &mut size,
                    );
                    let p = AxialRope2dParams {
                        batch,
                        seq,
                        hidden,
                        end_x: *end_x as u32,
                        end_y: *end_y as u32,
                        head_dim: *head_dim as u32,
                        num_heads: *num_heads as u32,
                        repeat_factor: *repeat_factor as u32,
                        theta: *theta,
                        in_off,
                        out_off: arena_local_off_elems(&arena, node.id, base),
                        n_total: batch * seq * hidden,
                    };
                    schedule.push(Step::AxialRope2d { params: p });
                    let sk = axial_rope2d_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<AxialRope2dParams>());
                    let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
            }
            Op::BatchNormInference { eps } if arena_binds_whole_at_zero(&dev.device, &arena) => {
                let x = node.inputs[0];
                let xd = node.shape.dims();
                let channels = xd.last().map_or(1, |d| d.unwrap_static() as u32);
                let n: u32 = xd.iter().map(|d| d.unwrap_static() as u32).product();
                let p = BatchNormInferenceParams {
                    n,
                    channels,
                    eps: *eps,
                    src_off: (arena.offset(x) / 4) as u32,
                    gamma_off: (arena.offset(node.inputs[1]) / 4) as u32,
                    beta_off: (arena.offset(node.inputs[2]) / 4) as u32,
                    mean_off: (arena.offset(node.inputs[3]) / 4) as u32,
                    var_off: (arena.offset(node.inputs[4]) / 4) as u32,
                    dst_off: (arena.offset(node.id) / 4) as u32,
                };
                schedule.push(Step::BatchNormInference {
                    params: p,
                    threads: n,
                });
                let sk = batch_norm_inference_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<BatchNormInferenceParams>());
                let bg = bind_op_output_window(&dev.device, sk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            // ── Native int8 `Quantize` / `Dequantize` path (`quant_i8.wgsl`) ── The affine table is
            // `vec4`-strided (a scalar array in a WGSL uniform has a 16-byte stride) and the packed-i8 writers
            // own a whole word (WGSL has no byte store).
            Op::Quantize {
                axis,
                scales,
                zero_points,
            }
            | Op::Dequantize {
                axis,
                scales,
                zero_points,
            } => {
                let is_quant = matches!(node.op, Op::Quantize { .. });
                let xd = node.shape.dims();
                let dims_usize: Vec<usize> = xd.iter().map(|d| d.unwrap_static()).collect();
                let n = dims_usize.iter().product::<usize>();
                let (chan_dim, inner) = match axis {
                    None => (1usize, n.max(1)),
                    Some(d) => (
                        dims_usize[*d],
                        dims_usize[*d + 1..].iter().product::<usize>().max(1),
                    ),
                };
                if chan_dim > QUANT_I8_MAX_CHAN || !arena_binds_whole_at_zero(&dev.device, &arena) {
                    schedule.push(host_op_step(&graph, node, &arena));
                } else {
                    let x_id = node.inputs[0];
                    let mut affine = [0u32; 24];
                    for c in 0..chan_dim.min(QUANT_I8_MAX_CHAN) {
                        affine[2 * c] = scales[c].to_bits();
                        affine[2 * c + 1] = zero_points[c] as u32;
                    }
                    let (a_off, out_off) = if is_quant {
                        (
                            (arena.offset(x_id) / 4) as u32,
                            arena.offset(node.id) as u32,
                        )
                    } else {
                        (
                            arena.offset(x_id) as u32,
                            (arena.offset(node.id) / 4) as u32,
                        )
                    };
                    let p = QuantI8Params {
                        n: n as u32,
                        chan_dim: chan_dim as u32,
                        inner: inner as u32,
                        a_off,
                        out_off,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                        affine,
                    };
                    let (kernel, threads) = if is_quant {
                        (QuantI8Kernel::Quantize, (n as u32).div_ceil(4))
                    } else {
                        (QuantI8Kernel::Dequantize, n as u32)
                    };
                    schedule.push(Step::QuantI8 {
                        params: p,
                        kernel,
                        threads,
                    });
                    let sk = if is_quant {
                        quantize_i8_kernel(&dev.device)
                    } else {
                        dequantize_i8_kernel(&dev.device)
                    };
                    let u = emit_uniform(std::mem::size_of::<QuantI8Params>());
                    let bg = bind_op_output_window(&dev.device, sk, &arena, node.id, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
            }
            Op::ScaledQuantScale {
                format,
                scale_layout,
            } if arena_binds_whole_at_zero(&dev.device, &arena) => {
                let x_id = node.inputs[0];
                let xs = graph.node(x_id).shape.dims();
                let cols = xs[xs.len() - 1].unwrap_static() as u32;
                let rows = graph.node(x_id).shape.num_elements().unwrap() as u32 / cols.max(1);
                let (scale_mode, block) = scale_layout.mode_block();
                let nblk = if scale_mode == 0 {
                    1
                } else {
                    cols.div_ceil(block.max(1))
                };
                let threads = if scale_mode == 0 {
                    1
                } else {
                    (rows * nblk).div_ceil(4)
                };
                let p = ScaledLowpParams {
                    a_byte_off: (arena.offset(x_id) / 4) as u32,
                    b_byte_off: 0,
                    a_scale_byte_off: arena.offset(node.id) as u32,
                    b_scale_byte_off: 0,
                    out_off: 0,
                    m: 0,
                    k: 0,
                    n: 0,
                    rows,
                    cols,
                    a_fmt: format.kernel_id(),
                    b_fmt: 0,
                    scale_mode,
                    block,
                };
                schedule.push(Step::ScaledLowp {
                    params: p,
                    kernel: ScaledLowpKernel::QuantScale,
                    threads,
                });
                let sk = scaled_quant_scale_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<ScaledLowpParams>());
                let bg = bind_op_output_window(&dev.device, sk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::ScaledQuantize {
                format,
                scale_layout,
            } if arena_binds_whole_at_zero(&dev.device, &arena) => {
                let x_id = node.inputs[0];
                let scale_id = node.inputs[1];
                let xs = graph.node(x_id).shape.dims();
                let cols = xs[xs.len() - 1].unwrap_static() as u32;
                let rows = graph.node(x_id).shape.num_elements().unwrap() as u32 / cols.max(1);
                let (scale_mode, block) = scale_layout.mode_block();
                let p = ScaledLowpParams {
                    a_byte_off: (arena.offset(x_id) / 4) as u32,
                    b_byte_off: 0,
                    a_scale_byte_off: arena.offset(scale_id) as u32,
                    b_scale_byte_off: 0,
                    out_off: arena.offset(node.id) as u32,
                    m: 0,
                    k: 0,
                    n: 0,
                    rows,
                    cols,
                    a_fmt: format.kernel_id(),
                    b_fmt: 0,
                    scale_mode,
                    block,
                };
                schedule.push(Step::ScaledLowp {
                    params: p,
                    kernel: ScaledLowpKernel::Quantize,
                    threads: (rows * cols).div_ceil(4),
                });
                let sk = scaled_quantize_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<ScaledLowpParams>());
                let bg = bind_op_output_window(&dev.device, sk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::ScaledMatMul {
                lhs_format,
                rhs_format,
                scale_layout,
            } if arena_binds_whole_at_zero(&dev.device, &arena) => {
                let lhs_id = node.inputs[0];
                let rhs_id = node.inputs[1];
                let ls_id = node.inputs[2];
                let rs_id = node.inputs[3];
                let ld = graph.node(lhs_id).shape.dims();
                let rd = graph.node(rhs_id).shape.dims();
                let m = ld[ld.len() - 2].unwrap_static() as u32;
                let k = ld[ld.len() - 1].unwrap_static() as u32;
                let n = rd[rd.len() - 2].unwrap_static() as u32;
                let (scale_mode, block) = scale_layout.mode_block();
                let p = ScaledLowpParams {
                    a_byte_off: arena.offset(lhs_id) as u32,
                    b_byte_off: arena.offset(rhs_id) as u32,
                    a_scale_byte_off: arena.offset(ls_id) as u32,
                    b_scale_byte_off: arena.offset(rs_id) as u32,
                    out_off: (arena.offset(node.id) / 4) as u32,
                    m,
                    k,
                    n,
                    rows: 0,
                    cols: 0,
                    a_fmt: lhs_format.kernel_id(),
                    b_fmt: rhs_format.kernel_id(),
                    scale_mode,
                    block,
                };
                schedule.push(Step::ScaledLowp {
                    params: p,
                    kernel: ScaledLowpKernel::MatmulDecode,
                    threads: 0,
                });
                let sk = scaled_matmul_decode_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<ScaledLowpParams>());
                let bg = bind_op_output_window(&dev.device, sk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            // The op list lives in `crate::supported_ops::routes_to_cpu_host` so the claim and the
            // route can be compared from outside this crate without a GPU.
            other if crate::supported_ops::routes_to_cpu_host(other) => {
                schedule.push(host_op_step(&graph, node, &arena));
            }
            Op::FftButterflyStage { stage, n_fft } => {
                let state = node.inputs[0];
                let state_shape = &graph.node(state).shape;
                assert_eq!(
                    state_shape.dtype(),
                    mahbot_rlx_ir::DType::F32,
                    "mahbot-rlx-wgpu Op::FftButterflyStage requires F32 state"
                );
                let gate = node.inputs[1];
                let rev = node.inputs[2];
                let tw_re = node.inputs[3];
                let tw_im = node.inputs[4];
                let win_ids = [node.id, state, gate, rev, tw_re, tw_im];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let state_raw = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    state,
                    &mut base,
                    &mut size,
                );
                let gate_raw = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    gate,
                    &mut base,
                    &mut size,
                );
                let rev_raw = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    rev,
                    &mut base,
                    &mut size,
                );
                let tw_re_raw = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    tw_re,
                    &mut base,
                    &mut size,
                );
                let tw_im_raw = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    tw_im,
                    &mut base,
                    &mut size,
                );
                let out_raw = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                let state_off = if arena_tensor_in_window(&arena, state, base, size) {
                    arena_local_off_elems(&arena, state, base)
                } else {
                    state_raw
                };
                let gate_off = if arena_tensor_in_window(&arena, gate, base, size) {
                    arena_local_off_elems(&arena, gate, base)
                } else {
                    gate_raw
                };
                let rev_off = if arena_tensor_in_window(&arena, rev, base, size) {
                    arena_local_off_elems(&arena, rev, base)
                } else {
                    rev_raw
                };
                let tw_re_off = if arena_tensor_in_window(&arena, tw_re, base, size) {
                    arena_local_off_elems(&arena, tw_re, base)
                } else {
                    tw_re_raw
                };
                let tw_im_off = if arena_tensor_in_window(&arena, tw_im, base, size) {
                    arena_local_off_elems(&arena, tw_im, base)
                } else {
                    tw_im_raw
                };
                let out_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                    arena_local_off_elems(&arena, node.id, base)
                } else {
                    out_raw
                };
                let batch = state_shape.dim(0).unwrap_static() as u32;
                let half = *n_fft / 2;
                let p = FftButterflyStageParams {
                    batch,
                    n_fft: *n_fft,
                    stage: *stage,
                    half,
                    state_off,
                    out_off,
                    gate_off,
                    rev_off,
                    tw_re_off,
                    tw_im_off,
                    _p0: 0,
                    _p1: 0,
                };
                schedule.push(Step::FftButterflyStage { params: p });
                let u = emit_uniform(std::mem::size_of::<FftButterflyStageParams>());
                let bg = bind_arena_window(
                    &dev.device,
                    fft_butterfly_stage_kernel(&dev.device),
                    &arena,
                    base,
                    size,
                    &u,
                );
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::ComplexNormSq => {
                let src = node.inputs[0];
                if graph.node(src).shape.dtype() != mahbot_rlx_ir::DType::C64 {
                    panic!(
                        "mahbot-rlx-wgpu ComplexNormSq: expected C64 input, got {:?}",
                        graph.node(src).shape.dtype()
                    );
                }
                let win_ids = [node.id, src];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let src_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    src,
                    &mut base,
                    &mut size,
                );
                let dst_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                let src_off = if arena_tensor_in_window(&arena, src, base, size) {
                    arena_local_off_elems(&arena, src, base)
                } else {
                    src_off
                };
                let dst_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                    arena_local_off_elems(&arena, node.id, base)
                } else {
                    dst_off
                };
                let p = ComplexWirtingerParams {
                    n: elems,
                    a_off: src_off,
                    b_off: 0,
                    c_off: dst_off,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                };
                schedule.push(Step::ComplexNormSq { params: p });
                let u = emit_uniform(std::mem::size_of::<ComplexWirtingerParams>());
                let bg = bind_arena_window(
                    &dev.device,
                    complex_norm_sq_kernel(&dev.device),
                    &arena,
                    base,
                    size,
                    &u,
                );
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::Conjugate => {
                let src = node.inputs[0];
                if graph.node(src).shape.dtype() != mahbot_rlx_ir::DType::C64 {
                    panic!(
                        "mahbot-rlx-wgpu Conjugate: expected C64 input, got {:?}",
                        graph.node(src).shape.dtype()
                    );
                }
                let win_ids = [node.id, src];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let src_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    src,
                    &mut base,
                    &mut size,
                );
                let dst_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                let src_off = if arena_tensor_in_window(&arena, src, base, size) {
                    arena_local_off_elems(&arena, src, base)
                } else {
                    src_off
                };
                let dst_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                    arena_local_off_elems(&arena, node.id, base)
                } else {
                    dst_off
                };
                let p = ComplexWirtingerParams {
                    n: elems,
                    a_off: src_off,
                    b_off: 0,
                    c_off: dst_off,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                };
                schedule.push(Step::ConjugateC64 { params: p });
                let u = emit_uniform(std::mem::size_of::<ComplexWirtingerParams>());
                let bg = bind_arena_window(
                    &dev.device,
                    conjugate_c64_kernel(&dev.device),
                    &arena,
                    base,
                    size,
                    &u,
                );
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::DoubleSingle(op) => {
                let dims = |id: NodeId| -> Vec<usize> {
                    graph
                        .node(id)
                        .shape
                        .dims()
                        .iter()
                        .map(|d| d.unwrap_static())
                        .collect()
                };
                let ins: Vec<Vec<usize>> = node.inputs.iter().map(|&i| dims(i)).collect();
                let refs: Vec<&[usize]> = ins.iter().map(|v| v.as_slice()).collect();
                let plan = mahbot_rlx_ir::double_single::DfPlan::from_pair_shapes(
                    op,
                    &refs,
                    &dims(node.id),
                )
                .unwrap_or_else(|e| panic!("mahbot-rlx-wgpu: {e}"));
                let mut win = vec![node.id];
                win.extend(node.inputs.iter().copied());
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let mut window_off = |id| {
                    arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        id,
                        &mut base,
                        &mut size,
                    )
                };
                let a_off = window_off(node.inputs[0]);
                let b_off = node.inputs.get(1).map_or(a_off, |&b| window_off(b));
                let mut p = crate::kernels::DoubleSingleParams::from_plan(op, &plan);
                p.a_off = a_off;
                p.b_off = b_off;
                p.out_off = arena_local_off_elems(&arena, node.id, base);
                schedule.push(Step::DoubleSingle { params: p });
                let sk = crate::kernels::double_single_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<crate::kernels::DoubleSingleParams>());
                let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::RoundToFormat { format, scaling } => {
                use mahbot_rlx_ir::FormatScaling;
                let in_id = node.inputs[0];
                let (mode, block) = match scaling {
                    FormatScaling::None => (0u32, 1u32),
                    FormatScaling::PerTensor => (1, 1),
                    FormatScaling::Block(b) => (2, *b),
                    FormatScaling::FineBlock(b) => (3, *b),
                };
                let mut win = vec![node.id, in_id];
                win.extend(node.inputs.get(1).copied());
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let mut window_off = |id| {
                    arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        id,
                        &mut base,
                        &mut size,
                    )
                };
                let in_off = window_off(in_id);
                let amax_off = node.inputs.get(1).map_or(0, |&a| window_off(a));
                let p = RoundToFormatParams {
                    n: node.shape.num_elements().unwrap() as u32,
                    last_dim: node
                        .shape
                        .dims()
                        .last()
                        .map_or(1, |d| d.unwrap_static())
                        .max(1) as u32,
                    block,
                    mode,
                    man_bits: format.man_bits as i32,
                    emin: format.emin(),
                    emax: format.emax(),
                    max_normal: format.max_normal,
                    in_off,
                    amax_off,
                    out_off: arena_local_off_elems(&arena, node.id, base),
                    _pad: 0,
                };
                schedule.push(Step::RoundToFormat { params: p });
                let sk = round_to_format_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<RoundToFormatParams>());
                let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::Scan { .. } => {
                // Host fallback (no unified memory): compile the body once, loop it on the CPU against a readback
                // of the arena span.
                schedule.push(Step::ScanHost {
                    desc: mahbot_rlx_cpu::rlx_scan_host_desc!(graph, node, |id| arena.offset(id)),
                });
            }
            Op::While { .. } => {
                schedule.push(host_op_step(&graph, node, &arena));
            }
            Op::ScatterNd { .. }
            | Op::ScatterElements { .. }
            | Op::GatherNd { .. }
            | Op::GatherElements { .. } => {
                let thunk = mahbot_rlx_cpu::rlx_indexing_thunk!(graph, node, |id| arena.offset(id))
                    .force_indices_f32();

                let is_scatter =
                    matches!(node.op, Op::ScatterNd { .. } | Op::ScatterElements { .. });
                let data_id = node.inputs[0];
                let idx_id = node.inputs[1];
                let upd_id = if is_scatter { node.inputs[2] } else { data_id };

                let planned = if mahbot_rlx_ir::env::flag("RLX_WGPU_INDEXING_HOST") {
                    None
                } else {
                    mahbot_rlx_gpu_host::indexing_plan::plan_indexing(&thunk)
                };
                let planned = planned.filter(|l| {
                    !matches!(
                        l.kind,
                        IndexKind::ScatterElements {
                            reduction: IndexReduction::Add,
                            ..
                        } | IndexKind::ScatterNd {
                            reduction: IndexReduction::Add,
                            ..
                        }
                    )
                });

                let Some(l) = planned else {
                    schedule.push(Step::CpuIndexing { thunk });
                    continue;
                };

                // Bind window over every operand: an absolute offset with an output-only binding is how
                // FusedResidualLN wrote all zeros on F5-scale arenas. All four must land inside one window.
                let win_ids = [node.id, data_id, idx_id, upd_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let mut local_off = |id, base: &mut u64, size: &mut u64| -> u32 {
                    let off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        id,
                        base,
                        size,
                    );
                    if arena_tensor_in_window(&arena, id, *base, *size) {
                        arena_local_off_elems(&arena, id, *base)
                    } else {
                        off
                    }
                };
                let data_off = local_off(data_id, &mut base, &mut size);
                let idx_off = local_off(idx_id, &mut base, &mut size);
                let upd_off = local_off(upd_id, &mut base, &mut size);
                let dst_off = local_off(node.id, &mut base, &mut size);
                let data_off = if arena_tensor_in_window(&arena, data_id, base, size) {
                    arena_local_off_elems(&arena, data_id, base)
                } else {
                    data_off
                };
                let idx_off = if arena_tensor_in_window(&arena, idx_id, base, size) {
                    arena_local_off_elems(&arena, idx_id, base)
                } else {
                    idx_off
                };
                let upd_off = if arena_tensor_in_window(&arena, upd_id, base, size) {
                    arena_local_off_elems(&arena, upd_id, base)
                } else {
                    upd_off
                };

                let meta_buf = dev.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("mahbot-rlx-wgpu indexing_nd meta"),
                    size: (l.meta.len() * 4).max(4) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                dev.queue
                    .write_buffer(&meta_buf, 0, bytemuck::cast_slice(&l.meta));
                let base_params = IndexingNdParams {
                    n: l.n,
                    data_off,
                    idx_off,
                    upd_off,
                    dst_off,
                    dst_len: l.dst_len,
                    rank: 0,
                    axis: 0,
                    axis_dim: 0,
                    k: 0,
                    slice: 0,
                    tuples_per_batch: 0,
                    batch_stride: 0,
                    reduction: 0,
                    src_len: 0,
                    flags: 0,
                };

                let mut emit = |params: IndexingNdParams, which: IndexingNdKernel| {
                    let k = match which {
                        IndexingNdKernel::GatherNd => gather_nd_kernel(&dev.device),
                        IndexingNdKernel::GatherElements => gather_elements_kernel(&dev.device),
                        IndexingNdKernel::ScatterElements => scatter_elements_kernel(&dev.device),
                        IndexingNdKernel::ScatterNd => scatter_nd_reduce_kernel(&dev.device),
                        IndexingNdKernel::CopySanitize => copy_sanitize_kernel(&dev.device),
                    };
                    let u = emit_uniform(std::mem::size_of::<IndexingNdParams>());
                    let bg = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("mahbot-rlx-wgpu indexing_nd bg"),
                        layout: &k.bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: arena_bind_buf(&arena, base).0,
                                    offset: arena_bind_buf(&arena, base).1,
                                    size: {
                                        let (b, lg) = arena_bind_buf(&arena, base);
                                        aligned_bind_size(size, lg, b.size())
                                    },
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: u.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: meta_buf.as_entire_binding(),
                            },
                        ],
                    });
                    schedule.push(Step::IndexingNd {
                        params,
                        kernel: which,
                    });
                    uniforms.push(u);
                    bind_groups.push(bg);
                };

                if let Some(pro) = l.prologue
                    && l.dst_len > 0
                {
                    let mut p = base_params;
                    p.n = l.dst_len;
                    p.src_len = pro.src_len;
                    p.flags = (pro.do_copy & 1) | ((pro.do_sanitize & 1) << 1);
                    emit(p, IndexingNdKernel::CopySanitize);
                }

                let mut p = base_params;
                let which = match l.kind {
                    IndexKind::GatherNd {
                        k,
                        slice,
                        tuples_per_batch,
                        batch_stride,
                    } => {
                        p.k = k;
                        p.slice = slice;
                        p.tuples_per_batch = tuples_per_batch;
                        p.batch_stride = batch_stride;
                        IndexingNdKernel::GatherNd
                    }
                    IndexKind::GatherElements {
                        rank,
                        axis,
                        axis_dim,
                        data_len,
                    } => {
                        p.rank = rank;
                        p.axis = axis;
                        p.axis_dim = axis_dim;
                        p.dst_len = data_len;
                        IndexingNdKernel::GatherElements
                    }
                    IndexKind::ScatterElements { rank, axis, .. } => {
                        p.rank = rank;
                        p.axis = axis;
                        IndexingNdKernel::ScatterElements
                    }
                    IndexKind::ScatterNd { k, slice, .. } => {
                        p.k = k;
                        p.slice = slice;
                        IndexingNdKernel::ScatterNd
                    }
                };
                emit(p, which);
            }
            Op::Custom { name, attrs, .. } => match name.as_str() {
                crate::unfuse::STRIDED_BMM => {
                    // Batched matmul reading A / B straight from their base tensors through strided views
                    // (`fold_strided_bmm`).
                    let v = crate::unfuse::StridedBmm::decode(attrs);
                    let (a_id, b_id) = (node.inputs[0], node.inputs[1]);
                    let (batch, m, n) = (v.batch, v.m, v.n);
                    let ids = [node.id, a_id, b_id];
                    let mut scratch = arena.scratch_off as u64;
                    let (mut base, mut size, _anchor) = arena_multi_op_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &mut scratch,
                        &ids,
                    );
                    for id in ids {
                        let _ = arena_off_in_bind_window(
                            &graph,
                            &param_offsets,
                            &dev.device,
                            &arena,
                            &mut schedule,
                            &mut scratch,
                            id,
                            &mut base,
                            &mut size,
                        );
                    }
                    for id in ids {
                        assert!(
                            arena_tensor_in_window(&arena, id, base, size),
                            "mahbot-rlx-wgpu strided_bmm: operand {id:?} outside the bind window"
                        );
                    }
                    let local = |id| arena_local_off_elems(&arena, id, base);
                    let p = MatmulStridedParams {
                        m,
                        k: v.k,
                        n,
                        batch,
                        b2: v.b2,
                        c_off: local(node.id) + v.c[0],
                        c_s0: v.c[1],
                        c_s1: v.c[2],
                        a_off: local(a_id) + v.a[0],
                        a_s0: v.a[1],
                        a_s1: v.a[2],
                        a_sr: v.a[3],
                        a_sc: v.a[4],
                        b_off: local(b_id) + v.b[0],
                        b_s0: v.b[1],
                        b_s1: v.b[2],
                        b_sr: v.b[3],
                        b_sc: v.b[4],
                        c_sr: v.c[3],
                        c_sc: v.c[4],
                    };
                    schedule.push(Step::MatmulStrided { params: p });
                    let sk = crate::kernels::matmul_coop_f32_strided_kernel(&dev.device)
                        .expect("fold_strided_bmm runs only with cooperative matrix");
                    let u = emit_uniform(std::mem::size_of::<MatmulStridedParams>());
                    let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
                "mahbot.gather_packed" => {
                    let table_id = node.inputs[0];
                    let idx_id = node.inputs[1];
                    assert!(
                        attrs.len() == 12,
                        "mahbot-rlx-wgpu: REFUSED (mahbot.gather_packed attributes): the op takes exactly \
                         12 attribute bytes [cols, rows, bias], got {}",
                        attrs.len()
                    );
                    let attr =
                        |i: usize| u32::from_le_bytes(attrs[i * 4..i * 4 + 4].try_into().unwrap());
                    let (cols, rows, bias) = (attr(0), attr(1), attr(2));
                    // Q8_0 only — the scheme is not on the wire because the route serves no other, and every other
                    // scheme's block geometry would give a plausible wrong `row_bytes`, i.e. a silently misread table.
                    let scheme = mahbot_rlx_ir::QuantScheme::GgufQ8_0;
                    assert!(
                        graph.node(table_id).shape.dtype() == mahbot_rlx_ir::DType::U8,
                        "mahbot-rlx-wgpu: REFUSED (mahbot.gather_packed table dtype): the table must be a \
                         U8 parameter of packed bytes, got {:?}",
                        graph.node(table_id).shape.dtype()
                    );
                    assert!(
                        rows > 0 && cols > 0,
                        "mahbot-rlx-wgpu: REFUSED (mahbot.gather_packed geometry): the table declares \
                         rows={rows}, cols={cols}; a zero row leaves an index nothing to clamp \
                         to, and a zero width writes no element. This route refuses the table \
                         rather than dispatch a step that reads or writes nothing."
                    );
                    let block_elems = scheme.gguf_block_size() as usize;
                    assert!(
                        (cols as usize).is_multiple_of(block_elems),
                        "mahbot-rlx-wgpu: REFUSED (mahbot.gather_packed row width): a row of {cols} elements \
                         is not a whole number of Q8_0 blocks ({block_elems}), so the row has no \
                         packed stride. Widen the table and gather the widened table instead."
                    );
                    let blocks_per_row = (cols as usize / block_elems) as u32;
                    let row_bytes = blocks_per_row as u64 * scheme.gguf_block_bytes() as u64;
                    let table_bytes = graph.node(table_id).shape.num_elements().unwrap_or(0) as u64;
                    let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                    // The row stride the kernel applies has to be the one the tensor actually has: a mismatch reads
                    // every row after the first from the wrong bytes, and Q8_0 garbage is plausible weight data.
                    assert!(
                        table_bytes == rows as u64 * row_bytes,
                        "mahbot-rlx-wgpu: REFUSED (mahbot.gather_packed row stride): the table declares \
                         {table_bytes} bytes, but the attrs' geometry (rows={rows}, cols={cols}, \
                         row_bytes={row_bytes}) is {} bytes — the packed row stride does not \
                         match the tensor",
                        rows as u64 * row_bytes
                    );
                    // One storage-binding window, or nothing: a windowed read of a
                    // packed table would stride into the wrong rows silently. The
                    // window is the one the bind group is given below, not the table's
                    // own length: the binding starts at the table's 256-byte-aligned
                    // base, so it can be up to 255 bytes longer.
                    let table_tag = arena.offset(table_id);
                    let (t_buf, t_raw) = arena.resolve_w(table_tag);
                    const TBL_ALIGN: u64 = 256;
                    let t_base = (t_raw as u64 / TBL_ALIGN) * TBL_ALIGN;
                    let t_needed = (t_raw as u64 + table_bytes - t_base).max(4);
                    // The size the bind group is actually handed — rounded up to 4
                    // and clamped to the buffer's capacity — so a table inside the
                    // rounding is refused here rather than by a raw wgpu validation
                    // error.
                    let t_bind = aligned_bind_size(t_needed, t_base, t_buf.size());
                    assert!(
                        t_bind.is_some_and(|s| s.get() <= max_binding),
                        "mahbot-rlx-wgpu: REFUSED (mahbot.gather_packed binding window): the table is \
                         bound as {} bytes ({table_bytes} of it, from base {t_base}) and does not \
                         fit one storage-binding window ({max_binding}) — this route refuses \
                         rather than read the wrong bytes. Widen the table, or gather it on a \
                         backend whose binding window is larger.",
                        t_bind.map_or(0, |s| s.get())
                    );
                    // The indices and the output are addressed by ABSOLUTE arena offset, so only the whole arena bound
                    // at base zero is correct. Refuse here, by this route's name, rather than let the generic
                    // bind-window assert speak for it.
                    assert!(
                        arena.binds_whole_at_base_zero(max_binding),
                        "mahbot-rlx-wgpu: REFUSED (mahbot.gather_packed arena window): this route reads the \
                         indices and writes the output by ABSOLUTE arena offset, so it needs the \
                         whole arena bound at base zero; this arena ({} bytes, sharded={}) does \
                         not fit one binding window ({max_binding}) or is striped. Unstripe it, \
                         or move the graph to a backend that can.",
                        arena.size,
                        arena.is_sharded()
                    );
                    // A table parked in the weight buffer can straddle two weight shards: `resolve_w` returns the
                    // shard it starts in and the binding clamps to that shard's end, so the shader would read zeros
                    // past the boundary.
                    if crate::buffer::is_weight_off(table_tag) {
                        let raw = crate::buffer::raw_weight_off(table_tag);
                        let shard = arena.weight_shard_size;
                        assert!(
                            shard == 0
                                || table_bytes == 0
                                || raw / shard == (raw + table_bytes as usize - 1) / shard,
                            "mahbot-rlx-wgpu: REFUSED (mahbot.gather_packed weight shards): the packed table \
                             ({table_bytes} bytes at weight offset {raw}) straddles two weight \
                             shards (shard size {shard}) and this route binds it whole. Raise the \
                             shard cap, or widen the table."
                        );
                    }
                    let idx_dims = graph.node(idx_id).shape.dims();
                    let n_idx: u32 = idx_dims.iter().map(|d| d.unwrap_static() as u32).product();
                    assert!(
                        node.shape.num_elements() == Some(n_idx as usize * cols as usize),
                        "mahbot-rlx-wgpu: REFUSED (mahbot.gather_packed output shape): the node declares {:?} \
                         elements, but gathering {n_idx} rows of {cols} elements writes {}",
                        node.shape.num_elements(),
                        n_idx as usize * cols as usize
                    );
                    // The shader's table offsets are relative to the 256-byte-aligned base `t_base` the binding starts
                    // at, whatever buffer it is in.
                    let params = GatherPackedParams {
                        n_idx,
                        cols,
                        rows,
                        blocks_per_row,
                        tbl_byte_off: (t_raw as u64 - t_base) as u32,
                        idx_off: arena_local_off_elems(&arena, idx_id, 0),
                        out_off: arena_local_off_elems(&arena, node.id, 0),
                        idx_bias: bias as f32,
                    };
                    schedule.push(Step::GatherPacked { params });
                    let gk = gather_packed_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<GatherPackedParams>());
                    let (bind_buf, bind_local) = arena_bind_buf(&arena, 0);
                    let arena_bytes = (arena.size as u64).min(bind_buf.size()).max(256);
                    let bg = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("mahbot-rlx-wgpu gather_packed bg"),
                        layout: &gk.bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: bind_buf,
                                    offset: bind_local,
                                    size: aligned_bind_size(
                                        arena_bytes,
                                        bind_local,
                                        bind_buf.size(),
                                    ),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: u.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: t_buf,
                                    offset: t_base,
                                    size: t_bind,
                                }),
                            },
                        ],
                    });
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
                other
                    if crate::wgpu_gpu_custom::has_gpu_kernel(other)
                        && node.inputs.len() <= 8
                        && !std::iter::once(node.id)
                            .chain(node.inputs.iter().copied())
                            .any(|id| crate::buffer::is_weight_off(arena.offset(id))) =>
                {
                    let gk = crate::wgpu_gpu_custom::lookup(other).unwrap();
                    let mut ids = vec![node.id];
                    ids.extend(node.inputs.iter().copied());
                    let (base, size) = arena_window_for_nodes(&dev.device, &arena, &ids);
                    let rel = |id: NodeId| ((arena.offset(id) as u64 - base) / 4) as u32;
                    let out_elems = node.shape.num_elements().unwrap() as u32;
                    let mut params: Vec<u32> =
                        vec![rel(node.id), out_elems, node.inputs.len() as u32, 0];
                    for &in_id in &node.inputs {
                        params.push(rel(in_id));
                        params.push(graph.node(in_id).shape.num_elements().unwrap() as u32);
                    }
                    let kernel = crate::wgpu_gpu_custom::get_or_build_pipeline(&dev.device, &*gk);
                    let pbuf = crate::wgpu_gpu_custom::make_params_buffer(&dev.device, &params);
                    let bg =
                        bind_arena_window(&dev.device, kernel.as_ref(), &arena, base, size, &pbuf);
                    let workgroups = gk.workgroups(out_elems);
                    schedule.push(Step::WgpuGpuKernel {
                        name: other.to_string(),
                        workgroups,
                    });
                    uniforms.push(pbuf);
                    bind_groups.push(bg);
                }
                other if crate::custom_host::has_host_kernel(other) => {
                    assert_custom_host_slots(&graph, &arena, node, other);
                    let in_specs: Vec<(usize, mahbot_rlx_ir::Shape)> = node
                        .inputs
                        .iter()
                        .map(|&id| (arena.offset(id), graph.node(id).shape.clone()))
                        .collect();
                    schedule.push(Step::CustomHost {
                        name: other.to_string(),
                        in_specs,
                        out_byte_off: arena.offset(node.id),
                        out_shape: node.shape.clone(),
                        attrs: attrs.clone(),
                    });
                }
                other => panic!("mahbot-rlx-wgpu: unsupported Op::Custom('{other}')"),
            },
            Op::GroupedMatMul => {
                let in_id = node.inputs[0];
                let w_id = node.inputs[1];
                let idx_id = node.inputs[2];
                let gd = mahbot_rlx_ir::shape::grouped_matmul_dims(
                    &graph.node(in_id).shape,
                    &graph.node(w_id).shape,
                    Some(&node.shape),
                )
                .unwrap_or_else(|e| panic!("mahbot-rlx-wgpu: node {:?}: {e}", node.id));
                let (m, k, n, ne) = (gd.m as u32, gd.k as u32, gd.n as u32, gd.num_experts as u32);
                let p = GroupedMatmulParams {
                    m,
                    k,
                    n,
                    num_experts: ne,
                    in_off: (arena.offset(in_id) / 4) as u32,
                    w_off: (arena.offset(w_id) / 4) as u32,
                    idx_off: (arena.offset(idx_id) / 4) as u32,
                    out_off: (arena.offset(node.id) / 4) as u32,
                };
                schedule.push(Step::GroupedMatmul { params: p });
                let gk = grouped_matmul_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<GroupedMatmulParams>());
                let bg = bind_op_output_window(&dev.device, gk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::DequantGroupedMatMul { scheme } => {
                let in_id = node.inputs[0];
                let w_id = node.inputs[1];
                let idx_id = node.inputs[2];
                let in_dims = graph.node(in_id).shape.dims();
                let out_dims = node.shape.dims();
                let m = in_dims[0].unwrap_static() as u32;
                let k = in_dims[1].unwrap_static() as u32;
                let n = out_dims[out_dims.len() - 1].unwrap_static() as u32;
                let block_elems = scheme.gguf_block_size() as usize;
                let block_bytes = scheme.gguf_block_bytes() as usize;
                let slab_bytes = (k as usize * n as usize) / block_elems * block_bytes;
                let total_bytes = graph.node(w_id).shape.num_elements().unwrap();
                let ne = (total_bytes / slab_bytes.max(1)) as u32;
                schedule.push(Step::DequantGroupedMatmulGguf {
                    m,
                    k,
                    n,
                    num_experts: ne,
                    scheme_id: crate::gguf_host::gguf_scheme_id(*scheme),
                    x_byte_off: arena.offset(in_id) as u64,
                    w_byte_off: arena.offset(w_id) as u64,
                    idx_byte_off: arena.offset(idx_id) as u64,
                    out_byte_off: arena.offset(node.id) as u64,
                });
            }
            Op::DequantGroupedMatMulMlx { scheme } => {
                let in_id = node.inputs[0];
                let in_dims = graph.node(in_id).shape.dims();
                let out_dims = node.shape.dims();
                let m = in_dims[in_dims.len() - 2].unwrap_static() as u32;
                let k = in_dims[in_dims.len() - 1].unwrap_static() as u32;
                let n = out_dims[out_dims.len() - 1].unwrap_static() as u32;
                let ne = graph.node(node.inputs[2]).shape.dims()[0].unwrap_static() as u32;
                schedule.push(Step::DequantGroupedMatmulMlxHost {
                    m,
                    k,
                    n,
                    num_experts: ne,
                    scheme: *scheme,
                    x_byte_off: arena.offset(in_id) as u64,
                    w_byte_off: arena.offset(node.inputs[1]) as u64,
                    scale_byte_off: arena.offset(node.inputs[2]) as u64,
                    zp_byte_off: arena.offset(node.inputs[3]) as u64,
                    idx_byte_off: arena.offset(node.inputs[4]) as u64,
                    out_byte_off: arena.offset(node.id) as u64,
                    scale_bf16: graph.node(node.inputs[2]).shape.dtype()
                        == mahbot_rlx_ir::DType::BF16,
                });
            }
            Op::TopK { k } => {
                let in_id = node.inputs[0];
                let in_dims = graph.node(in_id).shape.dims();
                let inner = in_dims.last().unwrap().unwrap_static() as u32;
                let outer: u32 = in_dims[..in_dims.len() - 1]
                    .iter()
                    .map(|d| d.unwrap_static() as u32)
                    .product::<u32>()
                    .max(1);
                let p = TopKParams {
                    outer,
                    inner,
                    k: *k as u32,
                    in_off: (arena.offset(in_id) / 4) as u32,
                    out_off: (arena.offset(node.id) / 4) as u32,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::TopK { params: p });
                let tk = topk_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<TopKParams>());
                let bg = bind_op_output_window(&dev.device, tk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::ScatterAdd { axis } => {
                assert_eq!(
                    *axis, 0,
                    "mahbot-rlx-wgpu: ScatterAdd axis {{axis}} reached the backend; \
                 LowerScatterAddAxis must run first"
                );
                let upd_id = node.inputs[0];
                let idx_id = node.inputs[1];
                let upd_dims = graph.node(upd_id).shape.dims();
                let out_dims = node.shape.dims();
                let num_updates = upd_dims[0].unwrap_static() as u32;
                let trailing: u32 = upd_dims
                    .iter()
                    .skip(1)
                    .map(|d| d.unwrap_static() as u32)
                    .product::<u32>()
                    .max(1);
                let out_dim = out_dims[0].unwrap_static() as u32;
                let out_total = out_dim * trailing;

                let common = ScatterAddParams {
                    op: 0,
                    out_off: (arena.offset(node.id) / 4) as u32,
                    upd_off: (arena.offset(upd_id) / 4) as u32,
                    idx_off: (arena.offset(idx_id) / 4) as u32,
                    out_total,
                    num_updates,
                    trailing,
                    out_dim,
                };
                let sk = scatter_add_kernel(&dev.device);

                schedule.push(Step::ScatterAdd { params: common });
                let u0 = emit_uniform(std::mem::size_of::<ScatterAddParams>());
                let bg0 = bind_op_output_window(&dev.device, sk, &arena, node.id, &u0);
                uniforms.push(u0);
                bind_groups.push(bg0);

                let mut acc = common;
                acc.op = 1;
                schedule.push(Step::ScatterAdd { params: acc });
                let u1 = emit_uniform(std::mem::size_of::<ScatterAddParams>());
                let bg1 = bind_op_output_window(&dev.device, sk, &arena, node.id, &u1);
                uniforms.push(u1);
                bind_groups.push(bg1);
            }
            Op::FusedResidualLN { has_bias, eps } => {
                let x_id = node.inputs[0];
                let r_id = node.inputs[1];
                let (bias_id, g_id, b_id) = if *has_bias {
                    (node.inputs[2], node.inputs[3], node.inputs[4])
                } else {
                    (x_id, node.inputs[2], node.inputs[3]) // bias unused
                };
                let in_dims = node.shape.dims();
                let inner = in_dims[in_dims.len() - 1].unwrap_static() as u32;
                let total: u32 = in_dims.iter().map(|d| d.unwrap_static() as u32).product();
                let outer = total / inner.max(1);
                let win_ids = [node.id, x_id, r_id, bias_id, g_id, b_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    x_id,
                    &mut base,
                    &mut size,
                );
                let residual_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    r_id,
                    &mut base,
                    &mut size,
                );
                let bias_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    bias_id,
                    &mut base,
                    &mut size,
                );
                let gamma_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    g_id,
                    &mut base,
                    &mut size,
                );
                let beta_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    b_id,
                    &mut base,
                    &mut size,
                );
                let out_off = arena_local_off_elems(&arena, node.id, base);
                let in_off = if arena_tensor_in_window(&arena, x_id, base, size) {
                    arena_local_off_elems(&arena, x_id, base)
                } else {
                    in_off
                };
                let residual_off = if arena_tensor_in_window(&arena, r_id, base, size) {
                    arena_local_off_elems(&arena, r_id, base)
                } else {
                    residual_off
                };
                let bias_off = if arena_tensor_in_window(&arena, bias_id, base, size) {
                    arena_local_off_elems(&arena, bias_id, base)
                } else {
                    bias_off
                };
                let gamma_off = if arena_tensor_in_window(&arena, g_id, base, size) {
                    arena_local_off_elems(&arena, g_id, base)
                } else {
                    gamma_off
                };
                let beta_off = if arena_tensor_in_window(&arena, b_id, base, size) {
                    arena_local_off_elems(&arena, b_id, base)
                } else {
                    beta_off
                };
                let out_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                    arena_local_off_elems(&arena, node.id, base)
                } else {
                    out_off
                };
                let p = FusedResidualLnParams {
                    outer,
                    inner,
                    in_off,
                    residual_off,
                    bias_off,
                    gamma_off,
                    beta_off,
                    out_off,
                    eps_bits: eps.to_bits(),
                    has_bias: if *has_bias { 1 } else { 0 },
                    _p0: 0,
                    _p1: 0,
                };
                schedule.push(Step::FusedResidualLn { params: p });
                let frk = fused_residual_ln_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<FusedResidualLnParams>());
                let bg = bind_arena_window(&dev.device, frk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::FusedResidualRmsNorm { has_bias, eps } => {
                let x_id = node.inputs[0];
                let r_id = node.inputs[1];
                let (bias_id, g_id, b_id) = if *has_bias {
                    (node.inputs[2], node.inputs[3], node.inputs[4])
                } else {
                    (x_id, node.inputs[2], node.inputs[3])
                };
                let in_dims = node.shape.dims();
                let inner = in_dims[in_dims.len() - 1].unwrap_static() as u32;
                let total: u32 = in_dims.iter().map(|d| d.unwrap_static() as u32).product();
                let outer = total / inner.max(1);
                let win_ids = [node.id, x_id, r_id, bias_id, g_id, b_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    x_id,
                    &mut base,
                    &mut size,
                );
                let residual_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    r_id,
                    &mut base,
                    &mut size,
                );
                let bias_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    bias_id,
                    &mut base,
                    &mut size,
                );
                let gamma_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    g_id,
                    &mut base,
                    &mut size,
                );
                let beta_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    b_id,
                    &mut base,
                    &mut size,
                );
                let p = FusedResidualRmsNormParams {
                    outer,
                    inner,
                    in_off,
                    residual_off,
                    bias_off,
                    gamma_off,
                    beta_off,
                    out_off: arena_local_off_elems(&arena, node.id, base),
                    eps_bits: eps.to_bits(),
                    has_bias: if *has_bias { 1 } else { 0 },
                    _p0: 0,
                    _p1: 0,
                };
                schedule.push(Step::FusedResidualRmsNorm { params: p });
                let frk = fused_residual_rms_norm_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<FusedResidualRmsNormParams>());
                let bg = bind_arena_window(&dev.device, frk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::AdaLayerNorm { norm, eps } => {
                let x_id = node.inputs[0];
                let scale_id = node.inputs[1];
                let shift_id = node.inputs[2];
                let in_dims = node.shape.dims();
                let inner = in_dims[in_dims.len() - 1].unwrap_static() as u32;
                let total: u32 = in_dims.iter().map(|d| d.unwrap_static() as u32).product();
                let outer = total / inner.max(1);
                let x_dims: Vec<usize> = in_dims.iter().map(|d| d.unwrap_static()).collect();
                let mod_dims: Vec<usize> = graph
                    .node(scale_id)
                    .shape
                    .dims()
                    .iter()
                    .map(|d| d.unwrap_static())
                    .collect();
                let lead_pack = ada_modulation_lead_pack(&x_dims, &mod_dims);
                let win_ids = [node.id, x_id, scale_id, shift_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    x_id,
                    &mut base,
                    &mut size,
                );
                let scale_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    scale_id,
                    &mut base,
                    &mut size,
                );
                let shift_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    shift_id,
                    &mut base,
                    &mut size,
                );
                let out_off = arena_local_off_elems(&arena, node.id, base);
                let in_off = if arena_tensor_in_window(&arena, x_id, base, size) {
                    arena_local_off_elems(&arena, x_id, base)
                } else {
                    in_off
                };
                let scale_off = if arena_tensor_in_window(&arena, scale_id, base, size) {
                    arena_local_off_elems(&arena, scale_id, base)
                } else {
                    scale_off
                };
                let shift_off = if arena_tensor_in_window(&arena, shift_id, base, size) {
                    arena_local_off_elems(&arena, shift_id, base)
                } else {
                    shift_off
                };
                let p = AdaLayerNormParams {
                    outer,
                    inner,
                    in_off,
                    scale_off,
                    shift_off,
                    out_off,
                    eps_bits: eps.to_bits(),
                    layer_norm: u32::from(matches!(norm, AdaNormKind::LayerNorm)),
                    lead_pack: lead_pack_uniform(lead_pack),
                };
                schedule.push(Step::AdaLayerNorm { params: p });
                let ak = ada_layer_norm_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<AdaLayerNormParams>());
                let bg = bind_arena_window(&dev.device, ak, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::GatedResidual => {
                let x_id = node.inputs[0];
                let y_id = node.inputs[1];
                let gate_id = node.inputs[2];
                let in_dims = node.shape.dims();
                let inner = in_dims[in_dims.len() - 1].unwrap_static() as u32;
                let total: u32 = in_dims.iter().map(|d| d.unwrap_static() as u32).product();
                let outer = total / inner.max(1);
                let x_dims: Vec<usize> = in_dims.iter().map(|d| d.unwrap_static()).collect();
                let gate_dims: Vec<usize> = graph
                    .node(gate_id)
                    .shape
                    .dims()
                    .iter()
                    .map(|d| d.unwrap_static())
                    .collect();
                let lead_pack = ada_modulation_lead_pack(&x_dims, &gate_dims);
                let win_ids = [node.id, x_id, y_id, gate_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let x_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    x_id,
                    &mut base,
                    &mut size,
                );
                let y_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    y_id,
                    &mut base,
                    &mut size,
                );
                let gate_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    gate_id,
                    &mut base,
                    &mut size,
                );
                let out_off = arena_local_off_elems(&arena, node.id, base);
                let x_off = if arena_tensor_in_window(&arena, x_id, base, size) {
                    arena_local_off_elems(&arena, x_id, base)
                } else {
                    x_off
                };
                let y_off = if arena_tensor_in_window(&arena, y_id, base, size) {
                    arena_local_off_elems(&arena, y_id, base)
                } else {
                    y_off
                };
                let gate_off = if arena_tensor_in_window(&arena, gate_id, base, size) {
                    arena_local_off_elems(&arena, gate_id, base)
                } else {
                    gate_off
                };
                let p = GatedResidualParams {
                    outer,
                    inner,
                    x_off,
                    y_off,
                    gate_off,
                    out_off,
                    _pre0: 0,
                    _pre1: 0,
                    lead_pack: lead_pack_uniform(lead_pack),
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                    _pad3: 0,
                };
                schedule.push(Step::GatedResidual { params: p });
                let gk = gated_residual_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<GatedResidualParams>());
                let bg = bind_arena_window(&dev.device, gk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::DequantMatMul { scheme } => {
                use mahbot_rlx_ir::QuantScheme;
                let x_id = node.inputs[0];
                let w_id = node.inputs[1];
                let out_total = node.shape.num_elements().unwrap_or(0) as u32;
                let n = node.shape.dim(node.shape.rank() - 1).unwrap_static() as u32;
                let m = out_total / n.max(1);
                let x_total = graph.node(x_id).shape.num_elements().unwrap_or(0) as u32;
                let k = x_total / m.max(1);
                if scheme.is_gguf() {
                    schedule.push(Step::DequantMatmulGguf {
                        m,
                        k,
                        n,
                        scheme_id: crate::gguf_host::gguf_scheme_id(*scheme),
                        x_byte_off: arena.offset(x_id) as u64,
                        w_byte_off: arena.offset(w_id) as u64,
                        out_byte_off: arena.offset(node.id) as u64,
                    });
                } else if matches!(
                    scheme,
                    QuantScheme::Int8Block { .. } | QuantScheme::Int8BlockAsym { .. }
                ) && (crate::device::coop_discrete_backend()
                    // The GPU kernel takes `u32` f32-word offsets, which truncate a parked
                    // weight's tagged offset; the host step takes u64 and resolves the buffer.
                    || node.inputs.iter().chain(std::iter::once(&node.id)).any(|&id| {
                        let off = arena.offset(id);
                        crate::buffer::is_weight_off(off) || off / 4 > u32::MAX as usize
                    }))
                {
                    let (block_size, is_asymmetric) = match scheme {
                        QuantScheme::Int8Block { block_size } => (*block_size, false),
                        QuantScheme::Int8BlockAsym { block_size } => (*block_size, true),
                        _ => unreachable!(),
                    };
                    let scale_id = node.inputs[2];
                    let zp_id = node.inputs[3];
                    schedule.push(Step::DequantMatmulInt8Host {
                        m,
                        k,
                        n,
                        block_size,
                        is_asymmetric,
                        x_byte_off: arena.offset(x_id) as u64,
                        w_byte_off: arena.offset(w_id) as u64,
                        scale_byte_off: arena.offset(scale_id) as u64,
                        zp_byte_off: arena.offset(zp_id) as u64,
                        out_byte_off: arena.offset(node.id) as u64,
                    });
                } else if let Some((kind, bits, group_size)) = scheme.mlx_gpu_launch() {
                    let scale_id = node.inputs[2];
                    let zp_id = node.inputs[3];
                    // The GPU WGSL kernel binds the packed weight as a storage buffer, so a weight past the binding
                    // limit (discrete Vulkan/DX12, where max_bind is 2 GiB) must host.
                    let max_bind = dev.device.limits().max_storage_buffer_binding_size as usize;
                    let w_off_tagged = arena.offset(w_id);
                    let weight_host = crate::buffer::raw_weight_off(w_off_tagged) >= max_bind;
                    // `DequantMatmulMlxParams` carries absolute word offsets and the kernel applies them to an output
                    // window, so the GPU branch is correct only below the per-binding ceiling and only while every
                    // operand is addressed from the act arena — the same two geometry questions
                    // `should_host_at_ceiling` asks, applied here because `Op::DequantMatMul` is not on that rule's
                    // list (its GGUF and Int8 sub-paths are host steps and must keep that route).
                    let whole_at_zero = arena.binds_whole_at_base_zero(max_bind as u64);
                    let parked_operand = any_parked_operand(&arena, node);
                    if mahbot_rlx_gpu_host::mlx_dequant_gpu_disabled()
                        || weight_host
                        || parked_operand
                        || !whole_at_zero
                    {
                        schedule.push(Step::DequantMatmulMlxHost {
                            m,
                            k,
                            n,
                            scheme: *scheme,
                            x_byte_off: arena.offset(x_id) as u64,
                            w_byte_off: arena.offset(w_id) as u64,
                            scale_byte_off: arena.offset(scale_id) as u64,
                            zp_byte_off: arena.offset(zp_id) as u64,
                            out_byte_off: arena.offset(node.id) as u64,
                        });
                    } else {
                        let p = DequantMatmulMlxParams {
                            m,
                            k,
                            n,
                            kind,
                            bits,
                            group_size,
                            x_byte_off: arena.offset(x_id) as u32,
                            w_byte_off: arena.offset(w_id) as u32,
                            scale_byte_off: arena.offset(scale_id) as u32,
                            zp_byte_off: arena.offset(zp_id) as u32,
                            out_byte_off: arena.offset(node.id) as u32,
                            _pad: 0,
                        };
                        schedule.push(Step::DequantMatmulMlx { params: p });
                        let dk = dequant_matmul_mlx_kernel(&dev.device);
                        let u = emit_uniform(std::mem::size_of::<DequantMatmulMlxParams>());
                        let bg = bind_op_output_window(&dev.device, dk, &arena, node.id, &u);
                        uniforms.push(u);
                        bind_groups.push(bg);
                    }
                } else {
                    let (block_size, scheme_id) = match scheme {
                        QuantScheme::Int8Block { block_size } => (*block_size, 0u32),
                        QuantScheme::Int8BlockAsym { block_size } => (*block_size, 1u32),
                        QuantScheme::Int4Block { block_size } => (*block_size, 2u32),
                        QuantScheme::Fp8E4m3 => (1, 3u32),
                        QuantScheme::Fp8E5m2 => (1, 4u32),
                        QuantScheme::Nvfp4Block => (mahbot_rlx_ir::NVFP4_GROUP_SIZE as u32, 5u32),
                        other => {
                            panic!("mahbot-rlx-wgpu DequantMatMul: unsupported scheme {other:?}")
                        }
                    };
                    let scale_id = node.inputs[2];
                    let zp_id = node.inputs[3];
                    // `DequantMatmulParams` carries absolute word offsets the kernel applies to an output window, so
                    // the GPU step needs the same two geometry questions the MLX arm above asks — asked here because
                    // `Op::DequantMatMul` is not on the ceiling rule's list (its GGUF and Int8 sub-paths are host
                    // steps and keep that route).
                    if !arena.binds_whole_at_base_zero(
                        dev.device.limits().max_storage_buffer_binding_size,
                    ) || any_parked_operand(&arena, node)
                    {
                        // A parked *packed* weight (the usual case for this arm) cannot be staged by the generic host
                        // route, which sizes every operand as f32; `assert_host_route_stageable` refuses it loudly instead
                        // of reading four times its length, past the operand and possibly past the weight buffer.
                        assert_host_route_stageable(&graph, &arena, node);
                        schedule.push(host_op_step(&graph, node, &arena));
                    } else {
                        let p = DequantMatmulParams {
                            m,
                            k,
                            n,
                            block_size,
                            scheme_id,
                            x_off: (arena.offset(x_id) / 4) as u32,
                            w_off: (arena.offset(w_id) / 4) as u32,
                            scale_off: (arena.offset(scale_id) / 4) as u32,
                            zp_off: (arena.offset(zp_id) / 4) as u32,
                            out_off: (arena.offset(node.id) / 4) as u32,
                            _p0: 0,
                            _p1: 0,
                        };
                        schedule.push(Step::DequantMatmul { params: p });
                        let dk = dequant_matmul_kernel(&dev.device);
                        let u = emit_uniform(std::mem::size_of::<DequantMatmulParams>());
                        let bg = bind_op_output_window(&dev.device, dk, &arena, node.id, &u);
                        uniforms.push(u);
                        bind_groups.push(bg);
                    }
                }
            }
            Op::If { .. } => {
                panic!("mahbot-rlx-wgpu: Op::If leaked past LowerIf");
            }
            Op::RngNormal {
                mean,
                scale,
                key,
                op_seed,
            } => {
                let len = node.shape.num_elements().unwrap_or(0) as u32;
                schedule.push(Step::RngNormalHost {
                    dst_byte_off: arena.offset(node.id) as u32,
                    len,
                    mean: *mean,
                    scale: *scale,
                    key: *key,
                    op_seed: *op_seed,
                });
            }
            Op::RngUniform {
                low,
                high,
                key,
                op_seed,
            } => {
                let len = node.shape.num_elements().unwrap_or(0) as u32;
                schedule.push(Step::RngUniformHost {
                    dst_byte_off: arena.offset(node.id) as u32,
                    len,
                    low: *low,
                    high: *high,
                    key: *key,
                    op_seed: *op_seed,
                });
            }
            other => panic!(
                "mahbot-rlx-wgpu: op {other:?} not yet lowered (v2 covers Matmul, \
                 Binary, Compare, Activation, Where — fall back to CPU/Metal/MLX)"
            ),
        }
    }

    if mahbot_rlx_ir::env::flag("RLX_WGPU_SCHEDULE")
        || mahbot_rlx_ir::env::flag("RLX_DISPATCH_REPORT")
    {
        let mut counts: std::collections::BTreeMap<&'static str, usize> =
            std::collections::BTreeMap::new();
        let mut fft_host = 0usize;
        for s in &schedule {
            *counts.entry(step_name(s)).or_insert(0) += 1;
            if matches!(s, Step::FftHost { .. }) {
                fft_host += 1;
            }
        }
        let arena_mb = arena.size as f64 / (1u64 << 20) as f64;
        eprintln!(
            "[mahbot-rlx-wgpu] schedule: {} steps, arena={arena_mb:.1} MiB, \
             fft_host={fft_host}, ceiling_hosted={ceiling_hosted}",
            schedule.len()
        );
        if ceiling_hosted > 0 {
            eprintln!(
                "    per-binding ceiling: {ceiling_hosted} step(s) computed on the host — the \
                 memory they address could not be bound whole at base zero (an arena over the \
                 device's max storage-buffer binding, a striped arena, or a parameter parked in \
                 the weight buffer), so absolute-addressing ops were hosted instead of reading \
                 the wrong slots. Keep the arena under the per-binding limit and its parameters \
                 in it (do not set RLX_WGPU_ALLOW_SHARD)."
            );
        }
        if im2col_fallbacks > 0 {
            eprintln!(
                "    im2col: {im2col_fallbacks} conv(s) cleared the route's shape gates but \
                 kept the direct/tiled route, for a reason the shapes alone do not settle: \
                 a weight parked in the weight buffer, a col panel over the {} B tail \
                 reserved for it, or an arena that with its panel does not fit one storage \
                 binding (max_storage_buffer_binding_size = {} B)",
                arena.scratch_bytes,
                dev.device.limits().max_storage_buffer_binding_size
            );
        }
        if conv1d_implicit_declines > 0 {
            eprintln!(
                "    conv1d_implicit: {conv1d_implicit_declines} conv(s) whose shape is the \
                 cooperative implicit-GEMM route's class kept the im2col/tiled/direct routing, \
                 for one of the terms the shape does not settle: RLX_WGPU_CONV_IM2COL=0, \
                 RLX_WGPU_CONV_IMPLICIT=0, an adapter without Metal's cooperative matrices, a \
                 failed (or RLX_WGPU_COOP_PROBE_FAIL-forced) self-check, a weight parked in the \
                 weight buffer, or an arena that does not bind in one storage binding \
                 (max_storage_buffer_binding_size = {} B).",
                dev.device.limits().max_storage_buffer_binding_size
            );
        }
        if attention_window_declines > 0 {
            eprintln!(
                "    attention: {attention_window_declines} many-row step(s) cleared the \
                 route's shape gates but kept the fused kernel, for a reason the shapes do \
                 not settle: an arena addressed in stripes rather than whole (a binding \
                 limit below it, or RLX_WGPU_ALLOW_SHARD), or one whose bind window does \
                 not reach the plan's regions. RLX_WGPU_DEBUG_ATTN_MASK names the term per \
                 step."
            );
        }
        if attention_band_declines > 0 {
            eprintln!(
                "    attention: {attention_band_declines} dense square or causal-window step(s) \
                 kept another arrangement because the band kernel's admission refused their \
                 shapes (head width, chunk count or dispatch grid) where the cooperative form \
                 was not booked for them. RLX_WGPU_DEBUG_ATTN_MASK names the shape and the \
                 conjunct per step."
            );
        }
        if attention_dense_coop_declines > 0 {
            eprintln!(
                "    attention: {attention_dense_coop_declines} dense square step(s) whose \
                 shapes the cooperative form admits kept another arrangement: the adapter \
                 does not build `matmul_coop_f16_f32acc` (SHADER_F16, \
                 EXPERIMENTAL_COOPERATIVE_MATRIX or its {} B of workgroup storage), the \
                 device probe has not shown it computes a·b, the bind window does not \
                 reach the plan's regions, or RLX_WGPU_NO_DENSE_COOP / \
                 RLX_WGPU_MATMUL_F32_ONLY declined it. RLX_WGPU_DEBUG_ATTN_MASK names the \
                 route per step.",
                crate::kernels::COOP_F16_F32ACC_STORAGE
            );
        }
        for (n, c) in &counts {
            eprintln!("    {c:>4} × {n}");
        }
    }

    if let Some(prev) = prev_node {
        while step_nodes.len() < schedule.len() {
            step_nodes.push(prev);
        }
    }
    // The schedule's one placement invariant, checked before anything runs: see
    // `assert_hosted_audio_step_placement`.
    assert_hosted_audio_step_placement(&schedule);
    let coop_f16_vk = schedule_uses_coop_f16_vk(&schedule);
    drop(mark);

    crate::backend::WgpuExecutable {
        graph,
        arena,
        dequant_slab: slab,
        gdn_scratch_off,
        schedule,
        step_nodes,
        in_snapshot: false,
        snapshot_stop: None,
        input_offsets,
        param_offsets,
        uniforms,
        bind_groups,
        unresolved: None,
        last_binding: None,
        pending_params: HashMap::new(),
        pending_param_bytes: HashMap::new(),
        pending_params_dirty: false,
        written_params: HashSet::new(),
        range_coverage: HashMap::new(),
        active_extent: None,
        uniforms_active_extent: None,
        gemm_coop,
        coop_f16_vk,
        coop_f16_b_param,
        coop_f16_vk_wide_b: HashSet::new(),
        coop_f16_vk_wide_bind_groups,
        coop_f16_vk_a_off,
        coop_f16_host_activations,
        stashed_params: HashMap::new(),
        readback_staging: std::sync::Mutex::new(None),
        tiny_readback: None,
        dispatch_only: false,
        gpu_handles: HashMap::new(),
        gpu_handle_feeds: HashMap::new(),
        saved_inputs: None,
        gpu_handle_resident: HashSet::new(),
        kv_row_feeds: HashMap::new(),
        state_feeds: Vec::new(),
        copy_staging: None,
        pending_read_indices: None,
        rng,
        static_once_steps,
        gemv_setup: crate::gguf_gpu::GemvSetupCache::default(),
        static_once_done: false,
        ceiling_hosted,
        im2col_fallbacks,
        conv1d_implicit_declines,
        attention_window_declines,
        attention_band_declines,
        attention_dense_coop_declines,
    }
}

/// Check the write targets a fold claims against each other. `RLX_WGPU_HAZARD_STRICT=1` turns a
/// finding into a panic, which is what CI should run: a hazard that only prints is a hazard that
/// ships as a plausible cosine (0.61–0.80 varying run to run in one model, 0.994 in another).
fn report_fold_write_hazards(
    graph: &Graph,
    arena: &Arena,
    folds: &[(NodeId, Vec<NodeId>, &'static str)],
) {
    use mahbot_rlx_compile::memory::{ByteRange, ScheduleHazard, StepIo, schedule_hazards};
    let span = |id: NodeId| -> Option<ByteRange> {
        let len = arena.len_of(id);
        (len != 0).then(|| ByteRange {
            off: arena.offset(id),
            len,
        })
    };
    let kind = |id: NodeId| -> String {
        graph
            .nodes()
            .iter()
            .find(|n| n.id == id)
            .map(|n| format!("{:?}", n.op.kind()))
            .unwrap_or_else(|| format!("{id:?}"))
    };
    let mut found = 0usize;
    for (parent, targets, what) in folds {
        let writes: Vec<ByteRange> = targets.iter().filter_map(|&t| span(t)).collect();
        let step = StepIo {
            label: what,
            writes,
            ..Default::default()
        };
        for hz in schedule_hazards(std::slice::from_ref(&step)) {
            let ScheduleHazard::AliasedWrites { range, .. } = hz else {
                continue;
            };
            found += 1;
            let at: Vec<String> = targets
                .iter()
                .filter(|&&t| span(t).is_some_and(|r| r.overlaps(&range)))
                .map(|&t| {
                    let r = span(t).unwrap_or_default();
                    format!("{} [{},{})", kind(t), r.off, r.end())
                })
                .collect();
            eprintln!(
                "[mahbot-rlx-wgpu] FOLD-ALIAS {what} on {} ({parent:?}): {} {} share bytes \
                 [{},{}) — one dispatch writes them all",
                kind(*parent),
                at.len(),
                if at.len() == 1 { "target" } else { "targets" },
                range.off,
                range.end(),
            );
            for t in &at {
                eprintln!("[mahbot-rlx-wgpu]              {t}");
            }
        }
    }
    if found > 0 && mahbot_rlx_ir::env::flag("RLX_WGPU_HAZARD_STRICT") {
        panic!(
            "[mahbot-rlx-wgpu] {found} fold write-target alias(es); RLX_WGPU_HAZARD_STRICT=1 is set. \
             A fold must not write two of its own targets into the same bytes."
        );
    }
}

fn report_slot_hazards(graph: &Graph, plan: &mahbot_rlx_compile::memory::MemoryPlan) {
    let pos: HashMap<NodeId, usize> = plan
        .schedule
        .iter()
        .enumerate()
        .map(|(i, id)| (*id, i))
        .collect();
    let span = |id: NodeId| {
        plan.assignments
            .get(&id)
            .map(|s| mahbot_rlx_ir::arena_range::ByteRange::new(s.offset, s.size))
    };
    let kind = |id: NodeId| {
        graph
            .nodes()
            .iter()
            .find(|n| n.id == id)
            .map(|n| format!("{:?}", n.op.kind()))
            .unwrap_or_else(|| "?".into())
    };
    let is_view = |id: NodeId| {
        graph
            .nodes()
            .iter()
            .find(|n| n.id == id)
            .is_some_and(|n| mahbot_rlx_compile::memory::is_pure_view(graph, n))
    };
    let mut found = 0usize;
    let mut real_hazards = 0usize;
    for (&consumer, &cpos) in &pos {
        let Some(node) = graph.nodes().iter().find(|n| n.id == consumer) else {
            continue;
        };
        for &input in &node.inputs {
            let (Some(ir), Some(&ipos)) = (span(input), pos.get(&input)) else {
                continue;
            };
            let (lo, hi) = (ir.off, ir.end());
            for (&writer, &wpos) in &pos {
                if writer == input || writer == consumer || wpos <= ipos || wpos >= cpos {
                    continue;
                }
                let Some(wr) = span(writer) else {
                    continue;
                };
                let (wlo, whi) = (wr.off, wr.end());
                if wr.overlaps(&ir) {
                    found += 1;
                    if !is_view(writer) && !is_view(input) {
                        real_hazards += 1;
                    }
                    if found <= 20 {
                        eprintln!(
                            "[mahbot-rlx-wgpu] HAZARD step {cpos} {} reads {} (step {ipos}, bytes \
                             [{lo},{hi})) but step {wpos} {} writes [{wlo},{whi}){}",
                            kind(consumer),
                            kind(input),
                            kind(writer),
                            if is_view(writer) || is_view(input) {
                                "  [view]"
                            } else {
                                ""
                            }
                        );
                    }
                }
            }
        }
    }
    let view_roots = mahbot_rlx_compile::memory::collect_view_aliases(graph);
    let root_of = |id: NodeId| plan.storage_root(id, &view_roots);
    let mut inplace = 0usize;
    let mut deliberate = 0usize;
    for (&consumer, &cpos) in &pos {
        let Some(node) = graph.nodes().iter().find(|n| n.id == consumer) else {
            continue;
        };
        if is_view(consumer) {
            continue;
        }
        let Some(or) = span(consumer) else {
            continue;
        };
        let (olo, ohi) = (or.off, or.end());
        for &input in &node.inputs {
            if input == consumer {
                continue;
            }
            let Some(ir2) = span(input) else {
                continue;
            };
            let (ilo, ihi) = (ir2.off, ir2.end());
            if or.overlaps(&ir2) {
                if plan.in_place.get(&consumer).copied() == Some(root_of(input)) {
                    deliberate += 1;
                    continue;
                }
                inplace += 1;
                if inplace <= 20 {
                    eprintln!(
                        "[mahbot-rlx-wgpu] INPLACE step {cpos} {} output [{olo},{ohi}) overlaps its                          input {} [{ilo},{ihi}){}",
                        kind(consumer),
                        kind(input),
                        if (olo, ohi) == (ilo, ihi) {
                            "  [exact]"
                        } else {
                            "  [partial]"
                        }
                    );
                }
            }
        }
    }
    eprintln!(
        "[mahbot-rlx-wgpu] hazard scan: {found} write-after-read hazard(s) ({real_hazards} not view-explained), {inplace} in-place          output/input overlap(s) over {} scheduled nodes ({deliberate} planned in place)",
        plan.schedule.len()
    );
}

/// Whether a large f32 weight has to be read from its f16 shadow. It halves the weight's precision,
/// so taking it whenever a weight passed `arena_stage_cap()` cost every big matmul ~1e-3 relative
/// error even where one f32 window covers everything — a 2048 × 158 241 LM head on wgpu-Metal (4
/// GiB bindings) moved its logits by 5e-3.
fn f16_mirror_needed(device: &wgpu::Device, arena: &crate::buffer::Arena, ids: &[NodeId]) -> bool {
    if mahbot_rlx_ir::env::flag("RLX_WGPU_F16_MIRROR") {
        return true;
    }
    let lo = ids
        .iter()
        .map(|&id| arena.offset(id) as u64)
        .min()
        .unwrap_or(0);
    let hi = ids
        .iter()
        .map(|&id| arena.offset(id) as u64 + arena.len_of(id) as u64)
        .max()
        .unwrap_or(0);
    hi.saturating_sub(lo / 256 * 256) > device.limits().max_storage_buffer_binding_size
}

#[cfg(test)]
mod slab_state_tests {
    use super::*;
    use crate::gguf_gpu::DequantSlab;

    struct Cleanup;
    impl Drop for Cleanup {
        fn drop(&mut self) {
            crate::buffer::set_param_sharing_scope("");
            crate::buffer::clear_shared_weights();
        }
    }

    #[test]
    fn the_dequant_slab_state_follows_the_arena() {
        if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, crate::is_available()) {
            return;
        }
        let _flat = mahbot_rlx_ir::env::scoped("RLX_WGPU_ALL_PARAMS_WEIGHT", "0");
        let _shared = mahbot_rlx_ir::env::scoped("RLX_WGPU_SHARE_WEIGHTS", "1");
        let _cleanup = Cleanup;
        let flat = crate::backend::WgpuExecutable::compile(slab_graph());
        assert!(
            matches!(flat.dequant_slab, DequantSlab::At(_)),
            "a flat arena books the requested slab an address: {:?}",
            flat.dequant_slab
        );
        drop(flat);
        crate::buffer::set_param_sharing_scope("slab-state/parameter-sharing");
        let split = crate::backend::WgpuExecutable::compile(slab_graph());
        assert!(
            matches!(split.dequant_slab, DequantSlab::Wanted),
            "a sharing scope splits the arena, which books the request no address: {:?}",
            split.dequant_slab
        );
    }

    fn slab_graph() -> Graph {
        let (m, k, n) = (4usize, 100usize, 8usize);
        let w: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.011).sin() * 0.5).collect();
        let packed =
            mahbot_rlx_gguf::quantize(&w, mahbot_rlx_gguf::GgmlType::Q8_0).expect("quantize");
        let mut g = Graph::new("slab_state");
        let x = g.input(
            "x",
            mahbot_rlx_ir::Shape::new(&[m, k], mahbot_rlx_ir::DType::F32),
        );
        let w = g.param(
            "w",
            mahbot_rlx_ir::Shape::new(&[packed.len()], mahbot_rlx_ir::DType::U8),
        );
        let y = g.add_node(
            Op::DequantMatMul {
                scheme: mahbot_rlx_ir::quant::QuantScheme::GgufQ8_0,
            },
            vec![x, w],
            mahbot_rlx_ir::Shape::new(&[m, n], mahbot_rlx_ir::DType::F32),
        );
        g.set_outputs(vec![y]);
        g
    }
}
