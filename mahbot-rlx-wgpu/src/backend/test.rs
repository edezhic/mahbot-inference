// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(unused_imports)]

use crate::buffer::{
    Arena, ReadbackLayout, ReadbackStaging, TinyReadbackStaging, decode_mapped_readback_f32,
    decode_tiny_mapped_f32, encode_readback_copies, plan_f32_uniform, read_f32_many_pooled,
    schedule_readback_map, use_tiny_readback, wait_readback_map,
};
use crate::device::wgpu_device;
use crate::kernels::{
    AdaLayerNormParams, ArgmaxParams, AttentionParams, BatchElementwiseRegionParams, BinaryParams,
    Conv1dParams, Conv2dParams, Conv3dParams, CopyParams, CumsumParams, DequantMatmulParams,
    ElementwiseRegionParams, ExpandParams, FmaParams, FusedResidualLnParams,
    FusedResidualLnTeeParams, FusedResidualRmsNormParams, GatedResidualParams, GatherAxisParams,
    GatherParams, GroupedMatmulParams, GruParams, Kernel, LayerNormParams, Mamba2Params,
    MatmulParams, MatmulQkvParams, NarrowConcatParams, Pool1dParams, Pool2dParams, Pool3dParams,
    ReduceParams, RnnParams, RopeParams, SampleParams, ScatterAddParams, SelectiveScanParams,
    SoftmaxParams, TopKParams, TransposeParams, UnaryParams, WelchPeaksGpuParams, WhereParams,
    argmax_kernel, attention_kernel, batch_elementwise_region_kernel, binary_kernel,
    cast_f32_to_f16_kernel, compare_kernel, concat_kernel, conv1d_kernel, conv2d_kernel,
    conv3d_kernel, copy_kernel, cumsum_kernel, dequant_matmul_kernel, elementwise_region_kernel,
    elementwise_region_spatial_kernel, expand_kernel, fma_kernel, fused_residual_ln_kernel,
    fused_residual_ln_tee_kernel, fused_residual_rms_norm_kernel, gather_axis_kernel,
    gather_kernel, gather_split_kernel, grouped_matmul_kernel, gru_kernel, layernorm_kernel,
    mamba2_kernel, matmul_coop_f16_vulkan_active_kernel, matmul_coop_f16_vulkan_kernel,
    matmul_coop_f32_active_kernel, matmul_coop16_kernel, matmul_f16_compute_kernel,
    matmul_f16w_kernel, matmul_kernel, matmul_qkv_coop_f16_vk_active_kernel,
    matmul_qkv_coop_f16_vk_kernel, matmul_qkv_coop_f32_kernel, matmul_qkv_kernel,
    matmul_wide_active_kernel, matmul_wide_kernel, narrow_kernel, pool1d_kernel, pool2d_kernel,
    pool3d_kernel, reduce_kernel, rnn_kernel, rope_kernel, sample_kernel, scatter_add_kernel,
    selective_scan_kernel, softmax_kernel, topk_kernel, transpose_kernel, unary_f16_mirror_kernel,
    unary_kernel, welch_peaks_gpu_kernel, where_kernel,
};
use mahbot_rlx_ir::dynamic::{
    bind_graph, has_dynamic_dims, infer_bindings_from_f32_inputs, same_binding,
};
use mahbot_rlx_ir::op::{Activation, BinaryOp, CmpOp, MaskKind, ReduceOp};
use mahbot_rlx_ir::shape::DimBinding;
use mahbot_rlx_ir::{Graph, NodeId, Op};
use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;

use super::run::copy_route_for;
use super::*;

impl WgpuExecutable {
    /// Test hook: first `Step::Attention` Q sequence stride (600 = packed QKV).
    #[doc(hidden)]
    pub fn test_attn_q_seq_stride(&self) -> Option<u32> {
        self.schedule.iter().find_map(|s| {
            if let Step::Attention { params, .. } = s {
                Some(params.q_seq_stride)
            } else {
                None
            }
        })
    }

    /// Test hook: `(q_off, k_off, v_off, q_seq_stride)` for the first attention step.
    #[doc(hidden)]
    pub fn test_attn_offsets_and_stride(&self) -> Option<(u32, u32, u32, u32)> {
        self.schedule.iter().find_map(|s| {
            if let Step::Attention { params, .. } = s {
                Some((
                    params.q_off,
                    params.k_off,
                    params.v_off,
                    params.q_seq_stride,
                ))
            } else {
                None
            }
        })
    }

    #[doc(hidden)]
    pub fn test_arena_offset_elems(&self, id: NodeId) -> u32 {
        (self.arena.offset(id) / 4) as u32
    }

    #[doc(hidden)]
    pub fn test_slot_bytes(&self, id: NodeId) -> Option<(usize, usize)> {
        self.arena
            .has(id)
            .then(|| (self.arena.offset(id), self.arena.len_of(id)))
    }

    #[doc(hidden)]
    pub fn test_step_names(&self) -> Vec<&'static str> {
        self.schedule.iter().map(step_name).collect()
    }

    /// Test hook: the route each copy step takes on this executable's arena, in schedule order —
    /// `"device"`, `"host"` or `"skip"`. Geometry only: it passes no deferred host write.
    #[doc(hidden)]
    pub fn test_copy_routes(&self, device: &wgpu::Device) -> Vec<&'static str> {
        self.schedule
            .iter()
            .filter_map(|step| {
                copy_route_for(step, &self.arena, device, false).map(|route| match route {
                    CopyRoute::Skip => "skip",
                    CopyRoute::Device { .. } => "device",
                    CopyRoute::Host => "host",
                })
            })
            .collect()
    }

    #[doc(hidden)]
    pub fn test_attention_skip_masked(&self) -> Vec<u32> {
        self.schedule
            .iter()
            .filter_map(|step| match step {
                Step::Attention { params, .. } => Some(params.skip_masked),
                _ => None,
            })
            .collect()
    }

    /// Test hook: the bytes the arena was built at — the activation plan, whatever parameters the plan
    /// left in it, and the tail scratch a route's panel reservation books past it, at the binding
    /// alignment.
    #[doc(hidden)]
    pub fn test_arena_bytes(&self) -> u64 {
        self.arena.size as u64
    }

    #[doc(hidden)]
    pub fn test_scratch_bytes(&self) -> u64 {
        self.arena.scratch_bytes as u64
    }

    #[doc(hidden)]
    pub fn test_conv1d_implicit_declines(&self) -> usize {
        self.conv1d_implicit_declines
    }

    #[doc(hidden)]
    pub fn test_conv_panel_bytes(&self) -> u64 {
        self.schedule
            .iter()
            .filter_map(|s| match s {
                Step::Conv1dImplicit { params } => Some(
                    params.k_total as u64
                        * params.out_len as u64
                        * std::mem::size_of::<f32>() as u64,
                ),
                _ => None,
            })
            .sum()
    }

    #[doc(hidden)]
    pub fn test_all_steps_safe_for_active_extent(&self) -> bool {
        self.all_safe_for_active()
    }

    /// Test hook: the windowed bind path an absolute-offset arm uses, against this executable's own
    /// arena. The `kernel` argument only supplies a bind-group layout to refuse against; the callers
    /// pass `cumsum_kernel` for that reason and the graph they built computes something else entirely.
    #[doc(hidden)]
    pub fn test_windowed_bind_for_nodes(
        &self,
        device: &wgpu::Device,
        kernel: &Kernel,
        ids: &[NodeId],
    ) -> wgpu::BindGroup {
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mahbot-rlx-wgpu test windowed bind"),
            size: 256,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        bind_op_window(device, kernel, &self.arena, ids, &params)
    }

    /// Test hook: the `(base, size)` window `bind_op_window` would bind for `ids`, so a test can pin
    /// the base it starts at rather than infer it from the refusal message.
    #[doc(hidden)]
    pub fn test_window_for_nodes(&self, device: &wgpu::Device, ids: &[NodeId]) -> (u64, u64) {
        arena_window_for_nodes(device, &self.arena, ids)
    }
}
