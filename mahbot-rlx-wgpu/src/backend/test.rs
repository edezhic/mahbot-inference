// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `test` — extracted from the `backend` module for navigability (see `mod.rs`).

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

    /// Global arena offset in f32 elements (not bind-window-local).
    #[doc(hidden)]
    pub fn test_arena_offset_elems(&self, id: NodeId) -> u32 {
        (self.arena.offset(id) / 4) as u32
    }

    /// Test hook: a node's own slot as the compiler's plan placed it —
    /// `(byte offset, byte size)`, `None` where the node has no slot. The offset is
    /// raw, so a weight parked in the weight buffer is visible to `is_weight_off`
    /// ([`Self::test_arena_offset_elems`] divides it for element-addressed callers).
    /// A lowering fold's placement premises read this rather than re-running the
    /// compiler's pass sequence in the test, so the premise cannot describe a plan
    /// other than the one the decision was taken on.
    #[doc(hidden)]
    pub fn test_slot_bytes(&self, id: NodeId) -> Option<(usize, usize)> {
        self.arena
            .has(id)
            .then(|| (self.arena.offset(id), self.arena.len_of(id)))
    }

    /// Test hook: step names in compile order (for native-path checks).
    #[doc(hidden)]
    pub fn test_step_names(&self) -> Vec<&'static str> {
        self.schedule.iter().map(step_name).collect()
    }

    /// Test hook: the `skip_masked` word of every attention step, in compile order
    /// — the lowering's own output, so a gate can hold the mask-skip switch to
    /// having reached the kernel rather than to two identical compiles.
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

    /// Test hook: the bytes the arena was built at — the activation plan, whatever
    /// parameters the plan left in it, and the tail scratch a route's panel reservation
    /// books past it, at the binding alignment. [`Self::test_scratch_bytes`] is the tail
    /// alone, so this is the only accessor that says the whole arena; the shared weight pool
    /// and the f16 arena mirror sit outside it.
    #[doc(hidden)]
    pub fn test_arena_bytes(&self) -> u64 {
        self.arena.size as u64
    }

    /// Test hook: the tail scratch zone's bytes — what a route's panel reservation
    /// books past the activation plan. [`Self::test_arena_bytes`] adds it to the plan,
    /// so this is the only accessor that says which half moved; the arena report's
    /// `plan … + scratch …` line is the same figure on stderr.
    #[doc(hidden)]
    pub fn test_scratch_bytes(&self) -> u64 {
        self.arena.scratch_bytes as u64
    }

    /// Test hook: convs whose shape is the cooperative implicit-GEMM route's class
    /// but which kept the im2col/tiled/direct routing, for one of the terms the
    /// shape does not settle (see the field of the same name). Zero on a graph whose
    /// class-shaped convs all took the route.
    #[doc(hidden)]
    pub fn test_conv1d_implicit_declines(&self) -> usize {
        self.conv1d_implicit_declines
    }

    /// Test hook: bytes of im2col panel the cooperative implicit-GEMM route
    /// removed from this schedule — `k_total · out_len · 4` for every conv it
    /// took, which is the scratch the im2col route would have written and read
    /// back. Zero when the route took nothing of this graph.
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

    /// Test hook: every step in the schedule is marked safe for the
    /// active-extent (bucketed/padded decode) path. A step that is not
    /// silently vetoes that optimisation for the whole graph.
    #[doc(hidden)]
    pub fn test_all_steps_safe_for_active_extent(&self) -> bool {
        self.all_safe_for_active()
    }

    /// Test hook: the windowed bind path an absolute-offset arm uses, against this
    /// executable's own arena. It panics exactly as the real path does, so a test can
    /// pin the net under `lower::should_host_at_ceiling` for a geometry the routing
    /// rule exists to keep such arms away from. That test pins a shrunken ceiling —
    /// a process-global switch — so it runs in its own file/process, not next to the
    /// process-global device here.
    ///
    /// The `kernel` argument only supplies a bind-group layout to refuse against; the
    /// callers pass `cumsum_kernel` for that reason and the graph they built computes
    /// something else entirely.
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

    /// Test hook: the `(base, size)` window `bind_op_window` would bind for `ids`,
    /// so a test can pin the base it starts at rather than infer it from the
    /// refusal message.
    #[doc(hidden)]
    pub fn test_window_for_nodes(&self, device: &wgpu::Device, ids: &[NodeId]) -> (u64, u64) {
        arena_window_for_nodes(device, &self.arena, ids)
    }
}
