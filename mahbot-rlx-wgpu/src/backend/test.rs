// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::kernels::Kernel;
use mahbot_rlx_ir::NodeId;

use super::run::copy_route_for;
use super::*;

impl WgpuExecutable {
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
