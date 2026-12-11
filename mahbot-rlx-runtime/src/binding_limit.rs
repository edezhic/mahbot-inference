// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Whether a graph keeps its arena in one buffer binding, and the arithmetic that decides it.
use mahbot_rlx_driver::Device;
use mahbot_rlx_ir::Graph;

pub fn device_binding_limit(device: Device) -> Option<u64> {
    match device {
        #[cfg(feature = "gpu")]
        Device::Gpu => mahbot_rlx_wgpu::arena_binding_limit(),
        _ => None,
    }
}

/// A tensor fits a stripe when it is at most the binding limit less this reserve.
pub fn device_stripe_reserve(device: Device) -> Option<u64> {
    match device {
        #[cfg(feature = "gpu")]
        Device::Gpu => Some(mahbot_rlx_wgpu::buffer::shard_stage_reserve() as u64),
        _ => None,
    }
}

pub fn binding_arena_bytes(graph: &Graph, device: Device) -> Option<usize> {
    match device {
        #[cfg(feature = "gpu")]
        Device::Gpu => Some(mahbot_rlx_wgpu::planned_arena_bytes(graph.clone())),
        _ => {
            let _ = graph;
            None
        }
    }
}

pub fn binding_largest_tensor_bytes(graph: &Graph, device: Device) -> Option<usize> {
    match device {
        #[cfg(feature = "gpu")]
        Device::Gpu => Some(mahbot_rlx_wgpu::planned_largest_tensor_bytes(graph.clone())),
        _ => {
            let _ = graph;
            None
        }
    }
}
