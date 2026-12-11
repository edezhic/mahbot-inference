// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Generic host-delegate for `Op::Custom("onnx.*")` on wgpu arenas.

use crate::buffer::Arena;
use crate::host_stage::WgpuArena;
use mahbot_rlx_ir::Shape;

pub use mahbot_rlx_gpu_host::has_host_kernel;

#[allow(clippy::too_many_arguments)]
pub fn run_custom_host(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    name: &str,
    in_specs: &[(usize, Shape)],
    out_byte_off: usize,
    out_shape: &Shape,
    attrs: &[u8],
) {
    let mut a = WgpuArena {
        arena,
        device,
        queue,
        size_bytes: 0,
    };
    mahbot_rlx_gpu_host::run_custom_host_bytes(
        &mut a,
        name,
        in_specs,
        out_byte_off,
        out_shape,
        attrs,
    );
}
