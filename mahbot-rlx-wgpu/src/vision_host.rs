// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host-side NCHW vision ops for wgpu arenas.

use crate::buffer::Arena;
use crate::host_stage::WgpuArena;

pub fn run_layer_norm2d(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: usize,
    gamma: usize,
    beta: usize,
    dst: usize,
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    eps: f32,
) {
    let mut a = WgpuArena::new(arena, device, queue);
    mahbot_rlx_gpu_host::run_layer_norm2d_nchw(&mut a, src, gamma, beta, dst, n, c, h, w, eps);
}

pub fn run_reverse(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: usize,
    dst: usize,
    dims: &[u32],
    rev_mask: &[bool],
    elem_bytes: usize,
) {
    let mut a = WgpuArena::new(arena, device, queue);
    mahbot_rlx_gpu_host::run_reverse(&mut a, src, dst, dims, rev_mask, elem_bytes);
}

pub fn run_argreduce(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: usize,
    dst: usize,
    outer: usize,
    reduced: usize,
    inner: usize,
) {
    let mut a = WgpuArena::new(arena, device, queue);
    mahbot_rlx_gpu_host::run_argreduce(&mut a, src, dst, outer, reduced, inner);
}
