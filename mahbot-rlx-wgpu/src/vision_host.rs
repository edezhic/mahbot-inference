// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host-fallbacks for NCHW vision ops (whole-arena) and staged reverse/arg-reduce ops. Byte offsets throughout.

use crate::buffer::Arena;
use crate::host_stage::{DeviceArena, WgpuArena, stage_span, with_whole_arena};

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
    run_layer_norm2d_nchw(&mut a, src, gamma, beta, dst, n, c, h, w, eps);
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
    run_reverse_staged(&mut a, src, dst, dims, rev_mask, elem_bytes);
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
    run_argreduce_staged(&mut a, src, dst, outer, reduced, inner);
}

/// Channel-wise NCHW LayerNorm.
pub(crate) fn run_layer_norm2d_nchw<A: DeviceArena>(
    a: &mut A,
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
    with_whole_arena(a, |host| unsafe {
        mahbot_rlx_cpu::thunk::execute_layer_norm2d_nchw_f32(
            src,
            gamma,
            beta,
            dst,
            n,
            c,
            h,
            w,
            eps,
            host.as_mut_ptr(),
        );
    });
}

pub(crate) fn run_conv_transpose2d_nchw<A: DeviceArena>(
    a: &mut A,
    src: usize,
    weight: usize,
    dst: usize,
    n: usize,
    c_in: usize,
    h: usize,
    w_in: usize,
    c_out: usize,
    h_out: usize,
    w_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    dh: usize,
    dw: usize,
    groups: usize,
) {
    with_whole_arena(a, |host| unsafe {
        mahbot_rlx_cpu::thunk::execute_conv_transpose2d_nchw_f32(
            src,
            weight,
            dst,
            n,
            c_in,
            h,
            w_in,
            c_out,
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
            groups,
            host.as_mut_ptr(),
        );
    });
}

fn run_reverse_staged<A: DeviceArena>(
    a: &mut A,
    src: usize,
    dst: usize,
    dims: &[u32],
    rev_mask: &[bool],
    elem_bytes: usize,
) {
    let total: usize = dims.iter().map(|&d| d as usize).product::<usize>().max(1);
    let bytes = total * elem_bytes;
    let span_start = src.min(dst);
    let span_end = (src + bytes).max(dst + bytes);
    stage_span(a, span_start, span_end, |host| unsafe {
        mahbot_rlx_cpu::thunk::execute_reverse(
            src - span_start,
            dst - span_start,
            dims,
            rev_mask,
            elem_bytes,
            host.as_mut_ptr(),
        );
    });
}

/// `Op::ArgMax`, f32-encoded indices, over the middle `reduced` axis.
fn run_argreduce_staged<A: DeviceArena>(
    a: &mut A,
    src: usize,
    dst: usize,
    outer: usize,
    reduced: usize,
    inner: usize,
) {
    let in_bytes = outer * reduced * inner * 4;
    let out_bytes = outer * inner * 4;
    let span_start = src.min(dst);
    let span_end = (src + in_bytes).max(dst + out_bytes);
    stage_span(a, span_start, span_end, |host| unsafe {
        mahbot_rlx_cpu::thunk::execute_argreduce_f32(
            src - span_start,
            dst - span_start,
            outer,
            reduced,
            inner,
            host.as_mut_ptr(),
        );
    });
}
