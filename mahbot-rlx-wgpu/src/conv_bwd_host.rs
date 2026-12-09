// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host conv input-gradient for wgpu (D2H → CPU → H2D).
//!
//! A thin adapter over [`mahbot_rlx_gpu_host`]'s compact-scratch staging. The
//! kernel is `col2im`, which is what `Op::ConvTranspose2d`'s forward needs too,
//! so this is also its host route.

use crate::buffer::Arena;
use crate::host_stage::WgpuArena;

/// Host conv input-gradient (D2H → CPU → H2D).
#[allow(clippy::too_many_arguments)]
pub fn run_conv2d_backward_input(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    dy_byte_off: u32,
    w_byte_off: u32,
    dx_byte_off: u32,
    n: u32,
    c_in: u32,
    h: u32,
    w_in: u32,
    c_out: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
    dh: u32,
    dw_dil: u32,
    groups: u32,
) {
    let mut a = WgpuArena {
        arena,
        device,
        queue,
        size_bytes: 0,
    };
    mahbot_rlx_gpu_host::run_conv2d_backward_input(
        &mut a,
        dy_byte_off as usize / 4,
        w_byte_off as usize / 4,
        dx_byte_off as usize / 4,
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
        dw_dil,
        groups,
    );
}
