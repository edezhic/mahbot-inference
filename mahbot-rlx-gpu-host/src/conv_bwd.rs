// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Compact-scratch host fallback for the 2-D convolution input-gradient, which
//! also serves `Op::ConvTranspose2d`'s forward (transposed conv is `col2im`).
//!
//! Stages only the touched tensors, so a multi-GiB arena is not mirrored.
//! Offsets are **f32 elements**.

use crate::DeviceArena;

/// Host-side conv input-gradient (`col2im`) via compact scratch. Offsets are **f32 elements**.
#[allow(clippy::too_many_arguments)]
pub fn run_conv2d_backward_input<A: DeviceArena>(
    a: &mut A,
    dy_f32_off: usize,
    w_f32_off: usize,
    dx_f32_off: usize,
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
    dw: u32,
    groups: u32,
) {
    let n = n as usize;
    let c_in = c_in as usize;
    let h = h as usize;
    let w_in = w_in as usize;
    let c_out = c_out as usize;
    let h_out = h_out as usize;
    let w_out = w_out as usize;
    let groups = groups.max(1) as usize;
    let c_in_per_g = c_in / groups;
    let kh = kh as usize;
    let kw = kw as usize;
    let dy_len = n * c_out * h_out * w_out;
    let w_len = c_out * c_in_per_g * kh * kw;
    let dx_len = n * c_in * h * w_in;
    let scratch_len = dy_len + w_len + dx_len;

    a.sync();
    let mut scratch = vec![0f32; scratch_len];
    a.dtoh(
        dy_f32_off * 4,
        bytemuck::cast_slice_mut(&mut scratch[..dy_len]),
    );
    a.dtoh(
        w_f32_off * 4,
        bytemuck::cast_slice_mut(&mut scratch[dy_len..dy_len + w_len]),
    );
    let dx_base = (dy_len + w_len) * 4;
    unsafe {
        mahbot_rlx_cpu::conv_bwd::execute_conv2d_backward_input_f32(
            scratch.as_mut_ptr() as *mut u8,
            0,
            dy_len * 4,
            dx_base,
            n as u32,
            c_in as u32,
            h as u32,
            w_in as u32,
            c_out as u32,
            h_out as u32,
            w_out as u32,
            kh as u32,
            kw as u32,
            sh,
            sw,
            ph,
            pw,
            dh,
            dw,
            groups as u32,
        );
    }
    a.htod(
        dx_f32_off * 4,
        bytemuck::cast_slice(&scratch[dy_len + w_len..dy_len + w_len + dx_len]),
    );
}
