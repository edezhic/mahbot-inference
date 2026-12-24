// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Whole-arena host-fallbacks for NCHW vision ops. Byte offsets throughout.

use crate::{DeviceArena, with_whole_arena};

/// Channel-wise NCHW LayerNorm.
pub fn run_layer_norm2d_nchw<A: DeviceArena>(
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

pub fn run_conv_transpose2d_nchw<A: DeviceArena>(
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
