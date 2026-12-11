// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Op::ConvTranspose2d` when its weight is parked in the separate weight buffer.

use mahbot_rlx_ir::{DType, Graph, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

mod common;

const C_IN: usize = 4;
const C_OUT: usize = 2;
const L_IN: usize = 8;
const K: usize = 3;
const S: usize = 2;
const L_OUT: usize = (L_IN - 1) * S + K;

fn graph() -> Graph {
    let mut g = Graph::new("conv_transpose2d_parked");
    let x = g.input("x", Shape::new(&[1, C_IN, 1, L_IN], DType::F32));
    let w = g.param("w", Shape::new(&[C_IN, C_OUT, 1, K], DType::F32));
    let y = g.conv_transpose2d(x, w, [1, K], [1, S], [0, 0], [1, 1], [0, 0], 1);
    g.set_outputs(vec![y]);
    g
}

fn form_graph(geo: &common::ConvTranspose2dGeometry) -> Graph {
    let mut g = Graph::new("conv_transpose2d_parked");
    let x = g.input(
        "x",
        Shape::new(&[geo.n, geo.c_in, geo.h, geo.w], DType::F32),
    );
    let w = g.param(
        "w",
        Shape::new(&[geo.c_in, geo.c_out, geo.k[0], geo.k[1]], DType::F32),
    );
    let y = g.conv_transpose2d(x, w, geo.k, geo.s, geo.p, geo.d, geo.op, geo.groups);
    g.set_outputs(vec![y]);
    g
}

#[test]
fn a_parked_upsampler_weight_is_staged_on_the_device_route_and_refused_on_the_host_one() {
    let _route = common::route_lock();
    common::neutralise_device_route_env();
    if common::no_device() {
        return;
    }
    mahbot_rlx_ir::env::set("RLX_WGPU_ALL_PARAMS_WEIGHT", "1");
    let mut exe = WgpuExecutable::compile(graph());
    let kinds = exe.step_kind_counts();
    assert_eq!(
        kinds.get("conv_transpose2d_tiled").copied().unwrap_or(0),
        1,
        "the parked weight must not move the op off the device step; schedule = {kinds:?}"
    );
    let x: Vec<f32> = (0..C_IN * L_IN)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
        .collect();
    let w: Vec<f32> = (0..C_IN * C_OUT * K)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.03)
        .collect();
    exe.set_param("w", &w);
    let got = exe.run(&[("x", &x)]);
    let mut want = vec![0f32; C_OUT * L_OUT];
    mahbot_rlx_cpu::kernels::conv_transpose2d_nchw(
        &x, &w, &mut want, 1, C_IN, 1, L_IN, C_OUT, 1, L_OUT, 1, K, 1, S, 0, 0, 1, 1, 1,
    );
    let max = common::max_abs_diff(&got[0], &want);
    assert!(
        max <= 1e-6,
        "the parked weight's staged copy must be read correctly: max abs diff {max} > 1e-6"
    );
    let got_max = got[0].iter().fold(0f32, |m, v| m.max(v.abs()));
    let want_max = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(
        got_max > 1e-3 && got_max > 0.5 * want_max,
        "the staged operand must have been read: max|out| {got_max:e} vs oracle max {want_max:e}"
    );
    mahbot_rlx_ir::env::set("RLX_WGPU_CONV_HOST", "1");
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        WgpuExecutable::compile(graph())
    }));
    mahbot_rlx_ir::env::unset("RLX_WGPU_CONV_HOST");
    let Err(payload) = caught else {
        panic!("a parked weight was accepted instead of refused");
    };
    let msg = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    assert!(
        msg.contains("mahbot-rlx-wgpu: REFUSED (parked ConvTranspose2d operand)"),
        "refusal must carry the stable marker; got: {msg}"
    );
    assert!(
        msg.contains("RLX_WGPU_CONV_HOST")
            && msg.contains("RLX_WGPU_FORCE_HOST")
            && msg.contains("let the op take its device step instead"),
        "the refusal must name the way out it offers — the device step; got: {msg}"
    );
}

#[test]
fn a_parked_real_decoder_weight_reads_bit_like_the_unparked_arm() {
    let _route = common::route_lock();
    common::neutralise_device_route_env();
    if common::no_device() {
        return;
    }
    let (label, geo) = common::DECODER_FORMS[5];
    let x: Vec<f32> = (0..geo.n * geo.c_in * geo.h * geo.w)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
        .collect();
    let w: Vec<f32> = (0..geo.c_in * geo.c_out * geo.k[0] * geo.k[1])
        .map(|i| ((i % 17) as f32 - 8.0) * 0.03)
        .collect();
    mahbot_rlx_ir::env::set("RLX_WGPU_ALL_PARAMS_WEIGHT", "0");
    let mut plain = WgpuExecutable::compile(form_graph(&geo));
    let plain_counts = plain.step_kind_counts();
    plain.set_param("w", &w);
    let plain_out = plain.run(&[("x", &x)]).remove(0);
    mahbot_rlx_ir::env::set("RLX_WGPU_ALL_PARAMS_WEIGHT", "1");
    let mut parked = WgpuExecutable::compile(form_graph(&geo));
    let parked_counts = parked.step_kind_counts();
    parked.set_param("w", &w);
    let parked_out = parked.run(&[("x", &x)]).remove(0);
    assert_eq!(
        plain_counts
            .get("conv_transpose2d_tiled")
            .copied()
            .unwrap_or(0),
        1,
        "{label}: nothing parked must still take the tiled device step; schedule = \
         {plain_counts:?}"
    );
    assert_eq!(
        parked_counts
            .get("conv_transpose2d_tiled")
            .copied()
            .unwrap_or(0),
        1,
        "{label}: the parked weight must not move the op off the tiled device step; schedule = \
         {parked_counts:?}"
    );
    common::assert_bit_identical(
        &parked_out,
        &plain_out,
        "a parked decoder weight against the same weight unparked",
    );
    let parked_max = parked_out.iter().fold(0f32, |m, v| m.max(v.abs()));
    let plain_max = plain_out.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(
        parked_max > 1e-3 && parked_max > 0.5 * plain_max,
        "the staged operand must have been read: max|out| {parked_max:e} against unparked \
         {plain_max:e}"
    );
}
