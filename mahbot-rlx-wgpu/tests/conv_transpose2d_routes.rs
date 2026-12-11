// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;
use common::max_abs_diff;
use mahbot_rlx_ir::{DType, Graph, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

const C_IN: usize = 8;
const C_OUT: usize = 6;
const L_IN: usize = 96;
const K: usize = 16;
const S: usize = 8;
const N: usize = 4;

fn graph(batch: usize) -> Graph {
    let mut g = Graph::new("conv_transpose2d_routes");
    let x = g.input("x", Shape::new(&[batch, C_IN, 1, L_IN], DType::F32));
    let w = g.param("w", Shape::new(&[C_IN, C_OUT, 1, K], DType::F32));
    let y = g.conv_transpose2d(x, w, [1, K], [1, S], [0, 0], [1, 1], [0, 0], 1);
    g.set_outputs(vec![y]);
    g
}

const DECODER: common::ConvTranspose2dGeometry = common::ConvTranspose2dGeometry {
    n: 1,
    c_in: C_IN,
    c_out: C_OUT,
    h: 1,
    w: L_IN,
    k: [1, K],
    s: [1, S],
    p: [0, 0],
    d: [1, 1],
    op: [0, 0],
    groups: 1,
};
#[test]
fn the_upsampler_takes_the_device_step_and_falls_back_to_the_host_step_behind_its_lever() {
    let _route = common::route_lock();
    common::neutralise_device_route_env();
    if common::no_device() {
        return;
    }
    let mut device = WgpuExecutable::compile(graph(1));
    let device_kinds = device.step_kind_counts();
    assert_eq!(
        device_kinds
            .get("conv_transpose2d_tiled")
            .copied()
            .unwrap_or(0),
        1,
        "this is a decoder form, so with the structure-host preference off the route must be \
         the tiled device step; schedule = {device_kinds:?}"
    );
    assert!(
        !device_kinds.contains_key("conv_transpose2d"),
        "and the incumbent gather must not also be in the schedule; schedule = {device_kinds:?}"
    );
    assert!(
        !device_kinds.contains_key("conv_transpose2d_host"),
        "that route must not leave the host step in place; schedule = {device_kinds:?}"
    );
    mahbot_rlx_ir::env::set("RLX_WGPU_CONV_HOST", "1");
    let mut host = WgpuExecutable::compile(graph(1));
    mahbot_rlx_ir::env::unset("RLX_WGPU_CONV_HOST");
    let host_kinds = host.step_kind_counts();
    assert_eq!(
        host_kinds
            .get("conv_transpose2d_host")
            .copied()
            .unwrap_or(0),
        1,
        "the conv-host lever must still select the host step; schedule = {host_kinds:?}"
    );
    assert!(
        !host_kinds.contains_key("conv_transpose2d"),
        "the conv-host lever must not leave the device step in place; schedule = {host_kinds:?}"
    );
    let x: Vec<f32> = (0..C_IN * L_IN)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
        .collect();
    let w: Vec<f32> = (0..C_IN * C_OUT * K)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.03)
        .collect();
    let l_out = (L_IN - 1) * S + K;
    let mut want = vec![0f32; C_OUT * l_out];
    mahbot_rlx_cpu::kernels::conv_transpose2d_nchw(
        &x, &w, &mut want, 1, C_IN, 1, L_IN, C_OUT, 1, l_out, 1, K, 1, S, 0, 0, 1, 1, 1,
    );
    host.set_param("w", &w);
    let host_out = host.run(&[("x", &x)]);
    let host_max = max_abs_diff(&host_out[0], &want);
    assert!(
        host_max <= 1e-3,
        "host route vs scalar reference: max abs diff {host_max} > 1e-3"
    );
    device.set_param("w", &w);
    let got = device.run(&[("x", &x)]);
    let measured = max_abs_diff(&got[0], &want);
    let (bound, _worst_terms, _worst_abs) =
        common::conv_transpose2d_pair_error_bound(&DECODER, &x, &w);
    assert!(
        measured as f64 <= bound,
        "device route vs scalar reference: measured {measured:e} > derived bound {bound:e}"
    );
    assert!(
        device.test_all_steps_safe_for_active_extent(),
        "the device step must honour (not veto) the active-extent mode; schedule = {device_kinds:?}"
    );
    let mut batched = WgpuExecutable::compile(graph(N));
    let batched_kinds = batched.step_kind_counts();
    assert_eq!(
        batched_kinds.get("conv_transpose2d").copied().unwrap_or(0),
        1,
        "batch {N} is outside the tiled family, so it must keep the incumbent device \
         gather; schedule = {batched_kinds:?}"
    );
    assert!(
        !batched_kinds.contains_key("conv_transpose2d_tiled")
            && !batched_kinds.contains_key("conv_transpose2d_host"),
        "and neither the tiled step nor the host step may serve it; schedule = {batched_kinds:?}"
    );
    let mut padded = Graph::new("conv_transpose2d_height_padding");
    let px = padded.input("x", Shape::new(&[1, C_IN, 1, L_IN], DType::F32));
    let pw = padded.param("w", Shape::new(&[C_IN, C_OUT, 1, 1], DType::F32));
    let py = padded.conv_transpose2d(px, pw, [1, 1], [1, 1], [1, 0], [1, 1], [2, 0], 1);
    padded.set_outputs(vec![py]);
    let padded_kinds = WgpuExecutable::compile(padded).step_kind_counts();
    assert_eq!(
        padded_kinds.get("conv_transpose2d").copied().unwrap_or(0),
        1,
        "a height-padded form is outside the tiled family, so it must keep the incumbent device \
         gather; schedule = {padded_kinds:?}"
    );
    assert!(
        !padded_kinds.contains_key("conv_transpose2d_tiled")
            && !padded_kinds.contains_key("conv_transpose2d_host"),
        "and neither the tiled step nor the host step may serve it; schedule = {padded_kinds:?}"
    );
    batched.set_param("w", &w);
    let x4: Vec<f32> = (0..N * C_IN * L_IN)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
        .collect();
    let full = batched.run(&[("x", &x4)]).remove(0);
    batched.set_active_extent(Some((2, N)));
    let reduced = batched.run(&[("x", &x4)]).remove(0);
    batched.set_active_extent(None);
    let prefix = 2 * C_OUT * l_out;
    assert_eq!(
        &reduced[..prefix],
        &full[..prefix],
        "the (2, {N}) extent must reproduce the full-extent run's first two batches"
    );
}

#[test]
fn a_declared_kernel_size_the_weight_disagrees_with_is_refused_on_the_device_route() {
    let _route = common::route_lock();
    common::neutralise_device_route_env();
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("conv_transpose2d_routes");
    let x = g.input("x", Shape::new(&[1, C_IN, 1, L_IN], DType::F32));
    let w = g.param("w", Shape::new(&[C_IN, C_OUT, 3, 3], DType::F32));
    let y = g.conv_transpose2d(x, w, [4, 4], [1, S], [0, 0], [1, 1], [0, 0], 1);
    g.set_outputs(vec![y]);
    let caught =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| WgpuExecutable::compile(g)));
    let Err(payload) = caught else {
        panic!("a kernel size the weight disagrees with was accepted instead of refused");
    };
    let msg = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    assert!(
        msg.contains("mahbot-rlx-wgpu: REFUSED (Op::ConvTranspose2d kernel size)"),
        "the refusal must carry this op's own guard template; got: {msg}"
    );
    assert!(
        msg.contains("declares 4x4 taps and the weight is 3x3 per channel"),
        "the refusal must name both the declared taps and the weight's own; got: {msg}"
    );
    assert!(
        msg.contains("Declare the kernel size the weight really has."),
        "the refusal must name the way out it offers — the graph's own attribute; got: {msg}"
    );
}
