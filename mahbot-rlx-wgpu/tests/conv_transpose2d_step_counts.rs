// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;
use mahbot_rlx_ir::{DType, Graph, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;
use mahbot_rlx_wgpu::{device_submit_count, device_wait_count, reset_device_counts};

const C_IN: usize = 8;
const C_OUT: usize = 6;
const L_IN: usize = 96;
const K: usize = 16;
const S: usize = 8;

fn graph() -> Graph {
    let mut g = Graph::new("conv_transpose2d_step_counts");
    let x = g.input("x", Shape::new(&[1, C_IN, 1, L_IN], DType::F32));
    let w = g.param("w", Shape::new(&[C_IN, C_OUT, 1, K], DType::F32));
    let y = g.conv_transpose2d(x, w, [1, K], [1, S], [0, 0], [1, 1], [0, 0], 1);
    g.set_outputs(vec![y]);
    g
}

#[test]
fn the_host_step_spends_its_own_submission_and_poll_and_the_device_step_does_not() {
    common::refuse_under_run_report();
    let _route = common::route_lock();
    common::neutralise_device_route_env();
    if common::no_device() {
        return;
    }
    let x: Vec<f32> = (0..C_IN * L_IN)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
        .collect();
    let w: Vec<f32> = (0..C_IN * C_OUT * K)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.03)
        .collect();
    let mut device = WgpuExecutable::compile(graph());
    let device_kinds = device.step_kind_counts();
    device.set_param("w", &w);
    let _ = device.run(&[("x", &x)]).remove(0);
    mahbot_rlx_ir::env::set("RLX_WGPU_CONV_HOST", "1");
    let mut host = WgpuExecutable::compile(graph());
    mahbot_rlx_ir::env::unset("RLX_WGPU_CONV_HOST");
    let host_kinds = host.step_kind_counts();
    host.set_param("w", &w);
    let _ = host.run(&[("x", &x)]).remove(0);
    reset_device_counts();
    let _ = device.run(&[("x", &x)]).remove(0);
    let (device_submits, device_waits) = (device_submit_count(), device_wait_count());
    reset_device_counts();
    let _ = host.run(&[("x", &x)]).remove(0);
    let (host_submits, host_waits) = (device_submit_count(), device_wait_count());
    assert_eq!(
        device_kinds
            .get("conv_transpose2d_tiled")
            .copied()
            .unwrap_or(0),
        1,
        "with the structure-host preference off the route must be the device step; schedule = \
         {device_kinds:?}"
    );
    assert_eq!(
        host_kinds
            .get("conv_transpose2d_host")
            .copied()
            .unwrap_or(0),
        1,
        "the levered executable must name the host step; schedule = {host_kinds:?}"
    );
    assert_eq!(
        (device_submits, device_waits),
        (1, 1),
        "the device step is one submission (its dispatch) and one wait (the output \
         readback); measured {device_submits}/{device_waits}, schedule = {device_kinds:?}"
    );
    assert_eq!(
        (host_submits, host_waits),
        (device_submits + 2, device_waits + 3),
        "the host step's own two staged reads plus the run loop's post-host-step \
         poll must be the whole difference — measured device {device_submits} \
         submission(s)/{device_waits} wait(s), host {host_submits}/{host_waits}"
    );
}
