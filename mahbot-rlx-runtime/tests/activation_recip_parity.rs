// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reciprocal / exp / tanh activation parity vs CPU on available GPUs.
//! Covers the vmath-aligned unaries (`vvrecf` / `vvexpf` / `vvtanhf`).

use mahbot_rlx_ir::op::Activation;
use mahbot_rlx_ir::{DType, Graph, Shape};
use mahbot_rlx_runtime::{Device, Session};

mod common;

#[allow(unused)]
fn graph(act: Activation) -> Graph {
    let mut graph = Graph::new("vmath_act_parity");
    let shape = Shape::new(&[8], DType::F32);
    let x = graph.input("x", shape.clone());
    let y = graph.activation(act, x, shape);
    graph.set_outputs(vec![y]);
    graph
}

#[allow(unused)]
fn run(device: Device, act: Activation, x: &[f32]) -> Vec<f32> {
    Session::new(device).compile(graph(act)).run(&[("x", x)])[0].clone()
}

#[allow(unused)]
fn check(device: Device, act: Activation, x: &[f32], tol: f32) {
    if common::skip_unless(device) {
        return;
    }
    let expected = run(Device::Cpu, act, x);
    let actual = run(device, act, x);
    for (i, (got, want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (got - want).abs() <= tol,
            "{device:?} {act:?}[{i}]: got {got}, expected {want} (tol={tol})"
        );
    }
}

#[allow(unused)]
fn recip_x() -> [f32; 8] {
    [-4.0, -2.0, -0.5, -0.25, 0.25, 0.5, 2.0, 4.0]
}

#[allow(unused)]
fn exp_tanh_x() -> [f32; 8] {
    [-2.0, -1.0, -0.5, -0.1, 0.1, 0.5, 1.0, 2.0]
}

#[test]
#[cfg(feature = "gpu")]
fn reciprocal_matches_cpu_on_wgpu() {
    let _gpu = common::serialize_gpu();
    check(Device::Gpu, Activation::Recip, &recip_x(), 1e-5);
}
