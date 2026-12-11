// RLX — versatile ML compiler and runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use mahbot_rlx_ir::op::BinaryOp;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};

#[test]
fn parked_per_channel_parameter_is_staged_and_read_channel_wise() {
    for key in [
        "RLX_WGPU_FORCE_HOST",
        "RLX_WGPU_DISCRETE_HOST",
        "RLX_WGPU_HOST_NORM",
        "RLX_WGPU_GPU_NORM",
        "RLX_WGPU_SHARD_GPU",
        "RLX_WGPU_ALLOW_SHARD",
    ] {
        mahbot_rlx_ir::env::set(key, "0");
    }
    mahbot_rlx_ir::env::set("RLX_WGPU_SHARD_CAP_MIB", "1048576");
    mahbot_rlx_ir::env::set("RLX_WGPU_ALL_PARAMS_WEIGHT", "1");
    if common::no_device() {
        return;
    }
    let (b, c, t) = (2usize, 6usize, 5usize);
    let xs: Vec<f32> = (0..b * c * t)
        .map(|i| ((i * 41 % 173) as f32) / 8.0 - 4.0)
        .collect();
    let bias: Vec<f32> = (0..c).map(|i| i as f32 * 0.25 - 0.5).collect();
    let mut g = Graph::new("parked_per_channel");
    let x = g.input("x", Shape::new(&[b, c, t], DType::F32));
    let p = g.param("bias", Shape::new(&[1, c, 1], DType::F32));
    let y = g.add_node(
        Op::Binary(BinaryOp::Add),
        vec![x, p],
        Shape::new(&[b, c, t], DType::F32),
    );
    g.set_outputs(vec![y]);
    let names = common::legalised_step_names(&g);
    if names == ["host_op"] {
    } else {
        assert_eq!(
            names,
            ["buffer_copy", "binary"],
            "parked per-channel operand: expected a staging copy and the elementwise step"
        );
    }
    let mut gpu = Session::new(Device::Gpu).compile(g.clone());
    gpu.set_param("bias", &bias);
    let got = gpu.run(&[("x", &xs)]).remove(0);
    let mut cpu = Session::new(Device::Cpu).compile(g);
    cpu.set_param("bias", &bias);
    let want = cpu.run(&[("x", &xs)]).remove(0);
    let max_d = common::max_abs_diff(&got, &want);
    assert_eq!(
        max_d, 0.0,
        "a parked per-channel parameter must reach the kernel channel-wise (max|Δ| = {max_d:.3e})"
    );
}
