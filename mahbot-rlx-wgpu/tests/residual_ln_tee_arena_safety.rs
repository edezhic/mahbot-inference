// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;
use mahbot_rlx_ir::op::BinaryOp;
use mahbot_rlx_ir::{DType, Graph, GraphExt, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};

fn build(rows: usize, cols: usize) -> Graph {
    let mut g = Graph::new("res_ln_tee_arena");
    let x = g.input("x", Shape::new(&[rows, cols], DType::F32));
    let w = g.input("w", Shape::new(&[cols, cols], DType::F32));
    let h = g.mm(x, w);
    let delta = g.mm(h, w);
    let s = g.add(h, delta);
    let small_a = g.input("small_a", Shape::new(&[1, cols], DType::F32));
    let small = g.mm(small_a, w);
    let small2 = g.mm(small, w);
    let gamma = g.param("gamma", Shape::new(&[cols], DType::F32));
    let beta = g.param("beta", Shape::new(&[cols], DType::F32));
    let n = g.add_node(
        Op::LayerNorm {
            axis: -1,
            eps: 1e-5,
        },
        vec![s, gamma, beta],
        Shape::new(&[rows, cols], DType::F32),
    );
    let out = g.add_node(
        Op::Binary(BinaryOp::Add),
        vec![n, s],
        Shape::new(&[rows, cols], DType::F32),
    );
    let small_b = g.add_node(
        Op::Expand {
            target_shape: vec![rows as i64, cols as i64],
        },
        vec![small2],
        Shape::new(&[rows, cols], DType::F32),
    );
    let out = g.add(out, small_b);
    g.set_outputs(vec![out]);
    g
}

#[test]
fn tee_operands_survive_slot_reuse() {
    if common::no_gpu_device() {
        return;
    }
    let (rows, cols) = (256usize, 128usize);
    let g = build(rows, cols);
    let x: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.017).sin())
        .collect();
    let w: Vec<f32> = (0..cols * cols)
        .map(|i| ((i as f32) * 0.011).cos() * 0.1)
        .collect();
    let small_a: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.023).sin()).collect();
    let gamma = vec![1.0f32; cols];
    let beta = vec![0.0f32; cols];
    let run = |device: Device| -> Vec<f32> {
        let mut c = Session::new(device).compile(g.clone());
        c.set_param("gamma", &gamma);
        c.set_param("beta", &beta);
        c.run(&[
            ("x", x.as_slice()),
            ("w", w.as_slice()),
            ("small_a", small_a.as_slice()),
        ])
        .remove(0)
    };
    let gpu = run(Device::Gpu);
    let cpu = run(Device::Cpu);
    let max_abs = cpu
        .iter()
        .zip(&gpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_abs <= 1e-4,
        "wgpu residual-LN tee diverged from CPU: max_abs {max_abs} > 1e-4 \
         (tee read an operand whose slot was reused)"
    );
}
