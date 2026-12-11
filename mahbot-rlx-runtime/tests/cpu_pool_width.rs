// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A requested pool width is the width compiled graphs run with. Own test binary:
//! Rayon's pool is process-wide and created once, so `RLX_WORKERS` is set before
//! anything else can claim it.

#![cfg(feature = "cpu")]

use mahbot_rlx_ir::op::BinaryOp;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};

const F: DType = DType::F32;

#[test]
fn a_requested_width_is_the_width_compiled_graphs_run_with() {
    let want = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(3);
    mahbot_rlx_ir::env::set("RLX_WORKERS", want.to_string());

    let mut g = Graph::new("add");
    let x = g.input("x", Shape::new(&[4], F));
    let y = g.input("y", Shape::new(&[4], F));
    let out = g.add_node(Op::Binary(BinaryOp::Add), vec![x, y], Shape::new(&[4], F));
    g.set_outputs(vec![out]);
    let mut exec = Session::new(Device::Cpu).compile(g);
    assert_eq!(rayon::current_num_threads(), want);
    assert_eq!(mahbot_rlx_runtime::cpu_pool_width(), want);
    let out = exec.run(&[
        ("x", &[1.0, 2.0, 3.0, 4.0]),
        ("y", &[10.0, 20.0, 30.0, 40.0]),
    ]);
    assert_eq!(out[0], vec![11.0, 22.0, 33.0, 44.0]);
}
