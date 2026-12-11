// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The single check every generic-host-route operand read passes through.

mod common;
use mahbot_rlx_ir::{DType, Graph, GraphExt, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

const ROWS: usize = 8;
const COLS: usize = 4;

fn host_op_graph(name: &str, dtype: DType, view: bool) -> Graph {
    let mut g = Graph::new(name);
    let p = g.param("p", Shape::new(&[ROWS, COLS], dtype));
    let (x, shape) = if view {
        (
            g.narrow_(p, 0, 1, ROWS - 1),
            Shape::new(&[ROWS - 1, COLS], DType::F32),
        )
    } else {
        (p, Shape::new(&[ROWS, COLS], DType::F32))
    };
    let y = g.softmax(x, 0, shape);
    g.set_outputs(vec![y]);
    g
}

fn refusal(graph: Graph, why: &str) {
    let mut exe = WgpuExecutable::compile(graph);
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| exe.run(&[])));
    let Err(payload) = caught else {
        panic!("{why}: the operand was staged instead of refused");
    };
    let msg = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    assert!(
        msg.contains("mahbot-rlx-wgpu: REFUSED (operand not stageable as f32)")
            && msg.contains("Bool")
            && msg.contains("1 byte per element"),
        "{why}: the refusal must name the operand's real encoding and width; got {msg}"
    );
    assert!(
        msg.contains("in the activation arena"),
        "{why}: the refusal must say where the parameter lives; got {msg}"
    );
}

#[test]
fn host_route_reads_are_bounded_by_what_the_arena_holds() {
    if common::no_device() {
        return;
    }
    let mut exe = WgpuExecutable::compile(host_op_graph("host-fit-f32", DType::F32, false));
    let x: Vec<f32> = (0..ROWS * COLS)
        .map(|i| ((i * 7) % 11) as f32 * 0.25 - 1.0)
        .collect();
    let mut want = vec![0.0f32; ROWS * COLS];
    for c in 0..COLS {
        let col: Vec<f32> = (0..ROWS).map(|r| x[r * COLS + c].exp()).collect();
        let sum: f32 = col.iter().sum();
        for r in 0..ROWS {
            want[r * COLS + c] = col[r] / sum;
        }
    }
    exe.set_param("p", &x);
    let got = exe.run(&[]);
    for (i, (a, b)) in got[0].iter().zip(&want).enumerate() {
        assert!(
            (a - b).abs() <= 1e-6,
            "F32 parameter through the host route: element {i} {a} != {b}"
        );
    }
    refusal(
        host_op_graph("host-fit-bool", DType::Bool, false),
        "an in-arena Bool parameter",
    );
    refusal(
        host_op_graph("host-fit-bool-view", DType::Bool, true),
        "a view of an in-arena Bool parameter",
    );
}
