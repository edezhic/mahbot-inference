// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The structural host steps' operand reads are bounded as well.

mod common;
use mahbot_rlx_ir::{DType, Graph, GraphExt, Op, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

const ROWS: usize = 8;
const COLS: usize = 4;

fn narrow_graph(name: &str, dtype: DType) -> Graph {
    let mut g = Graph::new(name);
    let p = g.param("p", Shape::new(&[ROWS, COLS], dtype));
    let y = g.narrow_(p, 0, 1, ROWS - 1);
    g.set_outputs(vec![y]);
    g
}

fn transpose_graph(name: &str, dtype: DType) -> Graph {
    let mut g = Graph::new(name);
    let p = g.param("p", Shape::new(&[ROWS, COLS], dtype));
    let y = g.transpose_(p, vec![1, 0]);
    g.set_outputs(vec![y]);
    g
}

fn expand_graph(name: &str, dtype: DType) -> Graph {
    let mut g = Graph::new(name);
    let p = g.param("p", Shape::new(&[1, COLS], dtype));
    let y = g.add_node(
        Op::Expand {
            target_shape: vec![ROWS as i64, COLS as i64],
        },
        vec![p],
        Shape::new(&[ROWS, COLS], dtype),
    );
    g.set_outputs(vec![y]);
    g
}

fn concat_graph(name: &str, dtype: DType) -> Graph {
    let mut g = Graph::new(name);
    let a = g.param("a", Shape::new(&[ROWS, COLS], dtype));
    let b = g.param("b", Shape::new(&[ROWS, COLS], dtype));
    let y = g.concat_(vec![a, b], 0);
    g.set_outputs(vec![y]);
    g
}

fn refusal(graph: Graph, op: &str, why: &str) {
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
        msg.contains("mahbot-rlx-wgpu: REFUSED (operand not stageable as f32)") && msg.contains(op),
        "{why}: got {msg}"
    );
    assert!(
        msg.contains("in the activation arena")
            && msg.contains("narrower than the four bytes per element"),
        "{why}: the refusal must say where the operand is and why the read does not fit; got {msg}"
    );
    assert!(
        msg.contains("Bool") && msg.contains("1 byte per element"),
        "{why}: the refusal must name the operand's real encoding and width; got {msg}"
    );
}

fn accepted(graph: Graph, op: &str) {
    let mut exe = WgpuExecutable::compile(graph);
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| exe.run(&[])));
    if let Err(payload) = caught {
        panic!("{op}: an F32 parameter must be staged, not refused — {payload:?}");
    }
}

#[test]
fn structural_host_reads_are_bounded_by_what_the_arena_holds() {
    mahbot_rlx_ir::env::set("RLX_WGPU_FORCE_HOST", "1");
    if common::no_device() {
        return;
    }
    let mut exe = WgpuExecutable::compile(narrow_graph("structure-fit-f32", DType::F32));
    let x: Vec<f32> = (0..ROWS * COLS)
        .map(|i| ((i * 7) % 11) as f32 * 0.25 - 1.0)
        .collect();
    exe.set_param("p", &x);
    let got = exe.run(&[]);
    let want = &x[COLS..];
    assert_eq!(
        got[0].len(),
        want.len(),
        "the narrowed output is {ROWS}-1 rows of {COLS}"
    );
    for (i, (a, b)) in got[0].iter().zip(want).enumerate() {
        assert!(
            (a - b).abs() <= 1e-6,
            "F32 parameter through the host step: element {i} {a} != {b}"
        );
    }
    refusal(
        narrow_graph("structure-fit-bool", DType::Bool),
        "Narrow",
        "an in-arena Bool parameter at a structural host step",
    );
    for (arm, build, op) in [
        (
            "transpose",
            transpose_graph as fn(&str, DType) -> Graph,
            "Transpose",
        ),
        ("expand", expand_graph, "Expand"),
        ("concat", concat_graph, "Concat"),
    ] {
        accepted(build(&format!("structure-fit-{arm}-f32"), DType::F32), op);
        refusal(
            build(&format!("structure-fit-{arm}-bool"), DType::Bool),
            op,
            "an in-arena Bool parameter at a structural host step",
        );
    }
}
