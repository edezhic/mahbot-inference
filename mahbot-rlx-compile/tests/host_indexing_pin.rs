// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A graph indexing with a data-dependent index tensor must plan conservatively: a
//! hosted step defers its arena write to the next flush, so "an operand dies at its
//! last consumer" stops describing when a buffer is free. Plain `Gather` is the
//! common case. `cargo test -p mahbot-rlx-compile --features hand-run --test
//! host_indexing_pin`

use mahbot_rlx_compile::memory::plan_memory_f32_uniform;
use mahbot_rlx_ir::{DType, Graph, GraphExt, Shape};

const F: DType = DType::F32;

fn chain(g: &mut Graph, x: mahbot_rlx_ir::NodeId, depth: usize) -> mahbot_rlx_ir::NodeId {
    let mut h = x;
    for _ in 0..depth {
        let a = g.mul(h, h);
        let b = g.add(a, h);
        h = g.mul(b, a);
    }
    h
}

fn with_gather() -> Graph {
    let mut g = Graph::new("gather");
    let table = g.param("table", Shape::new(&[128, 64], F));
    let idx = g.input("idx", Shape::new(&[64], F));
    let rows = g.gather_(table, idx, 0);
    let h = chain(&mut g, rows, 6);
    g.set_outputs(vec![h]);
    g
}

fn without_gather() -> Graph {
    let mut g = Graph::new("no-gather");
    let x = g.input("x", Shape::new(&[64, 64], F));
    let h = chain(&mut g, x, 6);
    g.set_outputs(vec![h]);
    g
}

#[test]
fn a_plain_gather_makes_the_planner_pin() {
    let with = plan_memory_f32_uniform(&with_gather(), 16);
    let without = plan_memory_f32_uniform(&without_gather(), 16);
    assert!(
        with.bytes_saved() < without.bytes_saved(),
        "a gather graph reused as aggressively as one without: {} vs {} bytes saved",
        with.bytes_saved(),
        without.bytes_saved()
    );
    assert!(
        without.bytes_saved() > 0,
        "the planner stopped reusing slots for a plain elementwise chain"
    );
    for g in [with_gather(), without_gather()] {
        let plan = plan_memory_f32_uniform(&g, 16);
        let report = mahbot_rlx_compile::plan_check::check_plan(&g, &plan);
        assert!(report.is_clean(), "{}", report.render());
    }
}
