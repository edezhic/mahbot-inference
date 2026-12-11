// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The split-QKV elision must refuse when the Q/K/V sinks alias **each other**.

mod common;
use mahbot_rlx_ir::infer::GraphExt as _;
use mahbot_rlx_ir::{DType, Graph, NodeId, Shape};
use mahbot_rlx_runtime::{Device, Session};

const F: DType = DType::F32;

fn vals(n: usize, k: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((((i * 31 + k * 17) % 97) as f32) - 48.0) * 0.021)
        .collect()
}

fn build(n: usize, l: usize, d: usize, heads: usize) -> Graph {
    let hd = d / heads;
    let mut g = Graph::new("qkv_split");
    let x = g.input("x", Shape::new(&[n, l, d], F));
    let w = g.input("w", Shape::new(&[d, 3 * d], F));
    let b = g.input("b", Shape::new(&[3 * d], F));
    let proj = g.mm(x, w);
    let qkv = g.add(proj, b); // the matmul+bias fold makes this one FMB step
    let mut parts: Vec<NodeId> = Vec::with_capacity(3);
    for i in 0..3 {
        let part = g.narrow_(qkv, 2, i * d, d);
        let part = g.reshape_(part, vec![n as i64, l as i64, heads as i64, hd as i64]);
        parts.push(g.transpose_(part, vec![0, 2, 1, 3]));
    }
    let (q, k, v) = (parts[0], parts[1], parts[2]);
    let kt = g.transpose_(k, vec![0, 1, 3, 2]);
    let scores = g.mm(q, kt);
    let scale = g.constant(1.0 / (hd as f64).sqrt(), F);
    let scores = g.mul(scores, scale);
    let out = g.mm(scores, v); // no softmax: keep the graph about the split
    let out = g.transpose_(out, vec![0, 2, 1, 3]);
    let out = g.reshape_(out, vec![n as i64, l as i64, d as i64]);
    g.set_outputs(vec![out]);
    g
}

fn check(n: usize, l: usize, d: usize, heads: usize) {
    let g = build(n, l, d, heads);
    let (xv, wv, bv) = (vals(n * l * d, 1), vals(d * 3 * d, 2), vals(3 * d, 3));
    let feed = [
        ("x", xv.as_slice()),
        ("w", wv.as_slice()),
        ("b", bv.as_slice()),
    ];
    let want = Session::new(Device::Cpu)
        .compile(g.clone())
        .run(&feed)
        .remove(0);
    let scale = want.iter().fold(0f32, |m, &q| m.max(q.abs()));
    assert!(
        scale > 1e-3,
        "{n}x{l}x{d}: reference is all but zero (max {scale:e}) — the test would pass on anything"
    );
    let mut exe = Session::new(Device::Gpu).compile(g);
    for attempt in 0..3 {
        let got = exe.run(&feed).remove(0);
        assert_eq!(got.len(), want.len());
        let worst = got
            .iter()
            .zip(&want)
            .map(|(p, q)| (p - q).abs())
            .fold(0f32, f32::max);
        assert!(
            worst <= 1e-4 * scale.max(1.0),
            "{n}x{l}x{d} heads={heads} attempt {attempt}: max |wgpu - cpu| = {worst:e} (scale {scale:e})"
        );
    }
}

#[test]
fn qkv_split_with_aliased_sinks_matches_cpu() {
    if common::no_device() {
        return;
    }
    for (n, l, d, heads) in [(2, 16, 64, 4), (1, 32, 128, 8), (4, 8, 96, 6)] {
        check(n, l, d, heads);
    }
}

#[test]
fn sinks_share_a_slot() {
    if mahbot_rlx_wgpu::buffer::hosts_structural_ops() {
        return;
    }
    let g = build(2, 16, 64, 4);
    let plan = mahbot_rlx_wgpu::buffer::plan_f32_uniform(&g, 16);
    let narrows: Vec<NodeId> = g
        .nodes()
        .iter()
        .filter(|nd| matches!(nd.op, mahbot_rlx_ir::Op::Narrow { axis: 2, .. }))
        .map(|nd| nd.id)
        .collect();
    assert_eq!(narrows.len(), 3, "expected the three qkv narrows");
    let offs: Vec<usize> = narrows
        .iter()
        .map(|id| plan.assignments[id].offset)
        .collect();
    assert!(
        offs[0] == offs[1] && offs[1] == offs[2],
        "the qkv narrows no longer share a slot ({offs:?}) — this file's premise \
         is gone and `qkv_split_with_aliased_sinks_matches_cpu` now covers nothing"
    );
}
