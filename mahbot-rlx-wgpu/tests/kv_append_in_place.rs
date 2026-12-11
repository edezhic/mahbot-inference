// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A KV append's row is written where the attention reads it, not copied there.

use mahbot_rlx_ir::op::Activation;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

mod common;

const ROWS: usize = 5;
const W: usize = 8;
const POS: usize = 4;

fn graph(shared: bool, from_input: bool) -> Graph {
    let mut g = Graph::new("kv_append_in_place");
    let cache = g.input("cache", Shape::new(&[ROWS, W], DType::F32));
    let cache2 = g.input("cache2", Shape::new(&[ROWS, W], DType::F32));
    let x = g.input("x", Shape::new(&[1, W], DType::F32));
    let y = g.input("y", Shape::new(&[1, W], DType::F32));
    let row = |g: &mut Graph, src| {
        if from_input {
            src
        } else {
            g.add_node(
                Op::Activation(Activation::Relu),
                vec![src],
                Shape::new(&[1, W], DType::F32),
            )
        }
    };
    let r1 = row(&mut g, x);
    let r2 = if shared { r1 } else { row(&mut g, y) };
    let out = g.add_node(
        Op::KvAppend { axis: 0, pos: POS },
        vec![cache, r1],
        Shape::new(&[ROWS, W], DType::F32),
    );
    let out2 = g.add_node(
        Op::KvAppend { axis: 0, pos: POS },
        vec![cache2, r2],
        Shape::new(&[ROWS, W], DType::F32),
    );
    g.set_outputs(vec![out, out2]);
    g
}

fn ramp(n: usize, base: f32) -> Vec<f32> {
    (0..n).map(|i| base + i as f32).collect()
}

fn expected(cache_base: f32, row: &[f32], relu: bool) -> Vec<f32> {
    let mut want = ramp(ROWS * W, cache_base);
    want[POS * W..(POS + 1) * W]
        .iter_mut()
        .zip(row)
        .for_each(|(w, v)| *w = if relu { v.max(0.0) } else { *v });
    want
}

fn kept(g: Graph, inputs: &[(&str, &[f32])], copies: usize, why: &str) -> Vec<Vec<f32>> {
    let mut exe = WgpuExecutable::compile(g);
    let steps = exe.test_step_names();
    let got = steps.iter().filter(|s| **s == "buffer_copy").count();
    assert_eq!(got, copies, "{why}: {steps:?}");
    exe.run(inputs)
}

#[test]
fn the_row_producer_writes_the_spare_row_and_the_copy_steps_disappear() {
    if common::no_device() {
        return;
    }
    let x: Vec<f32> = (0..W).map(|i| (i as f32) - 3.0).collect();
    let y: Vec<f32> = (0..W).map(|i| 2.0 - i as f32).collect();
    let out = kept(
        graph(false, false),
        &[
            ("cache", &ramp(ROWS * W, 0.0)),
            ("cache2", &ramp(ROWS * W, 100.0)),
            ("x", &x),
            ("y", &y),
        ],
        0,
        "each append's row is already where its cache reads it, so no copy is scheduled",
    );
    assert_eq!(out[0], expected(0.0, &x, true));
    assert_eq!(out[1], expected(100.0, &y, true));
}

#[test]
fn two_appends_at_one_position_keep_the_copy() {
    if common::no_device() {
        return;
    }
    let x: Vec<f32> = (0..W).map(|i| (i as f32) - 3.0).collect();
    let y: Vec<f32> = (0..W).map(|i| 2.0 - i as f32).collect();
    let whole = || Shape::new(&[ROWS, W], DType::F32);
    let row_of = || Shape::new(&[1, W], DType::F32);
    let mut g = Graph::new("kv_append_duplicate_pos");
    let cache = g.input("cache", whole());
    let xi = g.input("x", row_of());
    let yi = g.input("y", row_of());
    let a = g.add_node(Op::Activation(Activation::Relu), vec![xi], row_of());
    let b = g.add_node(Op::Activation(Activation::Relu), vec![yi], row_of());
    let one = g.add_node(Op::KvAppend { axis: 0, pos: POS }, vec![cache, b], whole());
    let two = g.add_node(Op::KvAppend { axis: 0, pos: POS }, vec![one, a], whole());
    g.set_outputs(vec![two]);
    let out = kept(
        g,
        &[("cache", &ramp(ROWS * W, 0.0)), ("x", &x), ("y", &y)],
        2,
        "one row cannot hold two producers' writes, so both appends keep their copy",
    );
    assert_eq!(
        out[0],
        expected(0.0, &x, true),
        "the later append's row is the one the cache carries"
    );
    let mut g = Graph::new("kv_append_duplicate_pos_refused_first");
    let cache = g.input("cache", whole());
    let xi = g.input("x", row_of());
    let yi = g.input("y", row_of());
    let b = g.add_node(Op::Activation(Activation::Relu), vec![yi], row_of());
    let one = g.add_node(Op::KvAppend { axis: 0, pos: POS }, vec![cache, xi], whole());
    let two = g.add_node(Op::KvAppend { axis: 0, pos: POS }, vec![one, b], whole());
    g.set_outputs(vec![two]);
    let out = kept(
        g,
        &[("cache", &ramp(ROWS * W, 0.0)), ("x", &x), ("y", &y)],
        2,
        "both appends of one position keep their copy, whichever of them another \
         term also refuses",
    );
    assert_eq!(
        out[0],
        expected(0.0, &y, true),
        "the later append's row is the one the cache carries, not the refused \
         first one's"
    );
}

#[test]
fn a_reader_between_the_producer_and_the_append_keeps_the_copy() {
    if common::no_device() {
        return;
    }
    let x: Vec<f32> = (0..W).map(|i| (i as f32) - 3.0).collect();
    let mut g = Graph::new("kv_append_intermediate_reader");
    let cache = g.input("cache", Shape::new(&[ROWS, W], DType::F32));
    let xi = g.input("x", Shape::new(&[1, W], DType::F32));
    let row = g.add_node(
        Op::Activation(Activation::Relu),
        vec![xi],
        Shape::new(&[1, W], DType::F32),
    );
    let before = g.add_node(
        Op::Activation(Activation::Relu),
        vec![cache],
        Shape::new(&[ROWS, W], DType::F32),
    );
    let out = g.add_node(
        Op::KvAppend { axis: 0, pos: POS },
        vec![cache, row],
        Shape::new(&[ROWS, W], DType::F32),
    );
    g.set_outputs(vec![out, before]);
    let mut out = kept(
        g,
        &[("cache", &ramp(ROWS * W, 0.0)), ("x", &x)],
        1,
        "a reader stands between the producer and the append, so the row is copied \
         there",
    );
    let before = out.pop().unwrap();
    let appended = out.pop().unwrap();
    assert_eq!(appended, expected(0.0, &x, true));
    assert_eq!(
        before,
        ramp(ROWS * W, 0.0),
        "the reader sees the cache before the row is appended"
    );
}

#[test]
fn a_striped_arena_still_computes_its_row() {
    const MARKER: &str = "KV_IN_PLACE_CHILD";
    const FIXTURE: &str = "striped";
    const FILTER: &str = "a_striped_arena_still_computes_its_row";
    if let Ok(fixture) = std::env::var(MARKER) {
        assert_eq!(fixture, FIXTURE);
        eprintln!("{MARKER} {FIXTURE}");
        let mut g = Graph::new("kv_append_striped");
        let cache = g.input("cache", Shape::new(&[1024, 512], DType::F32));
        let x = g.input("x", Shape::new(&[1, 512], DType::F32));
        let row = g.add_node(
            Op::Activation(Activation::Relu),
            vec![x],
            Shape::new(&[1, 512], DType::F32),
        );
        let out = g.add_node(
            Op::KvAppend { axis: 0, pos: 1023 },
            vec![cache, row],
            Shape::new(&[1024, 512], DType::F32),
        );
        g.set_outputs(vec![out]);
        let mut exe = WgpuExecutable::compile(g);
        let steps = exe.test_step_names();
        assert!(
            !steps.contains(&"buffer_copy") && steps.contains(&"host_op"),
            "the append's operands straddle stripes, so no device copy step is \
             scheduled and the append runs on the host: {steps:?}"
        );
        let xv: Vec<f32> = (0..512).map(|i| (i as f32) * 0.5 - 100.0).collect();
        let got = exe
            .run(&[("cache", &ramp(1024 * 512, 0.0)), ("x", &xv)])
            .remove(0);
        let mut want = ramp(1024 * 512, 0.0);
        for (w, v) in want[1023 * 512..1024 * 512].iter_mut().zip(&xv) {
            *w = v.max(0.0);
        }
        assert_eq!(got, want, "the striped geometry still writes the spare row");
        return;
    }
    if common::no_device() {
        return;
    }
    let (ok, stderr) = common::rerun_self(
        FILTER,
        MARKER,
        FIXTURE,
        &common::cleared_switches(),
        &[
            ("RLX_WGPU_SHARD_CAP_MIB", "2"),
            ("RLX_WGPU_SHARD_STAGE_MIB", "1"),
            ("RLX_WGPU_ALLOW_SHARD", "1"),
        ],
    );
    assert!(ok, "the striped-arena child failed:\n{stderr}");
    assert!(
        stderr.contains("hosting KvAppend"),
        "the striped geometry's append runs on the host:\n{stderr}"
    );
}
