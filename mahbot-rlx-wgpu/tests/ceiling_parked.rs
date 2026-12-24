// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The parked-operand half of the per-binding-ceiling rule, in its own process.

mod common;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

const F: DType = DType::F32;
const ROWS: usize = 4;
const COLS: usize = 64;

fn values() -> Vec<f32> {
    (0..ROWS * COLS).map(|i| (i % 16) as f32).collect()
}

fn sampled(v: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; ROWS];
    for r in 0..ROWS {
        let row = &v[r * COLS..(r + 1) * COLS];
        let (mut best_i, mut best) = (0usize, f32::NEG_INFINITY);
        for (i, &x) in row.iter().enumerate() {
            if x > best {
                best = x;
                best_i = i;
            }
        }
        out[r] = best_i as f32;
    }
    out
}

fn sample_op() -> Op {
    Op::Sample {
        top_k: 0,
        top_p: 1.0,
        temperature: 0.0,
        seed: 0,
    }
}

#[test]
fn a_parked_parameter_sends_a_listed_op_to_the_host_route() {
    if common::no_device() {
        return;
    }
    unsafe { std::env::set_var("RLX_WGPU_ALL_PARAMS_WEIGHT", "1") };
    let v = values();
    let want = sampled(&v);
    let mut gp = Graph::new("parked-param");
    let p = gp.param("p", Shape::new(&[ROWS, COLS], F));
    let cp = gp.add_node(sample_op(), vec![p], Shape::new(&[ROWS], F));
    gp.set_outputs(vec![cp]);
    let mut exe = WgpuExecutable::compile(gp);
    exe.set_param("p", &v);
    let got = exe.run(&[]);
    assert!(
        exe.ceiling_hosted_steps() >= 1,
        "a parked parameter must route the op to the host route, or this test proves nothing \
         ({} step(s) hosted)",
        exe.ceiling_hosted_steps()
    );
    assert_eq!(got[0], want, "hosted sample over a parked parameter");
    let mut gi = Graph::new("act-input");
    let a = gi.input("a", Shape::new(&[ROWS, COLS], F));
    let ci = gi.add_node(sample_op(), vec![a], Shape::new(&[ROWS], F));
    gi.set_outputs(vec![ci]);
    let mut exe = WgpuExecutable::compile(gi);
    let got = exe.run(&[("a", &v)]);
    assert_eq!(
        exe.ceiling_hosted_steps(),
        0,
        "an operand in the activation arena must not be hosted"
    );
    assert_eq!(got[0], want, "GPU sample over an activation operand");
}
