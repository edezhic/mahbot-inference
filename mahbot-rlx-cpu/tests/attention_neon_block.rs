// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The NEON route's own score buffer is one block of query rows too: with `RLX_SDPA_THRESHOLD`
//! raised past a 100-row prompt, the walk takes that route in blocks of 32 and still answers the
//! f64 reference. Raising the knob is the one setting that used to make the buffer the prompt
//! squared, so this is where the bound has to hold.

mod common;
use common::attn::{Run, causal_row, val};
use mahbot_rlx_ir::op::MaskKind;
use mahbot_rlx_ir::{DType, Graph, Shape};

const S: usize = 100;
const NH: usize = 4;
const DH: usize = 64;

#[test]
fn a_raised_threshold_walks_the_prompt_in_blocks() {
    // Set before the first compile reads the config, so the route decision sees it.
    mahbot_rlx_ir::env::set("RLX_SDPA_THRESHOLD", "4096");
    assert_eq!(
        mahbot_rlx_cpu::config::RuntimeConfig::global().sdpa_seq_threshold,
        4096,
        "the raised threshold must reach the route decision, or this test measures nothing"
    );
    let f = DType::F32;
    let hs = NH * DH;
    let mut g = Graph::new("attn_neon");
    let q = g.input("q", Shape::new(&[1, S, hs], f));
    let k = g.input("k", Shape::new(&[1, S, hs], f));
    let v = g.input("v", Shape::new(&[1, S, hs], f));
    let out = g.attention_kind(
        q,
        k,
        v,
        NH,
        DH,
        MaskKind::Causal,
        Shape::new(&[1, S, hs], f),
    );
    g.set_outputs(vec![out]);
    let qd: Vec<f32> = (0..S * hs).map(|i| val(1, i)).collect();
    let kd: Vec<f32> = (0..S * hs).map(|i| val(2, i)).collect();
    let vd: Vec<f32> = (0..S * hs).map(|i| val(3, i)).collect();
    let mut run = Run::new(&g, |name, _| match name {
        "q" => qd.clone(),
        "k" => kd.clone(),
        _ => vd.clone(),
    });
    // The answer alone cannot tell the two routes apart — both answer the reference — so the run
    // itself must say the NEON arm executed. A route that regressed to the flat/BLAS arm would leave
    // the counter where it was.
    let before = mahbot_rlx_cpu::thunk::neon_route_runs();
    run.call();
    assert!(
        mahbot_rlx_cpu::thunk::neon_route_runs() > before,
        "the raised threshold must run this prompt on the NEON arm"
    );
    let got = run.output(&g);

    let mut worst = 0f64;
    // The rows on and beside each block edge of the 32-row walk, its short tail included.
    for &qi in &[0usize, 31, 32, 33, 63, 64, 95, 96, 99] {
        for hi in 0..NH {
            let want = causal_row(&qd, &kd, &vd, hs, DH, qi, hi);
            for (d, want) in want.iter().enumerate() {
                let g = got[qi * hs + hi * DH + d] as f64;
                worst = worst.max((g - want).abs());
            }
        }
    }
    assert!(worst < 1e-5, "max |d| {worst:e}");
}
