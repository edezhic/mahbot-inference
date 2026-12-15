// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A whole-context prompt walks its score rows in blocks: 200 rows at 200 keys, checked against an
//! f64 reference over the keys each row keeps. The block bounds the score buffer; it changes neither
//! the keys a row reads nor the answer.

mod common;
use common::attn::{Run, causal_row, val};
use mahbot_rlx_ir::op::MaskKind;
use mahbot_rlx_ir::{DType, Graph, Shape};

const S: usize = 200;
const NH: usize = 16;
const DH: usize = 64;

#[test]
fn a_causal_prompt_answers_the_blocked_walk() {
    let f = DType::F32;
    let hs = NH * DH;
    let mut g = Graph::new("attn_causal");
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
    run.call();
    let got = run.output(&g);

    let mut worst = 0f64;
    // The rows on and beside each block edge, where a block that read the wrong span would show.
    for &qi in &[
        0usize, 31, 32, 33, 63, 64, 65, 95, 96, 127, 128, 159, 160, 199,
    ] {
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
