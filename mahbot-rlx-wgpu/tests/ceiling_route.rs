// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;
use mahbot_rlx_ir::{DType, Graph, GraphExt, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

const F: DType = DType::F32;
const SHARD_MIB: usize = 4;
const STAGE_MIB: usize = 1;

#[test]
fn absolute_addressing_ops_over_a_striped_arena_are_hosted_and_correct() {
    if common::no_device() {
        return;
    }
    unsafe {
        std::env::set_var("RLX_WGPU_SHARD_CAP_MIB", SHARD_MIB.to_string());
        std::env::set_var("RLX_WGPU_SHARD_STAGE_MIB", STAGE_MIB.to_string());
        std::env::set_var("RLX_WGPU_ALLOW_SHARD", "1");
    }
    const COLS: usize = 256;
    const VOCAB: usize = 512;
    const PEAK: usize = 401;
    const F_ROWS: usize = 3 * 1024 * 1024 / 4 / COLS;
    const A_ROWS: usize = 1024 * 1024 / 4 / COLS;
    let mut g = Graph::new("ceiling");
    let f = g.param("f", Shape::new(&[F_ROWS, COLS], F));
    let s1 = g.sum(f, vec![1], false);
    let a = g.input("a", Shape::new(&[A_ROWS, COLS], F));
    let cs = g.cumsum(a, -1, false, Shape::new(&[A_ROWS, COLS], F));
    let logits = g.input("logits", Shape::new(&[1, VOCAB], F));
    let tok = g.sample(logits, 0, 1.0, 0.0, 0, Shape::new(&[1], F));
    let s2 = g.sum(f, vec![0], false);
    g.set_outputs(vec![cs, s1, s2, tok]);
    let mut exe = WgpuExecutable::compile(g);
    exe.set_param("f", &vec![0.5f32; F_ROWS * COLS]);
    let av: Vec<f32> = (0..A_ROWS * COLS).map(|i| (i % 32) as f32).collect();
    let mut logits_v = vec![0.0f32; VOCAB];
    logits_v[PEAK] = 1000.0;
    let got = exe.run(&[("a", &av), ("logits", &logits_v)]);
    assert!(
        exe.ceiling_hosted_steps() >= 2,
        "the pinned cap did not stripe the arena, or the ceiling rule did not fire for both \
         ops ({} step(s) hosted) — this test would pass vacuously",
        exe.ceiling_hosted_steps()
    );
    let mut want = vec![0.0f32; A_ROWS * COLS];
    for r in 0..A_ROWS {
        let mut acc = 0.0f32;
        for c in 0..COLS {
            acc += av[r * COLS + c];
            want[r * COLS + c] = acc;
        }
    }
    let bad = got[0]
        .iter()
        .zip(&want)
        .filter(|(x, w)| (**x - **w).abs() > 1e-4 * (1.0 + w.abs()))
        .count();
    let zeros = got[0].iter().filter(|v| **v == 0.0).count();
    assert_eq!(
        bad,
        0,
        "{bad} of {} cumsum outputs wrong ({zeros} exactly zero) — absolute arena \
         offsets were read through a re-based window. Expected the running sum, \
         got e.g. {:?}",
        want.len(),
        &got[0][..got[0].len().min(4)]
    );
    assert_eq!(
        got[3][0] as usize, PEAK,
        "greedy draw returned token {} but the logits peak at {PEAK} — the argmax \
         kernel read through a re-based window (a wrong window reads as 0, so the \
         draw lands on index 0)",
        got[3][0]
    );
}
