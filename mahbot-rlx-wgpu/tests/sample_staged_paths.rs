// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;
use mahbot_rlx_wgpu::kernels::SAMPLE_STAGE;

fn sampler(width: usize, top_k: usize, top_p: f32, temperature: f32, seed: u64) -> WgpuExecutable {
    let mut g = Graph::new("sample-paths");
    let l = g.input("l", Shape::new(&[1, width], DType::F32));
    let id = g.add_node(
        Op::Sample {
            top_k,
            top_p,
            temperature,
            seed,
        },
        vec![l],
        Shape::new(&[1], DType::F32),
    );
    g.set_outputs(vec![id]);
    WgpuExecutable::compile(g)
}

fn row(width: usize, kind: usize) -> Vec<f32> {
    let mut s = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 11) as f32) / ((1u64 << 53) as f32)
    };
    (0..width)
        .map(|i| match kind {
            0 => next() * 6.0 - 3.0,
            1 => {
                if i == width / 3 {
                    12.0
                } else {
                    next() * 0.5
                }
            }
            2 => ((i % 6) as f32) * 0.25,
            _ => ((i / 7) as f32) * 0.05,
        })
        .collect()
}

fn draw(exe: &mut WgpuExecutable, logits: &[f32]) -> i32 {
    exe.run(&[("l", logits)])[0][0] as i32
}

#[test]
fn a_staged_draw_agrees_with_the_cooperative_path() {
    if common::no_device() {
        return;
    }
    let _guard = common::route_lock();
    let cfgs = [
        (50usize, 1.0f32, 0.9f32),
        (64, 1.0, 0.9),
        (50, 0.9, 0.9),
        (0, 1.0, 1.0),
        (0, 0.9, 1.0),
        (200, 0.5, 1.0),
        (200, 1.0, 0.9),
    ];
    for width in [SAMPLE_STAGE as usize, 2047, 1000, 17, 3] {
        let rows: Vec<Vec<f32>> = (0..4).map(|kind| row(width, kind)).collect();
        for extra in [1usize, 64, width] {
            let wide = SAMPLE_STAGE as usize + extra;
            for (top_k, top_p, temp) in cfgs {
                for seed in [12_345u64, 7, 0xDEAD_BEEF] {
                    let mut staged = sampler(width, top_k, top_p, temp, seed);
                    let mut coop = sampler(wide, top_k, top_p, temp, seed);
                    for (kind, logits) in rows.iter().enumerate() {
                        let mut padded = logits.clone();
                        padded.resize(wide, f32::NEG_INFINITY);
                        let a = draw(&mut staged, logits);
                        let b = draw(&mut coop, &padded);
                        assert_eq!(
                            a, b,
                            "width {width} padded to {wide} kind {kind} top_k {top_k} top_p \
                             {top_p} seed {seed}: the staged draw took {a}, the cooperative path \
                             {b}"
                        );
                        assert!(
                            (0..width as i32).contains(&a),
                            "drawn id {a} outside the row (kind {kind}, top_k {top_k}, seed \
                             {seed})"
                        );
                        assert_eq!(a, draw(&mut staged, logits), "kind {kind} top_k {top_k}");
                    }
                }
            }
        }
    }
}
