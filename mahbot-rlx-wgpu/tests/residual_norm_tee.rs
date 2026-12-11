// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use mahbot_rlx_ir::{DType, Graph, GraphExt, Shape};
use mahbot_rlx_runtime::{Device, Session};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

mod common;

const F: DType = DType::F32;
const H: usize = 128;
const H_STRIDED: usize = 130;
const H_WIDE: usize = 512;
const DC: f32 = 1_000.0;
const BLOCKS: usize = 6;

fn block_graph(rms: bool, rows: usize, h: usize) -> (Graph, Vec<(String, usize)>) {
    let mut g = Graph::new("resid_norm");
    let x = g.input("x", Shape::new(&[rows, h], F));
    let mut cur = x;
    let mut names = Vec::new();
    for l in 0..BLOCKS {
        let (gn, bn, wn) = (format!("g{l}"), format!("b{l}"), format!("w{l}"));
        let gam = g.param(&gn, Shape::new(&[h], F));
        let bet = g.param(&bn, Shape::new(&[h], F));
        let w = g.param(&wn, Shape::new(&[h, h], F));
        names.push((gn, h));
        names.push((bn, h));
        names.push((wn, h * h));
        let n = if rms {
            g.rms_norm(cur, gam, bet, 1e-5)
        } else {
            g.layer_norm(cur, gam, bet, -1, 1e-5, Shape::new(&[rows, h], F))
        };
        let proj = g.matmul(n, w, Shape::new(&[rows, h], F));
        cur = g.add(cur, proj);
    }
    g.set_outputs(vec![cur]);
    (g, names)
}

fn fill(n: usize, seed: u64) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let mut z = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed;
            z ^= z >> 30;
            z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z ^= z >> 27;
            ((z >> 40) as f32 / 8_388_608.0 - 0.5) * 0.5
        })
        .collect()
}

fn dc_ramp(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| DC + (((i + seed) % 17) as f32 - 8.0) * 0.5)
        .collect()
}

fn run_cpu(rms: bool, rows: usize, h: usize, x: &[f32]) -> Vec<f32> {
    let (g, names) = block_graph(rms, rows, h);
    let mut c = Session::new(Device::Cpu).compile(g);
    for (n, len) in &names {
        c.set_param(n, &fill(*len, n.len() as u64 + 7));
    }
    c.finalize_params();
    c.run(&[("x", x)]).remove(0)
}

fn check(rms: bool, rows: usize, h: usize, x: &[f32], tol: f32, case: &str) {
    let label = if rms { "RmsNorm" } else { "LayerNorm" };
    let (g, names) = block_graph(rms, rows, h);
    let mut exe = WgpuExecutable::compile(g);
    for (n, len) in &names {
        exe.set_param(n, &fill(*len, n.len() as u64 + 7));
    }
    let _guard = common::route_lock();
    mahbot_rlx_wgpu::reset_norm_vec4_count();
    let got = exe.run(&[("x", x)])[0].clone();
    let vec4 = mahbot_rlx_wgpu::norm_vec4_count();
    let want = run_cpu(rms, rows, h, x);
    let maxd = common::max_abs_diff(&got, &want);
    assert!(
        maxd < tol,
        "{case}: {label} at h={h}: wgpu differs from CPU by {maxd:.3e} (bar {tol:.1e}) \
         — the tee kernel is computing the wrong norm (check the `is_rms` selector, \
         the tree reduction's tail stride, or the two-pass variance)"
    );
    let counts = exe.step_kind_counts();
    let tees = counts.get("fused_residual_ln_tee").copied().unwrap_or(0);
    let binaries = counts.get("binary").copied().unwrap_or(0);
    let norms = counts.get("layer_norm").copied().unwrap_or(0);
    if tees == 0 && binaries == 0 && norms == 0 {
        return;
    }
    assert!(
        tees >= BLOCKS - 1,
        "{case}: {label} rows={rows} h={h}: only {tees} of {BLOCKS} blocks used the tee \
         ({binaries} binary + {norms} norm steps remain) — the multi-consumer residual \
         pattern is not being recognised, so every block pays a separate \
         Add dispatch"
    );
    let want_vec4 = if h.is_multiple_of(4) {
        (tees + norms) as u64
    } else {
        0
    };
    assert_eq!(
        vec4,
        want_vec4,
        "{case}: {label} h={h}: {vec4} vectorised norm dispatch(es) against {} norm step(s) \
         — a norm step must take the `vec4` module when `inner % 4 == 0` and every offset \
         it touches is 4-word aligned",
        tees + norms
    );
}

#[test]
fn the_tee_fires_for_both_norms_and_matches_cpu() {
    if common::no_device() {
        return;
    }
    let x = fill(H, 4);
    for rms in [false, true] {
        check(rms, 1, H, &x, 1e-4, "tee blocks");
    }
    let wide = fill(H_WIDE, 11);
    for rms in [false, true] {
        check(rms, 1, H_WIDE, &wide, 1e-3, "decode width");
    }
}

#[test]
fn the_folded_step_at_a_partial_stride_with_dc_offset_matches_cpu() {
    if common::no_device() {
        return;
    }
    let x = dc_ramp(2 * H_STRIDED, 4);
    for rms in [false, true] {
        check(rms, 2, H_STRIDED, &x, 2e-3, "strided width + DC offset");
    }
}
