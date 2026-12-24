// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "cpu")]

use mahbot_rlx_ir::{DType, Graph, Shape};
use mahbot_rlx_runtime::{Device, Session};

mod common;

fn build_sample_graph(b: usize, v: usize, top_k: usize, top_p: f32, temp: f32, seed: u64) -> Graph {
    let mut g = Graph::new("sample");
    let logits = g.input("logits", Shape::new(&[b, v], DType::F32));
    let y = g.sample(
        logits,
        top_k,
        top_p,
        temp,
        seed,
        Shape::new(&[b], DType::F32),
    );
    g.set_outputs(vec![y]);
    g
}

fn logits_data(b: usize, v: usize) -> Vec<f32> {
    (0..b * v)
        .map(|i| {
            let r = (i % v) as f32;
            ((r * 0.37).sin() * 3.0) + ((i / v) as f32) * 0.1
        })
        .collect()
}

fn sample_logits(
    device: Device,
    logits: &[f32],
    b: usize,
    v: usize,
    top_k: usize,
    top_p: f32,
    temp: f32,
    seed: u64,
) -> Vec<f32> {
    let mut exe = Session::new(device).compile(build_sample_graph(b, v, top_k, top_p, temp, seed));
    exe.run(&[("logits", logits)]).pop().unwrap()
}

#[cfg(feature = "gpu")]
fn run_on(
    device: Device,
    b: usize,
    v: usize,
    top_k: usize,
    top_p: f32,
    temp: f32,
    seed: u64,
) -> Vec<f32> {
    sample_logits(device, &logits_data(b, v), b, v, top_k, top_p, temp, seed)
}

#[cfg(feature = "gpu")]
const BATCH1_DRAW: (&str, usize, usize, usize, f32, f32, u64) =
    ("batch1-draw", 1, 4096, 0, 1.0, 1.0, 11);

#[cfg(feature = "gpu")]
const FILTERED_DRAW: (usize, f32, f32) = (40, 1.0, 0.9);

fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn assert_in_graph_draw_keeps_logits(
    device: Device,
    b: usize,
    v: usize,
    top_k: usize,
    top_p: f32,
    temperature: f32,
    seed: u64,
) {
    let logits = logits_data(b, v);
    let shape = Shape::new(&[b, v], DType::F32);

    let mut standalone = Graph::new("standalone");
    let l = standalone.input("logits", shape.clone());
    let y = standalone.sample(
        l,
        top_k,
        top_p,
        temperature,
        seed,
        Shape::new(&[b], DType::F32),
    );
    standalone.set_outputs(vec![y]);

    let mut reference = Graph::new("reference");
    let l = reference.input("logits", shape.clone());
    let sm = reference.softmax(l, 1, shape.clone());
    reference.set_outputs(vec![sm]);

    let mut shared = Graph::new("shared");
    let l = shared.input("logits", shape.clone());
    let y = shared.sample(
        l,
        top_k,
        top_p,
        temperature,
        seed,
        Shape::new(&[b], DType::F32),
    );
    let sm = shared.softmax(l, 1, shape.clone());
    shared.set_outputs(vec![l, sm, y]);

    let mut standalone_exe = Session::new(device).compile(standalone);
    let mut reference_exe = Session::new(device).compile(reference);
    let mut shared_exe = Session::new(device).compile(shared);

    let standalone_out = standalone_exe.run(&[("logits", logits.as_slice())]);
    let reference_out = reference_exe.run(&[("logits", logits.as_slice())]);
    let shared_out = shared_exe.run(&[("logits", logits.as_slice())]);

    assert!(
        close(&shared_out[0], &logits, 1e-5),
        "{device:?}: sample clobbered the logits it read (max|Δ| = {:e})",
        max_abs_diff(&shared_out[0], &logits),
    );
    assert!(
        close(&shared_out[1], &reference_out[0], 1e-5),
        "{device:?}: the other consumer of the logits saw changed values (max|Δ| = {:e})",
        max_abs_diff(&shared_out[1], &reference_out[0]),
    );
    assert!(
        close(&shared_out[2], &standalone_out[0], 1e-5),
        "{device:?}: in-graph draw {:?} != standalone draw {:?}",
        shared_out[2],
        standalone_out[0],
    );
}

#[test]
fn sample_in_graph_matches_standalone_and_keeps_logits_cpu() {
    let _gpu = common::serialize_gpu();
    assert_in_graph_draw_keeps_logits(Device::Cpu, 4, 512, 0, 1.0, 1.0, 7);
}

#[test]
#[cfg(feature = "gpu")]
fn sample_in_graph_matches_standalone_and_keeps_logits_wgpu() {
    if common::skip_unless_available(Device::Gpu, "wgpu") {
        return;
    }
    let _gpu = common::serialize_gpu();
    assert_in_graph_draw_keeps_logits(Device::Gpu, 4, 512, 0, 1.0, 1.0, 7);
}

fn assert_default_config_draws(device: Device) {
    let _gpu = common::serialize_gpu();
    let (b, v) = (8, 256);
    let logits = vec![0.0f32; b * v];
    let draw = |seed: u64| -> Vec<f32> {
        let mut exe = Session::new(device).compile(build_sample_graph(b, v, 0, 1.0, 1.0, seed));
        exe.run(&[("logits", logits.as_slice())]).pop().unwrap()
    };
    let first = draw(1);
    let second = draw(2);
    let differing = first.iter().zip(&second).filter(|(a, b)| a != b).count();
    assert!(
        differing > 0,
        "{device:?}: default Sample config must draw, not argmax: two seeds agreed on all {b} rows ({first:?})"
    );
}

#[test]
fn sample_default_config_is_a_genuine_draw_cpu() {
    assert_default_config_draws(Device::Cpu);
}

#[test]
#[cfg(feature = "gpu")]
fn sample_default_config_is_a_genuine_draw_wgpu() {
    if common::skip_unless_available(Device::Gpu, "wgpu") {
        return;
    }
    assert_default_config_draws(Device::Gpu);
}

#[test]
#[cfg(feature = "gpu")]
fn sample_batch1_coop_draw_matches_the_serial_row_wgpu() {
    let (_, _, v, top_k, top_p, temp, case_seed) = BATCH1_DRAW;
    if common::skip_unless_available(Device::Gpu, "wgpu") {
        return;
    }
    let _gpu = common::serialize_gpu();

    for (top_k, top_p, temp) in [(top_k, top_p, temp), FILTERED_DRAW] {
        let mut drew_apart = false;
        for seed in [case_seed].into_iter().chain(1u64..=8) {
            let coop = run_on(Device::Gpu, 1, v, top_k, top_p, temp, seed);
            let serial = run_on(Device::Gpu, 2, v, top_k, top_p, temp, seed);
            assert_eq!(coop.len(), 1, "seed {seed}: expected one drawn row");
            assert_eq!(serial.len(), 2, "seed {seed}: expected two drawn rows");
            for &idx in coop.iter().chain(&serial) {
                assert!(
                    idx >= 0.0 && (idx as usize) < v,
                    "batch1-draw (top_k={top_k}) seed {seed}: index {idx} out of range"
                );
            }
            assert_eq!(
                coop[0], serial[0],
                "batch1-draw (top_k={top_k}, temp={temp}) seed {seed}: the cooperative one-row draw {} != serial row 0 {}",
                coop[0], serial[0]
            );
            drew_apart |= serial[0] != serial[1];
        }
        assert!(
            drew_apart,
            "batch1-draw (top_k={top_k}, temp={temp}): both rows of every batch-2 draw picked the same token — that is an argmax, not a draw"
        );
    }
}

fn host_argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best
}

#[test]
#[cfg(feature = "gpu")]
fn greedy_sample_matches_host_argmax() {
    if common::skip_unless_available(Device::Gpu, "wgpu") {
        return;
    }
    let _gpu = common::serialize_gpu();
    for (rows, vocab) in [(1usize, 248_320usize), (3, 248_320), (5, 1000), (2, 1)] {
        let mut logits: Vec<f32> = (0..rows * vocab)
            .map(|i| (((i * 7919 + 13) % 100_003) as f32) / 1000.0 - 60.0)
            .collect();
        for r in 0..rows {
            let row = &mut logits[r * vocab..(r + 1) * vocab];
            match r % 3 {
                0 if vocab > 10 => {
                    row[vocab - 7] = 500.0;
                    row[vocab - 3] = 500.0;
                }
                1 => row.iter_mut().for_each(|v| *v = -1000.0 - v.abs()),
                _ => {}
            }
        }
        let mut g = Graph::new("greedy");
        let x = g.input("logits", Shape::new(&[rows, 1, vocab], DType::F32));
        let y = g.sample(x, 0, 1.0, 0.0, 0, Shape::new(&[rows, 1], DType::F32));
        g.set_outputs(vec![y]);
        let got = Session::new(Device::Gpu)
            .compile(g)
            .run(&[("logits", &logits)]);
        for r in 0..rows {
            let want = host_argmax(&logits[r * vocab..(r + 1) * vocab]);
            assert_eq!(
                got[0][r] as usize, want,
                "rows={rows} vocab={vocab} row {r}"
            );
        }
    }
}

/// `top_p <= 0` keeps exactly the single most probable token. The shapes cover the wgpu kernel's
/// serial row path (`rows > 1`), staged one-row path (`vocab <= SAMPLE_STAGE`) and cooperative
/// one-row path (`vocab > SAMPLE_STAGE`).
fn assert_top_p_nonpositive_is_argmax(device: Device) {
    let _gpu = common::serialize_gpu();
    for (rows, vocab) in [(3usize, 64usize), (1, 64), (1, 4096)] {
        // A flat row with one modest peak: a full draw would land on it only rarely.
        let mut logits = vec![0.0f32; rows * vocab];
        for r in 0..rows {
            logits[r * vocab + (r * 17 + 5) % vocab] = 0.5;
        }
        for top_p in [0.0f32, -1.0] {
            for seed in [7u64, 0xDEAD_BEEF] {
                let got = sample_logits(device, &logits, rows, vocab, 0, top_p, 1.0, seed);
                for r in 0..rows {
                    let want = host_argmax(&logits[r * vocab..(r + 1) * vocab]);
                    assert_eq!(
                        got[r] as usize, want,
                        "{device:?}: top_p={top_p} seed={seed} rows={rows} vocab={vocab} row {r}"
                    );
                }
            }
        }
    }
}

#[test]
fn sample_top_p_nonpositive_keeps_the_argmax_cpu() {
    assert_top_p_nonpositive_is_argmax(Device::Cpu);
}

#[test]
#[cfg(feature = "gpu")]
fn sample_top_p_nonpositive_keeps_the_argmax_wgpu() {
    if common::skip_unless_available(Device::Gpu, "wgpu") {
        return;
    }
    assert_top_p_nonpositive_is_argmax(Device::Gpu);
}
