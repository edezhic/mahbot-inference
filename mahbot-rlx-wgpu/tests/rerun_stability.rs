// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod common;
use mahbot_rlx_ir::op::ReduceOp;
use mahbot_rlx_ir::{DType, Graph, GraphExt, Shape};
use mahbot_rlx_runtime::{Device, Session};

const F32: DType = DType::F32;

fn fill(n: usize, seed: u64) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let mut z = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed;
            z ^= z >> 30;
            z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z ^= z >> 27;
            (z >> 40) as f32 / 8_388_608.0 - 0.5
        })
        .collect()
}

fn lora_graph(m: usize, k: usize, r: usize, n: usize) -> Graph {
    let mut g = Graph::new("lora");
    let x = g.input("x", Shape::new(&[m, k], F32));
    let a = g.param("a", Shape::new(&[k, r], F32));
    let b = g.param("b", Shape::new(&[r, n], F32));
    let lo = g.mm(x, a);
    let y = g.mm(lo, b);
    g.set_outputs(vec![y]);
    g
}

#[test]
fn repeated_runs_of_a_low_rank_matmul_match_cpu() {
    if common::no_gpu_device() {
        return;
    }
    let mut failures = Vec::new();
    for &(m, k, r, n) in &[
        (40usize, 200usize, 4usize, 200usize),
        (880, 200, 8, 200),
        (40, 200, 1, 200),
    ] {
        let mut cpu = Session::new(Device::Cpu).compile(lora_graph(m, k, r, n));
        let mut gpu = Session::new(Device::Gpu).compile(lora_graph(m, k, r, n));
        for (s, sess) in [(&mut cpu, 0u8), (&mut gpu, 1u8)]
            .iter()
            .map(|_| (0, 0))
            .take(0)
        {
            let _ = (s, sess);
        }
        for name in ["a", "b"] {
            let len = if name == "a" { k * r } else { r * n };
            let seed = if name == "a" { 11 } else { 12 };
            cpu.set_param(name, &fill(len, seed));
            gpu.set_param(name, &fill(len, seed));
        }
        cpu.finalize_params();
        gpu.finalize_params();
        for rep in 0..3 {
            let x = fill(m * k, 20 + rep as u64);
            let want = cpu.run(&[("x", &x)]).remove(0);
            let got = gpu.run(&[("x", &x)]).remove(0);
            let max = want
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let scale = want.iter().fold(0f32, |acc, v| acc.max(v.abs())).max(1e-6);
            if !(max / scale < 1e-4) {
                failures.push(format!(
                    "m={m} k={k} r={r} n={n} run {rep}: {:.2e} rel",
                    max / scale
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "wgpu low-rank matmul diverges:\n  {}",
        failures.join("\n  ")
    );
}

#[test]
fn per_op_at_transformer_shapes_matches_cpu() {
    if common::no_gpu_device() {
        return;
    }
    let (b, n, d) = (1usize, 40usize * 22, 200usize);
    let mut failures = Vec::new();
    for op in ["ln", "gelu", "mm", "softmax_last"] {
        let mut g = Graph::new(op);
        let x = g.input("x", Shape::new(&[b, n, d], F32));
        let y = match op {
            "ln" => {
                let gw = g.param("gw", Shape::new(&[d], F32));
                let gb = g.param("gb", Shape::new(&[d], F32));
                g.ln(x, gw, gb, 1e-5)
            }
            "gelu" => g.gelu(x),
            "mm" => {
                let w = g.param("w", Shape::new(&[d, d], F32));
                g.mm(x, w)
            }
            _ => {
                let keep = Shape::new(&[b, n, 1], F32);
                let m = g.reduce(x, ReduceOp::Max, vec![2], true, keep.clone());
                let e0 = g.sub(x, m);
                let e = g.exp(e0);
                let s = g.reduce(e, ReduceOp::Sum, vec![2], true, keep);
                g.div(e, s)
            }
        };
        g.set_outputs(vec![y]);
        let mut g2 = Graph::new(op);
        {
            let x = g2.input("x", Shape::new(&[b, n, d], F32));
            let y = match op {
                "ln" => {
                    let gw = g2.param("gw", Shape::new(&[d], F32));
                    let gb = g2.param("gb", Shape::new(&[d], F32));
                    g2.ln(x, gw, gb, 1e-5)
                }
                "gelu" => g2.gelu(x),
                "mm" => {
                    let w = g2.param("w", Shape::new(&[d, d], F32));
                    g2.mm(x, w)
                }
                _ => {
                    let keep = Shape::new(&[b, n, 1], F32);
                    let m = g2.reduce(x, ReduceOp::Max, vec![2], true, keep.clone());
                    let e0 = g2.sub(x, m);
                    let e = g2.exp(e0);
                    let s = g2.reduce(e, ReduceOp::Sum, vec![2], true, keep);
                    g2.div(e, s)
                }
            };
            g2.set_outputs(vec![y]);
        }
        let mut cpu = Session::new(Device::Cpu).compile(g);
        let mut gpu = Session::new(Device::Gpu).compile(g2);
        for (name, len) in [("gw", d), ("gb", d), ("w", d * d)] {
            if op == "ln" && (name == "gw" || name == "gb") || op == "mm" && name == "w" {
                cpu.set_param(name, &fill(len, 61));
                gpu.set_param(name, &fill(len, 61));
            }
        }
        cpu.finalize_params();
        gpu.finalize_params();
        for rep in 0..2 {
            let xs: Vec<f32> = fill(b * n * d, 70)
                .iter()
                .map(|v| v + rep as f32 * 0.25)
                .collect();
            let want = cpu.run(&[("x", &xs)]).remove(0);
            let got = gpu.run(&[("x", &xs)]).remove(0);
            let max = want
                .iter()
                .zip(&got)
                .map(|(a, c)| (a - c).abs())
                .fold(0f32, f32::max);
            let scale = want.iter().fold(0f32, |acc, v| acc.max(v.abs())).max(1e-6);
            if !(max / scale < 1e-4) {
                failures.push(format!("{op} run {rep}: {:.2e} rel", max / scale));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "wgpu per-op diverges:\n  {}",
        failures.join("\n  ")
    );
}
