// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "cpu")]

#[cfg(feature = "gpu")]
use mahbot_rlx_ir::op::{Op, ReduceOp};
#[cfg(feature = "gpu")]
use mahbot_rlx_ir::{DType, Graph, Shape};
#[cfg(feature = "gpu")]
use mahbot_rlx_runtime::{Device, Session};

mod common;

#[cfg(feature = "gpu")]
const F: DType = DType::F32;
const EPS: f32 = 1e-5;
const DC: f32 = 1_000.0;

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[cfg(feature = "gpu")]
fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: len");
    let e = max_abs(got, want);
    assert!(
        e <= tol,
        "{label}: max_abs={e:.6e} > tol={tol} (n={})",
        got.len()
    );
}

#[cfg(feature = "gpu")]
fn run(device: Device, g: Graph, inputs: &[(&str, &[f32])]) -> Vec<f32> {
    Session::new(device)
        .compile(g)
        .run(inputs)
        .pop()
        .expect("one output")
}

#[cfg(feature = "gpu")]
fn host_steps(g: &Graph) -> Option<String> {
    Session::new(Device::Gpu)
        .compile(g.clone())
        .host_execution_summary()
}

fn dc_ramp(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| DC + (((i + seed) % 17) as f32 - 8.0) * 0.05)
        .collect()
}

fn ref_layer_norm_two_pass(
    x: &[f32],
    rows: usize,
    inner: usize,
    gamma: &[f32],
    beta: &[f32],
) -> Vec<f32> {
    let mut y = vec![0.0f32; x.len()];
    let n_inv = 1.0 / inner as f32;
    for r in 0..rows {
        let off = r * inner;
        let row = &x[off..off + inner];
        let mean = row.iter().sum::<f32>() * n_inv;
        let var = row
            .iter()
            .map(|v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            * n_inv;
        let inv = 1.0 / (var + EPS).sqrt();
        for i in 0..inner {
            y[off + i] = (row[i] - mean) * inv * gamma[i] + beta[i];
        }
    }
    y
}

fn ref_layer_norm_one_pass(
    x: &[f32],
    rows: usize,
    inner: usize,
    gamma: &[f32],
    beta: &[f32],
) -> Vec<f32> {
    let mut y = vec![0.0f32; x.len()];
    let n_inv = 1.0 / inner as f32;
    for r in 0..rows {
        let off = r * inner;
        let row = &x[off..off + inner];
        let (sum, sumsq) = row
            .iter()
            .fold((0.0f32, 0.0f32), |(s, ss), &v| (s + v, ss + v * v));
        let mean = sum * n_inv;
        let var = (sumsq * n_inv - mean * mean).max(0.0);
        let inv = 1.0 / (var + EPS).sqrt();
        for i in 0..inner {
            y[off + i] = (row[i] - mean) * inv * gamma[i] + beta[i];
        }
    }
    y
}

#[cfg(feature = "gpu")]
fn argreduce(dims: &[usize], axis: usize, keep: bool, is_max: bool) -> Graph {
    let mut g = Graph::new("argreduce");
    let i = g.input("x", Shape::new(dims, F));
    let mut out = dims.to_vec();
    if keep {
        out[axis] = 1;
    } else {
        out.remove(axis);
    }
    let op = if is_max {
        Op::ArgMax {
            axis,
            keep_dim: keep,
        }
    } else {
        Op::ArgMin {
            axis,
            keep_dim: keep,
        }
    };
    let y = g.add_node(op, vec![i], Shape::new(&out, F));
    g.set_outputs(vec![y]);
    g
}

#[test]
#[cfg(feature = "gpu")]
fn argreduce_matches_cpu_across_axes_and_ties() {
    let Some(_gpu) = common::serialize_gpu() else {
        return;
    };
    if common::skip_unless_available(Device::Gpu, "wgpu") {
        return;
    }
    let dims = [5usize, 7, 6];
    let n: usize = dims.iter().product();
    let mut x: Vec<f32> = (0..n)
        .map(|i| ((i % 3) + (i / 6) % 2 + (i / 84)) as f32)
        .collect();
    x[0] = f32::NAN;
    x[13] = f32::NAN;
    x[40] = f32::INFINITY;
    x[41] = f32::NEG_INFINITY;

    let mut bad = Vec::new();
    for axis in 0..3 {
        for is_max in [true, false] {
            for keep in [false, true] {
                let g = argreduce(&dims, axis, keep, is_max);
                assert_eq!(
                    host_steps(&g),
                    None,
                    "argreduce axis {axis} keep={keep} still has host steps"
                );
                let (a, b) = (
                    run(Device::Gpu, g.clone(), &[("x", &x)]),
                    run(Device::Cpu, g, &[("x", &x)]),
                );
                if a.iter().zip(&b).any(|(p, q)| p.to_bits() != q.to_bits()) {
                    bad.push(format!(
                        "arg{} axis {axis} keep={keep}: gpu {a:?} cpu {b:?}",
                        if is_max { "max" } else { "min" }
                    ));
                }
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

#[test]
#[cfg(feature = "gpu")]
fn reverse_matches_cpu_and_has_no_host_steps() {
    let Some(_gpu) = common::serialize_gpu() else {
        return;
    };
    if common::skip_unless_available(Device::Gpu, "wgpu") {
        return;
    }
    let x: Vec<f32> = (0..210).map(|i| i as f32 * 0.5).collect();
    let mut bad = Vec::new();
    for (shape, axes) in [
        (vec![5usize, 7, 6], vec![0usize]),
        (vec![5, 7, 6], vec![1, 2]),
        (vec![5, 7, 6], vec![0, 1, 2]),
        (vec![210], vec![0]),
        (vec![2, 3, 5, 7], vec![1, 3]),
    ] {
        let mut g = Graph::new("reverse");
        let i = g.input("x", Shape::new(&shape, F));
        let y = g.add_node(
            Op::Reverse { axes: axes.clone() },
            vec![i],
            Shape::new(&shape, F),
        );
        g.set_outputs(vec![y]);
        assert_eq!(
            host_steps(&g),
            None,
            "reverse {shape:?}/{axes:?} still has host steps"
        );
        let (a, b) = (
            run(Device::Gpu, g.clone(), &[("x", &x)]),
            run(Device::Cpu, g, &[("x", &x)]),
        );
        if a.iter().zip(&b).any(|(p, q)| p.to_bits() != q.to_bits()) {
            bad.push(format!("reverse {shape:?} axes {axes:?}"));
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

#[test]
#[cfg(feature = "gpu")]
fn reduce_over_non_trailing_axes_matches_cpu() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless_available(Device::Gpu, "wgpu") {
        return;
    }
    for (name, dims, axes, out) in [
        ("axis0_rank2", &[4usize, 3][..], vec![0usize], &[3usize][..]),
        ("mid_axis_rank3", &[2, 4, 3], vec![1], &[2, 3]),
        ("leading_block_rank3", &[2, 4, 3], vec![0, 1], &[3]),
        ("trailing_control", &[4, 3], vec![1], &[4]),
    ] {
        let n: usize = dims.iter().product();
        let x: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 1.0).collect();
        let mut g = Graph::new("nontrailing_reduce");
        let inp = g.input("x", Shape::new(dims, F));
        let y = g.add_node(
            Op::Reduce {
                op: ReduceOp::Sum,
                axes: axes.clone(),
                keep_dim: false,
            },
            vec![inp],
            Shape::new(out, F),
        );
        g.set_outputs(vec![y]);
        let want = run(Device::Cpu, g.clone(), &[("x", &x)]);
        let got = run(Device::Gpu, g, &[("x", &x)]);
        assert_close(name, &got, &want, 1e-5);
    }
}

#[test]
fn dc_offset_exposes_one_pass_layer_norm_cancellation() {
    let _gpu = common::serialize_gpu();
    let (rows, inner) = (2usize, 32usize);
    let x = dc_ramp(rows * inner, 3);
    let gamma = vec![1.0f32; inner];
    let beta = vec![0.0f32; inner];
    let one = ref_layer_norm_one_pass(&x, rows, inner, &gamma, &beta);
    let two = ref_layer_norm_two_pass(&x, rows, inner, &gamma, &beta);
    let e = max_abs(&one, &two);
    assert!(
        e > 1e-2,
        "expected one-pass vs two-pass divergence under DC={DC}, got {e:.3e}"
    );
}

#[test]
#[cfg(feature = "gpu")]
fn layer_norm_two_pass_matches_reference_under_a_dc_offset() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless_available(Device::Gpu, "wgpu") {
        return;
    }
    let (rows, inner) = (3usize, 130usize);
    let x = dc_ramp(rows * inner, 11);
    let gamma: Vec<f32> = (0..inner).map(|i| 0.8 + (i as f32) * 0.001).collect();
    let beta: Vec<f32> = (0..inner).map(|i| -0.1 + (i as f32) * 0.0005).collect();
    let two = ref_layer_norm_two_pass(&x, rows, inner, &gamma, &beta);
    let one = ref_layer_norm_one_pass(&x, rows, inner, &gamma, &beta);
    assert!(
        max_abs(&one, &two) > 1e-2,
        "DC={DC} should make one-pass diverge from two-pass"
    );

    let mut g = Graph::new("ln_dc");
    let xin = g.input("x", Shape::new(&[rows, inner], F));
    let gin = g.input("gamma", Shape::new(&[inner], F));
    let bin = g.input("beta", Shape::new(&[inner], F));
    let y = g.layer_norm(xin, gin, bin, -1, EPS, Shape::new(&[rows, inner], F));
    g.set_outputs(vec![y]);
    let inputs: &[(&str, &[f32])] = &[
        ("x", x.as_slice()),
        ("gamma", gamma.as_slice()),
        ("beta", beta.as_slice()),
    ];
    let cpu = run(Device::Cpu, g.clone(), inputs);
    assert_close("cpu LayerNorm two-pass vs reference", &cpu, &two, 1e-3);
    let got = run(Device::Gpu, g, inputs);
    assert_close("wgpu LayerNorm DC-offset vs two-pass", &got, &two, 1e-3);
}
