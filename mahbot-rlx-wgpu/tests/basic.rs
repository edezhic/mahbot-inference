// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! End-to-end matmul basic test for the wgpu backend.

use mahbot_rlx_ir::op::{Activation, AdaNormKind, BinaryOp, CmpOp, MaskKind, ReduceOp};
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

mod common;

fn build_graph() -> Graph {
    let mut g = Graph::new("basic");
    let x = g.input("x", Shape::new(&[2, 3], DType::F32));
    let w = g.param("w", Shape::new(&[3, 2], DType::F32));
    let y = g.matmul(x, w, Shape::new(&[2, 2], DType::F32));
    g.set_outputs(vec![y]);
    g
}

fn matmul_ref(x: &[f32], w: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut y = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0f32;
            for kk in 0..k {
                s += x[i * k + kk] * w[kk * n + j];
            }
            y[i * n + j] = s;
        }
    }
    y
}

fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
}

#[test]
fn binary_add_matches_reference() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("add");
    let x = g.input("x", Shape::new(&[4], DType::F32));
    let y = g.input("y", Shape::new(&[4], DType::F32));
    let z = g.binary(BinaryOp::Add, x, y, Shape::new(&[4], DType::F32));
    g.set_outputs(vec![z]);
    let mut exe = WgpuExecutable::compile(g);
    let out = exe.run(&[
        ("x", &[1.0, 2.0, 3.0, 4.0]),
        ("y", &[10.0, 20.0, 30.0, 40.0]),
    ]);
    assert_eq!(out[0], vec![11.0, 22.0, 33.0, 44.0]);
}

#[test]
fn binary_max_min_pow_match_reference() {
    if common::no_device() {
        return;
    }
    for (op, want) in [
        (BinaryOp::Max, vec![3.0, 4.0, 3.0, 4.0]),
        (BinaryOp::Min, vec![1.0, 2.0, 1.0, 2.0]),
        (BinaryOp::Pow, vec![1.0, 16.0, 3.0, 16.0]), // a^b where a=[1,2,3,4], b=[3,4,1,2]
    ] {
        let mut g = Graph::new("bin");
        let a = g.input("a", Shape::new(&[4], DType::F32));
        let b = g.input("b", Shape::new(&[4], DType::F32));
        let c = g.binary(op, a, b, Shape::new(&[4], DType::F32));
        g.set_outputs(vec![c]);
        let mut exe = WgpuExecutable::compile(g);
        let out = exe.run(&[("a", &[1.0, 2.0, 3.0, 4.0]), ("b", &[3.0, 4.0, 1.0, 2.0])]);
        assert!(
            close(&out[0], &want, 1e-4),
            "Binary({op:?}) mismatch: got {:?} want {want:?}",
            out[0]
        );
    }
}

#[test]
fn activations_relu_silu_match_reference() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("act");
    let x = g.input("x", Shape::new(&[5], DType::F32));
    let r = g.activation(Activation::Relu, x, Shape::new(&[5], DType::F32));
    let s = g.activation(Activation::Silu, r, Shape::new(&[5], DType::F32));
    g.set_outputs(vec![s]);
    let mut exe = WgpuExecutable::compile(g);
    let xs = vec![-2.0, -0.5, 0.0, 1.0, 3.0];
    let out = exe.run(&[("x", &xs)]);
    let want = vec![0.0, 0.0, 0.0, 0.7311, 2.857];
    assert!(
        close(&out[0], &want, 1e-2),
        "Relu+Silu mismatch: got {:?} want {want:?}",
        out[0]
    );
}

#[test]
fn compare_then_where_implements_abs() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("cw");
    let x = g.input("x", Shape::new(&[4], DType::F32));
    let z = g.input("z", Shape::new(&[4], DType::F32));
    let nx = g.activation(Activation::Neg, x, Shape::new(&[4], DType::F32));
    let cond = g.add_node(
        Op::Compare(CmpOp::Gt),
        vec![x, z],
        Shape::new(&[4], DType::Bool),
    );
    let out = g.add_node(Op::Where, vec![cond, x, nx], Shape::new(&[4], DType::F32));
    g.set_outputs(vec![out]);
    let mut exe = WgpuExecutable::compile(g);
    let r = exe.run(&[("x", &[1.0, -2.0, 3.0, -4.0]), ("z", &[0.0, 0.0, 0.0, 0.0])]);
    assert_eq!(r[0], vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn reduce_sum_last_axis_matches_reference() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("rsum");
    let x = g.input("x", Shape::new(&[2, 3], DType::F32));
    let y = g.reduce(
        x,
        ReduceOp::Sum,
        vec![1],
        false,
        Shape::new(&[2], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let r = exe.run(&[("x", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])]);
    assert_eq!(r[0], vec![6.0, 15.0]);
}

#[test]
fn reduce_mean_max_min_match_reference() {
    if common::no_device() {
        return;
    }
    for (op, want) in [
        (ReduceOp::Mean, vec![2.0, 5.0]),
        (ReduceOp::Max, vec![3.0, 6.0]),
        (ReduceOp::Min, vec![1.0, 4.0]),
    ] {
        let mut g = Graph::new("red");
        let x = g.input("x", Shape::new(&[2, 3], DType::F32));
        let y = g.reduce(x, op, vec![1], false, Shape::new(&[2], DType::F32));
        g.set_outputs(vec![y]);
        let mut exe = WgpuExecutable::compile(g);
        let r = exe.run(&[("x", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])]);
        assert!(
            close(&r[0], &want, 1e-5),
            "Reduce({op:?}) mismatch: got {:?} want {want:?}",
            r[0]
        );
    }
}

#[test]
fn softmax_last_axis_matches_reference() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("smx");
    let x = g.input("x", Shape::new(&[1, 3], DType::F32));
    let y = g.softmax(x, -1, Shape::new(&[1, 3], DType::F32));
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let r = exe.run(&[("x", &[1.0, 2.0, 3.0])]);
    let want = vec![0.0900, 0.2447, 0.6652];
    assert!(
        close(&r[0], &want, 1e-3),
        "softmax mismatch: got {:?} want {want:?}",
        r[0]
    );
}

#[test]
fn layer_norm_matches_reference() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("ln");
    let x = g.input("x", Shape::new(&[2, 4], DType::F32));
    let ga = g.param("g", Shape::new(&[4], DType::F32));
    let be = g.param("b", Shape::new(&[4], DType::F32));
    let y = g.layer_norm(x, ga, be, -1, 1e-5, Shape::new(&[2, 4], DType::F32));
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    exe.set_param("g", &[1.0, 1.0, 1.0, 1.0]);
    exe.set_param("b", &[0.0, 0.0, 0.0, 0.0]);
    let xs = vec![1.0, 2.0, 3.0, 4.0, 2.0, 0.0, 0.0, 0.0];
    let r = exe.run(&[("x", &xs)]);
    let mut want = vec![0f32; 8];
    for row in 0..2 {
        let off = row * 4;
        let mean = (0..4).map(|i| xs[off + i]).sum::<f32>() / 4.0;
        let var = (0..4).map(|i| (xs[off + i] - mean).powi(2)).sum::<f32>() / 4.0;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for i in 0..4 {
            want[off + i] = (xs[off + i] - mean) * inv;
        }
    }
    assert!(
        close(&r[0], &want, 1e-3),
        "layer_norm mismatch: got {:?} want {want:?}",
        r[0]
    );
}

fn group_norm_ref(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    groups: usize,
    eps: f32,
) -> Vec<f32> {
    let hw = h * w;
    let cpg = c / groups;
    let mut y = vec![0f32; n * c * hw];
    for ni in 0..n {
        for gi in 0..groups {
            let base = ni * c * hw + gi * cpg * hw;
            let span = cpg * hw;
            let mean = (0..span).map(|i| x[base + i]).sum::<f32>() / span as f32;
            let var = (0..span).map(|i| (x[base + i] - mean).powi(2)).sum::<f32>() / span as f32;
            let inv = 1.0 / (var + eps).sqrt();
            for i in 0..span {
                let ch = gi * cpg + i / hw;
                y[base + i] = (x[base + i] - mean) * inv * gamma[ch] + beta[ch];
            }
        }
    }
    y
}

#[test]
fn group_norm_matches_reference() {
    if common::no_device() {
        return;
    }
    let (n, c, h, w) = (2usize, 6usize, 5usize, 3usize);
    let hw = h * w;
    let xs: Vec<f32> = (0..n * c * hw)
        .map(|i| ((i * 37 % 101) as f32 / 101.0) - 0.5 + (i % 7) as f32 * 0.25)
        .collect();
    let gamma: Vec<f32> = (0..c).map(|i| 1.0 + i as f32 * 0.1).collect();
    let beta: Vec<f32> = (0..c).map(|i| i as f32 * 0.05 - 0.15).collect();
    for &groups in &[1usize, 3, 6] {
        let mut g = Graph::new("gn");
        let x = g.input("x", Shape::new(&[n, c, h, w], DType::F32));
        let ga = g.param("g", Shape::new(&[c], DType::F32));
        let be = g.param("b", Shape::new(&[c], DType::F32));
        let y = g.add_node(
            Op::GroupNorm {
                num_groups: groups,
                eps: 1e-5,
            },
            vec![x, ga, be],
            Shape::new(&[n, c, h, w], DType::F32),
        );
        g.set_outputs(vec![y]);
        let mut exe = WgpuExecutable::compile(g);
        exe.set_param("g", &gamma);
        exe.set_param("b", &beta);
        let r = exe.run(&[("x", &xs)]);
        let want = group_norm_ref(&xs, &gamma, &beta, n, c, h, w, groups, 1e-5);
        assert!(
            close(&r[0], &want, 1e-3),
            "group_norm(groups={groups}) mismatch:\n got {:?}\nwant {want:?}",
            r[0]
        );
    }
}

#[test]
fn group_norm_chain_matches_reference() {
    if common::no_device() {
        return;
    }
    let (n, c, h, w) = (1usize, 8usize, 6usize, 6usize);
    let hw = h * w;
    let xs: Vec<f32> = (0..n * c * hw)
        .map(|i| ((i * 53 % 197) as f32 / 197.0) - 0.5)
        .collect();
    let gamma: Vec<f32> = (0..c).map(|i| 1.0 + i as f32 * 0.05).collect();
    let beta: Vec<f32> = (0..c).map(|i| i as f32 * 0.02 - 0.08).collect();
    let sh = Shape::new(&[n, c, h, w], DType::F32);
    let mut g = Graph::new("gn_chain");
    let x = g.input("x", sh.clone());
    let ga = g.param("g", Shape::new(&[c], DType::F32));
    let be = g.param("b", Shape::new(&[c], DType::F32));
    let n1 = g.add_node(
        Op::GroupNorm {
            num_groups: c,
            eps: 1e-5,
        },
        vec![x, ga, be],
        sh.clone(),
    );
    let r1 = g.add_node(Op::Activation(Activation::Relu), vec![n1], sh.clone());
    let n2 = g.add_node(
        Op::GroupNorm {
            num_groups: c,
            eps: 1e-5,
        },
        vec![r1, ga, be],
        sh.clone(),
    );
    let r2 = g.add_node(Op::Activation(Activation::Relu), vec![n2], sh.clone());
    g.set_outputs(vec![r2]);
    let mut exe = WgpuExecutable::compile(g);
    exe.set_param("g", &gamma);
    exe.set_param("b", &beta);
    let got = exe.run(&[("x", &xs)]);
    let a = group_norm_ref(&xs, &gamma, &beta, n, c, h, w, c, 1e-5);
    let a: Vec<f32> = a.iter().map(|v| v.max(0.0)).collect();
    let b = group_norm_ref(&a, &gamma, &beta, n, c, h, w, c, 1e-5);
    let want: Vec<f32> = b.iter().map(|v| v.max(0.0)).collect();
    assert!(
        close(&got[0], &want, 1e-3),
        "group_norm chain mismatch:\n got {:?}\nwant {want:?}",
        got[0]
    );
}

#[test]
fn cumsum_inclusive_matches_reference() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("cs");
    let x = g.input("x", Shape::new(&[4], DType::F32));
    let y = g.cumsum(x, 0, false, Shape::new(&[4], DType::F32));
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let r = exe.run(&[("x", &[1.0, 2.0, 3.0, 4.0])]);
    assert_eq!(r[0], vec![1.0, 3.0, 6.0, 10.0]);
}

#[test]
fn reshape_passes_data_through() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("rs");
    let x = g.input("x", Shape::new(&[2, 3], DType::F32));
    let y = g.reshape(x, vec![3, 2], Shape::new(&[3, 2], DType::F32));
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let r = exe.run(&[("x", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])]);
    assert_eq!(r[0], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn transpose_2x3_to_3x2_matches_reference() {
    if common::no_device() {
        return;
    }
    let _route = common::route_lock();
    let mut g = Graph::new("tr");
    let x = g.input("x", Shape::new(&[2, 3], DType::F32));
    let y = g.add_node(
        Op::Transpose { perm: vec![1, 0] },
        vec![x],
        Shape::new(&[3, 2], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let r = exe.run(&[("x", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])]);
    assert_eq!(r[0], vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

#[test]
fn transpose_param_then_matmul_matches_reference() {
    if common::no_device() {
        return;
    }
    let _route = common::route_lock();
    let mut g = Graph::new("tr_param_mm");
    let x = g.input("x", Shape::new(&[1, 2], DType::F32));
    let w = g.param("w", Shape::new(&[3, 2], DType::F32)); // ONNX Gemm transB layout
    let wt = g.add_node(
        Op::Transpose { perm: vec![1, 0] },
        vec![w],
        Shape::new(&[2, 3], DType::F32),
    );
    let y = g.matmul(x, wt, Shape::new(&[1, 3], DType::F32));
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    exe.set_param("w", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let r = exe.run(&[("x", &[1.0, 1.0])]);
    assert_eq!(r[0], vec![3.0, 7.0, 11.0]);
}

#[test]
fn transpose_bhsd_layout_swap_matches_reference() {
    if common::no_device() {
        return;
    }
    let _route = common::route_lock();
    let mut g = Graph::new("tr4");
    let x = g.input("x", Shape::new(&[1, 2, 2, 2], DType::F32));
    let y = g.add_node(
        Op::Transpose {
            perm: vec![0, 2, 1, 3],
        },
        vec![x],
        Shape::new(&[1, 2, 2, 2], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let xs: Vec<f32> = (1..=8).map(|i| i as f32).collect();
    let r = exe.run(&[("x", &xs)]);
    let want = vec![1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0];
    assert_eq!(r[0], want);
}

#[test]
fn narrow_axis2_slice_matches_reference() {
    if common::no_device() {
        return;
    }
    let _route = common::route_lock();
    let mut g = Graph::new("nrw");
    let x = g.input("x", Shape::new(&[1, 1, 4], DType::F32));
    let y = g.add_node(
        Op::Narrow {
            axis: 2,
            start: 1,
            len: 2,
        },
        vec![x],
        Shape::new(&[1, 1, 2], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let r = exe.run(&[("x", &[10.0, 20.0, 30.0, 40.0])]);
    assert_eq!(r[0], vec![20.0, 30.0]);
}

#[test]
fn concat_axis_minus_one_matches_reference() {
    if common::no_device() {
        return;
    }
    let _route = common::route_lock();
    let mut g = Graph::new("cat");
    let a = g.input("a", Shape::new(&[2, 2], DType::F32));
    let b = g.input("b", Shape::new(&[2, 3], DType::F32));
    let y = g.concat(vec![a, b], 1, Shape::new(&[2, 5], DType::F32));
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let r = exe.run(&[
        ("a", &[1.0, 2.0, 3.0, 4.0]),
        ("b", &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]),
    ]);
    assert_eq!(
        r[0],
        vec![1.0, 2.0, 10.0, 20.0, 30.0, 3.0, 4.0, 40.0, 50.0, 60.0]
    );
}

fn movement_cpu_vs_wgpu(g: Graph, inputs: &[(&str, &[f32])], what: &str, expect_vec4: u64) {
    let cpu = mahbot_rlx_runtime::Session::new(mahbot_rlx_runtime::Device::Cpu)
        .compile(g.clone())
        .run(inputs)
        .remove(0);
    let mut exe = WgpuExecutable::compile(g);
    mahbot_rlx_wgpu::reset_vec4_move_count();
    let gpu = exe.run(inputs).remove(0);
    let moved = mahbot_rlx_wgpu::vec4_move_count();
    if expect_vec4 == 0 {
        assert_eq!(
            moved, 0,
            "{what}: the graph must fall back to the scalar kernels"
        );
    } else {
        assert_eq!(
            moved, expect_vec4,
            "{what}: {moved} vector kernel dispatches, expected {expect_vec4} \
             — the vector path was not the one dispatched"
        );
    }
    common::assert_bit_identical(&gpu, &cpu, what);
}

#[test]
fn movement_vector_paths_are_bit_identical_to_cpu() {
    if common::no_device() {
        return;
    }
    let _route = common::route_lock();
    {
        let mut g = Graph::new("cat_vec4_ax1");
        let a = g.input("a", Shape::new(&[2, 3, 8], DType::F32));
        let b = g.input("b", Shape::new(&[2, 2, 8], DType::F32));
        let y = g.concat(vec![a, b], 1, Shape::new(&[2, 5, 8], DType::F32));
        g.set_outputs(vec![y]);
        let a = common::data(2 * 3 * 8, 0.11, false);
        let b = common::data(2 * 2 * 8, 0.13, true);
        movement_cpu_vs_wgpu(g, &[("a", &a), ("b", &b)], "concat axis 1, inner 8", 2);
    }
    {
        let mut g = Graph::new("cat_vec4_ax2");
        let a = g.input("a", Shape::new(&[2, 2, 3, 4], DType::F32));
        let b = g.input("b", Shape::new(&[2, 2, 2, 4], DType::F32));
        let y = g.concat(vec![a, b], 2, Shape::new(&[2, 2, 5, 4], DType::F32));
        g.set_outputs(vec![y]);
        let a = common::data(2 * 2 * 3 * 4, 0.07, false);
        let b = common::data(2 * 2 * 2 * 4, 0.09, true);
        movement_cpu_vs_wgpu(g, &[("a", &a), ("b", &b)], "concat axis 2, inner 4", 2);
    }
    {
        let mut g = Graph::new("narrow_vec4");
        let x = g.input("x", Shape::new(&[2, 3, 8], DType::F32));
        let y = g.add_node(
            Op::Narrow {
                axis: 1,
                start: 1,
                len: 2,
            },
            vec![x],
            Shape::new(&[2, 2, 8], DType::F32),
        );
        g.set_outputs(vec![y]);
        let x = common::data(2 * 3 * 8, 0.05, false);
        movement_cpu_vs_wgpu(g, &[("x", &x)], "narrow axis 1, inner 8", 1);
    }
    {
        let mut g = Graph::new("tr4_vec4");
        let x = g.input("x", Shape::new(&[2, 3, 4, 8], DType::F32));
        let y = g.add_node(
            Op::Transpose {
                perm: vec![0, 2, 1, 3],
            },
            vec![x],
            Shape::new(&[2, 4, 3, 8], DType::F32),
        );
        g.set_outputs(vec![y]);
        let x = common::data(2 * 3 * 4 * 8, 0.03, false);
        movement_cpu_vs_wgpu(g, &[("x", &x)], "transpose [0,2,1,3], inner 8", 1);
    }
    {
        let mut g = Graph::new("tr3_vec4");
        let x = g.input("x", Shape::new(&[2, 3, 8], DType::F32));
        let y = g.add_node(
            Op::Transpose {
                perm: vec![0, 2, 1],
            },
            vec![x],
            Shape::new(&[2, 8, 3], DType::F32),
        );
        g.set_outputs(vec![y]);
        let x = common::data(2 * 3 * 8, 0.04, false);
        movement_cpu_vs_wgpu(g, &[("x", &x)], "transpose [0,2,1], inner 8", 1);
    }
    {
        let mut g = Graph::new("tr_generic_vec4");
        let x = g.input("x", Shape::new(&[2, 3, 4], DType::F32));
        let y = g.add_node(
            Op::Transpose {
                perm: vec![1, 0, 2],
            },
            vec![x],
            Shape::new(&[3, 2, 4], DType::F32),
        );
        g.set_outputs(vec![y]);
        let x = common::data(2 * 3 * 4, 0.06, false);
        movement_cpu_vs_wgpu(g, &[("x", &x)], "transpose [1,0,2], inner 4", 1);
    }
}

#[test]
fn gather_embedding_matches_reference() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("gat");
    let table = g.param("t", Shape::new(&[3, 2], DType::F32));
    let idx = g.input("i", Shape::new(&[2], DType::F32));
    let y = g.gather(table, idx, 0, Shape::new(&[2, 2], DType::F32));
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    exe.set_param("t", &[10.0, 11.0, 20.0, 21.0, 30.0, 31.0]);
    let r = exe.run(&[("i", &[2.0, 0.0])]);
    assert_eq!(r[0], vec![30.0, 31.0, 10.0, 11.0]);
}

fn cpu_attention_bshd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    b: usize,
    s: usize,
    nh: usize,
    dh: usize,
) -> Vec<f32> {
    let hs = nh * dh;
    let scale = 1.0f32 / (dh as f32).sqrt();
    let mut out = vec![0.0f32; b * s * hs];
    for bi in 0..b {
        for qi in 0..s {
            for hi in 0..nh {
                let q_base = bi * s * hs + qi * hs + hi * dh;
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                let mut acc = vec![0.0f32; dh];
                for ki in 0..s {
                    let k_base = bi * s * hs + ki * hs + hi * dh;
                    let mut score = 0.0f32;
                    for d in 0..dh {
                        score += q[q_base + d] * k[k_base + d];
                    }
                    score *= scale;
                    let m_new = m.max(score);
                    let e_old = (m - m_new).exp();
                    let e_cur = (score - m_new).exp();
                    l = e_old * l + e_cur;
                    let v_base = bi * s * hs + ki * hs + hi * dh;
                    for d in 0..dh {
                        acc[d] = e_old * acc[d] + e_cur * v[v_base + d];
                    }
                    m = m_new;
                }
                let inv_l = 1.0 / l;
                for d in 0..dh {
                    out[q_base + d] = acc[d] * inv_l;
                }
            }
        }
    }
    out
}

#[test]
fn eeg_attention_with_cpu_qkv_matches_cpu() {
    if common::no_device() {
        return;
    }
    let _route = common::route_lock();
    use mahbot_rlx_ir::infer::GraphExt as _;
    let (b, s, nh, dh) = (1, 191, 8, 25);
    let hd = nh * dh;
    let f = DType::F32;
    let n = b * s * hd;
    let x_v: Vec<f32> = (0..n).map(|i| (i as f32 * 0.05).sin()).collect();
    let w_v: Vec<f32> = (0..(hd * 3 * hd))
        .map(|i| (i as f32 * 0.01).cos() * 0.1)
        .collect();
    let b_v: Vec<f32> = (0..(3 * hd)).map(|i| i as f32 * 0.001).collect();
    let mut g_qkv = Graph::new("qkv");
    let x = g_qkv.input("x", Shape::new(&[b, s, hd], f));
    let w = g_qkv.param("w", Shape::new(&[hd, 3 * hd], f));
    let bias = g_qkv.param("b", Shape::new(&[3 * hd], f));
    let qkv = g_qkv.add_node(
        Op::FusedMatMulBiasAct { activation: None },
        vec![x, w, bias],
        Shape::new(&[b, s, 3 * hd], f),
    );
    let qkv4 = g_qkv.reshape_(qkv, vec![b as i64, s as i64, 3, nh as i64, dh as i64]);
    let q0 = g_qkv.add_node(
        Op::Narrow {
            axis: 2,
            start: 0,
            len: 1,
        },
        vec![qkv4],
        Shape::new(&[b, s, 1, nh, dh], f),
    );
    let k0 = g_qkv.add_node(
        Op::Narrow {
            axis: 2,
            start: 1,
            len: 1,
        },
        vec![qkv4],
        Shape::new(&[b, s, 1, nh, dh], f),
    );
    let v0 = g_qkv.add_node(
        Op::Narrow {
            axis: 2,
            start: 2,
            len: 1,
        },
        vec![qkv4],
        Shape::new(&[b, s, 1, nh, dh], f),
    );
    let q = g_qkv.reshape_(q0, vec![b as i64, s as i64, nh as i64, dh as i64]);
    let k = g_qkv.reshape_(k0, vec![b as i64, s as i64, nh as i64, dh as i64]);
    let v = g_qkv.reshape_(v0, vec![b as i64, s as i64, nh as i64, dh as i64]);
    g_qkv.set_outputs(vec![q, k, v]);
    let cpu = mahbot_rlx_runtime::Session::new(mahbot_rlx_runtime::Device::Cpu);
    let mut cc = cpu.compile(g_qkv.clone());
    cc.set_param("w", &w_v);
    cc.set_param("b", &b_v);
    let qkv_out = cc.run(&[("x", &x_v)]);
    let (q_v, k_v, v_v) = (&qkv_out[0], &qkv_out[1], &qkv_out[2]);
    let want = cpu_attention_bshd(q_v, k_v, v_v, b, s, nh, dh);
    let mut g_attn = Graph::new("attn");
    let qi = g_attn.input("q", Shape::new(&[b, s, nh, dh], f));
    let ki = g_attn.input("k", Shape::new(&[b, s, nh, dh], f));
    let vi = g_attn.input("v", Shape::new(&[b, s, nh, dh], f));
    let out = g_attn.add_node(
        Op::Attention {
            num_heads: nh,
            head_dim: dh,
            v_head_dim: None,
            mask_kind: MaskKind::None,
            score_scale: None,
            attn_logit_softcap: None,
            kv_pack: None,
        },
        vec![qi, ki, vi],
        Shape::new(&[b, s, nh, dh], f),
    );
    g_attn.set_outputs(vec![out]);
    let mut exe = WgpuExecutable::compile(g_attn);
    let got = exe
        .run(&[("q", q_v), ("k", k_v), ("v", v_v)])
        .into_iter()
        .next()
        .unwrap();
    let err = want
        .iter()
        .zip(got.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        err < 1e-3,
        "attention on CPU QKV max_abs={err:.3e} idx26862 cpu={} gpu={}",
        want[26862],
        got[26862]
    );
    let mut exe_qkv = WgpuExecutable::compile(g_qkv.clone());
    exe_qkv.set_param("w", &w_v);
    exe_qkv.set_param("b", &b_v);
    let gpu_qkv = exe_qkv.run(&[("x", &x_v)]);
    let ref_on_gpu_qkv = cpu_attention_bshd(&gpu_qkv[0], &gpu_qkv[1], &gpu_qkv[2], b, s, nh, dh);
    let got2 = exe
        .run(&[("q", &gpu_qkv[0]), ("k", &gpu_qkv[1]), ("v", &gpu_qkv[2])])
        .into_iter()
        .next()
        .unwrap();
    let err2 = ref_on_gpu_qkv
        .iter()
        .zip(got2.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        err2 < 1e-3,
        "wgpu attn on GPU QKV vs cpu ref max_abs={err2:.3e} idx26862 ref={} gpu={}",
        ref_on_gpu_qkv[26862],
        got2[26862]
    );
}

#[test]
fn attention_bshd_eeg_shape_matches_cpu() {
    if common::no_device() {
        return;
    }
    let (b, s, nh, dh) = (1, 191, 8, 25);
    let n = b * s * nh * dh;
    let q: Vec<f32> = (0..n).map(|i| (i as f32 * 0.07).sin() * 0.5).collect();
    let k: Vec<f32> = (0..n).map(|i| (i as f32 * 0.11).cos() * 0.3).collect();
    let v: Vec<f32> = (0..n).map(|i| (i as f32 * 0.03) % 1.0 - 0.5).collect();
    let want = cpu_attention_bshd(&q, &k, &v, b, s, nh, dh);
    let mut g = Graph::new("bshd_eeg");
    let qi = g.input("q", Shape::new(&[b, s, nh, dh], DType::F32));
    let ki = g.input("k", Shape::new(&[b, s, nh, dh], DType::F32));
    let vi = g.input("v", Shape::new(&[b, s, nh, dh], DType::F32));
    let o = g.add_node(
        Op::Attention {
            num_heads: nh,
            head_dim: dh,
            v_head_dim: None,
            mask_kind: MaskKind::None,
            score_scale: None,
            attn_logit_softcap: None,
            kv_pack: None,
        },
        vec![qi, ki, vi],
        Shape::new(&[b, s, nh, dh], DType::F32),
    );
    g.set_outputs(vec![o]);
    let mut exe = WgpuExecutable::compile(g);
    let got = exe
        .run(&[("q", &q), ("k", &k), ("v", &v)])
        .into_iter()
        .next()
        .unwrap();
    let err = want
        .iter()
        .zip(got.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        err < 1e-3,
        "BSHD attention [1,191,8,25] max_abs={err:.3e} (idx 26862: cpu={} gpu={})",
        want[26862],
        got[26862]
    );
}

#[test]
fn attention_no_mask_matches_reference() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("attn");
    let q = g.input("q", Shape::new(&[1, 1, 2, 2], DType::F32));
    let k = g.input("k", Shape::new(&[1, 1, 2, 2], DType::F32));
    let v = g.input("v", Shape::new(&[1, 1, 2, 2], DType::F32));
    let o = g.add_node(
        Op::Attention {
            num_heads: 1,
            head_dim: 2,
            v_head_dim: None,
            mask_kind: MaskKind::None,
            score_scale: None,
            attn_logit_softcap: None,
            kv_pack: None,
        },
        vec![q, k, v],
        Shape::new(&[1, 1, 2, 2], DType::F32),
    );
    g.set_outputs(vec![o]);
    let mut exe = WgpuExecutable::compile(g);
    let qd = vec![1.0, 0.0, 0.0, 1.0];
    let kd = vec![1.0, 0.0, 0.0, 1.0];
    let vd = vec![10.0, 20.0, 30.0, 40.0];
    let r = exe.run(&[("q", &qd), ("k", &kd), ("v", &vd)]);
    let want = vec![16.605, 26.605, 23.395, 33.395];
    assert!(
        close(&r[0], &want, 5e-3),
        "attention mismatch: got {:?} want {want:?}",
        r[0]
    );
}

#[test]
fn rope_identity_passes_through() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("rope");
    let x = g.input("x", Shape::new(&[1, 1, 1, 4], DType::F32));
    let cos = g.input("cos", Shape::new(&[1, 2], DType::F32));
    let sin = g.input("sin", Shape::new(&[1, 2], DType::F32));
    let y = g.add_node(
        Op::Rope {
            head_dim: 4,
            n_rot: 4,
            style: mahbot_rlx_ir::RopeStyle::NeoX,
        },
        vec![x, cos, sin],
        Shape::new(&[1, 1, 1, 4], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let r = exe.run(&[
        ("x", &[1.0, 2.0, 3.0, 4.0]),
        ("cos", &[1.0, 1.0]),
        ("sin", &[0.0, 0.0]),
    ]);
    assert_eq!(r[0], vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn rope_gptj_interleaved_matches_cpu() {
    if common::no_device() {
        return;
    }
    use mahbot_rlx_runtime::{Device, Session};
    let (b, s, h, d) = (1usize, 64usize, 32usize, 128usize);
    let half = d / 2;
    let w = h * d;
    let build = |style: mahbot_rlx_ir::RopeStyle| {
        let mut g = Graph::new("rope_styled");
        let x = g.input("x", Shape::new(&[b, s, w], DType::F32));
        let cos = g.input("cos", Shape::new(&[s, half], DType::F32));
        let sin = g.input("sin", Shape::new(&[s, half], DType::F32));
        let y = g.add_node(
            Op::Rope {
                head_dim: d,
                n_rot: d,
                style,
            },
            vec![x, cos, sin],
            Shape::new(&[b, s, w], DType::F32),
        );
        g.set_outputs(vec![y]);
        g
    };
    let x: Vec<f32> = (0..b * s * w)
        .map(|i| ((i as f32) * 0.0007).sin())
        .collect();
    let mut cos = vec![0f32; s * half];
    let mut sin = vec![0f32; s * half];
    for p in 0..s {
        for j in 0..half {
            let freq = 1.0f32 / (100_000_000.0f32).powf((2 * j) as f32 / d as f32);
            let ang = p as f32 * freq;
            cos[p * half + j] = ang.cos();
            sin[p * half + j] = ang.sin();
        }
    }
    let g_gptj = build(mahbot_rlx_ir::RopeStyle::GptJ);
    let mut wgpu_exe = WgpuExecutable::compile(g_gptj.clone());
    let got = wgpu_exe
        .run(&[("x", &x), ("cos", &cos), ("sin", &sin)])
        .remove(0);
    let cpu = mahbot_rlx_runtime::Session::new(mahbot_rlx_runtime::Device::Cpu);
    let mut cc = cpu.compile(g_gptj);
    let want = cc.run(&[("x", &x), ("cos", &cos), ("sin", &sin)]).remove(0);
    let max_abs = want
        .iter()
        .zip(got.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_abs < 1e-4, "gptj rope wgpu vs CPU max_abs={max_abs}");
    let cpu2 = Session::new(Device::Cpu);
    let mut cn = cpu2.compile(build(mahbot_rlx_ir::RopeStyle::NeoX));
    let cpu_neox = cn.run(&[("x", &x), ("cos", &cos), ("sin", &sin)]).remove(0);
    let differ = cpu_neox
        .iter()
        .zip(got.iter())
        .any(|(a, b)| (a - b).abs() > 1e-3);
    assert!(differ, "GptJ output identical to NeoX => style ignored");
}

#[test]
fn expand_broadcast_replicates_values() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("expand");
    let x = g.input("x", Shape::new(&[1, 3], DType::F32));
    let y = g.add_node(
        Op::Expand {
            target_shape: vec![2, 3],
        },
        vec![x],
        Shape::new(&[2, 3], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let r = exe.run(&[("x", &[1.0, 2.0, 3.0])]);
    assert_eq!(r[0], vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
}

#[test]
fn dot_general_canonical_matches_matmul() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("dg");
    let x = g.input("x", Shape::new(&[2, 3], DType::F32));
    let w = g.param("w", Shape::new(&[3, 2], DType::F32));
    let y = g.add_node(
        Op::DotGeneral {
            lhs_contracting: vec![1],
            rhs_contracting: vec![0],
            lhs_batch: vec![],
            rhs_batch: vec![],
        },
        vec![x, w],
        Shape::new(&[2, 2], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    exe.set_param("w", &[1.0, 0.0, 0.0, 1.0, 0.5, 0.5]);
    let r = exe.run(&[("x", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])]);
    assert!(close(&r[0], &[2.5, 3.5, 7.0, 8.0], 1e-5));
}

#[test]
fn sample_draws_dominant_logit_on_peaked_logits() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("samp");
    let logits = g.input("l", Shape::new(&[1, 5], DType::F32));
    let id = g.add_node(
        Op::Sample {
            top_k: 0,
            top_p: 1.0,
            temperature: 1.0,
            seed: 0,
        },
        vec![logits],
        Shape::new(&[1], DType::F32),
    );
    g.set_outputs(vec![id]);
    let mut exe = WgpuExecutable::compile(g);
    let r = exe.run(&[("l", &[0.0, 0.0, 100.0, 0.0, 0.0])]);
    assert_eq!(r[0][0] as i32, 2);
}

#[test]
fn pool_2x2_max_stride_2_matches_reference() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("pool");
    let x = g.input("x", Shape::new(&[1, 1, 4, 4], DType::F32));
    let p = g.add_node(
        Op::Pool {
            kind: ReduceOp::Max,
            kernel_size: vec![2, 2],
            stride: vec![2, 2],
            padding: vec![0, 0],
        },
        vec![x],
        Shape::new(&[1, 1, 2, 2], DType::F32),
    );
    g.set_outputs(vec![p]);
    let mut exe = WgpuExecutable::compile(g);
    let xs: Vec<f32> = (1..=16).map(|i| i as f32).collect();
    let r = exe.run(&[("x", &xs)]);
    assert_eq!(r[0], vec![6.0, 8.0, 14.0, 16.0]);
}

#[test]
fn conv2d_1x1_identity_matches_input() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("conv");
    let x = g.input("x", Shape::new(&[1, 1, 2, 2], DType::F32));
    let w = g.param("w", Shape::new(&[1, 1, 1, 1], DType::F32));
    let y = g.add_node(
        Op::Conv {
            kernel_size: vec![1, 1],
            stride: vec![1, 1],
            padding: vec![0, 0],
            dilation: vec![1, 1],
            groups: 1,
        },
        vec![x, w],
        Shape::new(&[1, 1, 2, 2], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    exe.set_param("w", &[1.0]);
    let r = exe.run(&[("x", &[1.0, 2.0, 3.0, 4.0])]);
    assert_eq!(r[0], vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn conv2d_general_matches_cpu_reference() {
    if common::no_device() {
        return;
    }
    let (c_in, c_out, h, w, kh, kw, sh, sw, ph, pw) = (2usize, 3, 5, 5, 3, 3, 2, 2, 1, 1);
    let h_out = (h + 2 * ph - kh) / sh + 1;
    let w_out = (w + 2 * pw - kw) / sw + 1;
    let xs: Vec<f32> = (0..c_in * h * w)
        .map(|i| ((i * 7 + 1) % 13) as f32 * 0.1 - 0.6)
        .collect();
    let ws: Vec<f32> = (0..c_out * c_in * kh * kw)
        .map(|i| ((i * 5 + 3) % 11) as f32 * 0.1 - 0.5)
        .collect();
    let mut expected = vec![0f32; c_out * h_out * w_out];
    for co in 0..c_out {
        for ho in 0..h_out {
            for wo in 0..w_out {
                let mut acc = 0f32;
                for ci in 0..c_in {
                    for kr in 0..kh {
                        for kc in 0..kw {
                            let ir = (ho * sh + kr) as isize - ph as isize;
                            let ic = (wo * sw + kc) as isize - pw as isize;
                            if ir < 0 || ic < 0 || ir >= h as isize || ic >= w as isize {
                                continue;
                            }
                            let xi = (ci * h + ir as usize) * w + ic as usize;
                            let wi = ((co * c_in + ci) * kh + kr) * kw + kc;
                            acc += xs[xi] * ws[wi];
                        }
                    }
                }
                expected[(co * h_out + ho) * w_out + wo] = acc;
            }
        }
    }
    let mut g = Graph::new("conv2d_general");
    let x = g.input("x", Shape::new(&[1, c_in, h, w], DType::F32));
    let wt = g.param("w", Shape::new(&[c_out, c_in, kh, kw], DType::F32));
    let y = g.add_node(
        Op::Conv {
            kernel_size: vec![kh, kw],
            stride: vec![sh, sw],
            padding: vec![ph, pw],
            dilation: vec![1, 1],
            groups: 1,
        },
        vec![x, wt],
        Shape::new(&[1, c_out, h_out, w_out], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    exe.set_param("w", &ws);
    let r = exe.run(&[("x", &xs)]);
    assert_eq!(r[0].len(), expected.len());
    let max_abs = r[0]
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_abs < 1e-5, "wgpu conv2d vs CPU max|Δ| = {max_abs}");
}

#[test]
fn conv1d_tiled_one_d_matches_cpu_reference() {
    if common::no_device() {
        return;
    }
    let (c_in, c_out, l, k, s, p, d) = (3usize, 5usize, 300usize, 3usize, 1usize, 1usize, 2usize);
    let l_out = (l + 2 * p - d * (k - 1) - 1) / s + 1; // 298 ≥ 256 → tiled path
    assert!(l_out >= 256);
    let xs: Vec<f32> = (0..c_in * l)
        .map(|i| ((i * 7 + 1) % 13) as f32 * 0.1 - 0.6)
        .collect();
    let ws: Vec<f32> = (0..c_out * c_in * k)
        .map(|i| ((i * 5 + 3) % 11) as f32 * 0.1 - 0.5)
        .collect();
    let mut expected = vec![0f32; c_out * l_out];
    for co in 0..c_out {
        for lo in 0..l_out {
            let mut acc = 0f32;
            for ci in 0..c_in {
                for kr in 0..k {
                    let pos = (lo * s + kr * d) as isize - p as isize;
                    if pos < 0 || pos >= l as isize {
                        continue;
                    }
                    acc += xs[ci * l + pos as usize] * ws[(co * c_in + ci) * k + kr];
                }
            }
            expected[co * l_out + lo] = acc;
        }
    }
    let mut g = Graph::new("conv1d_tiled");
    let x = g.input("x", Shape::new(&[1, c_in, 1, l], DType::F32));
    let wt = g.param("w", Shape::new(&[c_out, c_in, k, 1], DType::F32));
    let y = g.add_node(
        Op::Conv {
            kernel_size: vec![k, 1],
            stride: vec![s, 1],
            padding: vec![p, 0],
            dilation: vec![d, 1],
            groups: 1,
        },
        vec![x, wt],
        Shape::new(&[1, c_out, 1, l_out], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    exe.set_param("w", &ws);
    let r = exe.run(&[("x", &xs)]);
    assert_eq!(r[0].len(), expected.len());
    let max_abs = r[0]
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_abs < 1e-5,
        "wgpu conv1d_tiled vs CPU max|Δ| = {max_abs}"
    );
}

#[test]
fn pool1d_max_matches_reference() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("pool1d");
    let x = g.input("x", Shape::new(&[1, 1, 4], DType::F32));
    let p = g.add_node(
        Op::Pool {
            kind: ReduceOp::Max,
            kernel_size: vec![2],
            stride: vec![2],
            padding: vec![0],
        },
        vec![x],
        Shape::new(&[1, 1, 2], DType::F32),
    );
    g.set_outputs(vec![p]);
    let mut exe = WgpuExecutable::compile(g);
    let r = exe.run(&[("x", &[1.0, 3.0, 2.0, 4.0])]);
    assert_eq!(r[0], vec![3.0, 4.0]);
}

#[test]
fn pool3d_max_matches_reference() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("pool3d");
    let x = g.input("x", Shape::new(&[1, 1, 2, 2, 2], DType::F32));
    let p = g.add_node(
        Op::Pool {
            kind: ReduceOp::Max,
            kernel_size: vec![2, 2, 2],
            stride: vec![1, 1, 1],
            padding: vec![0, 0, 0],
        },
        vec![x],
        Shape::new(&[1, 1, 1, 1, 1], DType::F32),
    );
    g.set_outputs(vec![p]);
    let mut exe = WgpuExecutable::compile(g);
    let xs: Vec<f32> = (1..=8).map(|i| i as f32).collect();
    let r = exe.run(&[("x", &xs)]);
    assert_eq!(r[0], vec![8.0]);
}

#[test]
fn conv1d_simple_matches_reference() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("conv1d");
    let x = g.input("x", Shape::new(&[1, 1, 4], DType::F32));
    let w = g.param("w", Shape::new(&[1, 1, 2], DType::F32));
    let y = g.add_node(
        Op::Conv {
            kernel_size: vec![2],
            stride: vec![1],
            padding: vec![0],
            dilation: vec![1],
            groups: 1,
        },
        vec![x, w],
        Shape::new(&[1, 1, 3], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    exe.set_param("w", &[1.0, -1.0]);
    let r = exe.run(&[("x", &[1.0, 2.0, 3.0, 4.0])]);
    assert_eq!(r[0], vec![-1.0, -1.0, -1.0]);
}

#[test]
fn conv3d_1x1x1_identity_matches_input() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("conv3d");
    let x = g.input("x", Shape::new(&[1, 1, 2, 2, 2], DType::F32));
    let w = g.param("w", Shape::new(&[1, 1, 1, 1, 1], DType::F32));
    let y = g.add_node(
        Op::Conv {
            kernel_size: vec![1, 1, 1],
            stride: vec![1, 1, 1],
            padding: vec![0, 0, 0],
            dilation: vec![1, 1, 1],
            groups: 1,
        },
        vec![x, w],
        Shape::new(&[1, 1, 2, 2, 2], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    exe.set_param("w", &[1.0]);
    let xs: Vec<f32> = (1..=8).map(|i| i as f32).collect();
    let r = exe.run(&[("x", &xs)]);
    assert_eq!(r[0], xs);
}

#[test]
fn fused_matmul_bias_act_matches_unfused_reference() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("fmb");
    let x = g.input("x", Shape::new(&[2, 3], DType::F32));
    let w = g.param("w", Shape::new(&[3, 2], DType::F32));
    let b = g.param("b", Shape::new(&[2], DType::F32));
    let y = g.fused_matmul_bias_act(
        x,
        w,
        b,
        Some(Activation::Relu),
        Shape::new(&[2, 2], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let xv = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let wv = vec![0.1, 0.2, 0.3, 0.4, -0.5, 0.6];
    let bv = vec![-2.0, 0.5];
    exe.set_param("w", &wv);
    exe.set_param("b", &bv);
    let r = exe.run(&[("x", &xv)]);
    let mm = matmul_ref(&xv, &wv, 2, 3, 2);
    let want: Vec<f32> = mm
        .iter()
        .enumerate()
        .map(|(i, &v)| (v + bv[i % 2]).max(0.0))
        .collect();
    assert!(
        close(&r[0], &want, 1e-4),
        "FMB mismatch: got {:?} want {want:?}",
        r[0]
    );
}

#[test]
fn fused_residual_ln_matches_unfused_reference() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("frln");
    let x = g.input("x", Shape::new(&[2, 4], DType::F32));
    let r = g.input("r", Shape::new(&[2, 4], DType::F32));
    let ga = g.param("g", Shape::new(&[4], DType::F32));
    let be = g.param("b", Shape::new(&[4], DType::F32));
    let y = g.fused_residual_ln(x, r, None, ga, be, 1e-5, Shape::new(&[2, 4], DType::F32));
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    exe.set_param("g", &[1.0, 1.0, 1.0, 1.0]);
    exe.set_param("b", &[0.0, 0.0, 0.0, 0.0]);
    let xv = vec![1.0, 2.0, 3.0, 4.0, 0.0, 1.0, 2.0, 3.0];
    let rv = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let out = exe.run(&[("x", &xv), ("r", &rv)]);
    let mut want = vec![0f32; 8];
    for row in 0..2 {
        let off = row * 4;
        let s: Vec<f32> = (0..4).map(|i| xv[off + i] + rv[off + i]).collect();
        let mean = s.iter().sum::<f32>() / 4.0;
        let var = s.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 4.0;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for i in 0..4 {
            want[off + i] = (s[i] - mean) * inv;
        }
    }
    assert!(
        close(&out[0], &want, 1e-3),
        "FusedResidualLN mismatch: got {:?} want {want:?}",
        out[0]
    );
}

#[test]
fn fused_residual_rms_norm_matches_unfused_reference() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("frrms");
    let x = g.input("x", Shape::new(&[2, 4], DType::F32));
    let r = g.input("r", Shape::new(&[2, 4], DType::F32));
    let ga = g.param("g", Shape::new(&[4], DType::F32));
    let be = g.param("b", Shape::new(&[4], DType::F32));
    let y = g.fused_residual_rms_norm(x, r, None, ga, be, 1e-5, Shape::new(&[2, 4], DType::F32));
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    exe.set_param("g", &[1.0, 1.0, 1.0, 1.0]);
    exe.set_param("b", &[0.0, 0.0, 0.0, 0.0]);
    let xv = vec![1.0, 2.0, 3.0, 4.0, 0.0, 1.0, 2.0, 3.0];
    let rv = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let out = exe.run(&[("x", &xv), ("r", &rv)]);
    let mut want = vec![0f32; 8];
    for row in 0..2 {
        let off = row * 4;
        let s: Vec<f32> = (0..4).map(|i| xv[off + i] + rv[off + i]).collect();
        let mean_sq = s.iter().map(|v| v * v).sum::<f32>() / 4.0;
        let inv_rms = 1.0 / (mean_sq + 1e-5).sqrt();
        for i in 0..4 {
            want[off + i] = s[i] * inv_rms;
        }
    }
    assert!(
        close(&out[0], &want, 1e-3),
        "FusedResidualRmsNorm mismatch: got {:?} want {want:?}",
        out[0]
    );
}

#[test]
fn folded_residual_norm_strided_dc_matches_two_pass_reference() {
    if common::no_device() {
        return;
    }
    for rms in [false, true] {
        folded_case(rms, 2, 130, 1_000.0, false, 1e-3);
        folded_case(rms, 1, 512, 0.0, true, 1e-4);
    }
}

fn folded_case(rms: bool, rows: usize, h: usize, dc: f32, with_bias: bool, bar: f32) {
    const EPS: f32 = 1e-5;
    let shape = Shape::new(&[rows, h], DType::F32);
    let mut g = Graph::new("frln_case");
    let x = g.input("x", shape.clone());
    let r = g.input("r", shape.clone());
    let bias = with_bias.then(|| g.param("c", Shape::new(&[h], DType::F32)));
    let ga = g.param("g", Shape::new(&[h], DType::F32));
    let be = g.param("b", Shape::new(&[h], DType::F32));
    let y = if rms {
        g.fused_residual_rms_norm(x, r, bias, ga, be, EPS, shape.clone())
    } else {
        g.fused_residual_ln(x, r, bias, ga, be, EPS, shape.clone())
    };
    g.set_outputs(vec![y]);
    let gamma: Vec<f32> = (0..h).map(|i| 1.0 + (i % 5) as f32 * 0.1).collect();
    let beta: Vec<f32> = (0..h).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
    let bias_v: Vec<f32> = (0..h).map(|i| ((i % 11) as f32 - 5.0) * 0.03).collect();
    let mut exe = WgpuExecutable::compile(g);
    exe.set_param("g", &gamma);
    exe.set_param("b", &beta);
    if with_bias {
        exe.set_param("c", &bias_v);
    }
    let xv: Vec<f32> = (0..rows * h)
        .map(|i| dc + (((i + 3) % 17) as f32 - 8.0) * 0.5)
        .collect();
    let rv: Vec<f32> = (0..rows * h)
        .map(|i| (((i * 7) % 13) as f32 - 6.0) * 0.25)
        .collect();
    let got = exe.run(&[("x", &xv), ("r", &rv)]).remove(0);
    let mut want = vec![0f32; rows * h];
    for row in 0..rows {
        let o = row * h;
        let s: Vec<f64> = (0..h)
            .map(|i| {
                xv[o + i] as f64 + rv[o + i] as f64 + if with_bias { bias_v[i] as f64 } else { 0.0 }
            })
            .collect();
        let n = h as f64;
        let mean = s.iter().sum::<f64>() / n;
        let var = s.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
        let inv = if rms {
            1.0 / (var + mean * mean + EPS as f64).sqrt()
        } else {
            1.0 / (var + EPS as f64).sqrt()
        };
        for i in 0..h {
            let base = if rms { s[i] * inv } else { (s[i] - mean) * inv };
            want[o + i] = (base * gamma[i] as f64 + beta[i] as f64) as f32;
        }
    }
    let kind = if rms {
        "fused_residual_rms_norm"
    } else {
        "fused_residual_ln"
    };
    let maxd = common::max_abs_diff(&got, &want);
    assert!(
        maxd < bar,
        "{kind} rows={rows} h={h} dc={dc} bias={with_bias}: wgpu differs from the f64 \
         two-pass reference by {maxd:.3e} (bar {bar:.1e}) — check the tree reduction's tail \
         stride, the two-pass variance and the bias input"
    );
    let counts = exe.step_kind_counts();
    let steps = counts.get(kind).copied().unwrap_or(0);
    let binaries = counts.get("binary").copied().unwrap_or(0);
    let norms = counts.get("layer_norm").copied().unwrap_or(0);
    if steps == 0 && binaries == 0 && norms == 0 {
        return;
    }
    assert_eq!(
        steps, 1,
        "{kind} rows={rows} h={h} bias={with_bias}: expected one folded step on the device, \
         got {steps} ({binaries} binary + {norms} norm) — the folded kernel is not what ran"
    );
}

#[test]
fn ada_layer_norm_strided_dc_matches_reference() {
    if common::no_device() {
        return;
    }
    for norm in [AdaNormKind::LayerNorm, AdaNormKind::RmsNorm] {
        ada_case(norm, 130, 1_000.0, 1e-3);
        ada_case(norm, 512, 0.0, 1e-4);
    }
}

fn ada_case(norm: AdaNormKind, h: usize, dc: f32, bar: f32) {
    const B: usize = 2;
    const S: usize = 3;
    const EPS: f32 = 1e-5;
    let mut g = Graph::new("ada_case");
    let x = g.input("x", Shape::new(&[B, S, h], DType::F32));
    let scale = g.input("scale", Shape::new(&[B, 1, h], DType::F32));
    let shift = g.input("shift", Shape::new(&[B, 1, h], DType::F32));
    let y = g.add_node(
        Op::AdaLayerNorm { norm, eps: EPS },
        vec![x, scale, shift],
        Shape::new(&[B, S, h], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let xv: Vec<f32> = (0..B * S * h)
        .map(|i| dc + (((i + 3) % 17) as f32 - 8.0) * 0.5)
        .collect();
    let scale_v: Vec<f32> = (0..B * h)
        .map(|i| (((i * 5) % 11) as f32 - 5.0) * 0.02)
        .collect();
    let shift_v: Vec<f32> = (0..B * h)
        .map(|i| (((i * 7) % 13) as f32 - 6.0) * 0.05)
        .collect();
    let got = exe
        .run(&[("x", &xv), ("scale", &scale_v), ("shift", &shift_v)])
        .remove(0);
    let mut want = vec![0f32; B * S * h];
    for b in 0..B {
        for s in 0..S {
            let o = (b * S + s) * h;
            let row: Vec<f64> = (0..h).map(|i| xv[o + i] as f64).collect();
            let n = h as f64;
            let mean = row.iter().sum::<f64>() / n;
            let inv = match norm {
                AdaNormKind::LayerNorm => {
                    let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
                    1.0 / (var + EPS as f64).sqrt()
                }
                AdaNormKind::RmsNorm => {
                    1.0 / (row.iter().map(|v| v * v).sum::<f64>() / n + EPS as f64).sqrt()
                }
            };
            for i in 0..h {
                let base = match norm {
                    AdaNormKind::LayerNorm => (row[i] - mean) * inv,
                    AdaNormKind::RmsNorm => row[i] * inv,
                };
                want[o + i] =
                    (base * (1.0 + scale_v[b * h + i] as f64) + shift_v[b * h + i] as f64) as f32;
            }
        }
    }
    let maxd = common::max_abs_diff(&got, &want);
    assert!(
        maxd < bar,
        "ada {norm:?} rows={} h={h} dc={dc}: wgpu differs from the f64 reference by \
         {maxd:.3e} (bar {bar:.1e}) — check the tree reduction's tail stride and the \
         two-pass LayerNorm branch",
        B * S
    );
    let counts = exe.step_kind_counts();
    let steps = counts.get("ada_layer_norm").copied().unwrap_or(0);
    assert_eq!(
        steps,
        1,
        "ada {norm:?} rows={} h={h}: expected one ada_layer_norm step on the device, got {steps}",
        B * S
    );
}

#[test]
fn fused_swiglu_matches_unfused_reference() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("swg");
    let x = g.input("x", Shape::new(&[2, 4], DType::F32));
    let y = g.add_node(
        Op::FusedSwiGLU {
            cast_to: None,
            gate_first: false,
        },
        vec![x],
        Shape::new(&[2, 2], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let xv: Vec<f32> = vec![
        1.0, 2.0, 0.5, 1.5, // up=[1,2], gate=[0.5,1.5]
        3.0, 4.0, 1.0, 2.0, // up=[3,4], gate=[1.0,2.0]
    ];
    let r = exe.run(&[("x", &xv)]);
    let silu = |z: f32| z / (1.0 + (-z).exp());
    let want = vec![
        1.0 * silu(0.5),
        2.0 * silu(1.5),
        3.0 * silu(1.0),
        4.0 * silu(2.0),
    ];
    assert!(
        close(&r[0], &want, 1e-4),
        "FusedSwiGLU mismatch: got {:?} want {want:?}",
        r[0]
    );
}

#[test]
fn gelu_eeg_tensor_matches_cpu() {
    if common::no_device() {
        return;
    }
    use mahbot_rlx_runtime::{Device, Session};
    let n = 25 * 190 * 8;
    let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.017).sin() * 2.0).collect();
    let mut g = Graph::new("gelu");
    let xi = g.input("x", Shape::new(&[1, 25, 190, 8], DType::F32));
    let y = g.activation(
        Activation::Gelu,
        xi,
        Shape::new(&[1, 25, 190, 8], DType::F32),
    );
    g.set_outputs(vec![y]);
    let cpu = mahbot_rlx_runtime::Session::new(mahbot_rlx_runtime::Device::Cpu);
    let want = cpu
        .compile(g.clone())
        .run(&[("x", &x)])
        .into_iter()
        .next()
        .unwrap();
    let gpu = Session::new(Device::Gpu);
    let got = gpu.compile(g).run(&[("x", &x)]).into_iter().next().unwrap();
    let err = want
        .iter()
        .zip(got.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        err < 1e-5,
        "GELU [1,25,190,8] max_abs={err:.3e} (cpu[0]={} gpu[0]={})",
        want[0],
        got[0]
    );
}

#[test]
fn gelu_finite_for_large_inputs() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("gelu-large");
    let x = g.input("x", Shape::new(&[6], DType::F32));
    let y = g.activation(Activation::Gelu, x, Shape::new(&[6], DType::F32));
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let xs = vec![-25.0_f32, -17.0, -5.0, 5.0, 17.0, 25.0];
    let r = exe.run(&[("x", &xs)]);
    let nans = r[0].iter().filter(|v| v.is_nan()).count();
    let infs = r[0].iter().filter(|v| v.is_infinite()).count();
    assert_eq!(nans, 0, "GELU produced NaN: r={:?}", r[0]);
    assert_eq!(infs, 0, "GELU produced Inf: r={:?}", r[0]);
    assert!(
        r[0][0].abs() < 1e-3,
        "gelu(-25) should ≈ 0, got {}",
        r[0][0]
    );
    assert!(
        (r[0][5] - 25.0).abs() < 1e-2,
        "gelu(25) should ≈ 25, got {}",
        r[0][5]
    );
}

#[test]
fn attention_rank3_with_2d_mask_produces_finite_output() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("attn-rank3");
    let b = 1;
    let s = 3;
    let h = 2;
    let d = 4;
    let inner = h * d;
    let q = g.input("q", Shape::new(&[b, s, inner], DType::F32));
    let k = g.input("k", Shape::new(&[b, s, inner], DType::F32));
    let v = g.input("v", Shape::new(&[b, s, inner], DType::F32));
    let m = g.input("m", Shape::new(&[b, s], DType::F32));
    let y = g.add_node(
        Op::Attention {
            num_heads: h,
            head_dim: d,
            v_head_dim: None,
            mask_kind: MaskKind::Custom,
            score_scale: None,
            attn_logit_softcap: None,
            kv_pack: None,
        },
        vec![q, k, v, m],
        Shape::new(&[b, s, inner], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let qv: Vec<f32> = (0..b * s * inner).map(|i| (i as f32) * 0.01).collect();
    let kv = qv.clone();
    let vv = qv.clone();
    let mv = vec![0.0; b * s]; // additive zero — no masking
    let r = exe.run(&[("q", &qv), ("k", &kv), ("v", &vv), ("m", &mv)]);
    let nans = r[0].iter().filter(|v| v.is_nan()).count();
    let infs = r[0].iter().filter(|v| v.is_infinite()).count();
    assert_eq!(
        nans,
        0,
        "rank-3 attention produced {nans} NaN values; \
        first 8 = {:?}",
        &r[0][..8.min(r[0].len())]
    );
    assert_eq!(infs, 0, "rank-3 attention produced {infs} Inf values");
}

#[test]
fn fused_attention_block_end_to_end() {
    if common::no_device() {
        return;
    }
    let _route = common::route_lock();
    let mut g = Graph::new("fab");
    let b = 1;
    let s = 2;
    let h = 2;
    let d = 2;
    let inner = h * d;
    let hidden_shape = Shape::new(&[b, s, inner], DType::F32);
    let qkv_w_shape = Shape::new(&[inner, 3 * inner], DType::F32);
    let out_w_shape = Shape::new(&[inner, inner], DType::F32);
    let mask_shape = Shape::new(&[b, h, s, s], DType::F32);
    let hidden = g.input("h", hidden_shape.clone());
    let qkv_w = g.param("qkv_w", qkv_w_shape);
    let out_w = g.param("out_w", out_w_shape);
    let mask = g.input("mask", mask_shape);
    let y = g.add_node(
        Op::FusedAttentionBlock {
            num_heads: h,
            head_dim: d,
            has_bias: false,
            has_rope: false,
        },
        vec![hidden, qkv_w, out_w, mask],
        hidden_shape,
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let mut qkv_w = vec![0f32; inner * 3 * inner];
    for i in 0..inner {
        qkv_w[i * 3 * inner + i] = 1.0;
    }
    for i in 0..inner {
        qkv_w[i * 3 * inner + 2 * inner + i] = 1.0;
    }
    let mut out_w = vec![0f32; inner * inner];
    for i in 0..inner {
        out_w[i * inner + i] = 1.0;
    }
    exe.set_param("qkv_w", &qkv_w);
    exe.set_param("out_w", &out_w);
    let hidden_v = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let mask_v = vec![0.0; b * h * s * s];
    let r = exe.run(&[("h", &hidden_v), ("mask", &mask_v)]);
    let want = vec![3.0, 4.0, 5.0, 6.0, 3.0, 4.0, 5.0, 6.0];
    assert!(
        close(&r[0], &want, 1e-3),
        "FAB mismatch: got {:?} want {want:?}",
        r[0]
    );
}

#[test]
fn selective_scan_minimum_config_matches_cpu_reference() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("ssm");
    let b = 1;
    let s = 2;
    let h = 2;
    let n = 2;
    let x = g.input("x", Shape::new(&[b, s, h], DType::F32));
    let dt = g.input("dt", Shape::new(&[b, s, h], DType::F32));
    let a = g.param("a", Shape::new(&[h, n], DType::F32));
    let bb = g.input("b", Shape::new(&[b, s, n], DType::F32));
    let cc = g.input("c", Shape::new(&[b, s, n], DType::F32));
    let y = g.add_node(
        Op::SelectiveScan { state_size: n },
        vec![x, dt, a, bb, cc],
        Shape::new(&[b, s, h], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let av = vec![-1.0; h * n];
    exe.set_param("a", &av);
    let xv = vec![1.0, 1.0, 1.0, 1.0]; // [B, S, H]
    let dtv = vec![1.0, 1.0, 1.0, 1.0];
    let bv = vec![1.0, 0.0, 0.0, 1.0]; // [B, S, N]
    let cv = vec![1.0, 1.0, 1.0, 1.0];
    let r = exe.run(&[("x", &xv), ("dt", &dtv), ("b", &bv), ("c", &cv)]);
    let mut want = vec![0f32; b * s * h];
    let mut state = vec![0f32; h * n];
    for bi in 0..b {
        for v in state.iter_mut() {
            *v = 0.0;
        }
        for si in 0..s {
            for ci in 0..h {
                let d = dtv[bi * s * h + si * h + ci];
                let xv_ = xv[bi * s * h + si * h + ci];
                let mut acc = 0.0;
                for ni in 0..n {
                    let da = (d * av[ci * n + ni]).exp();
                    state[ci * n + ni] =
                        da * state[ci * n + ni] + d * bv[bi * s * n + si * n + ni] * xv_;
                    acc += cv[bi * s * n + si * n + ni] * state[ci * n + ni];
                }
                want[bi * s * h + si * h + ci] = acc;
            }
        }
    }
    assert!(
        close(&r[0], &want, 1e-4),
        "SelectiveScan mismatch: got {:?} want {want:?}",
        r[0]
    );
}

#[test]
fn gated_delta_net_matches_cpu_reference() {
    if common::no_device() {
        return;
    }
    let (b, s, h, n) = (1, 4, 2, 3);
    let mut g = Graph::new("gdn");
    let bshn = Shape::new(&[b, s, h, n], DType::F32);
    let bsh = Shape::new(&[b, s, h], DType::F32);
    let q = g.input("q", bshn.clone());
    let k = g.input("k", bshn.clone());
    let v = g.input("v", bshn.clone());
    let g_in = g.input("g", bsh.clone());
    let beta = g.input("beta", bsh);
    let y = g.add_node(
        Op::GatedDeltaNet {
            state_size: n,
            carry_state: false,
            gate_per_channel: false,
        },
        vec![q, k, v, g_in, beta],
        bshn,
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let nqkv = b * s * h * n;
    let ngb = b * s * h;
    let q_data: Vec<f32> = (0..nqkv).map(|i| 0.05 + 0.03 * (i as f32)).collect();
    let k_data: Vec<f32> = (0..nqkv).map(|i| 0.10 + 0.02 * (i as f32)).collect();
    let v_data: Vec<f32> = (0..nqkv).map(|i| 0.30 + 0.05 * (i as f32)).collect();
    let g_data: Vec<f32> = (0..ngb).map(|i| -0.20 - 0.01 * (i as f32)).collect();
    let beta_data: Vec<f32> = (0..ngb).map(|i| 0.40 + 0.02 * (i as f32)).collect();
    let r = exe.run(&[
        ("q", &q_data),
        ("k", &k_data),
        ("v", &v_data),
        ("g", &g_data),
        ("beta", &beta_data),
    ]);
    let scale = 1.0f32 / (n as f32).sqrt();
    let mut want = vec![0f32; nqkv];
    let mut state = vec![0f32; h * n * n];
    let mut sk = vec![0f32; n];
    for bi in 0..b {
        for st in state.iter_mut() {
            *st = 0.0;
        }
        for ti in 0..s {
            let step_qkv = bi * s * h * n + ti * h * n;
            let step_gb = bi * s * h + ti * h;
            for hi in 0..h {
                let q_row = &q_data[step_qkv + hi * n..step_qkv + (hi + 1) * n];
                let k_row = &k_data[step_qkv + hi * n..step_qkv + (hi + 1) * n];
                let v_row = &v_data[step_qkv + hi * n..step_qkv + (hi + 1) * n];
                let g_t = g_data[step_gb + hi];
                let beta_t = beta_data[step_gb + hi];
                let s_base = hi * n * n;
                let s_mat = &mut state[s_base..s_base + n * n];
                let g_exp = g_t.exp();
                for v in s_mat.iter_mut() {
                    *v *= g_exp;
                }
                for j in 0..n {
                    let mut acc = 0.0f32;
                    for i in 0..n {
                        acc += s_mat[i * n + j] * k_row[i];
                    }
                    sk[j] = acc;
                }
                for j in 0..n {
                    sk[j] = (v_row[j] - sk[j]) * beta_t;
                }
                for i in 0..n {
                    for j in 0..n {
                        s_mat[i * n + j] += k_row[i] * sk[j];
                    }
                }
                let out_row = &mut want[step_qkv + hi * n..step_qkv + (hi + 1) * n];
                for j in 0..n {
                    let mut acc = 0.0f32;
                    for i in 0..n {
                        acc += s_mat[i * n + j] * q_row[i];
                    }
                    out_row[j] = acc * scale;
                }
            }
        }
    }
    assert!(
        close(&r[0], &want, 1e-4),
        "GatedDeltaNet mismatch: got {:?} want {want:?}",
        r[0]
    );
}

#[test]
fn dequant_matmul_int8_symmetric_matches_dequant_then_matmul() {
    if common::no_device() {
        return;
    }
    use mahbot_rlx_ir::QuantScheme;
    let m = 2usize;
    let k = 4usize;
    let n = 3usize;
    let block_size: u32 = 2;
    let n_blocks = (k as u32).div_ceil(block_size);
    let mut g = Graph::new("dq");
    let x = g.input("x", Shape::new(&[m, k], DType::F32));
    let wq = g.param("wq", Shape::new(&[k, n], DType::I8));
    let sc = g.param("sc", Shape::new(&[n_blocks as usize, n], DType::F32));
    let zp = g.param("zp", Shape::new(&[n_blocks as usize, n], DType::F32));
    let y = g.dequant_matmul(
        x,
        wq,
        sc,
        zp,
        QuantScheme::Int8Block { block_size },
        Shape::new(&[m, n], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let w_i8: Vec<i8> = vec![
        1, 2, 3, // k=0
        -1, 0, 4, // k=1
        5, -2, 1, // k=2
        2, 3, -1, // k=3
    ];
    let w_bytes: Vec<u8> = w_i8.iter().map(|&b| b as u8).collect();
    exe.set_param_bytes("wq", &w_bytes);
    let scales = vec![
        0.1, 0.2, 0.3, // block 0 (k=0,1)
        0.4, 0.5, 0.6, // block 1 (k=2,3)
    ];
    let zps = vec![0.0; (n_blocks as usize) * n]; // symmetric — zp ignored
    exe.set_param("sc", &scales);
    exe.set_param("zp", &zps);
    let xv = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let r = exe.run(&[("x", &xv)]);
    let mut w_dq = vec![0f32; k * n];
    for ki in 0..k {
        let block = ki / (block_size as usize);
        for ni in 0..n {
            let q = w_i8[ki * n + ni] as f32;
            w_dq[ki * n + ni] = q * scales[block * n + ni];
        }
    }
    let want = matmul_ref(&xv, &w_dq, m, k, n);
    assert!(
        close(&r[0], &want, 1e-3),
        "DequantMatMul mismatch: got {:?} want {want:?}",
        r[0]
    );
}

#[test]
fn dequant_matmul_nvfp4_matches_reference() {
    if common::no_device() {
        return;
    }
    use mahbot_rlx_ir::{NVFP4_GROUP_SIZE, QuantScheme, fp4_e2m1_to_f32, fp8_e4m3_scale_to_f32};
    let m = 1usize;
    let k = NVFP4_GROUP_SIZE;
    let n = 4usize;
    let n_scale = k.div_ceil(NVFP4_GROUP_SIZE) * n;
    let mut g = Graph::new("nvfp4");
    let x = g.input("x", Shape::new(&[m, k], DType::F32));
    let wq = g.param("wq", Shape::new(&[(k * n).div_ceil(2)], DType::U8));
    let sc = g.param("sc", Shape::new(&[n_scale], DType::U8));
    let gs = g.param("gs", Shape::new(&[1], DType::F32));
    let y = g.dequant_matmul(
        x,
        wq,
        sc,
        gs,
        QuantScheme::Nvfp4Block,
        Shape::new(&[m, n], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let codes: Vec<u8> = (0..k * n)
        .map(|i| if i % 2 == 0 { 2u8 } else { 4u8 })
        .collect();
    let mut packed = vec![0u8; (k * n).div_ceil(2)];
    for (i, chunk) in codes.chunks(2).enumerate() {
        packed[i] = chunk[0] | (chunk[1] << 4);
    }
    exe.set_param_bytes("wq", &packed);
    let scale_bytes = vec![0x38u8; n_scale]; // FP8 E4M3 1.0
    exe.set_param_bytes("sc", &scale_bytes);
    exe.set_param("gs", &[2.0f32]);
    let xv: Vec<f32> = (1..=k).map(|v| v as f32).collect();
    let r = exe.run(&[("x", &xv)]);
    let gs_val = 2.0f32;
    let mut w_dq = vec![0f32; k * n];
    for p in 0..k {
        for j in 0..n {
            let nib = codes[p * n + j];
            let scale = fp8_e4m3_scale_to_f32(scale_bytes[j]);
            w_dq[p * n + j] = fp4_e2m1_to_f32(nib) * scale * gs_val;
        }
    }
    let want = matmul_ref(&xv, &w_dq, m, k, n);
    assert!(
        close(&r[0], &want, 1e-3),
        "DequantMatMul NVFP4 mismatch: got {:?} want {want:?}",
        r[0]
    );
}

#[test]
fn dynamic_shape_auto_infers_at_run_time() {
    if common::no_device() {
        return;
    }
    use mahbot_rlx_ir::shape::Dim;
    let mut g = Graph::new("dyn-auto");
    let dyn_shape = mahbot_rlx_ir::Shape::from_dims(&[Dim::Dynamic(0), Dim::Static(4)], DType::F32);
    let x = g.input("x", dyn_shape);
    let two = g.add_node(
        Op::Constant {
            data: 2.0_f32.to_le_bytes().to_vec(),
        },
        vec![],
        mahbot_rlx_ir::Shape::from_dims(&[Dim::Static(1), Dim::Static(1)], DType::F32),
    );
    let two_b = g.add_node(
        Op::Expand {
            target_shape: vec![3, 4],
        },
        vec![two],
        Shape::new(&[3, 4], DType::F32),
    );
    let dyn_out = mahbot_rlx_ir::Shape::from_dims(&[Dim::Dynamic(0), Dim::Static(4)], DType::F32);
    let y = g.binary(BinaryOp::Mul, x, two_b, dyn_out);
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g); // no explicit binding!
    let xv: Vec<f32> = (1..=12).map(|i| i as f32).collect();
    let r = exe.run(&[("x", &xv)]);
    let want: Vec<f32> = xv.iter().map(|v| v * 2.0).collect();
    assert!(
        close(&r[0], &want, 1e-4),
        "auto-infer DimBinding mismatch: got {:?} want {want:?}",
        r[0]
    );
}

#[test]
fn dynamic_shape_resolves_via_compile_with_bindings() {
    if common::no_device() {
        return;
    }
    use mahbot_rlx_ir::shape::{Dim, DimBinding};
    let mut g = Graph::new("dyn");
    let dyn_shape = mahbot_rlx_ir::Shape::from_dims(&[Dim::Dynamic(0), Dim::Static(4)], DType::F32);
    let x = g.input("x", dyn_shape.clone());
    let two = g.add_node(
        Op::Constant {
            data: 2.0_f32.to_le_bytes().to_vec(),
        },
        vec![],
        Shape::new(&[1, 1], DType::F32),
    );
    let two_b = g.add_node(
        Op::Expand {
            target_shape: vec![3, 4],
        },
        vec![two],
        Shape::new(&[3, 4], DType::F32),
    );
    let y = g.binary(BinaryOp::Mul, x, two_b, Shape::new(&[3, 4], DType::F32));
    g.set_outputs(vec![y]);
    let mut bindings = DimBinding::new();
    bindings.set(0, 3);
    let mut exe = WgpuExecutable::compile_with_bindings(g, &bindings);
    let xv: Vec<f32> = (1..=12).map(|i| i as f32).collect();
    let r = exe.run(&[("x", &xv)]);
    let want: Vec<f32> = xv.iter().map(|v| v * 2.0).collect();
    assert!(
        close(&r[0], &want, 1e-4),
        "DimBinding mismatch: got {:?} want {want:?}",
        r[0]
    );
}

#[test]
fn op_if_picks_branch_per_predicate() {
    if common::no_device() {
        return;
    }
    let then_branch = {
        let mut g = Graph::new("then");
        let x = g.input("x", Shape::new(&[3], DType::F32));
        let c = g.add_node(
            Op::Constant {
                data: 1.0_f32.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1], DType::F32),
        );
        let cb = g.add_node(
            Op::Expand {
                target_shape: vec![3],
            },
            vec![c],
            Shape::new(&[3], DType::F32),
        );
        let y = g.binary(BinaryOp::Add, x, cb, Shape::new(&[3], DType::F32));
        g.set_outputs(vec![y]);
        g
    };
    let else_branch = {
        let mut g = Graph::new("else");
        let x = g.input("x", Shape::new(&[3], DType::F32));
        let c = g.add_node(
            Op::Constant {
                data: 2.0_f32.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1], DType::F32),
        );
        let cb = g.add_node(
            Op::Expand {
                target_shape: vec![3],
            },
            vec![c],
            Shape::new(&[3], DType::F32),
        );
        let y = g.binary(BinaryOp::Mul, x, cb, Shape::new(&[3], DType::F32));
        g.set_outputs(vec![y]);
        g
    };
    let mut g = Graph::new("ifx");
    let pred = g.input("pred", Shape::new(&[3], DType::Bool));
    let xv = g.input("x", Shape::new(&[3], DType::F32));
    let y = g.add_node(
        Op::If {
            then_branch: Box::new(then_branch),
            else_branch: Box::new(else_branch),
        },
        vec![pred, xv],
        Shape::new(&[3], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let xs = vec![1.0f32, 2.0, 3.0];
    let pv = vec![1.0f32, 0.0, 1.0]; // bool encoded as f32 in our arena
    let r = exe.run(&[("x", &xs), ("pred", &pv)]);
    let want = vec![
        1.0 + 1.0, // pred=true  → x + 1
        2.0 * 2.0, // pred=false → x * 2
        3.0 + 1.0,
    ];
    assert!(
        close(&r[0], &want, 1e-4),
        "Op::If mismatch: got {:?} want {want:?}",
        r[0]
    );
}

#[test]
fn op_while_unrolls_until_cond_false() {
    if common::no_device() {
        return;
    }
    let body = {
        let mut g = Graph::new("body");
        let x = g.input("x", Shape::new(&[1], DType::F32));
        let c = g.add_node(
            Op::Constant {
                data: 2.0_f32.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1], DType::F32),
        );
        let y = g.binary(BinaryOp::Mul, x, c, Shape::new(&[1], DType::F32));
        g.set_outputs(vec![y]);
        g
    };
    let cond = {
        let mut g = Graph::new("cond");
        let x = g.input("x", Shape::new(&[1], DType::F32));
        let c = g.add_node(
            Op::Constant {
                data: 16.0_f32.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1], DType::F32),
        );
        let y = g.add_node(
            Op::Compare(CmpOp::Lt),
            vec![x, c],
            Shape::new(&[1], DType::Bool),
        );
        g.set_outputs(vec![y]);
        g
    };
    let mut g = Graph::new("loopy");
    let x = g.input("x", Shape::new(&[1], DType::F32));
    let y = g.add_node(
        Op::While {
            cond: Box::new(cond),
            body: Box::new(body),
            max_iterations: Some(6),
        },
        vec![x],
        Shape::new(&[1], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let r = exe.run(&[("x", &[1.0f32])]);
    assert!(
        close(&r[0], &[16.0], 1e-4),
        "Op::While mismatch: got {:?}, expected 16",
        r[0]
    );
}

#[test]
fn dot_general_batched_matches_per_batch_reference() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("dg-batched");
    let l = g.input("l", Shape::new(&[2, 2, 3], DType::F32));
    let r = g.input("r", Shape::new(&[2, 3, 2], DType::F32));
    let y = g.add_node(
        Op::DotGeneral {
            lhs_contracting: vec![2],
            rhs_contracting: vec![1],
            lhs_batch: vec![0],
            rhs_batch: vec![0],
        },
        vec![l, r],
        Shape::new(&[2, 2, 2], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let lv: Vec<f32> = (1..=12).map(|i| i as f32).collect();
    let rv: Vec<f32> = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let r = exe.run(&[("l", &lv), ("r", &rv)]);
    let mut want = vec![0f32; 8];
    for bi in 0..2 {
        let l_slice = &lv[bi * 6..(bi + 1) * 6];
        let r_slice = &rv[bi * 6..(bi + 1) * 6];
        let y = matmul_ref(l_slice, r_slice, 2, 3, 2);
        want[bi * 4..(bi + 1) * 4].copy_from_slice(&y);
    }
    assert!(
        close(&r[0], &want, 1e-4),
        "batched DotGeneral mismatch: got {:?} want {want:?}",
        r[0]
    );
}

#[test]
fn dot_general_lhs_transposed_matches_reference() {
    if common::no_device() {
        return;
    }
    let _route = common::route_lock();
    let mut g = Graph::new("dg-lhs-t");
    let m = 2;
    let k = 3;
    let n = 2;
    let l = g.input("l", Shape::new(&[k, m], DType::F32));
    let r = g.input("r", Shape::new(&[k, n], DType::F32));
    let y = g.add_node(
        Op::DotGeneral {
            lhs_contracting: vec![0],
            rhs_contracting: vec![0],
            lhs_batch: vec![],
            rhs_batch: vec![],
        },
        vec![l, r],
        Shape::new(&[m, n], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let lv = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // [K=3, M=2]
    let rv = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]; // [K=3, N=2]
    let out = exe.run(&[("l", &lv), ("r", &rv)]);
    let want = vec![6.0, 8.0, 8.0, 10.0];
    assert!(
        close(&out[0], &want, 1e-4),
        "DotGeneral lhs.T mismatch: got {:?} want {want:?}",
        out[0]
    );
}

#[test]
fn sample_top_k_one_collapses_to_argmax() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("samp-k1");
    let x = g.input("x", Shape::new(&[2, 4], DType::F32));
    let y = g.add_node(
        Op::Sample {
            top_k: 1,
            top_p: 1.0,
            temperature: 1.0,
            seed: 42,
        },
        vec![x],
        Shape::new(&[2], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let xs = vec![
        1.0, 5.0, 2.0, 3.0, // argmax = 1
        9.0, 0.0, 0.0, 0.0,
    ]; // argmax = 0
    let r = exe.run(&[("x", &xs)]);
    assert_eq!(r[0], vec![1.0, 0.0]);
}

fn threefry2x32_20_ref(c_in: [u32; 2], k_in: [u32; 2]) -> [u32; 2] {
    fn rotl32(x: u32, n: u32) -> u32 {
        x.rotate_left(n)
    }
    let ks0 = k_in[0];
    let ks1 = k_in[1];
    let ks2 = ks0 ^ ks1 ^ 0x1BD11BDA;
    let mut x0 = c_in[0].wrapping_add(ks0);
    let mut x1 = c_in[1].wrapping_add(ks1);
    let r2x32: [u32; 8] = [13, 15, 26, 6, 17, 29, 16, 24];
    for round in 0..20 {
        x0 = x0.wrapping_add(x1);
        x1 = rotl32(x1, r2x32[round % 8]);
        x1 ^= x0;
        if (round + 1) % 4 == 0 {
            let inj = (round / 4 + 1) as u32;
            let ksx = match inj % 3 {
                0 => ks0,
                1 => ks1,
                _ => ks2,
            };
            let ksy = match (inj + 1) % 3 {
                0 => ks0,
                1 => ks1,
                _ => ks2,
            };
            x0 = x0.wrapping_add(ksx);
            x1 = x1.wrapping_add(ksy);
            x1 = x1.wrapping_add(inj);
        }
    }
    [x0, x1]
}

#[test]
fn threefry_reference_distributes_uniformly() {
    let mut buckets = [0u32; 8];
    for row in 0..64u32 {
        let r = threefry2x32_20_ref([row, 0], [0xC0FFEE, 0]);
        let u = r[0] as f64 / 4294967296.0;
        let bucket = (u * 8.0) as usize;
        buckets[bucket.min(7)] += 1;
    }
    let hit = buckets.iter().filter(|&&n| n > 0).count();
    assert!(
        hit >= 6,
        "Reference Threefry only hit {hit}/8 buckets — buckets={buckets:?}"
    );
}

#[test]
fn sample_leaves_its_logits_intact_for_other_consumers() {
    if common::no_device() {
        return;
    }
    let (b, v) = (4usize, 256usize);
    let xs: Vec<f32> = (0..b * v)
        .map(|i| ((i as f32) * 0.013).sin() * 0.5)
        .collect();
    let maxdiff = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    };
    let build = |with_sample: bool| -> Graph {
        let mut g = Graph::new("sample-shared");
        let logits = g.input("logits", Shape::new(&[b, v], DType::F32));
        let y = with_sample.then(|| {
            g.add_node(
                Op::Sample {
                    top_k: 0,
                    top_p: 1.0,
                    temperature: 1.0,
                    seed: 0x5EED,
                },
                vec![logits],
                Shape::new(&[b], DType::F32),
            )
        });
        let sm = g.softmax(logits, 1, Shape::new(&[b, v], DType::F32));
        let mut outs = vec![logits, sm];
        outs.extend(y);
        g.set_outputs(outs);
        g
    };
    let mut shared = WgpuExecutable::compile(build(true));
    let mut reference = WgpuExecutable::compile(build(false));
    let sh = shared.run(&[("logits", &xs)]);
    let rf = reference.run(&[("logits", &xs)]);
    assert!(
        close(&sh[0], &xs, 1e-5),
        "sample clobbered the logits it read: max|Δ| = {:e}",
        maxdiff(&sh[0], &xs),
    );
    assert!(
        close(&sh[1], &rf[1], 1e-5),
        "the other consumer of the logits saw changed values: max|Δ| = {:e}",
        maxdiff(&sh[1], &rf[1]),
    );
}

#[test]
fn attention_causal_mask_zeros_future_tokens() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("attn-causal");
    let q = g.input("q", Shape::new(&[1, 1, 2, 2], DType::F32));
    let k = g.input("k", Shape::new(&[1, 1, 2, 2], DType::F32));
    let v = g.input("v", Shape::new(&[1, 1, 2, 2], DType::F32));
    let y = g.add_node(
        Op::Attention {
            num_heads: 1,
            head_dim: 2,
            v_head_dim: None,
            mask_kind: MaskKind::Causal,
            score_scale: None,
            attn_logit_softcap: None,
            kv_pack: None,
        },
        vec![q, k, v],
        Shape::new(&[1, 1, 2, 2], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let qv = vec![1.0, 0.0, 0.0, 1.0];
    let kv = vec![1.0, 0.0, 0.0, 1.0];
    let vv = vec![1.0, 2.0, 3.0, 4.0];
    let r = exe.run(&[("q", &qv), ("k", &kv), ("v", &vv)]);
    let s = 1.0 / 2.0_f32.sqrt();
    let e0 = (0.0_f32 - s).exp();
    let e1 = 1.0_f32;
    let z = e0 + e1;
    let w0 = e0 / z;
    let w1 = e1 / z;
    let want = vec![1.0, 2.0, w0 * 1.0 + w1 * 3.0, w0 * 2.0 + w1 * 4.0];
    assert!(
        close(&r[0], &want, 1e-3),
        "Causal attention mismatch: got {:?} want {want:?}",
        r[0]
    );
}

#[test]
fn attention_sliding_window_limits_lookback() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("attn-sw");
    let q = g.input("q", Shape::new(&[1, 1, 2, 2], DType::F32));
    let k = g.input("k", Shape::new(&[1, 1, 2, 2], DType::F32));
    let v = g.input("v", Shape::new(&[1, 1, 2, 2], DType::F32));
    let y = g.add_node(
        Op::Attention {
            num_heads: 1,
            head_dim: 2,
            v_head_dim: None,
            mask_kind: MaskKind::SlidingWindow(0),
            score_scale: None,
            attn_logit_softcap: None,
            kv_pack: None,
        },
        vec![q, k, v],
        Shape::new(&[1, 1, 2, 2], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let qv = vec![1.0, 0.0, 0.0, 1.0];
    let kv = vec![1.0, 0.0, 0.0, 1.0];
    let vv = vec![1.0, 2.0, 3.0, 4.0];
    let r = exe.run(&[("q", &qv), ("k", &kv), ("v", &vv)]);
    assert!(
        close(&r[0], &vv, 1e-3),
        "SlidingWindow attention mismatch: got {:?} want {vv:?}",
        r[0]
    );
}

#[test]
fn grouped_matmul_routes_per_token_to_expert() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("gmm");
    let m = 2;
    let k = 2;
    let n = 2;
    let ne = 2;
    let x = g.input("x", Shape::new(&[m, k], DType::F32));
    let w = g.param("w", Shape::new(&[ne, k, n], DType::F32));
    let idx = g.input("idx", Shape::new(&[m], DType::F32));
    let y = g.add_node(
        Op::GroupedMatMul,
        vec![x, w, idx],
        Shape::new(&[m, n], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let wv = vec![
        1.0, 0.0, 0.0, 1.0, // expert 0
        2.0, 0.0, 0.0, 2.0, // expert 1
    ];
    exe.set_param("w", &wv);
    let xv = vec![3.0, 4.0, 5.0, 6.0];
    let idxv = vec![0.0, 1.0];
    let r = exe.run(&[("x", &xv), ("idx", &idxv)]);
    assert!(
        close(
            &r[0],
            &[
                3.0, 4.0, // token 0 @ expert 0
                10.0, 12.0
            ], // token 1 @ expert 1 (×2)
            1e-4
        ),
        "GroupedMatMul mismatch: got {:?}",
        r[0]
    );
}

#[test]
fn topk_picks_largest_three_indices() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("topk");
    let x = g.input("x", Shape::new(&[2, 5], DType::F32));
    let y = g.add_node(Op::TopK { k: 3 }, vec![x], Shape::new(&[2, 3], DType::F32));
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let xv = vec![
        5.0, 1.0, 4.0, 2.0, 3.0, // top 3: indices 0, 2, 4
        0.5, 9.0, 0.1, 7.0, 8.0,
    ]; // top 3: indices 1, 4, 3
    let r = exe.run(&[("x", &xv)]);
    assert_eq!(r[0], vec![0.0, 2.0, 4.0, 1.0, 4.0, 3.0]);
}

#[test]
fn batched_matmul_3d_by_3d_matches_per_batch_reference() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("bmm3");
    let l = g.input("l", Shape::new(&[2, 2, 3], DType::F32));
    let r = g.input("r", Shape::new(&[2, 3, 2], DType::F32));
    let y = g.matmul(l, r, Shape::new(&[2, 2, 2], DType::F32));
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let lv: Vec<f32> = (1..=12).map(|i| i as f32).collect();
    let rv: Vec<f32> = vec![
        0.1, 0.2, 0.3, 0.4, 0.5, 0.6, // batch 0
        1.0, 0.0, 0.0, 1.0, 1.0, 1.0, // batch 1 (different rhs)
    ];
    let r = exe.run(&[("l", &lv), ("r", &rv)]);
    let mut want = vec![0f32; 2 * 2 * 2];
    for bi in 0..2 {
        let l_slice = &lv[bi * 6..(bi + 1) * 6];
        let r_slice = &rv[bi * 6..(bi + 1) * 6];
        let y = matmul_ref(l_slice, r_slice, 2, 3, 2);
        want[bi * 4..(bi + 1) * 4].copy_from_slice(&y);
    }
    assert!(
        close(&r[0], &want, 1e-4),
        "batched 3D@3D mismatch: got {:?} want {want:?}",
        r[0]
    );
}

#[test]
fn batched_matmul_3d_by_2d_matches_per_row_reference() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("bmm");
    let x = g.input("x", Shape::new(&[2, 2, 3], DType::F32));
    let w = g.param("w", Shape::new(&[3, 2], DType::F32));
    let y = g.matmul(x, w, Shape::new(&[2, 2, 2], DType::F32));
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let xv: Vec<f32> = (1..=12).map(|i| i as f32).collect();
    let wv = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    exe.set_param("w", &wv);
    let r = exe.run(&[("x", &xv)]);
    let want = matmul_ref(&xv, &wv, 4, 3, 2);
    assert!(
        close(&r[0], &want, 1e-4),
        "batched matmul mismatch: got {:?} want {want:?}",
        r[0]
    );
}

#[test]
fn scatter_add_accumulates_into_destination() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("sa");
    let upd = g.input("upd", Shape::new(&[4, 2], DType::F32));
    let idx = g.input("idx", Shape::new(&[4], DType::F32));
    let y = g.add_node(
        Op::ScatterAdd { axis: 0 },
        vec![upd, idx],
        Shape::new(&[3, 2], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    let updv = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let idxv = vec![1.0, 0.0, 1.0, 2.0];
    let r = exe.run(&[("upd", &updv), ("idx", &idxv)]);
    let want = vec![
        3.0,
        4.0, // dst[0] = upd[1]
        1.0 + 5.0,
        2.0 + 6.0, // dst[1] = upd[0] + upd[2]
        7.0,
        8.0, // dst[2] = upd[3]
    ];
    assert!(
        close(&r[0], &want, 1e-4),
        "ScatterAdd mismatch: got {:?} want {want:?}",
        r[0]
    );
}

#[test]
fn region_relu_matches_atomic() {
    if common::no_device() {
        return;
    }
    use mahbot_rlx_ir::op::{ChainOperand, ChainStep};
    let mut g_reg = Graph::new("relu_region");
    let xr = g_reg.input("x", Shape::new(&[8], DType::F32));
    let chain = vec![ChainStep::Activation(
        Activation::Relu,
        ChainOperand::Input(0),
    )];
    let region = g_reg.add_node(
        Op::ElementwiseRegion {
            chain,
            num_inputs: 1,
            scalar_input_mask: 0,
            input_modulus: [0u32; 16],
            prologue: mahbot_rlx_ir::RegionPrologue::None,
            prologue_input: 0,
        },
        vec![xr],
        Shape::new(&[8], DType::F32),
    );
    g_reg.set_outputs(vec![region]);
    let xs = vec![-1.0f32, 0.0, 0.5, 1.0, -2.0, 3.0, -0.5, 2.5];
    let mut reg = WgpuExecutable::compile(g_reg);
    let got_reg = reg.run(&[("x", &xs)]).into_iter().next().unwrap();
    let want: Vec<f32> = xs.iter().map(|v| v.max(0.0)).collect();
    assert!(
        close(&got_reg, &want, 1e-5),
        "region mismatch: got {got_reg:?} want {want:?}"
    );
}

#[test]
fn matmul_2x3x2_matches_cpu_reference() {
    if common::no_device() {
        return;
    }
    let g = build_graph();
    let mut exe = WgpuExecutable::compile(g);
    let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let w = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    exe.set_param("w", &w);
    let outs = exe.run(&[("x", &x)]);
    assert_eq!(outs.len(), 1);
    let want = matmul_ref(&x, &w, 2, 3, 2);
    assert!(
        close(&outs[0], &want, 1e-4),
        "matmul mismatch: got {:?} want {want:?}",
        outs[0]
    );
}

#[test]
fn welch_peaks_gpu_matches_cpu_reference() {
    if common::no_device() {
        return;
    }
    let batch = 8usize;
    let n_fft = 256usize;
    let n_segments = 2usize;
    let k = 16usize;
    let seg_batch = batch * n_segments;
    let row_len = n_fft * 2;
    let mut spectrum = vec![0f32; seg_batch * row_len];
    for i in 0..spectrum.len() {
        spectrum[i] = ((i as f32) * 0.013).sin() * 0.5 + 0.01 * (i as f32).cos();
    }
    let mut g = Graph::new("welch_peaks");
    let spec_in = g.input("spec", Shape::new(&[seg_batch, row_len], DType::F32));
    let peaks = g.welch_peaks(spec_in, k, n_segments);
    g.set_outputs(vec![peaks]);
    let mut exe = WgpuExecutable::compile(g);
    let gpu_out = exe.run(&[("spec", &spectrum)]).remove(0);
    let mut ref_out = vec![0f32; batch * k * 2];
    mahbot_rlx_ir::audio::welch_peaks_block_f32(
        &spectrum,
        batch,
        n_fft,
        n_segments,
        k,
        &mut ref_out,
    );
    assert!(
        close(&gpu_out, &ref_out, 1e-4),
        "welch_peaks_gpu mismatch max={:.3e}",
        gpu_out
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max)
    );
}
