// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "cpu")]

use mahbot_rlx_ir::infer::GraphExt as _;
use mahbot_rlx_ir::op::{Activation, BinaryOp};
use mahbot_rlx_ir::{DType, Graph, NodeId, Op, OpKind, Shape};
use mahbot_rlx_runtime::{Device, Session};

mod common;

const F: DType = DType::F32;

fn structural_run(kind: &str, dims: &[usize], x: &[f32], device: Device) -> Vec<f32> {
    let mut g = Graph::new("structural");
    let inp = g.input("x", Shape::new(dims, F));
    let y = match kind {
        "clamp" => g.clamp_(inp, -1.0, 2.5),
        "tile" => g.tile_(inp, vec![2, 2]),
        _ => g.trilu_(inp, true, 0),
    };
    g.set_outputs(vec![y]);
    Session::new(device).compile(g).run(&[("x", x)]).remove(0)
}

fn tile_ref(dims: &[usize], reps: &[usize], x: &[f32]) -> Vec<f32> {
    let rank = dims.len();
    let out_dims: Vec<usize> = (0..rank).map(|i| dims[i] * reps[i]).collect();
    let stride = |d: &[usize]| {
        let mut s = vec![1usize; rank];
        for i in (0..rank.saturating_sub(1)).rev() {
            s[i] = s[i + 1] * d[i + 1];
        }
        s
    };
    let ins = stride(dims);
    let outs = stride(&out_dims);
    let total: usize = out_dims.iter().product();
    let mut out = vec![0f32; total];
    for (o, slot) in out.iter_mut().enumerate() {
        let mut rem = o;
        let mut inflat = 0usize;
        for ax in 0..rank {
            let c = rem / outs[ax];
            rem %= outs[ax];
            inflat += (c % dims[ax]) * ins[ax];
        }
        *slot = x[inflat];
    }
    out
}

fn trilu_ref(dims: &[usize], upper: bool, x: &[f32]) -> Vec<f32> {
    let rank = dims.len();
    let (rows, cols) = (dims[rank - 2], dims[rank - 1]);
    let mut out = x.to_vec();
    for p in 0..dims[..rank - 2].iter().product::<usize>().max(1) {
        for r in 0..rows {
            for c in 0..cols {
                let keep = if upper { c >= r } else { c <= r };
                if !keep {
                    out[p * rows * cols + r * cols + c] = 0.0;
                }
            }
        }
    }
    out
}

#[cfg(feature = "gpu")]
fn expand(g: &mut Graph, x: NodeId, dims: &[usize]) -> NodeId {
    g.add_node(
        Op::Expand {
            target_shape: dims.iter().map(|&d| d as i64).collect(),
        },
        vec![x],
        Shape::new(dims, F),
    )
}

#[cfg(feature = "gpu")]
fn fill(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32 + 1.0) * seed).sin() * 1.7)
        .collect()
}

#[test]
fn clamp_tile_and_trilu_match_their_reference() {
    let _gpu = common::serialize_gpu();
    let cx = [-3.0f32, -0.5, 0.0, 1.2, 4.0, 2.0, -1.0, 3.5];
    let want: Vec<f32> = cx.iter().map(|v| v.clamp(-1.0, 2.5)).collect();
    assert_eq!(structural_run("clamp", &[8], &cx, Device::Cpu), want);

    let (td, tx) = ([2usize, 3], (1..=6).map(|i| i as f32).collect::<Vec<f32>>());
    assert_eq!(
        structural_run("tile", &td, &tx, Device::Cpu),
        tile_ref(&td, &[2, 2], &tx)
    );

    let (hd, hx) = (
        [4usize, 4],
        (1..=16).map(|i| i as f32).collect::<Vec<f32>>(),
    );
    assert_eq!(
        structural_run("trilu", &hd, &hx, Device::Cpu),
        trilu_ref(&hd, true, &hx)
    );

    #[cfg(feature = "gpu")]
    if !common::skip_unless(Device::Gpu) {
        assert_eq!(
            structural_run("clamp", &[8], &cx, Device::Gpu),
            structural_run("clamp", &[8], &cx, Device::Cpu)
        );
        assert_eq!(
            structural_run("tile", &td, &tx, Device::Gpu),
            structural_run("tile", &td, &tx, Device::Cpu)
        );
        assert_eq!(
            structural_run("trilu", &hd, &hx, Device::Gpu),
            structural_run("trilu", &hd, &hx, Device::Cpu)
        );
    }
}

fn t(g: &mut Graph, x: NodeId, perm: &[usize]) -> NodeId {
    let dims = g.node(x).shape.dims().to_vec();
    let nd: Vec<_> = perm.iter().map(|&p| dims[p]).collect();
    g.add_node(
        Op::Transpose {
            perm: perm.to_vec(),
        },
        vec![x],
        Shape::from_dims(&nd, F),
    )
}

fn island() -> Graph {
    let mut g = Graph::new("island");
    let x = g.input("x", Shape::new(&[1, 3, 4, 5], F));
    let y = g.input("y", Shape::new(&[1, 3, 4, 5], F));
    let mut h = x;
    for _ in 0..2 {
        let a = t(&mut g, h, &[0, 2, 3, 1]);
        let b = t(&mut g, y, &[0, 2, 3, 1]);
        let s = g.node(a).shape.clone();
        let r = g.add_node(Op::Activation(Activation::Relu), vec![a], s.clone());
        let two = g.add_node(
            Op::Constant {
                data: 2f32.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[], F),
        );
        let m = g.binary(BinaryOp::Mul, r, two, s.clone());
        let p = g.binary(BinaryOp::Add, m, b, s);
        h = t(&mut g, p, &[0, 3, 1, 2]);
    }
    let c_data: Vec<u8> = (0..60)
        .flat_map(|i| (i as f32 * 0.1).to_le_bytes())
        .collect();
    let c = g.add_node(
        Op::Constant { data: c_data },
        vec![],
        Shape::new(&[1, 4, 5, 3], F),
    );
    let ct = t(&mut g, c, &[0, 3, 1, 2]);
    let out = g.binary(BinaryOp::Sub, h, ct, Shape::new(&[1, 3, 4, 5], F));
    let c1 = t(&mut g, out, &[0, 2, 1, 3]);
    let c2 = t(&mut g, c1, &[0, 1, 3, 2]);
    g.set_outputs(vec![out, c2]);
    g
}

fn island_feeds() -> (Vec<f32>, Vec<f32>) {
    (
        (0..60).map(|i| (i as f32 * 0.37).sin()).collect(),
        (0..60).map(|i| (i as f32 * 0.11).cos()).collect(),
    )
}

#[test]
fn simplify_transposes_removes_movement_and_keeps_the_values() {
    use mahbot_rlx_compile::SimplifyTransposes;
    use mahbot_rlx_fusion::pass::Pass;
    let _gpu = common::serialize_gpu();
    let (x, y) = island_feeds();
    let g = island();
    let before = g
        .nodes()
        .iter()
        .filter(|n| n.op.kind() == OpKind::Transpose)
        .count();
    let simplified = SimplifyTransposes.run(g.clone());
    let after = simplified
        .nodes()
        .iter()
        .filter(|n| n.op.kind() == OpKind::Transpose)
        .count();
    assert_eq!(before, 9);
    assert_eq!(after, 1, "only the composed chain should remain");
    let run = |graph: Graph| {
        Session::new(Device::Cpu)
            .compile(graph)
            .run(&[("x", &x), ("y", &y)])
    };
    assert_eq!(run(g), run(simplified));

    for dev in mahbot_rlx_runtime::device_ext::available_devices() {
        let on = mahbot_rlx_runtime::CompileOptions {
            simplify_transposes: true,
            ..Default::default()
        };
        let run = |opts: &mahbot_rlx_runtime::CompileOptions| {
            Session::new(dev)
                .compile_with(island(), opts)
                .run(&[("x", &x), ("y", &y)])
        };
        let a = run(&mahbot_rlx_runtime::CompileOptions::default());
        let b = run(&on);
        for (p, q) in a.iter().zip(&b) {
            let d = p
                .iter()
                .zip(q)
                .map(|(u, v)| (u - v).abs())
                .fold(0f32, f32::max);
            assert!(d <= 1e-6, "{dev:?}: option changed the result by {d}");
        }
    }
}

#[test]
fn a_folded_transposes_input_lives_until_the_matmul() {
    let (k, t, n) = (9usize, 5usize, 16usize);
    let a: Vec<f32> = (0..k * t)
        .map(|i| ((i * 7 % 13) as f32) * 0.3 + 0.1)
        .collect();
    let p: Vec<f32> = (0..k * t)
        .map(|i| ((i * 5 % 11) as f32) * 0.7 - 3.0)
        .collect();
    let wa: Vec<f32> = (0..k * n).map(|i| ((i * 3 % 7) as f32) - 3.0).collect();
    let wp: Vec<f32> = (0..k * n).map(|i| ((i * 5 % 9) as f32) - 4.0).collect();
    let mut g = Graph::new("two_branches");
    let ai = g.input("a", Shape::new(&[k, t], F));
    let pi = g.input("p", Shape::new(&[k, t], F));
    let wai = g.input("wa", Shape::new(&[k, n], F));
    let wpi = g.input("wp", Shape::new(&[k, n], F));
    let x = g.mul(ai, ai);
    let y = g.mul(pi, pi);
    let x = g.transpose_(x, vec![1, 0]);
    let y = g.transpose_(y, vec![1, 0]);
    let x = g.mm(x, wai);
    let y = g.mm(y, wpi);
    g.set_outputs(vec![x, y]);
    let mut c = Session::new(Device::Cpu).compile(g);
    c.finalize_params();
    let out = c.run(&[("a", &a), ("p", &p), ("wa", &wa), ("wp", &wp)]);
    let mut worst = 0f32;
    for j in 0..t {
        for m in 0..n {
            let xs: f32 = (0..k)
                .map(|r| a[r * t + j] * a[r * t + j] * wa[r * n + m])
                .sum();
            let ys: f32 = (0..k)
                .map(|r| p[r * t + j] * p[r * t + j] * wp[r * n + m])
                .sum();
            worst = worst
                .max((out[0][j * n + m] - xs).abs())
                .max((out[1][j * n + m] - ys).abs());
        }
    }
    assert!(worst < 1e-4, "off by {worst}");
}

#[test]
#[cfg(feature = "gpu")]
fn expand_folding_matches_cpu_bit_for_bit() {
    let Some(_gpu) = common::serialize_gpu() else {
        return;
    };
    if common::skip_unless(Device::Gpu) {
        return;
    }
    let same_bits = |what: &str, build: &dyn Fn() -> Graph, inputs: &[(&str, Vec<f32>)]| {
        let borrowed: Vec<(&str, &[f32])> =
            inputs.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let run = |d: Device| Session::new(d).compile(build()).run(&borrowed);
        let (gpu, cpu) = (run(Device::Gpu), run(Device::Cpu));
        assert_eq!(gpu.len(), cpu.len(), "{what}: output count");
        for (o, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
            for (i, (a, b)) in g.iter().zip(c).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{what}: output {o} element {i} — wgpu {a} vs cpu {b}"
                );
            }
        }
    };

    let full = [4, 8, 3, 33];
    same_bits(
        "bn affine",
        &|| {
            let mut g = Graph::new("bn_affine");
            let x = g.input("x", Shape::new(&full, F));
            let gamma = g.input("gamma", Shape::new(&[1, 8, 1, 1], F));
            let beta = g.input("beta", Shape::new(&[1, 8, 1, 1], F));
            let ge = expand(&mut g, gamma, &full);
            let be = expand(&mut g, beta, &full);
            let y = g.binary(BinaryOp::Mul, x, ge, Shape::new(&full, F));
            let y = g.binary(BinaryOp::Add, be, y, Shape::new(&full, F));
            g.set_outputs(vec![y]);
            g
        },
        &[
            ("x", fill(4 * 8 * 3 * 33, 0.37)),
            ("gamma", fill(8, 1.3)),
            ("beta", fill(8, 2.9)),
        ],
    );

    for as_output in [false, true] {
        let dims = [2, 5, 7];
        same_bits(
            if as_output {
                "expand is an output"
            } else {
                "expand read by relu"
            },
            &|| {
                let mut g = Graph::new("shared_expand");
                let x = g.input("x", Shape::new(&dims, F));
                let b = g.input("b", Shape::new(&[5, 1], F));
                let be = expand(&mut g, b, &dims);
                let y = g.binary(BinaryOp::Sub, x, be, Shape::new(&dims, F));
                let other = if as_output {
                    be
                } else {
                    g.activation(Activation::Relu, be, Shape::new(&dims, F))
                };
                g.set_outputs(vec![y, other]);
                g
            },
            &[("x", fill(70, 0.5)), ("b", fill(5, 3.1))],
        );
    }

    let dims = [2, 3, 4, 5];
    same_bits(
        "non-contiguous",
        &|| {
            let mut g = Graph::new("noncontig");
            let x = g.input("x", Shape::new(&dims, F));
            let m = g.input("m", Shape::new(&[2, 1, 4, 5], F));
            let me = expand(&mut g, m, &dims);
            let y = g.binary(BinaryOp::Div, x, me, Shape::new(&dims, F));
            g.set_outputs(vec![y]);
            g
        },
        &[("x", fill(120, 0.29)), ("m", fill(40, 0.83))],
    );
}
