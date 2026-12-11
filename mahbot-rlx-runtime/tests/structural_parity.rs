// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "cpu")]

use mahbot_rlx_ir::compose::{parallel, sequential};
use mahbot_rlx_ir::infer::GraphExt as _;
use mahbot_rlx_ir::op::{Activation, BinaryOp};
use mahbot_rlx_ir::{DType, Graph, NodeId, Op, OpKind, Shape, Splice};
use mahbot_rlx_runtime::{Device, Session};
use std::collections::HashMap;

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

const B: usize = 2;
const D: usize = 8;

fn f32s(dims: &[usize]) -> Shape {
    Shape::new(dims, F)
}

fn dense() -> Graph {
    let mut g = Graph::new("dense");
    let x = g.input("x", f32s(&[B, D]));
    let w = g.param("w", f32s(&[D, D]));
    let b = g.param("b", f32s(&[D]));
    let mm = g.matmul(x, w, f32s(&[B, D]));
    let y = g.add(mm, b);
    let y = g.tanh(y);
    g.set_outputs(vec![y]);
    g
}

fn model() -> Graph {
    let mut g = Graph::new("model");
    let mut h = None;
    for l in 0..3 {
        let mut splice = Splice::new().prefix(format!("l{l}."));
        if let Some(h) = h {
            splice = splice.bind("x", h);
        }
        h = Some(g.splice(&dense(), &splice).unwrap().outputs[0]);
    }
    let x = g.input_id("l0.x").unwrap();
    let side = g.exp(x);
    g.set_outputs(vec![h.unwrap(), side]);
    g
}

fn compose_values(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| (((i as u32).wrapping_mul(2654435761) ^ seed) % 1000) as f32 / 1000.0 - 0.5)
        .collect()
}

fn compose_feeds() -> HashMap<String, Vec<f32>> {
    let mut f = HashMap::new();
    for l in 0..3u32 {
        f.insert(format!("l{l}.w"), compose_values(D * D, 11 + l));
        f.insert(format!("l{l}.b"), compose_values(D, 23 + l));
    }
    f.insert("w".into(), compose_values(D * D, 11));
    f.insert("b".into(), compose_values(D, 23));
    f.insert("l0.x".into(), compose_values(B * D, 5));
    f.insert("x".into(), compose_values(B * D, 5));
    f
}

fn compose_run(g: &Graph, feeds: &HashMap<String, Vec<f32>>) -> Vec<Vec<f32>> {
    let mut inputs = Vec::new();
    let mut params = Vec::new();
    for n in g.nodes() {
        match &n.op {
            Op::Input { name } => inputs.push(name.clone()),
            Op::Param { name } => params.push(name.clone()),
            _ => {}
        }
    }
    let mut c = Session::new(Device::Cpu).compile(g.clone());
    for p in &params {
        c.set_param(p, &feeds[p]);
    }
    let named: Vec<(&str, &[f32])> = inputs
        .iter()
        .map(|n| (n.as_str(), feeds[n].as_slice()))
        .collect();
    c.run(&named)
}

fn compose_close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= 1e-5, "[{i}] {x} vs {y}");
    }
}

#[test]
fn composed_graphs_compute_what_the_originals_do() {
    let _gpu = common::serialize_gpu();
    let f = compose_feeds();

    let chained = sequential("two", &[&dense(), &dense()]).unwrap();
    let out = compose_run(&chained, &f);
    let first = compose_run(&dense(), &f);
    let mut f2 = f.clone();
    f2.insert("x".into(), first[0].clone());
    compose_close(&out[0], &compose_run(&dense(), &f2)[0]);

    let mut ex = Graph::new("exp");
    let x = ex.input("x", f32s(&[B, D]));
    let y = ex.exp(x);
    ex.set_outputs(vec![y]);
    let both = parallel("both", &[&dense(), &ex]).unwrap();
    let out = compose_run(&both, &f);
    compose_close(&out[0], &compose_run(&dense(), &f)[0]);
    compose_close(&out[1], &compose_run(&ex, &f)[0]);

    let g = model();
    let whole = compose_run(&g, &f);
    let n = g.len();
    let p = g.partition(3, |id| (id.0 as usize * 3 / n).min(2)).unwrap();
    let mut env = f.clone();
    let mut part_outs = Vec::new();
    for part in &p.parts {
        let outs = compose_run(&part.graph, &env);
        for (name, v) in part.exports.iter().zip(&outs) {
            env.insert(name.clone(), v.clone());
        }
        part_outs.push(outs);
    }
    for (k, &(pi, j)) in p.outputs.iter().enumerate() {
        compose_close(&part_outs[pi][j], &whole[k]);
    }
    for (a, b) in compose_run(&p.merge().unwrap(), &f).iter().zip(&whole) {
        compose_close(a, b);
    }

    let cut = g
        .nodes()
        .iter()
        .filter(|n| matches!(n.op, Op::MatMul))
        .nth(1)
        .unwrap()
        .inputs[0];
    let sp = g.split_at(&[cut]).unwrap();
    let head = compose_run(&sp.parts[0].graph, &f);
    let mut env = f.clone();
    for (name, v) in sp.parts[0].exports.iter().zip(&head) {
        env.insert(name.clone(), v.clone());
    }
    let tail = compose_run(&sp.parts[1].graph, &env);
    let parts = [head, tail];
    for (k, &(pi, j)) in sp.outputs.iter().enumerate() {
        compose_close(&parts[pi][j], &whole[k]);
    }

    let comps = g.components().unwrap();
    assert_eq!(comps.parts.len(), 2);
    let outs: Vec<_> = comps
        .parts
        .iter()
        .map(|p| compose_run(&p.graph, &f))
        .collect();
    for (k, &(pi, j)) in comps.outputs.iter().enumerate() {
        compose_close(&outs[pi][j], &whole[k]);
    }
    for (a, b) in compose_run(&comps.merge().unwrap(), &f).iter().zip(&whole) {
        compose_close(a, b);
    }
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
