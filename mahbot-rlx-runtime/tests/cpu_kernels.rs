// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "cpu")]

use mahbot_rlx_ir::op::BinaryOp;
use mahbot_rlx_ir::{DType, Graph, GraphExt, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};

mod common;

const F: DType = DType::F32;

fn transpose_reference(input: &[f32], dims: &[usize]) -> Vec<f32> {
    let rank = dims.len();
    let (d_o, d_i) = (dims[rank - 2], dims[rank - 1]);
    let plane = d_o * d_i;
    let batches: usize = dims[..rank - 2].iter().product();
    let mut out = vec![0f32; input.len()];
    for b in 0..batches {
        for o in 0..d_o {
            for i in 0..d_i {
                out[b * plane + i * d_o + o] = input[b * plane + o * d_i + i];
            }
        }
    }
    out
}

fn run_transpose(dims: &[usize], data: &[f32]) -> Vec<f32> {
    let rank = dims.len();
    let mut perm: Vec<usize> = (0..rank).collect();
    perm.swap(rank - 2, rank - 1);
    let out_dims: Vec<usize> = perm.iter().map(|&p| dims[p]).collect();
    let mut g = Graph::new("batched_transpose");
    let x = g.input("x", Shape::new(dims, F));
    let y = g.add_node(Op::Transpose { perm }, vec![x], Shape::new(&out_dims, F));
    g.set_outputs(vec![y]);
    Session::new(Device::Cpu)
        .compile(g)
        .run(&[("x", data)])
        .remove(0)
}

fn ramp(n: usize) -> Vec<f32> {
    (0..n).map(|i| i as f32 * 0.5 - 3.0).collect()
}

#[test]
fn a_last_two_axis_swap_matches_the_definition() {
    let cases: &[&[usize]] = &[
        &[8, 64, 32],
        &[1, 33, 33],
        &[3, 16, 16],
        &[2, 7, 45],
        &[2, 45, 7],
        &[2, 3, 17, 9],
        &[2, 2, 2, 5, 6],
        &[4, 1, 10],
        &[4, 10, 1],
    ];
    for dims in cases {
        let data = ramp(dims.iter().product());
        let got = run_transpose(dims, &data);
        assert_eq!(got, transpose_reference(&data, dims), "{dims:?}");
    }
    for dims in [vec![5, 12, 7], vec![2, 3, 40, 9]] {
        let data = ramp(dims.iter().product());
        let once = run_transpose(&dims, &data);
        let mut swapped = dims.clone();
        swapped.swap(dims.len() - 2, dims.len() - 1);
        assert_eq!(run_transpose(&swapped, &once), data, "{dims:?}");
    }
}

const VOCAB: usize = 512;
const HIDDEN: usize = 256;

fn shared_model(seq: usize) -> Graph {
    let f = |d: &[usize]| Shape::new(d, F);
    let mut g = Graph::new("cpu_shared_weights");
    let ids = g.input("ids", f(&[seq]));
    let embed = g.param("embed", f(&[VOCAB, HIDDEN]));
    let w_flat = g.param("w_flat", f(&[HIDDEN * HIDDEN]));
    let w2 = g.param("w2", f(&[HIDDEN, HIDDEN]));
    let bias = g.param("bias", f(&[HIDDEN]));
    let x = g.add_node(Op::Gather { axis: 0 }, vec![embed, ids], f(&[seq, HIDDEN]));
    let w = g.add_node(
        Op::Reshape {
            new_shape: vec![HIDDEN as i64, HIDDEN as i64],
        },
        vec![w_flat],
        f(&[HIDDEN, HIDDEN]),
    );
    let h = g.add_node(Op::MatMul, vec![x, w], f(&[seq, HIDDEN]));
    let w2t = g.add_node(
        Op::Transpose { perm: vec![1, 0] },
        vec![w2],
        f(&[HIDDEN, HIDDEN]),
    );
    let y = g.add_node(Op::MatMul, vec![h, w2t], f(&[seq, HIDDEN]));
    let out = g.add_node(Op::Binary(BinaryOp::Add), vec![y, bias], f(&[seq, HIDDEN]));
    g.set_outputs(vec![out]);
    g
}

fn values(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 31 + salt * 17) % 97) as f32 - 48.0) / 97.0)
        .collect()
}

#[test]
fn shared_cpu_weights_match_private_ones() {
    let params = [
        ("embed", values(VOCAB * HIDDEN, 1)),
        ("w_flat", values(HIDDEN * HIDDEN, 2)),
        ("w2", values(HIDDEN * HIDDEN, 3)),
        ("bias", values(HIDDEN, 4)),
    ];
    let run = |c: &mut mahbot_rlx_runtime::CompiledGraph, seq: usize| {
        let ids: Vec<f32> = (0..seq).map(|i| ((i * 97 + 5) % VOCAB) as f32).collect();
        c.run(&[("ids", &ids)]).pop().unwrap()
    };
    let mut shared = Vec::new();
    for (i, seq) in [3usize, 5].into_iter().enumerate() {
        let mut c = mahbot_rlx_runtime::with_param_sharing_scope("cpu-shared-weights-test", || {
            Session::new(Device::Cpu).compile(shared_model(seq))
        });
        for (name, data) in &params {
            let present = c.param_already_set(name);
            assert_eq!(present, i > 0, "seq {seq}: param_already_set({name})");
            if !present {
                c.set_param(name, data);
            }
        }
        shared.push((seq, c));
    }
    for (seq, c) in &mut shared {
        let mut private = Session::new(Device::Cpu).compile(shared_model(*seq));
        for (name, data) in &params {
            private.set_param(name, data);
        }
        let want = run(&mut private, *seq);
        assert_eq!(run(c, *seq), want, "seq {seq}: shared weights differ");
    }
    let (seq, c) = &mut shared[0];
    let mut private = Session::new(Device::Cpu).compile(shared_model(*seq));
    for (name, data) in &params {
        private.set_param(name, data);
    }
    assert_eq!(run(c, *seq), run(&mut private, *seq));
}

fn round(w: &[f32], dt: DType) -> Vec<f32> {
    let bytes = mahbot_rlx_runtime::backend::narrow_f32_to_bytes(w, dt);
    mahbot_rlx_runtime::backend::widen_bytes_to_f32(&bytes, dt)
}

fn half_run(dt: DType, w1: &[f32], w2: &[f32], x: &[f32]) -> Vec<f32> {
    let mut g = Graph::new("mlp");
    let xi = g.input("x", Shape::new(&[3, 16], F));
    let a = g.param("w1", Shape::new(&[16, 8], dt));
    let b = g.param("w2", Shape::new(&[8, 4], dt));
    let h = g.mm(xi, a);
    let h = g.relu(h);
    let y = g.mm(h, b);
    g.set_outputs(vec![y]);
    let mut c = Session::new(Device::Cpu).compile(g);
    c.set_param_typed(
        "w1",
        &mahbot_rlx_runtime::backend::narrow_f32_to_bytes(w1, dt),
        dt,
    );
    c.set_param_typed(
        "w2",
        &mahbot_rlx_runtime::backend::narrow_f32_to_bytes(w2, dt),
        dt,
    );
    c.run(&[("x", x)]).remove(0)
}

#[test]
fn half_weights_compute_the_f32_product_of_their_values() {
    let w1: Vec<f32> = (0..128)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 61.0)
        .collect();
    let w2: Vec<f32> = (0..32)
        .map(|i| ((i * 13 % 29) as f32 - 14.0) / 17.0)
        .collect();
    let x: Vec<f32> = (0..48)
        .map(|i| ((i * 7 % 23) as f32 - 11.0) / 9.0)
        .collect();
    for dt in [DType::F16, DType::BF16] {
        let want = half_run(DType::F32, &round(&w1, dt), &round(&w2, dt), &x);
        let diff = half_run(dt, &w1, &w2, &x)
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(diff < 1e-5, "{dt:?}: {diff}");
    }

    let gather = |dt: DType, idx_dtype: DType, table: &[f32], ids: &[f32]| -> Vec<f32> {
        let mut g = Graph::new("embed");
        let ii = g.input("ids", Shape::new(&[ids.len()], idx_dtype));
        let t = g.param("table", Shape::new(&[10, 6], dt));
        let rows = g.gather(t, ii, 0, Shape::new(&[ids.len(), 6], dt));
        let out = if dt == F {
            rows
        } else {
            g.add_node(
                Op::Cast { to: F },
                vec![rows],
                Shape::new(&[ids.len(), 6], F),
            )
        };
        g.set_outputs(vec![out]);
        let mut c = Session::new(Device::Cpu).compile(g);
        c.set_param_typed(
            "table",
            &mahbot_rlx_runtime::backend::narrow_f32_to_bytes(table, dt),
            dt,
        );
        c.run(&[("ids", ids)]).remove(0)
    };
    let table: Vec<f32> = (0..60)
        .map(|i| ((i * 31 % 47) as f32 - 23.0) / 7.0)
        .collect();
    let ids = [3.0, 0.0, 9.0, 3.0];
    for dt in [DType::F16, DType::BF16] {
        for idx in [DType::I32, DType::I64] {
            let want = gather(DType::F32, idx, &round(&table, dt), &ids);
            assert_eq!(gather(dt, idx, &table, &ids), want, "{dt:?} ids {idx:?}");
        }
    }
}

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

#[test]
fn narrow_dtype_params_concatenate_exactly() {
    let (k, n1, n2) = (4usize, 3usize, 5usize);
    let a: Vec<f32> = (0..k * n1).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..k * n2).map(|i| 100.0 + i as f32).collect();
    let mut g = Graph::new("concat_bf16");
    let pa = g.param("a", Shape::new(&[k, n1], DType::BF16));
    let pb = g.param("b", Shape::new(&[k, n2], DType::BF16));
    let c = g.add_node(
        Op::Concat { axis: 1 },
        vec![pa, pb],
        Shape::new(&[k, n1 + n2], DType::BF16),
    );
    let f = g.add_node(Op::Cast { to: F }, vec![c], Shape::new(&[k, n1 + n2], F));
    g.set_outputs(vec![f]);
    let mut cg = Session::new(Device::Cpu).compile(g);
    cg.set_param_typed("a", &bf16_bytes(&a), DType::BF16);
    cg.set_param_typed("b", &bf16_bytes(&b), DType::BF16);
    let got = cg.run(&[]).remove(0);
    let want: Vec<f32> = (0..k)
        .flat_map(|r| {
            a[r * n1..(r + 1) * n1]
                .iter()
                .chain(&b[r * n2..(r + 1) * n2])
                .copied()
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(got, want);

    let mut g = Graph::new("concat_u8");
    let pa = g.param("a", Shape::new(&[2, 3], DType::U8));
    let pb = g.param("b", Shape::new(&[2, 5], DType::U8));
    let c = g.add_node(
        Op::Concat { axis: 1 },
        vec![pa, pb],
        Shape::new(&[2, 8], DType::U8),
    );
    let f = g.add_node(Op::Cast { to: F }, vec![c], Shape::new(&[2, 8], F));
    g.set_outputs(vec![f]);
    let mut cg = Session::new(Device::Cpu).compile(g);
    cg.set_param_typed("a", &[0, 1, 2, 3, 4, 5], DType::U8);
    cg.set_param_typed("b", &[10, 11, 12, 13, 14, 15, 16, 17, 18, 19], DType::U8);
    assert_eq!(
        cg.run(&[]).remove(0),
        vec![
            0., 1., 2., 10., 11., 12., 13., 14., 3., 4., 5., 15., 16., 17., 18., 19.
        ]
    );
}

#[test]
fn shared_input_bf16_matmuls_match_f32() {
    let (m, k, n) = (2usize, 64usize, 96usize);
    let x: Vec<f32> = (0..m * k)
        .map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.1)
        .collect();
    let w = |seed: usize| -> Vec<f32> {
        (0..k * n)
            .map(|i| {
                f32::from_bits(
                    ((((i * 5 + seed) % 17) as f32 - 8.0) * 0.05).to_bits() & 0xffff_0000,
                )
            })
            .collect()
    };
    let (w1, w2) = (w(0), w(3));
    let run = |dt: DType| {
        let mut g = Graph::new("shared_input");
        let xi = g.input("x", Shape::new(&[m, k], F));
        let p1 = g.param("w1", Shape::new(&[k, n], dt));
        let p2 = g.param("w2", Shape::new(&[k, n], dt));
        let a = g.matmul(xi, p1, Shape::new(&[m, n], F));
        let b = g.matmul(xi, p2, Shape::new(&[m, n], F));
        let y = g.add(a, b);
        g.set_outputs(vec![y]);
        let mut cg = Session::new(Device::Cpu).compile(g);
        if dt == DType::BF16 {
            cg.set_param_typed("w1", &bf16_bytes(&w1), dt);
            cg.set_param_typed("w2", &bf16_bytes(&w2), dt);
        } else {
            cg.set_param("w1", &w1);
            cg.set_param("w2", &w2);
        }
        cg.run(&[("x", &x)]).remove(0)
    };
    let (f, h) = (run(DType::F32), run(DType::BF16));
    let err = f
        .iter()
        .zip(&h)
        .fold(0f32, |e, (a, b)| e.max((a - b).abs()));
    assert!(
        err < 1e-4,
        "bf16 shared-input matmuls differ from f32 by {err}"
    );
}
