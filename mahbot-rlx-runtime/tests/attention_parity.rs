// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "cpu")]

use mahbot_rlx_ir::op::{MaskKind, Op};
use mahbot_rlx_ir::{DType, Graph, GraphExt, Shape};
use mahbot_rlx_runtime::{Device, Session};

mod common;

const F: DType = DType::F32;

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

fn attention_op(nh: usize, dh: usize) -> Op {
    Op::Attention {
        num_heads: nh,
        head_dim: dh,
        v_head_dim: None,
        mask_kind: MaskKind::None,
        score_scale: None,
        attn_logit_softcap: None,
        kv_pack: None,
    }
}

#[test]
#[cfg(feature = "gpu")]
fn bshd_rank4_attention_matches_cpu() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless_available(Device::Gpu, "wgpu") {
        return;
    }
    let (b, s, nh, dh) = (1usize, 191usize, 8usize, 25usize);
    let n = b * s * nh * dh;
    let q: Vec<f32> = (0..n).map(|i| (i as f32 * 0.07).sin() * 0.5).collect();
    let k: Vec<f32> = (0..n).map(|i| (i as f32 * 0.11).cos() * 0.3).collect();
    let v: Vec<f32> = (0..n).map(|i| (i as f32 * 0.03) % 1.0 - 0.5).collect();
    let run = |device: Device| {
        let mut g = Graph::new("bshd_attn");
        let qi = g.input("q", Shape::new(&[b, s, nh, dh], F));
        let ki = g.input("k", Shape::new(&[b, s, nh, dh], F));
        let vi = g.input("v", Shape::new(&[b, s, nh, dh], F));
        let out = g.add_node(
            attention_op(nh, dh),
            vec![qi, ki, vi],
            Shape::new(&[b, s, nh, dh], F),
        );
        g.set_outputs(vec![out]);
        Session::new(device)
            .compile(g)
            .run(&[("q", &q), ("k", &k), ("v", &v)])
            .remove(0)
    };
    let (cpu, gpu) = (run(Device::Cpu), run(Device::Gpu));
    assert_eq!(cpu.len(), b * s * nh * dh);
    let err = max_abs(&cpu, &gpu);
    assert!(err < 1e-4, "BSHD rank-4 attention parity failed: {err:.3e}");
}

const B: usize = 2;
const H: usize = 2;
const S: usize = 4;
const DH: usize = 8;

fn mask_graph(mask_dims: &[usize]) -> Graph {
    let mut g = Graph::new("attn_mask");
    let q = g.input("q", Shape::new(&[B, H, S, DH], F));
    let k = g.input("k", Shape::new(&[B, H, S, DH], F));
    let v = g.input("v", Shape::new(&[B, H, S, DH], F));
    let m = g.input("m", Shape::new(mask_dims, F));
    let o = g.attention(q, k, v, m, H, DH, Shape::new(&[B, H, S, DH], F));
    g.set_outputs(vec![o]);
    g
}

fn mask_reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    keep: &dyn Fn(usize, usize) -> bool,
) -> Vec<f32> {
    let scale = 1.0 / (DH as f32).sqrt();
    let mut out = vec![0.0f32; B * H * S * DH];
    for b in 0..B {
        for h in 0..H {
            let base = (b * H + h) * S * DH;
            for i in 0..S {
                let mut sc = [0.0f32; S];
                for (j, s) in sc.iter_mut().enumerate() {
                    let dot: f32 = (0..DH)
                        .map(|d| q[base + i * DH + d] * k[base + j * DH + d])
                        .sum();
                    *s = if keep(b, j) {
                        dot * scale
                    } else {
                        f32::NEG_INFINITY
                    };
                }
                let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut den = 0.0f32;
                for s in sc.iter_mut() {
                    *s = if s.is_finite() { (*s - mx).exp() } else { 0.0 };
                    den += *s;
                }
                for d in 0..DH {
                    let acc: f32 = (0..S).map(|j| sc[j] * v[base + j * DH + d]).sum();
                    out[base + i * DH + d] = if den > 0.0 { acc / den } else { 0.0 };
                }
            }
        }
    }
    out
}

const DEVICES: &[(&str, Device)] = &[("cpu", Device::Cpu), ("wgpu", Device::Gpu)];

fn qkv() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = B * H * S * DH;
    (
        (0..n).map(|i| (i as f32 * 0.13).sin()).collect(),
        (0..n).map(|i| (i as f32 * 0.17).cos()).collect(),
        (0..n).map(|i| (i as f32 * 0.11).sin()).collect(),
    )
}

fn check_mask(label: &str, dims: &[usize], data: &[f32], keep: &dyn Fn(usize, usize) -> bool) {
    let (q, k, v) = qkv();
    let want = mask_reference(&q, &k, &v, keep);
    let unmasked = mask_reference(&q, &k, &v, &|_, _| true);
    assert!(
        max_abs(&want, &unmasked) > 1e-3,
        "{label}: this mask barely changes the output — the case cannot tell a \
         correct read from a wrong one"
    );
    for (name, dev) in DEVICES {
        if common::skip_unless_available(*dev, name) {
            continue;
        }
        let got = Session::new(*dev)
            .compile(mask_graph(dims))
            .run(&[("q", &q), ("k", &k), ("v", &v), ("m", data)])
            .remove(0);
        let d = max_abs(&want, &got);
        assert!(
            d < 1e-4,
            "{name}: mask {dims:?} ({label}) differs from the reference by {d:.3e}"
        );
    }
}

#[test]
fn every_spelling_of_one_key_padding_mask_gives_one_answer() {
    let _gpu = common::serialize_gpu();
    let per_batch = |b: usize, j: usize| j + b < S;
    let data: Vec<f32> = (0..B * S)
        .map(|x| if per_batch(x / S, x % S) { 1.0 } else { 0.0 })
        .collect();
    for dims in [vec![B, S], vec![B, 1, S], vec![B, 1, 1, S]] {
        check_mask("per-batch key padding", &dims, &data, &per_batch);
    }

    let broadcast = |_b: usize, j: usize| j + 1 < S;
    let row: Vec<f32> = (0..S)
        .map(|j| if broadcast(0, j) { 1.0 } else { 0.0 })
        .collect();
    for dims in [vec![1, S], vec![1, 1, S], vec![1, 1, 1, S]] {
        check_mask("batch-broadcast key padding", &dims, &row, &broadcast);
    }

    let (q, k, v) = qkv();
    let per_batch_wide: Vec<f32> = (0..B * S)
        .map(|x| if broadcast(0, x % S) { 1.0 } else { 0.0 })
        .collect();
    for (name, dev) in DEVICES {
        if common::skip_unless_available(*dev, name) {
            continue;
        }
        let run = |dims: &[usize], d: &[f32]| {
            Session::new(*dev)
                .compile(mask_graph(dims))
                .run(&[("q", &q), ("k", &k), ("v", &v), ("m", d)])
                .remove(0)
        };
        let base = run(&[B, S], &per_batch_wide);
        for dims in [vec![1, S], vec![1, 1, S], vec![1, 1, 1, S]] {
            let d = max_abs(&base, &run(&dims, &row));
            assert!(
                d < 1e-5,
                "{name}: mask {dims:?} disagrees with the same mask written per batch by {d:.3e}"
            );
        }
    }
}

#[test]
fn attention_on_shared_heads_matches_the_broadcast() {
    let _gpu = common::serialize_gpu();
    const HEADS: usize = 8;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 16;
    const SEQ: usize = 3;
    const KV_SEQ: usize = 7;
    let group = HEADS / KV_HEADS;
    let build = || {
        let f = |d: &[usize]| Shape::new(d, F);
        let mut g = Graph::new("gqa");
        let q = g.input("q", f(&[1, SEQ, HEADS * HEAD_DIM]));
        let mut kv = Vec::new();
        for name in ["k", "v"] {
            let x = g.input(name, f(&[1, KV_SEQ, KV_HEADS * HEAD_DIM]));
            let split = g.reshape(
                x,
                vec![1, KV_SEQ as i64, KV_HEADS as i64, 1, HEAD_DIM as i64],
                f(&[1, KV_SEQ, KV_HEADS, 1, HEAD_DIM]),
            );
            let wide = g.add_node(
                Op::Expand {
                    target_shape: vec![
                        1,
                        KV_SEQ as i64,
                        KV_HEADS as i64,
                        group as i64,
                        HEAD_DIM as i64,
                    ],
                },
                vec![split],
                f(&[1, KV_SEQ, KV_HEADS, group, HEAD_DIM]),
            );
            kv.push(g.reshape(
                wide,
                vec![1, KV_SEQ as i64, (HEADS * HEAD_DIM) as i64],
                f(&[1, KV_SEQ, HEADS * HEAD_DIM]),
            ));
        }
        let a = g.add_node(
            attention_op(HEADS, HEAD_DIM),
            vec![q, kv[0], kv[1]],
            f(&[1, SEQ, HEADS * HEAD_DIM]),
        );
        g.set_outputs(vec![a]);
        g
    };
    let data = |n: usize, seed: u32| -> Vec<f32> {
        (0..n)
            .map(|i| {
                ((i as u32).wrapping_mul(2654435761).wrapping_add(seed) % 1000) as f32 / 500.0 - 1.0
            })
            .collect()
    };
    let (native, n) = mahbot_rlx_ir::retarget::gqa_native_attention(&build()).unwrap();
    assert_eq!(n, 1);
    let q = data(SEQ * HEADS * HEAD_DIM, 1);
    let k = data(KV_SEQ * KV_HEADS * HEAD_DIM, 2);
    let v = data(KV_SEQ * KV_HEADS * HEAD_DIM, 3);
    let feeds = [
        ("q", q.as_slice()),
        ("k", k.as_slice()),
        ("v", v.as_slice()),
    ];
    let want = Session::new(Device::Cpu)
        .compile(build())
        .run(&feeds)
        .remove(0);
    for (name, dev) in DEVICES {
        if common::skip_unless(*dev) {
            continue;
        }
        let got = Session::new(*dev)
            .compile(native.clone())
            .run(&feeds)
            .remove(0);
        let err = max_abs(&got, &want);
        assert!(
            err < 1e-4,
            "{name}: attention on shared K/V heads differs by {err}"
        );
    }
}

#[test]
fn a_windowed_mask_admits_the_last_window_of_the_step_mask() {
    let build = |cap: usize| {
        let mut g = Graph::new("step");
        let past = g.input("past_k_0", Shape::new(&[1, cap - 1, 1], F));
        let one = g.constant(1.0, F);
        let row = g.reshape_(one, vec![1, 1, 1]);
        let cache = g.concat(vec![past, row], 1, Shape::new(&[1, cap, 1], F));
        let mask = g.input("mask", Shape::new(&[1, cap], F));
        let local = g.input("mask_local", Shape::new(&[1, cap], F));
        let two = g.constant(2.0, F);
        let local = g.mul(local, two);
        let y = g.add(mask, local);
        g.set_outputs(vec![y, cache]);
        g
    };
    let masks = |position: f32, window: usize, cap: usize| -> Vec<f32> {
        let symbolic =
            mahbot_rlx_ir::dynamic::generalize(&build(37), &build(53), &[(0, 37, 53), (1, 36, 52)])
                .unwrap();
        let spec = mahbot_rlx_ir::stateful::StatefulDecode {
            position: "position".into(),
            tables: Vec::new(),
            mask: Some(("mask".into(), "iota".into(), 64)),
            cache_symbol: 0,
            tokens: 1,
            starts: None,
            rope_offset: None,
            windows: vec![("mask_local".into(), window)],
        };
        let step = mahbot_rlx_ir::stateful::stateful_decode(&symbolic, &spec).unwrap();
        let mut at = mahbot_rlx_ir::DimBinding::new();
        at.set(0, cap);
        let step = mahbot_rlx_ir::dynamic::specialize(&step, &at);
        let mut c = Session::new(Device::Cpu).compile(step);
        let iota: Vec<f32> = (0..64).map(|i| i as f32).collect();
        c.set_param("iota", &iota);
        c.run(&[("position", &[position])]).remove(0)
    };
    assert_eq!(masks(5.0, 3, 8), [1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 0.0, 0.0]);
    assert_eq!(masks(2.0, 4, 8), [3.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
}
