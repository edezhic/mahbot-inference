// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Attention precision on wgpu across key lengths.

use mahbot_rlx_ir::op::MaskKind;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};
use mahbot_rlx_wgpu::backend::ATTENTION_DECOMPOSE_MIN_Q;
use mahbot_rlx_wgpu::kernels::{
    AttentionRoutes, attention_route_counts, reset_attention_route_counts,
};
fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
        .sum();
    let den: f64 = a
        .iter()
        .map(|x| (*x as f64).powi(2))
        .sum::<f64>()
        .max(1e-30);
    (num / den).sqrt()
}

fn case_masked(nh: usize, hd: usize, seq: usize, masked: bool) -> Option<f64> {
    if mahbot_rlx_ir::env::skip_unless_device(
        "wgpu",
        true,
        mahbot_rlx_runtime::is_available(Device::Gpu),
    ) {
        return None;
    }
    let dim = nh * hd;
    let mut g = Graph::new("attn_long");
    let q = g.input("q", Shape::new(&[1, seq, dim], DType::F32));
    let k = g.input("k", Shape::new(&[1, seq, dim], DType::F32));
    let v = g.input("v", Shape::new(&[1, seq, dim], DType::F32));
    let mask = g.input("mask", Shape::new(&[1, seq], DType::F32));
    let y = g.add_node(
        Op::Attention {
            num_heads: nh,
            head_dim: hd,
            v_head_dim: None,
            mask_kind: if masked {
                MaskKind::Custom
            } else {
                MaskKind::None
            },
            score_scale: None,
            attn_logit_softcap: None,
            kv_pack: None,
        },
        if masked {
            vec![q, k, v, mask]
        } else {
            vec![q, k, v]
        },
        Shape::new(&[1, seq, dim], DType::F32),
    );
    g.set_outputs(vec![y]);
    let qs: Vec<f32> = (0..seq * dim).map(|i| ((i as f32) * 0.011).sin()).collect();
    let ks: Vec<f32> = (0..seq * dim).map(|i| ((i as f32) * 0.013).cos()).collect();
    let vs: Vec<f32> = (0..seq * dim).map(|i| ((i as f32) * 0.017).sin()).collect();
    let ms: Vec<f32> = (0..seq)
        .map(|i| if i % 7 == 0 { 0.0 } else { 1.0 })
        .collect();
    let run = |d: Device| -> Vec<f32> {
        let mut c = Session::new(d).compile(g.clone());
        if masked {
            c.run(&[
                ("q", qs.as_slice()),
                ("k", ks.as_slice()),
                ("v", vs.as_slice()),
                ("mask", ms.as_slice()),
            ])
            .remove(0)
        } else {
            c.run(&[
                ("q", qs.as_slice()),
                ("k", ks.as_slice()),
                ("v", vs.as_slice()),
            ])
            .remove(0)
        }
    };
    Some(rel_l2(&run(Device::Cpu), &run(Device::Gpu)))
}

fn case_decode_causal(nh: usize, nkv: usize, hd: usize, lk: usize) -> Option<f64> {
    if mahbot_rlx_ir::env::skip_unless_device(
        "wgpu",
        true,
        mahbot_rlx_runtime::is_available(Device::Gpu),
    ) {
        return None;
    }
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let mut g = Graph::new("attn_decode");
    let q = g.input("q", Shape::new(&[1, 1, q_dim], DType::F32));
    let k = g.input("k", Shape::new(&[1, lk, kv_dim], DType::F32));
    let v = g.input("v", Shape::new(&[1, lk, kv_dim], DType::F32));
    let y = g.add_node(
        Op::Attention {
            num_heads: nh,
            head_dim: hd,
            v_head_dim: None,
            mask_kind: MaskKind::Causal,
            score_scale: None,
            attn_logit_softcap: None,
            kv_pack: None,
        },
        vec![q, k, v],
        Shape::new(&[1, 1, q_dim], DType::F32),
    );
    g.set_outputs(vec![y]);
    let qs: Vec<f32> = (0..q_dim).map(|i| ((i as f32) * 0.011).sin()).collect();
    let ks: Vec<f32> = (0..lk * kv_dim)
        .map(|i| ((i as f32) * 0.013).cos())
        .collect();
    let vs: Vec<f32> = (0..lk * kv_dim)
        .map(|i| ((i as f32) * 0.017).sin())
        .collect();
    let run = |d: Device| -> Vec<f32> {
        let mut c = Session::new(d).compile(g.clone());
        c.run(&[
            ("q", qs.as_slice()),
            ("k", ks.as_slice()),
            ("v", vs.as_slice()),
        ])
        .remove(0)
    };
    Some(rel_l2(&run(Device::Cpu), &run(Device::Gpu)))
}

#[test]
fn attention_precision_across_key_lengths() {
    let mut rows = Vec::new();
    reset_attention_route_counts();
    for seq in [16usize, 64, 65, 186] {
        let Some(r) = case_masked(12, 64, seq, false) else {
            return;
        };
        rows.push((seq, r));
        if let Some(rm) = case_masked(12, 64, seq, true) {
            rows.push((seq, rm));
        }
    }
    assert_eq!(
        attention_route_counts(),
        AttentionRoutes {
            decode: 0,
            decomposed: rows.len() as u64,
            serial: 0,
            band: 0,
        },
        "every length in this sweep is at or above the route's floor \
         ({ATTENTION_DECOMPOSE_MIN_Q} query rows) and is neither decode-shaped nor \
         refused, so the route must serve all {} runs",
        rows.len()
    );
    let mut worst_decode = (0usize, 0f64);
    reset_attention_route_counts();
    let mut decode_cases = 0u64;
    for (nh, nkv, hd, lk) in [(12usize, 4usize, 64usize, 186usize), (16, 4, 128, 512)] {
        let Some(r) = case_decode_causal(nh, nkv, hd, lk) else {
            return;
        };
        decode_cases += 1;
        if r > worst_decode.1 {
            worst_decode = (lk, r);
        }
    }
    assert_eq!(
        attention_route_counts(),
        AttentionRoutes {
            decode: decode_cases,
            decomposed: 0,
            serial: 0,
            band: 0,
        },
        "a decode-shaped case ran on the serial kernel"
    );
    assert!(
        worst_decode.1 < 1e-4,
        "wgpu decode attention loses precision at lk={} (rel_l2 {:.3e})",
        worst_decode.0,
        worst_decode.1
    );
    let worst = rows
        .iter()
        .cloned()
        .fold((0usize, 0f64), |a, b| if b.1 > a.1 { b } else { a });
    assert!(
        worst.1 < 1e-5,
        "wgpu attention loses precision at seq={} (rel_l2 {:.3e}) — this is the \
         path this geometry takes",
        worst.0,
        worst.1
    );
}
