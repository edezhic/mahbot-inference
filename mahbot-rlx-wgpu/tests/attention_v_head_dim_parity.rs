// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Asymmetric `Op::Attention { v_head_dim: Some(v) }` (DeepSeek/Kimi MLA)

mod common;

use common::expected_attention_routes;
use mahbot_rlx_ir::op::MaskKind;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};
use mahbot_rlx_wgpu::backend::attention_decode_key_splits;
use mahbot_rlx_wgpu::kernels::{
    attention_decode_eligible, attention_route_counts, reset_attention_route_counts,
};
fn run_case(nh: usize, hd: usize, v_hd: usize, lq: usize, lk: usize) -> Option<f32> {
    if mahbot_rlx_ir::env::skip_unless_device(
        "wgpu",
        true,
        mahbot_rlx_runtime::is_available(Device::Gpu),
    ) {
        return None;
    }
    let b = 1usize;
    let q_dim = nh * hd; // Q/K per-head width = head_dim
    let v_dim = nh * v_hd; // V/out per-head width = v_head_dim (asymmetric)
    let q: Vec<f32> = (0..b * lq * q_dim)
        .map(|i| ((i as f32) * 0.021).sin())
        .collect();
    let k: Vec<f32> = (0..b * lk * q_dim)
        .map(|i| ((i as f32) * 0.017).cos())
        .collect();
    let v: Vec<f32> = (0..b * lk * v_dim)
        .map(|i| ((i as f32) * 0.013).sin())
        .collect();
    let mut g = Graph::new("attn_vhd");
    let qi = g.input("q", Shape::new(&[b, lq, q_dim], DType::F32));
    let ki = g.input("k", Shape::new(&[b, lk, q_dim], DType::F32));
    let vi = g.input("v", Shape::new(&[b, lk, v_dim], DType::F32));
    let y = g.add_node(
        Op::Attention {
            num_heads: nh,
            head_dim: hd,
            v_head_dim: Some(v_hd), // asymmetric MLA-style SDPA
            mask_kind: MaskKind::Causal,
            score_scale: None, // default = 1/sqrt(head_dim)
            attn_logit_softcap: None,
            kv_pack: None,
        },
        vec![qi, ki, vi],
        Shape::new(&[b, lq, v_dim], DType::F32),
    );
    g.set_outputs(vec![y]);
    let run = |device: Device| -> Vec<f32> {
        let mut c = Session::new(device).compile(g.clone());
        c.run(&[
            ("q", q.as_slice()),
            ("k", k.as_slice()),
            ("v", v.as_slice()),
        ])
        .remove(0)
    };
    reset_attention_route_counts();
    let gpu = run(Device::Gpu);
    let routes = attention_route_counts();
    let cpu = run(Device::Cpu);
    let decode = attention_decode_eligible(lq as u32, lk as u32, hd as u32, v_hd as u32);
    assert_eq!(
        routes,
        expected_attention_routes(lq, lk, hd, v_hd, 1, 1),
        "nh={nh} hd={hd} v_hd={v_hd} lq={lq} lk={lk}: attention_decode_eligible says \
         {decode}, the run says {routes:?}"
    );
    assert_eq!(
        gpu.len(),
        b * lq * v_dim,
        "gpu output width == H·v_head_dim"
    );
    assert_eq!(
        cpu.len(),
        b * lq * v_dim,
        "cpu output width == H·v_head_dim"
    );
    let max_abs = cpu
        .iter()
        .zip(&gpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    Some(max_abs)
}

#[test]
fn wgpu_attention_asymmetric_v_head_dim_parity() {
    let Some(max_abs) = run_case(2, 8, 4, 6, 6) else {
        return;
    };
    assert!(
        max_abs < 1e-3,
        "wgpu asymmetric v_head_dim max_abs {max_abs} >= 1e-3"
    );
    let Some(max_abs) = run_case(1, 192, 64, 1, 48) else {
        return;
    };
    assert!(
        max_abs < 1e-3,
        "wgpu asymmetric v_head_dim on the fused kernel: max_abs {max_abs} >= 1e-3"
    );
    for (nh, hd, v_hd) in [
        (2usize, 8usize, 4usize),
        (4, 128, 64),
        (4, 64, 128),
        (4, 72, 40),
        (4, 40, 72),
    ] {
        let Some(max_abs) = run_case(nh, hd, v_hd, 1, 186) else {
            return;
        };
        assert!(
            max_abs < 1e-3,
            "wgpu decode asymmetric v_head_dim nh={nh} hd={hd} v_hd={v_hd} \
             max_abs {max_abs} >= 1e-3"
        );
    }
    for (hd, v_hd) in [(128usize, 64usize), (128, 40)] {
        assert!(
            attention_decode_key_splits(1, 320, 4, hd as u32, v_hd as u32) > 1,
            "hd={hd} v_hd={v_hd}: this cell is meant to run the split form"
        );
        let Some(max_abs) = run_case(4, hd, v_hd, 1, 320) else {
            return;
        };
        assert!(
            max_abs < 1e-3,
            "wgpu split decode hd={hd} v_hd={v_hd} max_abs {max_abs} >= 1e-3"
        );
    }
}
