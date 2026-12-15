// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
mod common;

use common::{data, max_abs_diff, route_lock};
use mahbot_rlx_ir::op::MaskKind;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};
use mahbot_rlx_wgpu::kernels::{
    ATTENTION_DECODE_MAX_HEAD_DIM, AttentionRoutes, attention_decode_eligible,
    attention_route_counts, reset_attention_route_counts,
};
const NH: usize = 16;
const HD: usize = 128;
const LAYERS: usize = 28;
const DECODE_LK: usize = 512;
const DECODE_LK_SHORT: usize = 104;
const PREFILL_ROWS: usize = 64;
const WIDE_HD: usize = ATTENTION_DECODE_MAX_HEAD_DIM as usize + 128;

fn chain(
    rows: usize,
    lk: usize,
    layers: usize,
    nh: usize,
    hd: usize,
    mask_kind: MaskKind,
) -> Graph {
    let dim = nh * hd;
    let f = DType::F32;
    let mut g = Graph::new("attn_chain");
    let mut q = g.input("q", Shape::new(&[1, rows, dim], f));
    let k = g.input("k", Shape::new(&[1, lk, dim], f));
    let v = g.input("v", Shape::new(&[1, lk, dim], f));
    for _ in 0..layers {
        q = g.add_node(
            Op::Attention {
                num_heads: nh,
                head_dim: hd,
                v_head_dim: None,
                mask_kind,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            vec![q, k, v],
            Shape::new(&[1, rows, dim], f),
        );
    }
    g.set_outputs(vec![q]);
    g
}

fn masked_chain(
    rows: usize,
    lk: usize,
    layers: usize,
    nh: usize,
    hd: usize,
    kind: MaskKind,
) -> Graph {
    let dim = nh * hd;
    let f = DType::F32;
    let mut g = Graph::new("attn_chain_masked");
    let mut q = g.input("q", Shape::new(&[1, rows, dim], f));
    let k = g.input("k", Shape::new(&[1, lk, dim], f));
    let v = g.input("v", Shape::new(&[1, lk, dim], f));
    let mask = g.input(
        "mask",
        match kind {
            MaskKind::Bias => Shape::new(&[1, nh, rows, lk], f),
            _ => Shape::new(&[1, lk], f),
        },
    );
    for _ in 0..layers {
        q = g.add_node(
            Op::Attention {
                num_heads: nh,
                head_dim: hd,
                v_head_dim: None,
                mask_kind: kind,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            vec![q, k, v, mask],
            Shape::new(&[1, rows, dim], f),
        );
    }
    g.set_outputs(vec![q]);
    g
}

fn mask_data(kind: MaskKind, rows: usize, lk: usize, nh: usize) -> Vec<f32> {
    match kind {
        MaskKind::Custom => (0..lk)
            .map(|i| if i % 7 == 0 { 0.0 } else { 1.0 })
            .collect(),
        _ => (0..nh * rows * lk)
            .map(|i| {
                let s = (i % lk) as f32;
                let h = (i / lk) % nh;
                (s * 0.02 + h as f32 * 0.05).sin() * 0.5
            })
            .collect(),
    }
}

fn prefill_chain_matches_cpu(rows: usize, lk: usize, layers: usize) {
    let dim = NH * HD;
    let g = chain(rows, lk, layers, NH, HD, MaskKind::Causal);
    let q = data(rows * dim, 0.011, false);
    let k = data(lk * dim, 0.013, true);
    let v = data(lk * dim, 0.017, false);
    let inputs: Vec<(&str, &[f32])> = vec![("q", &q), ("k", &k), ("v", &v)];
    let cpu = Session::new(Device::Cpu)
        .compile(g.clone())
        .run(&inputs)
        .remove(0);
    let gpu = Session::new(Device::Gpu).compile(g).run(&inputs).remove(0);
    let d = max_abs_diff(&gpu, &cpu);
    assert!(d < 1e-6, "attention chain rows={rows} lk={lk}: max_abs {d}");
}

#[test]
fn prefill_path_matches_cpu() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    prefill_chain_matches_cpu(PREFILL_ROWS, 128, 2);
}

#[test]
fn decode_route_rank4_bshd_matches_cpu() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    const B: usize = 2;
    const LK: usize = 186;
    const NH4: usize = 4;
    const HD4: usize = 64;
    let f = DType::F32;
    for (nkv, kind) in [(NH4, MaskKind::Causal), (2, MaskKind::None)] {
        let mut g = Graph::new("attn_bshd_decode");
        let q = g.input("q", Shape::new(&[B, 1, NH4, HD4], f));
        let k = g.input("k", Shape::new(&[B, LK, nkv, HD4], f));
        let v = g.input("v", Shape::new(&[B, LK, nkv, HD4], f));
        let y = g.add_node(
            Op::Attention {
                num_heads: NH4,
                head_dim: HD4,
                v_head_dim: None,
                mask_kind: kind,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            vec![q, k, v],
            Shape::new(&[B, 1, NH4, HD4], f),
        );
        g.set_outputs(vec![y]);
        let qd = data(B * NH4 * HD4, 0.011, false);
        let kd = data(B * LK * nkv * HD4, 0.013, true);
        let vd = data(B * LK * nkv * HD4, 0.017, false);
        let inputs: Vec<(&str, &[f32])> = vec![("q", &qd), ("k", &kd), ("v", &vd)];
        reset_attention_route_counts();
        let gpu = Session::new(Device::Gpu)
            .compile(g.clone())
            .run(&inputs)
            .remove(0);
        let routes = attention_route_counts();
        let cpu = Session::new(Device::Cpu).compile(g).run(&inputs).remove(0);
        let d = max_abs_diff(&gpu, &cpu);
        assert_eq!(
            routes,
            AttentionRoutes {
                decode: 1,
                decomposed: 0,
                serial: 0,
                band: 0,
            },
            "rank-4 decode nkv={nkv} {kind:?}: the decode kernel must serve the step"
        );
        assert!(
            d < 1e-6,
            "rank-4 decode nkv={nkv} {kind:?}: max_abs {d} vs CPU"
        );
    }
}

#[test]
fn every_layer_takes_its_own_shapes_route() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    for (label, rows, lk, hd) in [
        ("serial-wide", 1usize, DECODE_LK_SHORT, WIDE_HD),
        ("decode", 1, DECODE_LK_SHORT, HD),
        ("decode", 1, DECODE_LK, HD),
        ("prefill", PREFILL_ROWS, DECODE_LK, HD),
    ] {
        let dim = NH * hd;
        let g = chain(rows, lk, LAYERS, NH, hd, MaskKind::Causal);
        let q = data(rows * dim, 0.011, false);
        let k = data(lk * dim, 0.013, true);
        let v = data(lk * dim, 0.017, false);
        let inputs: Vec<(&str, &[f32])> = vec![("q", &q), ("k", &k), ("v", &v)];
        let mut c = Session::new(Device::Gpu).compile(g);
        reset_attention_route_counts();
        let _ = c.run(&inputs).remove(0);
        let routes = attention_route_counts();
        let want = common::expected_attention_routes(rows, lk, hd, 0, LAYERS, 1);
        assert_eq!(
            routes, want,
            "{label} rows={rows} lk={lk}: every layer must take its own shape's route"
        );
    }
}

#[test]
fn a_patched_down_extent_keeps_the_decode_form_and_its_numbers() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    const UPPER: usize = 1024;
    const LAYERS_PATCHED: usize = 2;
    let dim = NH * HD;
    for actual in [512usize, 48] {
        let want = AttentionRoutes {
            decode: LAYERS_PATCHED as u64,
            decomposed: 0,
            serial: 0,
            band: 0,
        };
        let g = masked_chain(1, UPPER, LAYERS_PATCHED, NH, HD, MaskKind::Custom);
        let q = data(dim, 0.011, false);
        let k = data(UPPER * dim, 0.013, true);
        let v = data(UPPER * dim, 0.017, false);
        let mask: Vec<f32> = (0..UPPER)
            .map(|i| if i < actual { 1.0 } else { 0.0 })
            .collect();
        let inputs: Vec<(&str, &[f32])> = vec![("q", &q), ("k", &k), ("v", &v), ("mask", &mask)];
        let mut c = Session::new(Device::Gpu).compile(g.clone());
        let _ = c.run(&inputs).remove(0);
        reset_attention_route_counts();
        c.set_active_extent(Some((actual, UPPER)));
        let gpu = c.run(&inputs).remove(0);
        c.set_active_extent(None);
        let routes = attention_route_counts();
        assert_eq!(
            routes, want,
            "patched to {actual} of {UPPER} keys: the route must come from the \
             extent the run walks, not the one the graph was lowered at"
        );
        let cpu = Session::new(Device::Cpu).compile(g).run(&inputs).remove(0);
        let d = max_abs_diff(&gpu, &cpu);
        assert!(
            d < 1e-5,
            "patched attention walk actual={actual} of {UPPER}: max_abs {d} vs CPU"
        );
    }
}

#[test]
fn decode_route_mask_kinds_match_cpu() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    let dim = NH * HD;
    let q = data(dim, 0.011, false);
    let k = data(DECODE_LK * dim, 0.013, true);
    let v = data(DECODE_LK * dim, 0.017, false);
    for kind in [
        MaskKind::None,
        MaskKind::Causal,
        MaskKind::SlidingWindow(2),
        MaskKind::Custom,
        MaskKind::Bias,
    ] {
        let carries_mask = matches!(kind, MaskKind::Custom | MaskKind::Bias);
        let g = if carries_mask {
            masked_chain(1, DECODE_LK, 1, NH, HD, kind)
        } else {
            chain(1, DECODE_LK, 1, NH, HD, kind)
        };
        let mask = mask_data(kind, 1, DECODE_LK, NH);
        let mut inputs: Vec<(&str, &[f32])> = vec![("q", &q), ("k", &k), ("v", &v)];
        if carries_mask {
            inputs.push(("mask", &mask));
        }
        reset_attention_route_counts();
        let gpu = Session::new(Device::Gpu)
            .compile(g.clone())
            .run(&inputs)
            .remove(0);
        let routes = attention_route_counts();
        let cpu = Session::new(Device::Cpu).compile(g).run(&inputs).remove(0);
        let d = max_abs_diff(&gpu, &cpu);
        assert_eq!(
            routes,
            AttentionRoutes {
                decode: 1,
                decomposed: 0,
                serial: 0,
                band: 0,
            },
            "{kind:?} on the decode shape must take the decode kernel"
        );
        assert!(d < 1e-5, "{kind:?} on the decode shape: max_abs {d} vs CPU");
    }
}

#[test]
fn route_falls_back_outside_the_decode_form() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    let wide_hd = ATTENTION_DECODE_MAX_HEAD_DIM as usize + 128;
    let (rows, nh, hd, lk) = (1usize, 4usize, wide_hd, 186usize);
    let dim = nh * hd;
    let g = chain(rows, lk, 1, nh, hd, MaskKind::Causal);
    let q = data(rows * dim, 0.011, false);
    let k = data(lk * dim, 0.013, true);
    let v = data(lk * dim, 0.017, false);
    let inputs: Vec<(&str, &[f32])> = vec![("q", &q), ("k", &k), ("v", &v)];
    let mut c = Session::new(Device::Gpu).compile(g.clone());
    let _ = c.run(&inputs).remove(0);
    reset_attention_route_counts();
    let gpu = c.run(&inputs).remove(0);
    let routes = attention_route_counts();
    assert!(
        !attention_decode_eligible(rows as u32, lk as u32, hd as u32, 0),
        "rows={rows} nh={nh} hd={hd} lk={lk} is not decode-shaped"
    );
    assert_eq!(
        routes,
        AttentionRoutes {
            decode: 0,
            decomposed: 0,
            serial: 1,
            band: 0,
        },
        "rows={rows} nh={nh} hd={hd} lk={lk}: outside the decode form the \
         serial kernel must serve the step"
    );
    let cpu = Session::new(Device::Cpu).compile(g).run(&inputs).remove(0);
    let d = max_abs_diff(&gpu, &cpu);
    assert!(
        d < 1e-5,
        "serial-kernel fallback rows={rows} nh={nh} hd={hd} lk={lk}: max_abs {d} vs CPU"
    );
}
