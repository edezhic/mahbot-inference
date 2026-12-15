// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use common::{data, max_abs_diff, refuse_under_run_report, route_lock};
use mahbot_rlx_ir::op::MaskKind;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

const BAR: f32 = 5e-3;

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "cosine needs equal lengths");
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        dot += (*x as f64) * (*y as f64);
        na += (*x as f64) * (*x as f64);
        nb += (*y as f64) * (*y as f64);
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn attention_graph(rows: usize, nh: usize, nkv: usize, hd: usize, kind: MaskKind) -> Graph {
    attention_graph_scaled(rows, nh, nkv, hd, kind, None, None)
}

fn attention_graph_scaled(
    rows: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    kind: MaskKind,
    score_scale: Option<f32>,
    softcap: Option<f32>,
) -> Graph {
    let f = DType::F32;
    let mut g = Graph::new("attention_dense_coop");
    let q = g.input("q", Shape::new(&[1, rows, nh, hd], f));
    let k = g.input("k", Shape::new(&[1, rows, nkv, hd], f));
    let v = g.input("v", Shape::new(&[1, rows, nkv, hd], f));
    let y = g.add_node(
        Op::Attention {
            num_heads: nh,
            head_dim: hd,
            v_head_dim: None,
            mask_kind: kind,
            score_scale,
            attn_logit_softcap: softcap,
            kv_pack: None,
        },
        vec![q, k, v],
        Shape::new(&[1, rows, nh, hd], f),
    );
    g.set_outputs(vec![y]);
    g
}

const CASES: &[(usize, &str)] = &[(8192, "the encoder's global layers"), (2048, "the floor")];

fn run_case(rows: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (nh, nkv, hd) = (4usize, 1usize, 512usize);
    let q = data(rows * nh * hd, 0.0005, false);
    let k = data(rows * nkv * hd, 0.0007, true);
    let v = data(rows * nkv * hd, 0.0004, true);
    let inputs: [(&str, &[f32]); 3] = [("q", &q), ("k", &k), ("v", &v)];
    let _gate = route_lock();
    let mut c =
        Session::new(Device::Gpu).compile(attention_graph(rows, nh, nkv, hd, MaskKind::None));
    let _ = c.run(&inputs).remove(0);
    let before = mahbot_rlx_wgpu::coop_f16_f32acc_dispatch_count();
    let gpu = c.run(&inputs).remove(0);
    let disps = mahbot_rlx_wgpu::coop_f16_f32acc_dispatch_count() - before;
    let chunk = mahbot_rlx_wgpu::backend::DENSE_COOP_CHUNK_ROWS.min(rows as u32) as u64;
    let chunks = (rows as u64).div_ceil(chunk);
    assert_eq!(
        disps,
        2 * chunks,
        "rows={rows}: every chunk runs two cooperative multiplies ({} chunks), so the \
         step did not take the dense cooperative form",
        chunks
    );
    let cpu = Session::new(Device::Cpu)
        .compile(attention_graph(rows, nh, nkv, hd, MaskKind::None))
        .run(&inputs)
        .remove(0);
    let band = Session::new(Device::Gpu)
        .compile(attention_graph(rows, nh, nkv, hd, MaskKind::Window(rows)))
        .run(&inputs)
        .remove(0);
    (gpu, cpu, band)
}

#[test]
fn the_dense_square_form_matches_the_cpu_and_the_band_kernel() {
    if common::no_device() {
        return;
    }
    refuse_under_run_report();
    for &(rows, _label) in CASES {
        let (gpu, cpu, band) = run_case(rows);
        let d_cpu = max_abs_diff(&gpu, &cpu);
        let cos_cpu = cosine(&gpu, &cpu);
        let d_band = max_abs_diff(&gpu, &band);
        let cos_band = cosine(&gpu, &band);
        assert!(
            d_cpu < BAR,
            "rows={rows}: max-abs {d_cpu:.3e} against the CPU is over the {BAR:.1e} bar"
        );
        assert!(
            cos_cpu > 0.9999,
            "rows={rows}: cosine {cos_cpu:.9} against the CPU is short of the bar"
        );
        assert!(
            d_band < BAR,
            "rows={rows}: max-abs {d_band:.3e} against the band kernel is over the {BAR:.1e} bar"
        );
        assert!(
            cos_band > 0.9999,
            "rows={rows}: cosine {cos_band:.9} against the band kernel is short of the bar"
        );
    }
}

#[test]
fn a_dense_square_step_below_the_floor_keeps_the_band_kernel() {
    if common::no_device() {
        return;
    }
    refuse_under_run_report();
    let _gate = route_lock();
    let (rows, nh, nkv, hd) = (1536usize, 64usize, 64usize, 64usize);
    let inputs = (
        data(rows * nh * hd, 0.0007, false),
        data(rows * nkv * hd, 0.0009, true),
        data(rows * nkv * hd, 0.0005, true),
    );
    let inputs: [(&str, &[f32]); 3] = [("q", &inputs.0), ("k", &inputs.1), ("v", &inputs.2)];
    let mut c =
        Session::new(Device::Gpu).compile(attention_graph(rows, nh, nkv, hd, MaskKind::None));
    let _ = c.run(&inputs).remove(0);
    let before = mahbot_rlx_wgpu::coop_f16_f32acc_dispatch_count();
    let routes_before = mahbot_rlx_wgpu::kernels::attention_route_counts();
    let _ = c.run(&inputs).remove(0);
    let disps = mahbot_rlx_wgpu::coop_f16_f32acc_dispatch_count() - before;
    let routes = mahbot_rlx_wgpu::kernels::attention_route_counts();
    assert_eq!(
        disps, 0,
        "a step below the floor must not take the cooperative form"
    );
    assert_eq!(
        routes.band,
        routes_before.band + 1,
        "and it keeps the band kernel's route"
    );
    assert_eq!(routes.decomposed, routes_before.decomposed);
}

#[test]
fn the_decline_levers_keep_the_answer_and_count_themselves() {
    if common::no_device() {
        return;
    }
    refuse_under_run_report();
    let (rows, nh, nkv, hd) = (2048usize, 4usize, 1usize, 512usize);
    let q = data(rows * nh * hd, 0.0005, false);
    let k = data(rows * nkv * hd, 0.0007, true);
    let v = data(rows * nkv * hd, 0.0004, true);
    let inputs: [(&str, &[f32]); 3] = [("q", &q), ("k", &k), ("v", &v)];
    let _gate = route_lock();
    let cpu = Session::new(Device::Cpu)
        .compile(attention_graph(rows, nh, nkv, hd, MaskKind::None))
        .run(&inputs)
        .remove(0);
    for switch in ["RLX_WGPU_NO_DENSE_COOP", "RLX_WGPU_MATMUL_F32_ONLY"] {
        let _lever = mahbot_rlx_ir::env::RuntimeOverrides::install(Some((switch, "1")));
        let declines = WgpuExecutable::compile(attention_graph(rows, nh, nkv, hd, MaskKind::None))
            .attention_dense_coop_declines();
        let gpu = Session::new(Device::Gpu)
            .compile(attention_graph(rows, nh, nkv, hd, MaskKind::None))
            .run(&inputs)
            .remove(0);
        let d = max_abs_diff(&gpu, &cpu);
        let cos = cosine(&gpu, &cpu);
        assert!(
            declines >= 1,
            "{switch}: the switch must keep the step off the cooperative form"
        );
        assert!(
            d < BAR,
            "{switch}: max-abs {d:.3e} against the CPU is over the {BAR:.1e} bar"
        );
        assert!(
            cos > 0.9999,
            "{switch}: cosine {cos:.9} against the CPU is short of the bar"
        );
    }
}

#[test]
fn the_dense_form_folds_the_scale_into_the_kt_cast() {
    if common::no_device() {
        return;
    }
    let names = common::legalised_step_names(&attention_graph(8192, 4, 1, 512, MaskKind::None));
    let count = |what: &str| names.iter().filter(|n| **n == what).count();
    assert_eq!(
        count("attention_mask"),
        0,
        "the masked scale is folded into the Kᵀ cast, not spent on a pass"
    );
    assert_eq!(
        count("cast_f32_to_f16"),
        2,
        "Kᵀ and V′ are materialised as f16"
    );
    assert_eq!(count("matmul"), 8, "two multiplies a chunk, four chunks");
    assert_eq!(count("softmax"), 4);
    let f = DType::F32;
    let mut g = Graph::new("attention_dense_coop_softcap");
    let q = g.input("q", Shape::new(&[1, 8192, 4, 512], f));
    let k = g.input("k", Shape::new(&[1, 8192, 1, 512], f));
    let v = g.input("v", Shape::new(&[1, 8192, 1, 512], f));
    let y = g.add_node(
        Op::Attention {
            num_heads: 4,
            head_dim: 512,
            v_head_dim: None,
            mask_kind: MaskKind::None,
            score_scale: None,
            attn_logit_softcap: Some(50.0),
            kv_pack: None,
        },
        vec![q, k, v],
        Shape::new(&[1, 8192, 4, 512], f),
    );
    g.set_outputs(vec![y]);
    let names = common::legalised_step_names(&g);
    assert_eq!(
        names.iter().filter(|n| **n == "attention_mask").count(),
        4,
        "a softcapped step keeps one masked-scale pass a chunk"
    );
}

#[test]
fn a_softcapped_dense_step_keeps_its_masked_scale_and_matches_the_cpu() {
    if common::no_device() {
        return;
    }
    refuse_under_run_report();
    let (rows, nh, nkv, hd) = (2048usize, 4usize, 1usize, 512usize);
    let q = data(rows * nh * hd, 0.0005, false);
    let k = data(rows * nkv * hd, 0.0007, true);
    let v = data(rows * nkv * hd, 0.0004, true);
    let inputs: [(&str, &[f32]); 3] = [("q", &q), ("k", &k), ("v", &v)];
    let _gate = route_lock();
    let build = |scale: Option<f32>, cap: Option<f32>| {
        attention_graph_scaled(rows, nh, nkv, hd, MaskKind::None, scale, cap)
    };
    let before = mahbot_rlx_wgpu::coop_f16_f32acc_dispatch_count();
    let gpu = Session::new(Device::Gpu)
        .compile(build(Some(0.031), Some(50.0)))
        .run(&inputs)
        .remove(0);
    let disps = mahbot_rlx_wgpu::coop_f16_f32acc_dispatch_count() - before;
    let cpu = Session::new(Device::Cpu)
        .compile(build(Some(0.031), Some(50.0)))
        .run(&inputs)
        .remove(0);
    let d = max_abs_diff(&gpu, &cpu);
    let cos = cosine(&gpu, &cpu);
    assert_eq!(
        disps, 2,
        "the capped step still runs both multiplies on the form"
    );
    assert!(d < BAR, "max-abs {d:.3e} is over the {BAR:.1e} bar");
    assert!(cos > 0.9999, "cosine {cos:.9} is short of the bar");
}
