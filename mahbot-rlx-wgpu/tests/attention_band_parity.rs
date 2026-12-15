// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
mod common;

use common::{
    band_device, band_key_block, band_rows, band_stages_f16, data, max_abs_diff,
    refuse_under_run_report, route_lock,
};
use mahbot_rlx_ir::op::MaskKind;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};
use mahbot_rlx_wgpu::kernels::{
    AttentionRoutes, attention_route_counts, reset_attention_route_counts,
};
const BAND_BAR_F16: f32 = 5e-3;
const BAND_BAR_F32: f32 = 1e-5;

fn staging_bar() -> f32 {
    if band_stages_f16() {
        BAND_BAR_F16
    } else {
        BAND_BAR_F32
    }
}

fn band_graph(b: usize, rows: usize, nh: usize, nkv: usize, hd: usize, w: usize) -> Graph {
    attention_graph(b, rows, nh, nkv, hd, MaskKind::Window(w))
}

fn attention_graph(
    b: usize,
    rows: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    kind: MaskKind,
) -> Graph {
    let f = DType::F32;
    let mut g = Graph::new("attention_band");
    let q = g.input("q", Shape::new(&[b, rows, nh, hd], f));
    let k = g.input("k", Shape::new(&[b, rows, nkv, hd], f));
    let v = g.input("v", Shape::new(&[b, rows, nkv, hd], f));
    let y = g.add_node(
        Op::Attention {
            num_heads: nh,
            head_dim: hd,
            v_head_dim: None,
            mask_kind: kind,
            score_scale: None,
            attn_logit_softcap: None,
            kv_pack: None,
        },
        vec![q, k, v],
        Shape::new(&[b, rows, nh, hd], f),
    );
    g.set_outputs(vec![y]);
    g
}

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

fn assert_within_bar(label: &str, d: f32, cos: f64) {
    let bar = staging_bar();
    assert!(
        d < bar,
        "{label}: max-abs {d:.3e} is over the {bar:.1e} bar"
    );
    assert!(
        cos > 0.99999,
        "{label}: cosine {cos:.9} is short of the bar"
    );
}

fn run_case(label: &str, g: Graph, inputs: &[(&str, &[f32])]) -> (Vec<f32>, Vec<f32>, f32, f64) {
    let _gate = route_lock();
    let mut c = Session::new(Device::Gpu).compile(g.clone());
    let _ = c.run(inputs).remove(0);
    let gpu = c.run(inputs).remove(0);
    let cpu = Session::new(Device::Cpu).compile(g).run(inputs).remove(0);
    let d = max_abs_diff(&gpu, &cpu);
    let cos = cosine(&gpu, &cpu);
    assert_within_bar(label, d, cos);
    (gpu, cpu, d, cos)
}

#[test]
fn the_small_band_matches_the_cpu_reference() {
    if common::no_device() {
        return;
    }
    let (b, rows, nh, nkv, hd, w) = (1usize, 300usize, 2usize, 2usize, 64usize, 32usize);
    let g = band_graph(b, rows, nh, nkv, hd, w);
    let q = data(b * rows * nh * hd, 0.01, false);
    let k = data(b * rows * nkv * hd, 0.013, true);
    let v = data(b * rows * nkv * hd, 0.007, true);
    let inputs: [(&str, &[f32]); 3] = [("q", &q), ("k", &k), ("v", &v)];
    run_case("rows=300 w=32 nh=2 nkv=2 d=64", g, &inputs);
}

#[test]
fn a_narrow_band_matches_the_cpu_reference() {
    if common::no_device() {
        return;
    }
    let (b, rows, nh, nkv, hd, w) = (1usize, 512usize, 2usize, 2usize, 256usize, 8usize);
    let g = band_graph(b, rows, nh, nkv, hd, w);
    let q = data(b * rows * nh * hd, 0.011, false);
    let k = data(b * rows * nkv * hd, 0.017, true);
    let v = data(b * rows * nkv * hd, 0.005, true);
    let inputs: [(&str, &[f32]); 3] = [("q", &q), ("k", &k), ("v", &v)];
    run_case("rows=512 w=8 nh=2 nkv=2 d=256", g, &inputs);
}

#[test]
fn the_sliding_layer_geometry_matches_the_cpu_reference() {
    if common::no_device() {
        return;
    }
    let (b, rows, nh, nkv, hd, w) = (1usize, 8192usize, 4usize, 2usize, 256usize, 512usize);
    let g = band_graph(b, rows, nh, nkv, hd, w);
    let q = data(b * rows * nh * hd, 0.0007, false);
    let k = data(b * rows * nkv * hd, 0.0009, true);
    let v = data(b * rows * nkv * hd, 0.0005, true);
    let inputs: [(&str, &[f32]); 3] = [("q", &q), ("k", &k), ("v", &v)];
    run_case("rows=8192 w=512 nh=4 nkv=2 d=256", g, &inputs);
}

#[test]
fn the_global_layer_geometry_matches_the_cpu_reference() {
    if common::no_device() {
        return;
    }
    let (b, rows, nh, nkv, hd, w) = (1usize, 8192usize, 4usize, 1usize, 512usize, 8192usize);
    let g = band_graph(b, rows, nh, nkv, hd, w);
    let q = data(b * rows * nh * hd, 0.0005, false);
    let k = data(b * rows * nkv * hd, 0.0007, true);
    let v = data(b * rows * nkv * hd, 0.0004, true);
    let inputs: [(&str, &[f32]); 3] = [("q", &q), ("k", &k), ("v", &v)];
    run_case("rows=8192 w>=rows nh=4 nkv=1 d=512", g, &inputs);
}

#[test]
fn a_four_wide_kv_group_under_a_band_matches_the_cpu_reference() {
    if common::no_device() {
        return;
    }
    let (b, rows, nh, nkv, hd, w) = (1usize, 1024usize, 4usize, 1usize, 256usize, 128usize);
    let g = band_graph(b, rows, nh, nkv, hd, w);
    let q = data(b * rows * nh * hd, 0.011, false);
    let k = data(b * rows * nkv * hd, 0.013, true);
    let v = data(b * rows * nkv * hd, 0.005, true);
    let inputs: [(&str, &[f32]); 3] = [("q", &q), ("k", &k), ("v", &v)];
    run_case("rows=1024 w=128 nh=4 nkv=1 d=256", g, &inputs);
}

#[test]
fn a_band_narrower_than_a_key_block_matches_the_cpu_reference() {
    if common::no_device() {
        return;
    }
    let (b, rows, nh, nkv, hd, w) = (1usize, 512usize, 2usize, 1usize, 256usize, 2usize);
    let bm = band_rows(hd as u32);
    let bk = band_key_block(hd as u32);
    assert!(
        w < bk && w * 2 < bm,
        "the case needs a window narrower than a key block ({bk}) and than a query \
         block's own band ({bm} rows): w={w}"
    );
    let g = band_graph(b, rows, nh, nkv, hd, w);
    let q = data(b * rows * nh * hd, 0.011, false);
    let k = data(b * rows * nkv * hd, 0.017, true);
    let v = data(b * rows * nkv * hd, 0.005, true);
    let inputs: [(&str, &[f32]); 3] = [("q", &q), ("k", &k), ("v", &v)];
    run_case("rows=512 w=2 nh=2 nkv=1 d=256", g, &inputs);
}

#[test]
fn the_four_chunk_width_matches_the_cpu_reference() {
    if common::no_device() {
        return;
    }
    let (b, rows, nh, nkv, hd, w) = (1usize, 256usize, 2usize, 2usize, 128usize, 64usize);
    let g = band_graph(b, rows, nh, nkv, hd, w);
    let q = data(b * rows * nh * hd, 0.011, false);
    let k = data(b * rows * nkv * hd, 0.017, true);
    let v = data(b * rows * nkv * hd, 0.005, true);
    let inputs: [(&str, &[f32]); 3] = [("q", &q), ("k", &k), ("v", &v)];
    run_case("rows=256 w=64 nh=2 nkv=2 d=128", g, &inputs);
}

#[test]
fn a_dense_square_step_past_the_scratch_cap_matches_the_cpu_reference() {
    if common::no_device() {
        return;
    }
    refuse_under_run_report();
    let (b, rows, nh, nkv, hd) = (1usize, 1536usize, 64usize, 64usize, 64usize);
    let g = attention_graph(b, rows, nh, nkv, hd, MaskKind::None);
    let q = data(b * rows * nh * hd, 0.0007, false);
    let k = data(b * rows * nkv * hd, 0.0009, true);
    let v = data(b * rows * nkv * hd, 0.0005, true);
    let inputs: [(&str, &[f32]); 3] = [("q", &q), ("k", &k), ("v", &v)];
    let _gate = route_lock();
    let mut c = Session::new(Device::Gpu).compile(g.clone());
    let _ = c.run(&inputs).remove(0);
    reset_attention_route_counts();
    let gpu = c.run(&inputs).remove(0);
    let routes = attention_route_counts();
    let cpu = Session::new(Device::Cpu).compile(g).run(&inputs).remove(0);
    let d = max_abs_diff(&gpu, &cpu);
    let cos = cosine(&gpu, &cpu);
    assert_eq!(
        routes,
        AttentionRoutes {
            decode: 0,
            decomposed: 0,
            serial: 0,
            band: 1,
        },
        "a dense square step past the many-row scratch cap must take the band kernel, \
         with the band switched off"
    );
    assert_within_bar("dense square past the scratch cap", d, cos);
}

#[test]
fn a_windowed_step_is_counted_as_the_band_route() {
    if common::no_device() {
        return;
    }
    refuse_under_run_report();
    let _gate = route_lock();
    let (b, rows, nh, nkv, hd, w) = (1usize, 128usize, 2usize, 2usize, 64usize, 16usize);
    let g = band_graph(b, rows, nh, nkv, hd, w);
    let q = data(b * rows * nh * hd, 0.01, false);
    let k = data(b * rows * nkv * hd, 0.013, true);
    let v = data(b * rows * nkv * hd, 0.007, true);
    let inputs: [(&str, &[f32]); 3] = [("q", &q), ("k", &k), ("v", &v)];
    let mut c = Session::new(Device::Gpu).compile(g);
    let _ = c.run(&inputs).remove(0);
    reset_attention_route_counts();
    let _ = c.run(&inputs).remove(0);
    assert_eq!(
        attention_route_counts(),
        AttentionRoutes {
            decode: 0,
            decomposed: 0,
            serial: 0,
            band: 1,
        },
        "a MaskKind::Window step must take the band kernel: the other two entries \
         read kind 5 as no mask"
    );
}

#[test]
fn the_band_workgroup_is_the_adapters_and_splits_into_whole_rows() {
    if common::no_device() {
        return;
    }
    let dev = band_device();
    let threads = mahbot_rlx_wgpu::kernels::attention_band_threads(&dev.device);
    let limit = dev.device.limits().max_compute_invocations_per_workgroup;
    assert!(
        threads <= limit,
        "the band module's {threads}-thread workgroup is above this adapter's \
         maxComputeInvocationsPerWorkgroup ({limit})"
    );
    for hd in [64u32, 128, 256, 512] {
        let form = mahbot_rlx_wgpu::kernels::attention_band_form_at(hd, threads)
            .unwrap_or_else(|| panic!("hd={hd} has no form at {threads} threads"));
        assert_eq!(
            form.rows * form.chunks,
            threads,
            "hd={hd}: one row must be whole chunks of the {threads}-thread workgroup"
        );
        assert_eq!(
            band_rows(hd),
            form.rows as usize,
            "hd={hd}: the rows this file's band arithmetic uses must be the module's BM"
        );
    }
}
