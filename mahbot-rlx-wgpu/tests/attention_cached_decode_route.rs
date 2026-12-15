// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use common::{ATTENTION_BAR, data, max_abs_diff, route_lock};
use mahbot_rlx_ir::op::{BinaryOp, MaskKind};
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};
use mahbot_rlx_wgpu::backend::WgpuExecutable;
use mahbot_rlx_wgpu::kernels::{
    AttentionRoutes, attention_route_counts, reset_attention_route_counts,
};
const NH: usize = 16;
const NKV: usize = 8;
const HD: usize = 128;
const DIM: usize = NH * HD;
const KV_DIM: usize = NKV * HD;
const CACHE: usize = 512;
const ROWS: usize = 2;
const LAYERS: usize = 4;

fn cached_body(rows: usize, layers: usize) -> Graph {
    let f = DType::F32;
    let mut g = Graph::new("cached_decode_route");
    let q = g.input("q", Shape::new(&[1, rows, DIM], f));
    let kpre = g.input("kpre", Shape::new(&[layers, CACHE, KV_DIM], f));
    let vpre = g.input("vpre", Shape::new(&[layers, CACHE, KV_DIM], f));
    let kwin = g.input("kwin", Shape::new(&[1, rows, KV_DIM], f));
    let vwin = g.input("vwin", Shape::new(&[1, rows, KV_DIM], f));
    let head_major = |g: &mut Graph, x: mahbot_rlx_ir::NodeId, seq: usize, heads: usize| {
        let view = g.add_node(
            Op::Reshape {
                new_shape: vec![1, seq as i64, heads as i64, HD as i64],
            },
            vec![x],
            Shape::new(&[1, seq, heads, HD], f),
        );
        g.add_node(
            Op::Transpose {
                perm: vec![0, 2, 1, 3],
            },
            vec![view],
            Shape::new(&[1, heads, seq, HD], f),
        )
    };
    let cache_row = |g: &mut Graph, x: mahbot_rlx_ir::NodeId, layer: usize| {
        let row = g.add_node(
            Op::Narrow {
                axis: 0,
                start: layer,
                len: 1,
            },
            vec![x],
            Shape::new(&[1, CACHE, KV_DIM], f),
        );
        head_major(g, row, CACHE, NKV)
    };
    let window = |g: &mut Graph, x: mahbot_rlx_ir::NodeId| head_major(g, x, rows, NKV);
    let q4 = head_major(&mut g, q, rows, NH);
    let mut acc: Option<mahbot_rlx_ir::NodeId> = None;
    for layer in 0..layers {
        let (kp, kw) = (cache_row(&mut g, kpre, layer), window(&mut g, kwin));
        let (vp, vw) = (cache_row(&mut g, vpre, layer), window(&mut g, vwin));
        let k = g.add_node(
            Op::Concat { axis: 2 },
            vec![kp, kw],
            Shape::new(&[1, NKV, CACHE + rows, HD], f),
        );
        let v = g.add_node(
            Op::Concat { axis: 2 },
            vec![vp, vw],
            Shape::new(&[1, NKV, CACHE + rows, HD], f),
        );
        let a = g.add_node(
            Op::Attention {
                num_heads: NH,
                head_dim: HD,
                v_head_dim: None,
                mask_kind: MaskKind::Causal,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            vec![q4, k, v],
            Shape::new(&[1, NH, rows, HD], f),
        );
        let t = g.add_node(
            Op::Transpose {
                perm: vec![0, 2, 1, 3],
            },
            vec![a],
            Shape::new(&[1, rows, NH, HD], f),
        );
        let out = g.add_node(
            Op::Reshape {
                new_shape: vec![1, rows as i64, DIM as i64],
            },
            vec![t],
            Shape::new(&[1, rows, DIM], f),
        );
        acc = Some(match acc {
            Some(prev) => g.binary(BinaryOp::Add, prev, out, Shape::new(&[1, rows, DIM], f)),
            None => out,
        });
    }
    g.set_outputs(vec![acc.expect("at least one block")]);
    g
}

fn body_inputs(rows: usize, layers: usize) -> [(&'static str, Vec<f32>); 5] {
    [
        ("q", data(rows * DIM, 0.011, false)),
        ("kpre", data(layers * CACHE * KV_DIM, 0.013, true)),
        ("vpre", data(layers * CACHE * KV_DIM, 0.017, false)),
        ("kwin", data(rows * KV_DIM, 0.019, true)),
        ("vwin", data(rows * KV_DIM, 0.023, false)),
    ]
}

fn as_refs<'a>(xs: &'a [(&'static str, Vec<f32>)]) -> Vec<(&'static str, &'a [f32])> {
    xs.iter().map(|(name, v)| (*name, v.as_slice())).collect()
}

fn run_both(g: Graph, rows: usize, layers: usize) -> (AttentionRoutes, f32) {
    let xs = body_inputs(rows, layers);
    let inputs = as_refs(&xs);
    let cpu = Session::new(Device::Cpu)
        .compile(g.clone())
        .run(&inputs)
        .remove(0);
    let mut gpu_run = Session::new(Device::Gpu).compile(g);
    let _ = gpu_run.run(&inputs); // warm the pipelines, then bracket the counters
    reset_attention_route_counts();
    let gpu = gpu_run.run(&inputs).remove(0);
    let routes = attention_route_counts();
    (routes, max_abs_diff(&gpu, &cpu))
}

#[test]
fn a_two_row_cached_decode_step_takes_the_route() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    let (routes, d) = run_both(cached_body(ROWS, LAYERS), ROWS, LAYERS);
    assert_eq!(
        routes,
        AttentionRoutes {
            decode: 0,
            decomposed: LAYERS as u64,
            serial: 0,
            band: 0,
        },
        "the cached two-row step must take the dense arrangement"
    );
    assert!(
        d < ATTENTION_BAR,
        "cached two-row decode: max_abs {d} vs CPU"
    );
}

#[test]
fn a_one_row_cached_decode_step_keeps_the_decode_kernel() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    let (routes, d) = run_both(cached_body(1, 1), 1, 1);
    assert_eq!(
        routes,
        AttentionRoutes {
            decode: 1,
            decomposed: 0,
            serial: 0,
            band: 0,
        },
        "one query row is the decode kernel's, and the route must not take it"
    );
    assert!(
        d < ATTENTION_BAR,
        "cached one-row decode: max_abs {d} vs CPU"
    );
}

#[test]
fn the_cached_step_vetoes_the_graphs_active_extent_mode() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    let two = WgpuExecutable::compile(cached_body(ROWS, LAYERS));
    assert!(
        !two.test_all_steps_safe_for_active_extent(),
        "the dense arrangement's masked scale must veto the active-extent mode"
    );
    let one = WgpuExecutable::compile(cached_body(1, LAYERS));
    assert!(
        one.test_all_steps_safe_for_active_extent(),
        "the one-row cell on the decode kernel must keep the mode alive"
    );
}

#[test]
fn a_padded_run_keeps_the_live_rows_answers() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    const UPPER: usize = 8;
    let xs = body_inputs(UPPER, LAYERS);
    let inputs = as_refs(&xs);
    let mut padded_run = Session::new(Device::Gpu).compile(cached_body(UPPER, LAYERS));
    let _ = padded_run.run(&inputs).remove(0); // warm, then bracket the counters
    reset_attention_route_counts();
    padded_run.set_active_extent(Some((ROWS, UPPER)));
    let padded = padded_run.run(&inputs).remove(0);
    padded_run.set_active_extent(None);
    let routes = attention_route_counts();
    let live_xs = body_inputs(ROWS, LAYERS);
    let live = as_refs(&live_xs);
    let cpu = Session::new(Device::Cpu)
        .compile(cached_body(ROWS, LAYERS))
        .run(&live)
        .remove(0);
    let d = max_abs_diff(&padded[..ROWS * DIM], &cpu);
    assert_eq!(
        routes,
        AttentionRoutes {
            decode: 0,
            decomposed: LAYERS as u64,
            serial: 0,
            band: 0,
        },
        "the padded {UPPER}-row body must take the dense arrangement"
    );
    assert!(
        d < ATTENTION_BAR,
        "the live rows of a padded {UPPER}-row walk: max_abs {d} vs CPU"
    );
}
