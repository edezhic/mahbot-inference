// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
mod common;

use common::{ATTENTION_BAR, data, max_abs_diff, route_lock};
use mahbot_rlx_ir::op::MaskKind;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};
use mahbot_rlx_wgpu::backend::{ATTENTION_DECOMPOSE_MIN_Q, WgpuExecutable};
use mahbot_rlx_wgpu::kernels::{
    AttentionRoutes, attention_route_counts, reset_attention_route_counts,
};
fn chain(b: usize, rows: usize, lk: usize, nh: usize, hd: usize, kind: MaskKind) -> (Graph, bool) {
    let dim = nh * hd;
    let f = DType::F32;
    let mut g = Graph::new("attn_rows");
    let q = g.input("q", Shape::new(&[b, rows, dim], f));
    let k = g.input("k", Shape::new(&[b, lk, dim], f));
    let v = g.input("v", Shape::new(&[b, lk, dim], f));
    let carries_mask = matches!(kind, MaskKind::Custom | MaskKind::Bias);
    let mut inputs = vec![q, k, v];
    if carries_mask {
        let mask = g.input(
            "mask",
            match kind {
                MaskKind::Bias => Shape::new(&[b, nh, rows, lk], f),
                _ => Shape::new(&[b, lk], f),
            },
        );
        inputs.push(mask);
    }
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
        inputs,
        Shape::new(&[b, rows, dim], f),
    );
    g.set_outputs(vec![y]);
    (g, carries_mask)
}

fn chain_bhsd(
    b: usize,
    rows: usize,
    lk: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    kind: MaskKind,
) -> Graph {
    let f = DType::F32;
    let mut g = Graph::new("attn_rows_bhsd");
    let q = g.input("q", Shape::new(&[b, nh, rows, hd], f));
    let k = g.input("k", Shape::new(&[b, nkv, lk, hd], f));
    let v = g.input("v", Shape::new(&[b, nkv, lk, hd], f));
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
        Shape::new(&[b, nh, rows, hd], f),
    );
    g.set_outputs(vec![y]);
    g
}

fn mask_data(kind: MaskKind, b: usize, rows: usize, lk: usize, nh: usize) -> Vec<f32> {
    match kind {
        MaskKind::Custom => (0..b * lk)
            .map(|i| if i % 7 == 0 { 0.0 } else { 1.0 })
            .collect(),
        _ => (0..b * nh * rows * lk)
            .map(|i| {
                let s = (i % lk) as f32;
                let h = (i / lk) % nh;
                (s * 0.02 + h as f32 * 0.05).sin() * 0.5
            })
            .collect(),
    }
}

fn run_graph(g: Graph, inputs: &[(&str, &[f32])]) -> (Vec<f32>, AttentionRoutes, f64) {
    let mut c = Session::new(Device::Gpu).compile(g);
    let _ = c.run(inputs).remove(0);
    reset_attention_route_counts();
    let start = mahbot_rlx_runtime::Tick::now();
    let out = c.run(inputs).remove(0);
    let us = mahbot_rlx_runtime::Tick::now().elapsed_us(start);
    (out, attention_route_counts(), us)
}

fn run_case(
    b: usize,
    rows: usize,
    lk: usize,
    nh: usize,
    hd: usize,
    kind: MaskKind,
) -> (Vec<f32>, AttentionRoutes, f32, f64) {
    let dim = nh * hd;
    let (g, carries_mask) = chain(b, rows, lk, nh, hd, kind);
    let q = data(b * rows * dim, 0.011, false);
    let k = data(b * lk * dim, 0.013, true);
    let v = data(b * lk * dim, 0.017, false);
    let mask = mask_data(kind, b, rows, lk, nh);
    let mut inputs: Vec<(&str, &[f32])> = vec![("q", &q), ("k", &k), ("v", &v)];
    if carries_mask {
        inputs.push(("mask", &mask));
    }
    let (gpu, routes, us) = run_graph(g.clone(), &inputs);
    let cpu = Session::new(Device::Cpu).compile(g).run(&inputs).remove(0);
    let d = max_abs_diff(&gpu, &cpu);
    (gpu, routes, d, us)
}

fn rows_shape(b: usize, rows: usize, lk: usize, kind: MaskKind) {
    const NH: usize = 8;
    const HD: usize = 64;
    let (_, routes, d, _us) = run_case(b, rows, lk, NH, HD, kind);
    assert!(
        rows >= ATTENTION_DECOMPOSE_MIN_Q as usize,
        "rows={rows} is below the route's floor, so this case would not test it"
    );
    assert_eq!(
        routes,
        AttentionRoutes {
            decode: 0,
            decomposed: 1,
            serial: 0,
            band: 0,
        },
        "batch={b} rows={rows} lk={lk} {kind:?}: the step must take the dense arrangement"
    );
    assert!(
        d < ATTENTION_BAR,
        "batch={b} rows={rows} lk={lk} {kind:?}: max_abs {d} vs CPU"
    );
}

#[test]
fn many_row_shapes_take_the_route_and_match_cpu() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    rows_shape(1, 64, 256, MaskKind::Causal);
    rows_shape(2, 64, 256, MaskKind::Causal);
}

#[test]
fn a_one_row_short_key_step_takes_the_decode_form() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    const NH: usize = 16;
    const HD: usize = 128;
    const BAND_BAR: f32 = 4.0 * ATTENTION_BAR;
    for lk in [1usize, 2, 3, 4, 8, 16] {
        let (_, routes, d, _us) = run_case(1, 1, lk, NH, HD, MaskKind::None);
        assert_eq!(
            routes,
            AttentionRoutes {
                decode: 1,
                decomposed: 0,
                serial: 0,
                band: 0,
            },
            "one query row over {lk} keys is the lane-parallel form's"
        );
        assert!(d < BAND_BAR, "the decode form: max_abs {d} vs CPU");
    }
}

#[test]
fn a_causal_step_shorter_in_keys_than_rows_takes_the_route() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    const NH: usize = 8;
    const HD: usize = 64;
    let (_, routes, d, _us) = run_case(1, 4, 2, NH, HD, MaskKind::Causal);
    assert_eq!(
        routes,
        AttentionRoutes {
            decode: 0,
            decomposed: 1,
            serial: 0,
            band: 0,
        },
        "four query rows over two causal keys is the route's"
    );
    assert!(
        d < ATTENTION_BAR,
        "causal rows past the key sequence: max_abs {d} vs CPU"
    );
}

#[test]
fn route_mask_kinds_match_cpu() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    for rows in [ATTENTION_DECOMPOSE_MIN_Q as usize, 48] {
        for kind in [
            MaskKind::None,
            MaskKind::Causal,
            MaskKind::SlidingWindow(2),
            MaskKind::Custom,
            MaskKind::Bias,
        ] {
            rows_shape(1, rows, 192, kind);
        }
    }
}

#[test]
fn a_prompt_wider_than_the_window_takes_the_band_kernel() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    const ROWS: usize = 192;
    const NH: usize = 8;
    const HD: usize = 64;
    let (_, routes, d, _us) = run_case(1, ROWS, ROWS, NH, HD, MaskKind::SlidingWindow(16));
    assert_eq!(
        routes,
        AttentionRoutes {
            decode: 0,
            decomposed: 0,
            serial: 0,
            band: 1,
        },
        "a {ROWS}-row prompt over {ROWS} keys and a 16-key window is the band kernel's"
    );
    // The band entry's own bar at its f32 tile: it sums a row's score in chunk partials where the
    // processor sums it serially (`attention_band_parity`'s `BAND_BAR_F32`).
    const BAND_F32_BAR: f32 = 1e-5;
    assert!(
        d < BAND_F32_BAR,
        "the band walk over a causal window: max_abs {d} vs CPU"
    );
    // One key past the window's reach is where it starts to bind: `window + 2` rows is the boundary
    // from the outside, and it must take the band the same way.
    let (_, routes, _, _) = run_case(1, ROWS, ROWS, NH, HD, MaskKind::SlidingWindow(ROWS - 2));
    assert_eq!(
        routes,
        AttentionRoutes {
            decode: 0,
            decomposed: 0,
            serial: 0,
            band: 1,
        },
        "a {ROWS}-row prompt over {ROWS} keys and a {}-key window hides a key, so it is the band's",
        ROWS - 2
    );
}

#[test]
fn a_prompt_inside_the_window_keeps_the_arrangement_it_had() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    const ROWS: usize = 192;
    const NH: usize = 8;
    const HD: usize = 64;
    // A row keeps the window's keys plus the one being appended, so a prompt of `window + 1` rows is
    // the widest one the window hides nothing from — the boundary, from the inside.
    let (_, routes, d, _us) = run_case(1, ROWS, ROWS, NH, HD, MaskKind::SlidingWindow(ROWS - 1));
    assert_eq!(
        routes,
        AttentionRoutes {
            decode: 0,
            decomposed: 1,
            serial: 0,
            band: 0,
        },
        "a window that reaches every key is no band, so the step keeps the dense arrangement"
    );
    assert!(
        d < ATTENTION_BAR,
        "the dense arrangement under an inert window: max_abs {d} vs CPU"
    );
}

const CROSS_ONE_ROW_ROWS: usize = 1;
const CROSS_DENSE_ROWS: usize = 2;
const CROSS_LK: usize = 32;
const CROSS_NH: usize = 8;
const CROSS_HD: usize = 64;

#[test]
fn the_two_arrangements_agree_on_their_shared_row() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    let dim = CROSS_NH * CROSS_HD;
    let one_row = chain(
        1,
        CROSS_ONE_ROW_ROWS,
        CROSS_LK,
        CROSS_NH,
        CROSS_HD,
        MaskKind::Causal,
    )
    .0;
    let dense = chain(
        1,
        CROSS_DENSE_ROWS,
        CROSS_LK,
        CROSS_NH,
        CROSS_HD,
        MaskKind::Causal,
    )
    .0;
    let q = data(CROSS_DENSE_ROWS * dim, 0.011, false);
    let k = data(CROSS_LK * dim, 0.013, true);
    let v = data(CROSS_LK * dim, 0.017, false);
    let run = |g: Graph, qs: &[f32]| -> (Vec<f32>, AttentionRoutes, f64) {
        let inputs: Vec<(&str, &[f32])> = vec![("q", qs), ("k", &k), ("v", &v)];
        run_graph(g, &inputs)
    };
    let shared = (CROSS_DENSE_ROWS - 1) * dim;
    let (one_row_out, one_row_routes, _one_row_us) = run(one_row, &q[shared..shared + dim]);
    let (dense_out, dense_routes, _dense_us) = run(dense, &q[..CROSS_DENSE_ROWS * dim]);
    assert_eq!(
        one_row_routes,
        AttentionRoutes {
            decode: 1,
            decomposed: 0,
            serial: 0,
            band: 0,
        },
        "one query row over {CROSS_LK} keys must take the lane-parallel form"
    );
    assert_eq!(
        dense_routes,
        AttentionRoutes {
            decode: 0,
            decomposed: 1,
            serial: 0,
            band: 0,
        },
        "{CROSS_DENSE_ROWS} query rows over {CROSS_LK} keys must take the dense arrangement"
    );
    let cross = max_abs_diff(&dense_out[shared..shared + dim], &one_row_out);
    assert!(
        cross < ATTENTION_BAR,
        "the one-row and dense arrangements disagree on the shared row: max_abs {cross}"
    );
}

#[test]
fn the_scratch_budget_bounds_the_route() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    rows_shape(1, 64, 4096, MaskKind::Causal);
    const DIM: usize = 8 * 64;
    let (g, carries_mask) = chain(1, 4096, 4096, 8, 64, MaskKind::Causal);
    assert!(!carries_mask, "a causal step carries no mask");
    let q = data(4096 * DIM, 0.011, false);
    let k = data(4096 * DIM, 0.013, true);
    let v = data(4096 * DIM, 0.017, false);
    let (_, routes, _) = run_graph(g, &[("q", &q), ("k", &k), ("v", &v)]);
    assert_eq!(
        routes,
        AttentionRoutes {
            decode: 0,
            decomposed: 0,
            serial: 1,
            band: 0,
        },
        "a shape over the route's 512 MiB scratch cap must keep the fused kernel"
    );
}

#[test]
fn a_dense_square_step_the_band_admission_refuses_is_counted() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    let g = chain_bhsd(1, 8192, 8192, 4, 4, 96, MaskKind::None);
    let exe = WgpuExecutable::compile(g);
    let steps = exe.test_step_names();
    assert_eq!(
        exe.attention_band_declines(),
        1,
        "the 96-wide dense square step is one the band admission refuses"
    );
    assert_eq!(
        exe.attention_dense_coop_declines(),
        0,
        "and one the cooperative form never admitted, so not a decline of its own"
    );
    assert_eq!(
        steps,
        vec!["attention"],
        "the step keeps the fused walk — not the many-row arm, whose whole square \
         the plan did not book a region for"
    );
    let coop = WgpuExecutable::compile(chain_bhsd(1, 8192, 8192, 4, 4, 192, MaskKind::None));
    assert_eq!(
        coop.attention_band_declines(),
        0,
        "a 192-wide step the cooperative form booked is not a band decline: its route \
         is the cooperative form, and the band kernel's refusal is what it keeps only \
         where the adapter declines that form"
    );
}

#[test]
fn the_route_keeps_its_planned_extent_under_an_active_extent_hint() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    const UPPER: usize = 192;
    const ACTUAL: usize = 96;
    const NH: usize = 8;
    const HD: usize = 64;
    const ROWS: usize = 48;
    let dim = NH * HD;
    let (g, _) = chain(1, ROWS, UPPER, NH, HD, MaskKind::Custom);
    let q = data(ROWS * dim, 0.011, false);
    let k = data(UPPER * dim, 0.013, true);
    let v = data(UPPER * dim, 0.017, false);
    let mask: Vec<f32> = (0..UPPER)
        .map(|i| if i < ACTUAL { 1.0 } else { 0.0 })
        .collect();
    let inputs: Vec<(&str, &[f32])> = vec![("q", &q), ("k", &k), ("v", &v), ("mask", &mask)];
    let mut c = Session::new(Device::Gpu).compile(g.clone());
    let _ = c.run(&inputs).remove(0);
    reset_attention_route_counts();
    c.set_active_extent(Some((ACTUAL, UPPER)));
    let gpu = c.run(&inputs).remove(0);
    c.set_active_extent(None);
    let routes = attention_route_counts();
    assert_eq!(
        routes,
        AttentionRoutes {
            decode: 0,
            decomposed: 1,
            serial: 0,
            band: 0,
        },
        "the masked scale vetoes the active extent for the whole graph, so the \
         planned {ROWS}-row step must take the dense arrangement"
    );
    let cpu = Session::new(Device::Cpu).compile(g).run(&inputs).remove(0);
    let d = max_abs_diff(&gpu, &cpu);
    assert!(
        d < ATTENTION_BAR,
        "patched many-row walk: max_abs {d} vs CPU"
    );
}

#[test]
fn the_decline_count_is_per_graph_and_zero_where_the_route_fires() {
    if common::no_gpu_device() {
        return;
    }
    let rows = ATTENTION_DECOMPOSE_MIN_Q as usize;
    let (above, _) = chain(1, rows, 192, 8, 64, MaskKind::Causal);
    assert_eq!(
        WgpuExecutable::compile(above).attention_window_declines(),
        0,
        "{rows} query rows are at or above the floor, so the step asks for the route; a count \
         here means this adapter's bind window does not reach the plan's regions"
    );
    let (below, _) = chain(1, 1, 192, 8, 64, MaskKind::Causal);
    assert_eq!(
        WgpuExecutable::compile(below).attention_window_declines(),
        0,
        "one query row over 192 keys is the decode form's: the shape's own answer, not a \
         decline"
    );
}

fn unrolled_rank4(b: usize, rows: usize, lk: usize, nh: usize, hd: usize) -> Graph {
    let f = DType::F32;
    let dim = nh * hd;
    let mut g = Graph::new("attn_rows_unrolled");
    let unroll = |g: &mut Graph, name: &str, seq: usize| -> mahbot_rlx_ir::NodeId {
        let packed = g.input(name, Shape::new(&[b, seq, dim], f));
        g.add_node(
            Op::Reshape {
                new_shape: vec![b as i64, seq as i64, nh as i64, hd as i64],
            },
            vec![packed],
            Shape::new(&[b, seq, nh, hd], f),
        )
    };
    let (q, k, v) = (
        unroll(&mut g, "q", rows),
        unroll(&mut g, "k", lk),
        unroll(&mut g, "v", lk),
    );
    let y = g.add_node(
        Op::Attention {
            num_heads: nh,
            head_dim: hd,
            v_head_dim: None,
            mask_kind: MaskKind::None,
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

fn packed_rank4(b: usize, rows: usize, nh: usize, hd: usize) -> Graph {
    let f = DType::F32;
    let dim = nh * hd;
    let mut g = Graph::new("attn_rows_packed_rank4");
    let packed = g.input("qkv", Shape::new(&[b, rows, 3 * dim], f));
    let view = g.add_node(
        Op::Reshape {
            new_shape: vec![b as i64, rows as i64, 3, nh as i64, hd as i64],
        },
        vec![packed],
        Shape::new(&[b, rows, 3, nh, hd], f),
    );
    let operand = |g: &mut Graph, start: usize| -> mahbot_rlx_ir::NodeId {
        let narrow = g.add_node(
            Op::Narrow {
                axis: 2,
                start,
                len: 1,
            },
            vec![view],
            Shape::new(&[b, rows, 1, nh, hd], f),
        );
        g.add_node(
            Op::Reshape {
                new_shape: vec![b as i64, rows as i64, nh as i64, hd as i64],
            },
            vec![narrow],
            Shape::new(&[b, rows, nh, hd], f),
        )
    };
    let (q, k, v) = (operand(&mut g, 0), operand(&mut g, 1), operand(&mut g, 2));
    let y = g.add_node(
        Op::Attention {
            num_heads: nh,
            head_dim: hd,
            v_head_dim: None,
            mask_kind: MaskKind::None,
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

fn packed_rank3(b: usize, rows: usize, nh: usize, hd: usize) -> Graph {
    let f = DType::F32;
    let dim = nh * hd;
    let mut g = Graph::new("attn_rows_packed_rank3");
    let packed = g.input("qkv", Shape::new(&[b, rows, 3 * dim], f));
    let operand = |g: &mut Graph, start: usize| -> mahbot_rlx_ir::NodeId {
        g.add_node(
            Op::Narrow {
                axis: 2,
                start,
                len: dim,
            },
            vec![packed],
            Shape::new(&[b, rows, dim], f),
        )
    };
    let (q, k, v) = (
        operand(&mut g, 0),
        operand(&mut g, dim),
        operand(&mut g, 2 * dim),
    );
    let y = g.add_node(
        Op::Attention {
            num_heads: nh,
            head_dim: hd,
            v_head_dim: None,
            mask_kind: MaskKind::None,
            score_scale: None,
            attn_logit_softcap: None,
            kv_pack: None,
        },
        vec![q, k, v],
        Shape::new(&[b, rows, dim], f),
    );
    g.set_outputs(vec![y]);
    g
}

fn cpu_attention_rows_first(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    b: usize,
    rows: usize,
    lk: usize,
    nh: usize,
    hd: usize,
) -> Vec<f32> {
    let hs = nh * hd;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut out = vec![0.0f32; b * rows * hs];
    for bi in 0..b {
        for qi in 0..rows {
            for hi in 0..nh {
                let q_base = bi * rows * hs + qi * hs + hi * hd;
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                let mut acc = vec![0.0f32; hd];
                for ki in 0..lk {
                    let k_base = bi * lk * hs + ki * hs + hi * hd;
                    let mut score = 0.0f32;
                    for d in 0..hd {
                        score += q[q_base + d] * k[k_base + d];
                    }
                    score *= scale;
                    let m_new = m.max(score);
                    let e_old = (m - m_new).exp();
                    let e_cur = (score - m_new).exp();
                    l = e_old * l + e_cur;
                    let v_base = bi * lk * hs + ki * hs + hi * hd;
                    for d in 0..hd {
                        acc[d] = e_old * acc[d] + e_cur * v[v_base + d];
                    }
                    m = m_new;
                }
                let inv_l = 1.0 / l;
                for d in 0..hd {
                    out[q_base + d] = acc[d] * inv_l;
                }
            }
        }
    }
    out
}

#[test]
fn a_coincident_extent_computes_as_its_graph_lays_it_out() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    const HD: usize = 64;
    const LK: usize = 40;
    for (nh, rows) in [(16usize, 13usize), (16, 16), (16, 32), (32, 32)] {
        let dim = nh * HD;
        let q = data(rows * dim, 0.011, false);
        let k = data(LK * dim, 0.013, true);
        let v = data(LK * dim, 0.017, false);
        let inputs: Vec<(&str, &[f32])> = vec![("q", &q), ("k", &k), ("v", &v)];
        let (rank3, rank3_routes, _) =
            run_graph(chain(1, rows, LK, nh, HD, MaskKind::None).0, &inputs);
        let (rank4, rank4_routes, _) = run_graph(unrolled_rank4(1, rows, LK, nh, HD), &inputs);
        let cross = max_abs_diff(&rank4, &rank3);
        let want = cpu_attention_rows_first(&q, &k, &v, 1, rows, LK, nh, HD);
        let against_reference = max_abs_diff(&rank4, &want);
        assert_eq!(
            rank4_routes, rank3_routes,
            "rows={rows} heads={nh}: which way an operand is spelled must not move the step's \
             arrangement"
        );
        assert!(
            cross <= ATTENTION_BAR,
            "rows={rows} heads={nh}: the rank-4 rows-first spelling must compute the rank-3 \
             spelling's own numbers — the key length off the row axis, {LK}, and not the head \
             axis' {nh}: max_abs {cross}"
        );
        assert!(
            against_reference <= 1e-5,
            "rows={rows} heads={nh}: the rows-first spelling against the reference written in \
             this file: max_abs {against_reference}"
        );
    }
    const NH: usize = 16;
    let rows = NH;
    let dim = NH * HD;
    let packed = data(rows * 3 * dim, 0.007, false);
    let inputs: Vec<(&str, &[f32])> = vec![("qkv", &packed)];
    let (unrolled, unrolled_routes, _) = run_graph(packed_rank4(1, rows, NH, HD), &inputs);
    let (narrowed, narrowed_routes, _) = run_graph(packed_rank3(1, rows, NH, HD), &inputs);
    let d = max_abs_diff(&unrolled, &narrowed);
    assert_eq!(
        unrolled_routes, narrowed_routes,
        "the packed step's two spellings must take one arrangement"
    );
    assert!(
        d <= ATTENTION_BAR,
        "the packed rank-4 spelling must compute the rank-3 narrows of the same parent's own \
         numbers: max_abs {d}"
    );
}
