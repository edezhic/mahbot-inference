// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "cpu")]

use mahbot_rlx_ir::{DType, Graph, GraphExt, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};

mod common;

const F: DType = DType::F32;

fn devices() -> Vec<(&'static str, Device)> {
    let mut v = vec![("cpu", Device::Cpu)];
    if mahbot_rlx_runtime::is_available(Device::Gpu) {
        v.push(("wgpu", Device::Gpu));
    }
    v
}

fn kv_graph(dt: DType, batch: usize, seq_cap: usize, width: usize, pos: usize) -> Graph {
    let mut g = Graph::new("kv_append");
    let cache = g.input("cache", Shape::new(&[batch, seq_cap, width], dt));
    let row = g.input("row", Shape::new(&[batch, 1, width], dt));
    let out = g.add_node(
        Op::KvAppend { axis: 1, pos },
        vec![cache, row],
        Shape::new(&[batch, pos + 1, width], dt),
    );
    g.set_outputs(vec![out]);
    g
}

#[test]
fn kv_append_writes_exactly_one_row_on_every_backend() {
    let _gpu = common::serialize_gpu();
    #[cfg(feature = "gpu")]
    const CAP: usize = 8;
    const W: usize = 4;
    for pos in [0usize, 1, 5, CAP - 1] {
        let cache: Vec<f32> = (0..CAP * W).map(|i| i as f32).collect();
        let row: Vec<f32> = (0..W).map(|i| 1000.0 + i as f32).collect();
        let mut full = cache.clone();
        full[pos * W..pos * W + W].copy_from_slice(&row);
        let want = full[..(pos + 1) * W].to_vec();
        for (name, dev) in devices() {
            let mut c = Session::new(dev).compile(kv_graph(F, 1, CAP, W, pos));
            let got = c.run(&[("cache", &cache), ("row", &row)]).remove(0);
            assert_eq!(got, want, "{name} pos={pos}: KvAppend wrote the wrong row");
        }
    }
}

/// A cache declared half must be *planned* half on every backend, not widened back to 32 bits by the arena,
/// and it must still hand back the row it was given. Values are chosen exact in f16, so the round trip is
/// bit-for-bit.
#[test]
fn a_half_width_cache_is_planned_half_and_round_trips_on_every_backend() {
    let _gpu = common::serialize_gpu();
    const CAP: usize = 64;
    const W: usize = 64;
    const POS: usize = 40;
    let cache: Vec<f32> = (0..CAP * W).map(|i| (i % 1024) as f32).collect();
    let row: Vec<f32> = (0..W).map(|i| 1000.0 + i as f32).collect();
    let mut full = cache.clone();
    full[POS * W..POS * W + W].copy_from_slice(&row);
    let want = full[..(POS + 1) * W].to_vec();
    for (name, dev) in devices() {
        let mut wide = Session::new(dev).compile(kv_graph(F, 1, CAP, W, POS));
        let wide_bytes = wide.arena_bytes().expect("the backend reports no arena");
        assert_eq!(
            wide.run(&[("cache", &cache), ("row", &row)]).remove(0),
            want,
            "{name}: the wide cache wrote the wrong row"
        );
        let mut half = Session::new(dev).compile(kv_graph(DType::F16, 1, CAP, W, POS));
        let half_bytes = half.arena_bytes().expect("the backend reports no arena");
        assert_eq!(
            half.run(&[("cache", &cache), ("row", &row)]).remove(0),
            want,
            "{name}: the half cache did not round-trip"
        );
        assert!(
            half_bytes < wide_bytes,
            "{name}: the half cache was re-widened by the arena ({half_bytes} B held, {wide_bytes} B wide)"
        );
    }
}

#[test]
fn kv_append_uses_the_cache_stride_not_the_output_stride() {
    let _gpu = common::serialize_gpu();
    const B: usize = 2;
    const CAP: usize = 8;
    const W: usize = 4;
    let pos = 2usize;
    let cache: Vec<f32> = (0..B * CAP * W).map(|i| i as f32).collect();
    let row: Vec<f32> = (0..B * W).map(|i| 1000.0 + i as f32).collect();
    let mut full = cache.clone();
    for b in 0..B {
        let d = b * CAP * W + pos * W;
        full[d..d + W].copy_from_slice(&row[b * W..b * W + W]);
    }
    let mut want = Vec::with_capacity(B * (pos + 1) * W);
    for b in 0..B {
        let base = b * CAP * W;
        want.extend_from_slice(&full[base..base + (pos + 1) * W]);
    }
    for (name, dev) in devices() {
        let mut c = Session::new(dev).compile(kv_graph(F, B, CAP, W, pos));
        let got = c.run(&[("cache", &cache), ("row", &row)]).remove(0);
        assert_eq!(
            got, want,
            "{name}: batched KvAppend used the wrong row stride"
        );
    }
}

#[test]
fn kv_append_writes_a_row_computed_on_the_device() {
    let _gpu = common::serialize_gpu();
    const CAP: usize = 4;
    const W: usize = 8;
    let f = |d: &[usize]| Shape::new(d, F);
    let mut g = Graph::new("kv_append_computed");
    let cache = g.input("cache", f(&[1, CAP, W]));
    let x = g.input("x", f(&[1, 1, W]));
    let two = g.input("two", f(&[1, 1, W]));
    let row = g.binary(mahbot_rlx_ir::op::BinaryOp::Mul, x, two, f(&[1, 1, W]));
    let out = g.add_node(
        Op::KvAppend {
            axis: 1,
            pos: CAP - 1,
        },
        vec![cache, row],
        f(&[1, CAP, W]),
    );
    g.set_outputs(vec![out]);
    let cache_v: Vec<f32> = (0..CAP * W).map(|i| i as f32).collect();
    let x_v: Vec<f32> = (0..W).map(|i| 100.0 + i as f32).collect();
    let mut want = cache_v.clone();
    for (i, w) in want[(CAP - 1) * W..].iter_mut().enumerate() {
        *w = 2.0 * x_v[i];
    }
    for (name, dev) in devices() {
        let got = Session::new(dev)
            .compile(g.clone())
            .run(&[("cache", &cache_v), ("x", &x_v), ("two", &[2.0; W])])
            .remove(0);
        assert_eq!(got, want, "{name}: the computed row did not land");
    }
}

#[cfg(feature = "gpu")]
const ROW: usize = 4;
const CAP: usize = 4;

#[cfg(feature = "gpu")]
fn feed_graph() -> Graph {
    let mut g = Graph::new("kv_feed");
    let cache = g.input("past_k", Shape::new(&[1, CAP, ROW], F));
    let one = g.param("one", Shape::new(&[1, CAP, ROW], F));
    let out = g.mul(cache, one);
    g.set_outputs(vec![out]);
    g
}

#[test]
#[cfg(feature = "gpu")]
fn a_registered_row_feed_accumulates_into_the_resident_handle() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless(Device::Gpu) {
        return;
    }
    let mut c = Session::new(Device::Gpu).compile(feed_graph());
    c.set_param("one", &[1.0f32; CAP * ROW]);
    c.finalize_params();
    let zeros = vec![0.0f32; CAP * ROW];
    if !c.bind_gpu_handle("past_k", &zeros) || !c.register_kv_row_feed("past_k", 0, None) {
        return;
    }
    let mut seed = zeros.clone();
    seed[0..ROW].copy_from_slice(&[11.0, 12.0, 13.0, 14.0]);
    c.bind_gpu_handle("past_k", &seed);
    let _ = c.run(&[]);
    c.feed_kv_row(0, 1, ROW);
    let out = c.run(&[]);
    assert_eq!(
        &out[0][ROW..2 * ROW],
        &[11.0, 12.0, 13.0, 14.0],
        "the feed moved no bytes"
    );
}

const UPPER: usize = 4;
const D: usize = 3;

fn decode_graph() -> Graph {
    let mut g = Graph::new("resident_kv");
    let past = g.input("past_k", Shape::new(&[UPPER, D], F));
    let new = g.input("k_new", Shape::new(&[1, D], F));
    let grown = g.concat(vec![past, new], 0, Shape::new(&[UPPER + 1, D], F));
    let total = g.sum(grown, vec![0, 1], false);
    g.set_outputs(vec![total, grown]);
    g
}

#[test]
fn cpu_resident_kv_feeds_one_row_per_step() {
    let mut c = Session::new(Device::Cpu).compile(decode_graph());
    let caps = c.capabilities();
    assert!(caps.gpu_handles && caps.kv_resident);
    let mut model = vec![0f32; UPPER * D];
    model[..D].copy_from_slice(&[1.0, 2.0, 3.0]);
    assert!(c.bind_gpu_handle("past_k", &model));
    assert!(c.register_kv_row_feed("past_k", 1, None));
    assert!(c.has_gpu_handle("past_k"));

    for (step, past_len) in (1..=UPPER).enumerate() {
        let k_new: Vec<f32> = (0..D).map(|j| (10 * (step + 1) + j) as f32).collect();
        let outs = c.run_read_outputs(&[("k_new", &k_new)], Some(&[0]));
        assert_eq!(outs.len(), 1, "only the requested output comes back");
        let want: f32 = model.iter().sum::<f32>() + k_new.iter().sum::<f32>();
        assert!(
            (outs[0][0] - want).abs() < 1e-4,
            "step {step}: logits {} != {want} — the run did not see the resident cache",
            outs[0][0]
        );
        let row = c
            .read_output_row(1, UPPER, D)
            .expect("new row of the grown cache");
        assert_eq!(
            row, k_new,
            "step {step}: read_output_row returned the wrong row"
        );
        assert!(c.feed_kv_row(UPPER, past_len, D));
        if past_len < UPPER {
            model[past_len * D..(past_len + 1) * D].copy_from_slice(&k_new);
        }
        assert_eq!(
            c.read_gpu_handle("past_k").as_deref(),
            Some(model.as_slice()),
            "step {step}: handle diverged from the host model"
        );
    }

    let zeros = vec![0f32; UPPER * D];
    let outs = c.run(&[("past_k", &zeros), ("k_new", &[1.0, 1.0, 1.0])]);
    assert!((outs[0][0] - 3.0).abs() < 1e-6);
    assert_eq!(outs.len(), 2, "plain run still returns every output");
}

#[test]
fn cpu_row_reads_stay_in_bounds() {
    let mut c = Session::new(Device::Cpu).compile(decode_graph());
    c.run(&[("past_k", &[0.0; UPPER * D]), ("k_new", &[0.0; D])]);
    assert!(
        c.read_output_row(1, UPPER + 1, D).is_none(),
        "row past the tensor"
    );
    assert!(c.read_output_row(9, 0, D).is_none(), "no such output");
    assert!(
        c.read_gpu_handle_row("past_k", 0, D).is_none(),
        "nothing bound yet"
    );
}
