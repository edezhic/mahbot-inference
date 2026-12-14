// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A windowed prompt, a windowed block over a longer cache, and a decode step behind a mask read
//! only the keys their mask keeps: the sliding window bounds each query row's key range, a `Custom`
//! mask's first visible key raises its low edge, and an f64 reference over exactly those keys is
//! what each answers. Poisoning the keys below that edge proves the blocked walk never reads them.

mod common;

use common::attn::{Run, val};
use mahbot_rlx_ir::op::MaskKind;
use mahbot_rlx_ir::{DType, Graph, Shape};

const NH: usize = 4;
const KVH: usize = 2;
const DH: usize = 64;

/// Compile `g`, fill each named input, run it and return its single output.
fn run(g: &Graph, inputs: &[(&str, &[f32])]) -> Vec<f32> {
    let mut run = Run::new(g, |name, _| {
        inputs
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, d)| d.to_vec())
            .unwrap_or_default()
    });
    run.call();
    run.output(g)
}

/// Softmax-weighted `V` over the keys `keep` admits, in f64, for query row `qi` of head `hi`.
fn reference_row(
    qd: &[f32],
    kd: &[f32],
    vd: &[f32],
    kv_hs: usize,
    hs: usize,
    qi: usize,
    hi: usize,
    keep: impl Fn(usize) -> bool,
) -> Vec<f64> {
    let kv = hi / (NH / KVH);
    let qrow = &qd[qi * hs + hi * DH..][..DH];
    let scale = 1.0 / (DH as f64).sqrt();
    let sc: Vec<f64> = (0..kd.len() / kv_hs)
        .map(|ki| {
            if !keep(ki) {
                return f64::NEG_INFINITY;
            }
            let krow = &kd[ki * kv_hs + kv * DH..][..DH];
            qrow.iter()
                .zip(krow)
                .map(|(&a, &c)| a as f64 * c as f64)
                .sum::<f64>()
                * scale
        })
        .collect();
    let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    // A row the mask hides entirely carries no score at all; the softmax then weighs every key the
    // same, which is what the kernels answer over a masked row.
    let w: Vec<f64> = match mx.is_finite() {
        true => sc.iter().map(|&x| (x - mx).exp()).collect(),
        false => vec![1.0; sc.len()],
    };
    let z: f64 = w.iter().sum();
    (0..DH)
        .map(|d| {
            (0..sc.len())
                .map(|ki| w[ki] * vd[ki * kv_hs + kv * DH + d] as f64)
                .sum::<f64>()
                / z
        })
        .collect()
}

#[test]
fn a_windowed_prompt_reads_only_its_window() {
    let f = DType::F32;
    let (s, w) = (64usize, 8usize);
    let (hs, kv_hs) = (NH * DH, KVH * DH);
    let mut g = Graph::new("attn_window");
    let q = g.input("q", Shape::new(&[1, s, hs], f));
    let k = g.input("k", Shape::new(&[1, s, kv_hs], f));
    let v = g.input("v", Shape::new(&[1, s, kv_hs], f));
    let out = g.attention_kind(
        q,
        k,
        v,
        NH,
        DH,
        MaskKind::SlidingWindow(w),
        Shape::new(&[1, s, hs], f),
    );
    g.set_outputs(vec![out]);
    let qd: Vec<f32> = (0..s * hs).map(|i| val(1, i)).collect();
    let kd: Vec<f32> = (0..s * kv_hs).map(|i| val(2, i)).collect();
    let vd: Vec<f32> = (0..s * kv_hs).map(|i| val(3, i)).collect();
    let got = run(&g, &[("q", &qd), ("k", &kd), ("v", &vd)]);

    let mut worst = 0f64;
    for qi in 0..s {
        for hi in 0..NH {
            let want = reference_row(&qd, &kd, &vd, kv_hs, hs, qi, hi, |ki| {
                ki + w >= qi && ki <= qi
            });
            for (d, w) in want.iter().enumerate() {
                let g = got[qi * hs + hi * DH + d] as f64;
                worst = worst.max((g - w).abs());
            }
        }
    }
    assert!(worst < 1e-5, "max |d| {worst:e}");
}

/// A windowed layer whose cache is longer than its query: the kind's own span bounds the block, and
/// the f64 reference over the keys each row keeps is what the block answers.
#[test]
fn a_windowed_block_over_a_longer_cache_reads_only_the_window() {
    let f = DType::F32;
    let (q_s, k_s, window) = (2usize, 64usize, 8usize);
    // The engine states a query's absolute position as `k_s - q_s` when there is no mask tensor.
    let q_offset = k_s - q_s;
    let (hs, kv_hs) = (NH * DH, KVH * DH);
    let mut g = Graph::new("attn_window_cached");
    let q = g.input("q", Shape::new(&[1, q_s, hs], f));
    let k = g.input("k", Shape::new(&[1, k_s, kv_hs], f));
    let v = g.input("v", Shape::new(&[1, k_s, kv_hs], f));
    let out = g.attention_kind(
        q,
        k,
        v,
        NH,
        DH,
        MaskKind::SlidingWindow(window),
        Shape::new(&[1, q_s, hs], f),
    );
    g.set_outputs(vec![out]);
    let qd: Vec<f32> = (0..q_s * hs).map(|i| val(7, i)).collect();
    let kd: Vec<f32> = (0..k_s * kv_hs).map(|i| val(8, i)).collect();
    let vd: Vec<f32> = (0..k_s * kv_hs).map(|i| val(9, i)).collect();
    let got = run(&g, &[("q", &qd), ("k", &kd), ("v", &vd)]);

    let mut worst = 0f64;
    for qi in 0..q_s {
        let abs = q_offset + qi;
        for hi in 0..NH {
            let want = reference_row(&qd, &kd, &vd, kv_hs, hs, qi, hi, |ki| {
                ki + window >= abs && ki <= abs
            });
            for (d, want) in want.iter().enumerate() {
                let g = got[qi * hs + hi * DH + d] as f64;
                worst = worst.max((g - want).abs());
            }
        }
    }
    assert!(worst < 1e-5, "max |d| {worst:e}");
}

/// A query longer than the cache has rows past its last key. Their window covers no key at all, so
/// the mask hides every one of them and the row answers over the whole range — the span never
/// inverts, and the block's width never goes negative.
#[test]
fn a_query_past_the_caches_last_key_reads_the_whole_range() {
    let f = DType::F32;
    let (q_s, k_s, window) = (48usize, 16usize, 4usize);
    let (hs, kv_hs) = (NH * DH, KVH * DH);
    // A query wider than the cache starts at key 0, so row `qi` sits at absolute position `qi`.
    let mut g = Graph::new("attn_past_the_end");
    let q = g.input("q", Shape::new(&[1, q_s, hs], f));
    let k = g.input("k", Shape::new(&[1, k_s, kv_hs], f));
    let v = g.input("v", Shape::new(&[1, k_s, kv_hs], f));
    let out = g.attention_kind(
        q,
        k,
        v,
        NH,
        DH,
        MaskKind::SlidingWindow(window),
        Shape::new(&[1, q_s, hs], f),
    );
    g.set_outputs(vec![out]);
    let qd: Vec<f32> = (0..q_s * hs).map(|i| val(11, i)).collect();
    let kd: Vec<f32> = (0..k_s * kv_hs).map(|i| val(12, i)).collect();
    let vd: Vec<f32> = (0..k_s * kv_hs).map(|i| val(13, i)).collect();
    let got = run(&g, &[("q", &qd), ("k", &kd), ("v", &vd)]);

    let mut worst = 0f64;
    for qi in 0..q_s {
        for hi in 0..NH {
            let want = reference_row(&qd, &kd, &vd, kv_hs, hs, qi, hi, |ki| {
                ki + window >= qi && ki <= qi
            });
            for (d, want) in want.iter().enumerate() {
                let g = got[qi * hs + hi * DH + d] as f64;
                worst = worst.max((g - want).abs());
            }
        }
    }
    assert!(worst < 1e-5, "max |d| {worst:e}");
}

/// A decode step behind a `Custom` mask answers the f64 reference over the keys the mask keeps: the
/// mask's first visible key is where the walk starts, and it moves the read, not the answer.
#[test]
fn a_masked_decode_step_reads_from_the_masks_first_key() {
    let f = DType::F32;
    let (k_s, floor, keep_hi, last) = (48usize, 16usize, 32usize, 47usize);
    let (hs, kv_hs) = (NH * DH, KVH * DH);
    let qd: Vec<f32> = (0..hs).map(|i| val(4, i)).collect();
    let kd: Vec<f32> = (0..k_s * kv_hs).map(|i| val(5, i)).collect();
    let vd: Vec<f32> = (0..k_s * kv_hs).map(|i| val(6, i)).collect();
    // The append's scratch row keeps the last key; the mask keeps `[floor, keep_hi)`.
    let kept = |ki: usize| (floor..keep_hi).contains(&ki) || ki == last;
    let md: Vec<f32> = (0..k_s)
        .map(|ki| if kept(ki) { 1.0 } else { 0.0 })
        .collect();

    let mut g = Graph::new("attn_masked");
    let q = g.input("q", Shape::new(&[1, 1, hs], f));
    let k = g.input("k", Shape::new(&[1, k_s, kv_hs], f));
    let v = g.input("v", Shape::new(&[1, k_s, kv_hs], f));
    let mask = g.input("mask", Shape::new(&[1, k_s], f));
    let out = g.attention(q, k, v, mask, NH, DH, Shape::new(&[1, 1, hs], f));
    g.set_outputs(vec![out]);
    let bounded = run(&g, &[("q", &qd), ("k", &kd), ("v", &vd), ("mask", &md)]);

    let mut worst = 0f64;
    for hi in 0..NH {
        let want = reference_row(&qd, &kd, &vd, kv_hs, hs, 0, hi, kept);
        for (d, w) in want.iter().enumerate() {
            let g = bounded[hi * DH + d] as f64;
            worst = worst.max((g - w).abs());
        }
    }
    assert!(worst < 1e-5, "max |d| {worst:e}");
}

/// What bounds the walk: the kind's own window, or a `Custom` mask whose first visible key is `Mask`.
enum Bound {
    Window(usize),
    Mask(usize),
}

/// The bound is a read and never an answer: the keys below it are poisoned with NaN in K and V, and
/// the blocked walk — under the product's sliding window, and under a `Custom` mask — answers bit for
/// bit what it answered before. Only this route leaves a trace: its value gemm multiplies a
/// near-zero weight by the poisoned value and carries the NaN out, where the row-at-a-time routes
/// skip a masked key's contribution outright.
#[test]
fn the_blocked_walk_reads_no_key_below_its_bound() {
    let f = DType::F32;
    let (hs, kv_hs) = (NH * DH, KVH * DH);
    for (q_s, k_s, bound) in [
        (40usize, 64usize, Bound::Window(8)),
        (2, 64, Bound::Mask(54)),
    ] {
        let q_offset = k_s - q_s;
        let floor = match bound {
            Bound::Window(w) => q_offset.saturating_sub(w),
            Bound::Mask(f) => f,
        };
        let qd: Vec<f32> = (0..q_s * hs).map(|i| val(4, i)).collect();
        let kd: Vec<f32> = (0..k_s * kv_hs).map(|i| val(5, i)).collect();
        let vd: Vec<f32> = (0..k_s * kv_hs).map(|i| val(6, i)).collect();
        let md: Vec<f32> = (0..k_s)
            .map(|ki| match bound {
                Bound::Mask(f) => f32::from(ki >= f),
                Bound::Window(_) => 0.0,
            })
            .collect();
        let answer = |kd: &[f32], vd: &[f32]| {
            let mut g = Graph::new("attn_bound");
            let q = g.input("q", Shape::new(&[1, q_s, hs], f));
            let k = g.input("k", Shape::new(&[1, k_s, kv_hs], f));
            let v = g.input("v", Shape::new(&[1, k_s, kv_hs], f));
            let shape = Shape::new(&[1, q_s, hs], f);
            let out = match bound {
                Bound::Window(w) => {
                    g.attention_kind(q, k, v, NH, DH, MaskKind::SlidingWindow(w), shape)
                }
                Bound::Mask(_) => {
                    let mask = g.input("mask", Shape::new(&[1, k_s], f));
                    g.attention(q, k, v, mask, NH, DH, shape)
                }
            };
            g.set_outputs(vec![out]);
            let mut inputs = vec![("q", qd.as_slice()), ("k", kd), ("v", vd)];
            if matches!(bound, Bound::Mask(_)) {
                inputs.push(("mask", &md));
            }
            run(&g, &inputs)
        };
        let clean = answer(&kd, &vd);
        let (mut poisoned_k, mut poisoned_v) = (kd.clone(), vd.clone());
        for head in 0..KVH {
            for ki in 0..floor {
                let at = ki * kv_hs + head * DH;
                poisoned_k[at..at + DH].fill(f32::NAN);
                poisoned_v[at..at + DH].fill(f32::NAN);
            }
        }
        assert_eq!(
            answer(&poisoned_k, &poisoned_v),
            clean,
            "the blocked walk never reads a key below key {floor}"
        );
    }
}
