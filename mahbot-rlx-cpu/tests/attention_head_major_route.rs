// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Head-major attention runs the same arithmetic it ran before, a query row at a time on the pool
//! instead of the whole head on the caller's thread: at each geometry the MahBot product emits (tagger,
//! ASR encoder tail, decoder prefill, decode steps, the wake window) the pooled result is compared with
//! the same route on one thread, and the lane block with the scalar loop, and each pair must be the
//! same bits.
mod common;

use std::sync::{Mutex, MutexGuard};

use common::attn::{CASES, Case, Run, graph, keyed, scalar_body, serial};
use mahbot_rlx_ir::op::MaskKind;

fn arm() -> MutexGuard<'static, ()> {
    static ARM: Mutex<()> = Mutex::new(());
    assert!(
        mahbot_rlx_cpu::pool::num_threads() > 1,
        "a one-worker pool runs both head-major arms inline"
    );
    ARM.lock().unwrap_or_else(|e| e.into_inner())
}

fn run_arms(c: &Case, one_thread: bool, scalar: bool) -> Vec<f32> {
    let g = graph(c, true);
    let mut r = Run::new(&g, keyed);
    serial(one_thread);
    scalar_body(scalar);
    r.call();
    r.output(&g)
}

fn assert_same_bits(want: &[f32], got: &[f32], name: &str) {
    assert_eq!(want.len(), got.len(), "{name}: output length");
    for (i, (w, g)) in want.iter().zip(got).enumerate() {
        assert_eq!(
            w.to_bits(),
            g.to_bits(),
            "{name}: element {i} is {g:e}, the reference gives {w:e}"
        );
    }
}

#[test]
fn the_pool_is_the_one_thread_route() {
    let _arm = arm();
    for c in CASES {
        let one_thread = run_arms(c, true, false);
        let pooled = run_arms(c, false, false);
        assert_same_bits(&one_thread, &pooled, c.name);
        assert_same_bits(&pooled, &run_arms(c, false, false), c.name);
    }
}

#[test]
fn the_lane_kernels_are_the_scalar_loops() {
    let _arm = arm();
    for c in CASES {
        let want = run_arms(c, false, true);
        let got = run_arms(c, false, false);
        assert_same_bits(&want, &got, c.name);
    }
}

#[test]
fn keeps_the_logit_softcap() {
    let _arm = arm();
    let capped = *CASES
        .iter()
        .find(|c| c.softcap.is_some())
        .expect("a capped row in the table");
    let one_thread = run_arms(&capped, true, false);
    let pooled = run_arms(&capped, false, false);
    let uncapped = Case {
        softcap: None,
        ..capped
    };
    let bites = common::max_rel_err(&pooled, &run_arms(&uncapped, false, false));
    assert_same_bits(&one_thread, &pooled, capped.name);
    assert!(
        bites > 1e-2,
        "the logit soft-cap did not reach a head-major input ({bites:e})"
    );
}

#[test]
fn matches_an_f64_reference() {
    let _arm = arm();
    for c in CASES
        .iter()
        .filter(|c| c.name == "tagger 252" || c.name == "prefill 111" || c.name == "sliding 47")
    {
        let got = run_arms(c, false, false);
        let (b, s, ks, h, kv, d) = (c.batch, c.seq, c.kv_seq, c.heads, c.kv_heads, c.head_dim);
        let scale = 1.0 / (d as f64).sqrt();
        let q = keyed("q", b * h * s * d);
        let kk = keyed("k", b * kv * ks * d);
        let vv = keyed("v", b * kv * ks * d);
        let mask = keyed("mask", b * ks);
        let mut worst_d = 0f64;
        for bi in 0..b {
            for hi in 0..h {
                let kv_hi = hi * kv / h;
                for qi in 0..s {
                    let qrow = &q[(bi * h + hi) * s * d + qi * d..][..d];
                    let sc: Vec<f64> = (0..ks)
                        .map(|ki| {
                            let live =
                                !matches!(c.mask, MaskKind::Custom) || mask[bi * ks + ki] > 0.0;
                            let q_abs = qi + ks.saturating_sub(s);
                            let visible = match c.mask {
                                MaskKind::Causal => ki <= q_abs,
                                MaskKind::SlidingWindow(w) => ki <= q_abs && ki + w >= q_abs,
                                _ => true,
                            };
                            if !live || !visible {
                                return f64::NEG_INFINITY;
                            }
                            let krow = &kk[(bi * kv + kv_hi) * ks * d + ki * d..][..d];
                            qrow.iter()
                                .zip(krow)
                                .map(|(&a, &c)| a as f64 * c as f64)
                                .sum::<f64>()
                                * scale
                        })
                        .collect();
                    let max = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let ex: Vec<f64> = sc.iter().map(|&x| (x - max).exp()).collect();
                    let sum: f64 = ex.iter().sum();
                    for di in 0..d {
                        let want: f64 = (0..ks)
                            .map(|ki| {
                                let vrow = &vv[(bi * kv + kv_hi) * ks * d + ki * d..][..d];
                                ex[ki] / sum * vrow[di] as f64
                            })
                            .sum();
                        let have = got[(bi * h + hi) * s * d + qi * d + di] as f64;
                        worst_d = worst_d.max((have - want).abs());
                    }
                }
            }
        }
        assert!(
            worst_d < 1e-5,
            "{}: {worst_d:e} from the f64 reference",
            c.name
        );
    }
}
