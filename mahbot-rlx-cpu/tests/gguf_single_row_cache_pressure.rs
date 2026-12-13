// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Natalya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! A single-row packed (GGUF) multiply must not change its *route* when the dequant cache cannot hold
//! the model — one row per call over packed weights whose f32 form exceeds the budget, the decode shape
//! of a quantized transformer harness.
mod common;

use common::{activation, max_rel_err, packed};
use mahbot_rlx_cpu::dequant_cache::clear_dequant_cache;
use mahbot_rlx_cpu::gguf_matmul::gguf_matmul_bt_dispatch_at;
use mahbot_rlx_cpu::routing::{
    multi_row_refusal, q8_0_arm_ignores_cache, quantizes_activation, rounds_to_q8k,
    rounds_to_q8k_at,
};
use mahbot_rlx_gguf::{GgmlType, Q8K_BLOCK_BYTES, QK_K};
use mahbot_rlx_ir::quant::QuantScheme;

const K: usize = 1024;
const N: usize = 64;
const BUDGET: usize = 64 * 1024;
const TOL: f32 = 1e-4;

const SCHEMES: [(QuantScheme, GgmlType); 5] = [
    (QuantScheme::GgufQ6K, GgmlType::Q6K),
    (QuantScheme::GgufQ4K, GgmlType::Q4K),
    (QuantScheme::GgufQ5K, GgmlType::Q5K),
    (QuantScheme::GgufQ8_0, GgmlType::Q8_0),
    (QuantScheme::GgufQ8K, GgmlType::Q8K),
];

fn quantised_activation_row(x: &[f32]) -> Vec<f32> {
    let mut y = vec![0u8; K / QK_K * Q8K_BLOCK_BYTES];
    mahbot_rlx_gguf::quantize_q8_k_row(x, &mut y);
    let mut out = vec![0f32; K];
    for b in 0..K / QK_K {
        let mut blk = [0f32; QK_K];
        mahbot_rlx_gguf::dequant_q8_k_block(&y[b * Q8K_BLOCK_BYTES..], &mut blk);
        out[b * QK_K..(b + 1) * QK_K].copy_from_slice(&blk);
    }
    out
}

fn reference(x: &[f32], w: &[u8], ggml: GgmlType, m: usize, quantised: bool) -> Vec<f32> {
    use std::borrow::Cow;
    let dq =
        mahbot_rlx_gguf::dequant_typed(ggml, w, K * N, "test weight").expect("test weight dequant");
    let mut out = vec![0f32; m * N];
    for row in 0..m {
        let act = &x[row * K..(row + 1) * K];
        let act = if quantised {
            Cow::Owned(quantised_activation_row(act))
        } else {
            Cow::Borrowed(act)
        };
        for j in 0..N {
            let mut acc = 0f64;
            for p in 0..K {
                acc += f64::from(dq[j * K + p]) * f64::from(act[p]);
            }
            out[row * N + j] = acc as f32;
        }
    }
    out
}

fn tensors(ggml: GgmlType) -> Vec<(usize, Vec<u8>)> {
    (0..3).map(|t| (t * 4096, packed(ggml, K, N, t))).collect()
}

#[test]
fn single_row_packed_multiply_is_cache_pressure_independent() {
    let _cache_on = mahbot_rlx_ir::env::scoped("RLX_DEQUANT_CACHE", "1");
    let _legacy = mahbot_rlx_ir::env::scoped("RLX_GGUF_MATMUL_LEGACY", "0");
    let _fused_min_n = mahbot_rlx_ir::env::scoped("RLX_Q4K_FUSED_MIN_N", usize::MAX.to_string());
    let _q4k_exact = mahbot_rlx_ir::env::scoped("RLX_Q4K_EXACT_GEMV", "0");
    let _q6k_exact = mahbot_rlx_ir::env::scoped("RLX_Q6K_EXACT_GEMV", "0");
    let _q8_0_exact = mahbot_rlx_ir::env::scoped("RLX_Q8_0_EXACT_GEMV", "0");
    let _reproducible = mahbot_rlx_ir::env::scoped("RLX_REPRODUCIBLE", "0");

    let blobs: Vec<Vec<(usize, Vec<u8>)>> = SCHEMES.iter().map(|(_, g)| tensors(*g)).collect();
    let x = activation(K);

    let cached = cfg!(rlx_cpu_blas) && !mahbot_rlx_cpu::config::portable();
    let _budget = mahbot_rlx_ir::env::scoped("RLX_DEQUANT_CACHE_MAX_BYTES", BUDGET.to_string());
    clear_dequant_cache();
    for ((scheme, ggml), blobs) in SCHEMES.iter().zip(&blobs) {
        let oracle_rounds = q8_0_arm_ignores_cache(K, N, blobs[0].1.len(), *scheme);
        let wants: Vec<Vec<f32>> = if cached {
            blobs
                .iter()
                .map(|(_, w)| reference(&x, w, *ggml, 1, oracle_rounds))
                .collect()
        } else {
            Vec::new()
        };
        let mut first: Option<Vec<Vec<f32>>> = None;
        for pass in 0..3 {
            let got: Vec<Vec<f32>> = blobs
                .iter()
                .map(|(w_off, bytes)| {
                    let mut out = vec![0f32; N];
                    gguf_matmul_bt_dispatch_at(&x, bytes, &mut out, 1, K, N, *scheme, *w_off);
                    out
                })
                .collect();
            if cached {
                for (t, out) in got.iter().enumerate() {
                    let err = max_rel_err(out, &wants[t]);
                    assert!(
                        err < TOL,
                        "{scheme:?} tensor {t} pass {pass}: max rel err {err} vs the engine's \
                         32-bit dequant route — the single-row multiply must not change its route \
                         under cache pressure"
                    );
                }
            }
            match &first {
                Some(prev) => {
                    let bound = if quantizes_activation(*scheme) {
                        1e-5
                    } else {
                        TOL
                    };
                    for (t, out) in got.iter().enumerate() {
                        let drift = max_rel_err(out, &prev[t]);
                        assert!(
                            drift < bound,
                            "{scheme:?} tensor {t}: pass {pass} drifted from pass 0 by {drift} — \
                             the result depends on cache state"
                        );
                    }
                }
                None => first = Some(got),
            }
        }
    }

    {
        let _cache_off = mahbot_rlx_ir::env::scoped("RLX_DEQUANT_CACHE", "0");
        for ((scheme, ggml), blobs) in SCHEMES.iter().zip(&blobs) {
            if quantizes_activation(*scheme) && !rounds_to_q8k(*scheme) {
                println!(
                    "{scheme:?}: this build's single-row arm rounds to 32-element int8 blocks, \
                     which this harness has no oracle for — not measured here"
                );
                continue;
            }
            let quantised = rounds_to_q8k_at(K, N, blobs[0].1.len(), *scheme);
            for (t, (w_off, bytes)) in blobs.iter().enumerate() {
                let want = reference(&x, bytes, *ggml, 1, quantised);
                let mut out = vec![0f32; N];
                gguf_matmul_bt_dispatch_at(&x, bytes, &mut out, 1, K, N, *scheme, *w_off);
                let err = max_rel_err(&out, &want);
                assert!(
                    err < TOL,
                    "{scheme:?} tensor {t} with the cache off: max rel err {err}"
                );
            }
        }
    }

    // A batch of rows against one packed weight is the multi-row route's, which rounds every row's
    // activation to Q8_K exactly as the single-row arm does — so the oracle is the rounded one
    // wherever the route takes the shape.
    let m = 2;
    let xm: Vec<f32> = (0..m * K).map(|i| 0.001 * i as f32 - 0.5).collect();
    for (scheme, ggml) in [
        (QuantScheme::GgufQ6K, GgmlType::Q6K),
        (QuantScheme::GgufQ4K, GgmlType::Q4K),
    ] {
        let rounded = multi_row_refusal(m, K, N, scheme).is_none();
        for (w_off, bytes) in tensors(ggml) {
            let want = reference(&xm, &bytes, ggml, m, rounded);
            let mut out = vec![0f32; m * N];
            gguf_matmul_bt_dispatch_at(&xm, &bytes, &mut out, m, K, N, scheme, w_off);
            let err = max_rel_err(&out, &want);
            assert!(
                err < TOL,
                "{scheme:?} m={m} w_off={w_off} (activation rounded: {rounded}): max rel err {err}"
            );
        }
    }

    clear_dequant_cache();
}
