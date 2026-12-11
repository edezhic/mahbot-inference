// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Invariants for the low-precision element codec behind `Op::ScaledMatMul` and the MxFp4x2 residual scheme.

use mahbot_rlx_ir::ScaledFormat;
use mahbot_rlx_ir::lowp_codec::{decode, encode, max_finite};

fn all_formats() -> Vec<ScaledFormat> {
    let mut v = ScaledFormat::NAMED.to_vec();
    for exp in 1u8..=7 {
        for mant in 0u8..=(7 - exp) {
            let f = ScaledFormat::custom(exp, mant);
            v.push(f);
        }
    }
    v
}

#[test]
fn decode_encode_decode_is_closed() {
    for f in all_formats() {
        for c in 0..(1u16 << f.bit_width()) {
            let v = decode(f, c as u8);
            if !v.is_finite() {
                continue; // inf / NaN are not required to round-trip
            }
            let again = decode(f, encode(f, v));
            assert_eq!(
                again, v,
                "{f}: code {c:#04x} decodes to {v}, which re-encodes to {again}"
            );
        }
    }
}

#[test]
fn quantize_is_idempotent() {
    let probes: Vec<f32> = (0..400)
        .map(|i| {
            let t = (i as f32 - 200.0) / 13.0;
            t * 1.7
        })
        .chain([0.0, -0.0, 1e-8, -1e-8, 1e4, -1e4])
        .collect();
    for f in all_formats() {
        for &x in &probes {
            let once = f.quantize(x);
            let twice = f.quantize(once);
            assert_eq!(
                twice.to_bits(),
                once.to_bits(),
                "{f}: quantize({x}) = {once}, quantize again = {twice}"
            );
        }
    }
}

#[test]
fn encode_selects_a_nearest_grid_point() {
    for f in all_formats() {
        let grid = f.representable_values();
        let hi = max_finite(f);
        for i in 0..=200 {
            let x = -hi + (2.0 * hi) * (i as f32 / 200.0);
            let got = decode(f, encode(f, x));
            assert!(got.is_finite(), "{f}: encode({x}) decoded to {got}");
            let best = grid
                .iter()
                .map(|g| (g - x).abs())
                .fold(f32::INFINITY, f32::min);
            let actual = (got - x).abs();
            assert!(
                actual <= best + 1e-6 * hi.max(1.0),
                "{f}: encode({x}) chose {got} at distance {actual}, but {best} was available"
            );
        }
    }
}

#[test]
fn overflow_saturates_without_sign_flip() {
    for f in all_formats() {
        let hi = max_finite(f);
        for &mul in &[1.5f32, 10.0, 1e6] {
            let pos = decode(f, encode(f, hi * mul));
            let neg = decode(f, encode(f, -hi * mul));
            if f.has_inf() {
                assert!(pos > 0.0, "{f}: +overflow gave {pos}");
                assert!(neg < 0.0, "{f}: -overflow gave {neg}");
            } else {
                assert_eq!(pos, hi, "{f}: +{hi}×{mul} saturated to {pos}");
                assert_eq!(neg, -hi, "{f}: -{hi}×{mul} saturated to {neg}");
            }
        }
    }
}
