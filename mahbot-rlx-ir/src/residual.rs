// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! **Multi-level residual quantization** — the low-precision analog of double-word extended precision.

use crate::quant::{QuantScheme, ScaledFormat};

/// A block quantized to `levels` residual FP-code levels: a per-level block
/// `scale` plus one code per element per level.
#[derive(Clone, Debug)]
pub struct ResidualBlock {
    /// One block scale per level (`scales[k]`).
    pub scales: Vec<f32>,
    /// `codes[level][element]` — the FP-code (e.g. E2M1 nibble) at each level.
    pub codes: Vec<Vec<u8>>,
    /// The per-element numeric format (shared across levels).
    pub format: ScaledFormat,
}

/// Block scale mapping the block's max-abs onto the format's max magnitude
/// (the MX / `ScaledMatMul` convention).
fn block_scale(block: &[f32], fmt: ScaledFormat) -> f32 {
    let amax = block.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    let fmax = fmt
        .representable_values()
        .iter()
        .fold(0.0f32, |m, &x| m.max(x.abs()));
    (amax / fmax).max(f32::MIN_POSITIVE)
}

/// Quantize `block` to `levels` residual levels of `fmt` (`levels = 1` is plain
/// MXFP4/NVFP4; `MxFp4x2` is `ScaledFormat::F4E2M1` with `levels = 2`).
pub fn residual_quantize(block: &[f32], fmt: ScaledFormat, levels: usize) -> ResidualBlock {
    let mut resid: Vec<f32> = block.to_vec();
    let mut scales = Vec::with_capacity(levels);
    let mut codes = Vec::with_capacity(levels);
    for _ in 0..levels {
        let s = block_scale(&resid, fmt);
        let level_codes: Vec<u8> = resid.iter().map(|&v| fmt.encode(v / s)).collect();
        for (r, &c) in resid.iter_mut().zip(&level_codes) {
            *r -= s * fmt.decode(c);
        }
        scales.push(s);
        codes.push(level_codes);
    }
    ResidualBlock {
        scales,
        codes,
        format: fmt,
    }
}

/// Reconstruct `Σ_k s_k · dequant(q_k)` — the value the decode-GEMM would
/// accumulate.
pub fn residual_dequantize(rb: &ResidualBlock) -> Vec<f32> {
    let n = rb.codes.first().map(|c| c.len()).unwrap_or(0);
    let mut out = vec![0.0f32; n];
    for (level, codes) in rb.codes.iter().enumerate() {
        let s = rb.scales[level];
        for (o, &c) in out.iter_mut().zip(codes) {
            *o += s * rb.format.decode(c);
        }
    }
    out
}

/// Convenience: round-trip a block through `levels` residual levels of `fmt`.
pub fn residual_roundtrip(block: &[f32], fmt: ScaledFormat, levels: usize) -> Vec<f32> {
    residual_dequantize(&residual_quantize(block, fmt, levels))
}

fn dequant_rows(
    data: &[f32],
    rows: usize,
    cols: usize,
    fmt: ScaledFormat,
    levels: usize,
    block: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let base = r * cols;
        let mut c0 = 0;
        while c0 < cols {
            let c1 = (c0 + block).min(cols);
            let de = residual_roundtrip(&data[base + c0..base + c1], fmt, levels);
            out[base + c0..base + c1].copy_from_slice(&de);
            c0 = c1;
        }
    }
    out
}

pub fn scheme_roundtrip_rows(
    scheme: QuantScheme,
    data: &[f32],
    rows: usize,
    cols: usize,
) -> Option<Vec<f32>> {
    let (fmt, levels, group) = scheme.mxfp4x2_config()?;
    Some(dequant_rows(
        data,
        rows,
        cols,
        fmt,
        levels as usize,
        group as usize,
    ))
}

pub fn residual_matmul_ref(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    fmt: ScaledFormat,
    levels: usize,
    block: usize,
) -> Vec<f32> {
    // A rows are K-vectors; B columns are K-vectors → quantize Bᵀ rows.
    let aq = dequant_rows(a, m, k, fmt, levels, block);
    let mut bt = vec![0.0f32; n * k];
    for i in 0..k {
        for j in 0..n {
            bt[j * k + i] = b[i * n + j];
        }
    }
    let bq = dequant_rows(&bt, n, k, fmt, levels, block);
    let mut c = vec![0.0f32; m * n];
    for r in 0..m {
        for j in 0..n {
            let mut s = 0.0f32;
            for i in 0..k {
                s += aq[r * k + i] * bq[j * k + i];
            }
            c[r * n + j] = s;
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms_rel(orig: &[f32], approx: &[f32]) -> f64 {
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (&o, &a) in orig.iter().zip(approx) {
            num += (o - a).powi(2) as f64;
            den += (o as f64).powi(2);
        }
        (num / den.max(1e-30)).sqrt()
    }

    #[test]
    fn residual_fp4_doubles_precision() {
        let fmt = ScaledFormat::F4E2M1;
        const BLOCK: usize = 32;
        const BLOCKS: usize = 5_000;

        let mut s = 0x1234_5678_9abc_def0u64;
        let mut u = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f32 / (1u64 << 53) as f32
        };
        let mut normal = || {
            let (a, b) = (u().max(1e-7), u());
            (-2.0 * a.ln()).sqrt() * (core::f32::consts::TAU * b).cos()
        };

        let (mut e1, mut e2) = (0.0f64, 0.0f64);
        let (mut dot_ref, mut dot1, mut dot2) = (0.0f64, 0.0f64, 0.0f64);
        for _ in 0..BLOCKS {
            let a: Vec<f32> = (0..BLOCK).map(|_| normal()).collect();
            let b: Vec<f32> = (0..BLOCK).map(|_| normal()).collect();
            let a1 = residual_roundtrip(&a, fmt, 1);
            let a2 = residual_roundtrip(&a, fmt, 2);
            let b1 = residual_roundtrip(&b, fmt, 1);
            let b2 = residual_roundtrip(&b, fmt, 2);
            e1 += rms_rel(&a, &a1);
            e2 += rms_rel(&a, &a2);
            for i in 0..BLOCK {
                dot_ref += (a[i] * b[i]) as f64;
                dot1 += (a1[i] * b1[i]) as f64;
                dot2 += (a2[i] * b2[i]) as f64;
            }
        }
        e1 /= BLOCKS as f64;
        e2 /= BLOCKS as f64;
        let bits = |e: f64| -e.log2();
        eprintln!(
            "MXFP4 1-level RMS={e1:.3e} ({:.1} bits) | 2-level RMS={e2:.3e} ({:.1} bits) | {:.1}x",
            bits(e1),
            bits(e2),
            e1 / e2
        );
        eprintln!(
            "dot: 1-level err={:.2e}  2-level err={:.2e}",
            ((dot1 - dot_ref) / dot_ref).abs(),
            ((dot2 - dot_ref) / dot_ref).abs()
        );

        assert!(e1 > 5e-2, "1-level FP4 should be coarse, got {e1:e}");
        assert!(
            e2 < e1 / 4.0,
            "2-level should be >=4x better, got {e2:e} vs {e1:e}"
        );
        assert!(
            bits(e2) > bits(e1) + 2.0,
            "2-level should add >2 mantissa bits"
        );
    }
}
