// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pestle exact-ternary GGUF format `G8_0`, ggml type 143: every weight is a
//! 2-bit code `q ∈ {0,1,2}` mapped to `(q − 1) · d`, with one bf16 scale per
//! **group of 8** weights — 4 bits/weight. Used only for the untied
//! `token_embd` / `output` tables.
//!
//! Code `3` is unreachable from the fork's encoder
//! (it clamps to `0..=2`); we map it to `+2d` anyway.

use anyhow::{Result, bail};

pub const QKG8_0: usize = 32;
/// Weights sharing one bf16 scale.
pub const G8_0_GROUP: usize = 8;
pub const G8_0_SCALES: usize = QKG8_0 / G8_0_GROUP; // 4
/// 4 bf16 scales + 32×2-bit codes.
pub const G8_0_BLOCK_BYTES: usize = 2 * G8_0_SCALES + QKG8_0 / 4; // 16

pub fn g8_0_bytes(n: usize) -> Option<usize> {
    if !n.is_multiple_of(QKG8_0) {
        return None;
    }
    Some((n / QKG8_0) * G8_0_BLOCK_BYTES)
}

#[inline]
fn read_bf16_le(b: &[u8]) -> f32 {
    half::bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32()
}

pub fn dequant_g8_0_block(block: &[u8], out: &mut [f32; QKG8_0]) {
    let mut d = [0f32; G8_0_SCALES];
    for (g, slot) in d.iter_mut().enumerate() {
        *slot = read_bf16_le(&block[g * 2..g * 2 + 2]);
    }
    let qs = &block[2 * G8_0_SCALES..G8_0_BLOCK_BYTES];
    for (j, slot) in out.iter_mut().enumerate() {
        let q = (qs[j / 4] >> ((j % 4) * 2)) & 0x03;
        *slot = (q as i32 - 1) as f32 * d[j / G8_0_GROUP];
    }
}

pub fn dequant_g8_0(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QKG8_0) {
        bail!("G8_0: n={n} not divisible by {QKG8_0}");
    }
    let nb = n / QKG8_0;
    if bytes.len() != nb * G8_0_BLOCK_BYTES {
        bail!(
            "G8_0: expected {} bytes, got {}",
            nb * G8_0_BLOCK_BYTES,
            bytes.len()
        );
    }
    let mut out = vec![0f32; n];
    for i in 0..nb {
        let off = i * G8_0_BLOCK_BYTES;
        dequant_g8_0_block(
            &bytes[off..off + G8_0_BLOCK_BYTES],
            (&mut out[i * QKG8_0..(i + 1) * QKG8_0]).try_into().unwrap(),
        );
    }
    Ok(out)
}

/// Each group's scale is its max absolute value; each weight becomes
/// `clamp(round(w / d) + 1, 0..=2)`.
pub fn quantize_g8_0(src: &[f32]) -> Result<Vec<u8>> {
    let n = src.len();
    if !n.is_multiple_of(QKG8_0) {
        bail!("G8_0: n={n} not divisible by {QKG8_0}");
    }
    let nb = n / QKG8_0;
    let mut out = vec![0u8; nb * G8_0_BLOCK_BYTES];
    for i in 0..nb {
        let block = &src[i * QKG8_0..(i + 1) * QKG8_0];
        let off = i * G8_0_BLOCK_BYTES;
        for g in 0..G8_0_SCALES {
            let group = &block[g * G8_0_GROUP..(g + 1) * G8_0_GROUP];
            // Round-trip through bf16: the decoder reads the stored bits.
            let amax = half::bf16::from_f32(group.iter().map(|v| v.abs()).fold(0.0f32, f32::max));
            out[off + g * 2..off + g * 2 + 2].copy_from_slice(&amax.to_bits().to_le_bytes());
            let amax = amax.to_f32();
            let id = if amax > 0.0 { 1.0 / amax } else { 0.0 };
            for (j, &v) in group.iter().enumerate() {
                let p = g * G8_0_GROUP + j;
                let q = ((v * id).round() as i32 + 1).clamp(0, 2);
                out[off + 2 * G8_0_SCALES + p / 4] |= (q as u8) << ((p % 4) * 2);
            }
        }
    }
    Ok(out)
}

/// Only `indices` rows of a `[n_rows, row_len]` row-major matrix (`row_len` a
/// multiple of 32).
pub fn gather_rows_g8_0(bytes: &[u8], row_len: usize, indices: &[usize]) -> Result<Vec<f32>> {
    if !row_len.is_multiple_of(QKG8_0) {
        bail!("G8_0 gather: row_len={row_len} not a multiple of {QKG8_0}");
    }
    let blocks_per_row = row_len / QKG8_0;
    let row_bytes = blocks_per_row * G8_0_BLOCK_BYTES;
    let mut out = vec![0f32; indices.len() * row_len];
    for (i, &r) in indices.iter().enumerate() {
        let off = r * row_bytes;
        let end = off + row_bytes;
        if end > bytes.len() {
            bail!("G8_0 gather: row {r} past packed length {}", bytes.len());
        }
        let row_out = &mut out[i * row_len..(i + 1) * row_len];
        for b in 0..blocks_per_row {
            let boff = off + b * G8_0_BLOCK_BYTES;
            dequant_g8_0_block(
                &bytes[boff..boff + G8_0_BLOCK_BYTES],
                (&mut row_out[b * QKG8_0..(b + 1) * QKG8_0])
                    .try_into()
                    .unwrap(),
            );
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_is_exact_for_ternary_input() {
        // Powers of two are bf16-representable, so ternary input survives exactly.
        let mut src = vec![0f32; QKG8_0 * 2];
        for (j, v) in src.iter_mut().enumerate() {
            let d = [0.25f32, 2.0, 0.5, 4.0, 1.0, 0.125, 8.0, 16.0][(j / G8_0_GROUP) % 8];
            *v = [-1.0f32, 0.0, 1.0][j % 3] * d;
        }
        let packed = quantize_g8_0(&src).unwrap();
        assert_eq!(packed.len(), 2 * G8_0_BLOCK_BYTES);
        let back = dequant_g8_0(&packed, src.len()).unwrap();
        assert_eq!(back, src);
    }

    #[test]
    fn scales_are_per_group_of_eight() {
        let mut src = vec![0f32; QKG8_0];
        for (j, v) in src.iter_mut().enumerate() {
            *v = if j < 8 { 1.0 } else { 100.0 };
        }
        let back = dequant_g8_0(&quantize_g8_0(&src).unwrap(), QKG8_0).unwrap();
        assert_eq!(back[0], 1.0);
        assert_eq!(back[8], 100.0);
    }

    #[test]
    fn gather_rows_matches_full_dequant() {
        let n_rows = 6;
        let row_len = QKG8_0 * 2;
        let src: Vec<f32> = (0..n_rows * row_len)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.5)
            .collect();
        let packed = quantize_g8_0(&src).unwrap();
        let full = dequant_g8_0(&packed, src.len()).unwrap();
        let idx = [4usize, 0, 3];
        let got = gather_rows_g8_0(&packed, row_len, &idx).unwrap();
        for (i, &r) in idx.iter().enumerate() {
            assert_eq!(
                &got[i * row_len..(i + 1) * row_len],
                &full[r * row_len..(r + 1) * row_len]
            );
        }
    }

    #[test]
    fn code_three_reads_as_two_d() {
        let mut block = [0u8; G8_0_BLOCK_BYTES];
        for g in 0..G8_0_SCALES {
            block[g * 2..g * 2 + 2]
                .copy_from_slice(&half::bf16::from_f32(3.0).to_bits().to_le_bytes());
        }
        block[2 * G8_0_SCALES] = 0b11;
        let mut out = [0f32; QKG8_0];
        dequant_g8_0_block(&block, &mut out);
        assert_eq!(out[0], 6.0);
        assert_eq!(out[1], -3.0);
    }
}
