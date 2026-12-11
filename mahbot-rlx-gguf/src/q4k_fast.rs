// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The four-bit super-block widened into an f32 tile, for the one caller that
//! pays for the decode by the weight: `mahbot-rlx-cpu`'s `dequant_row`. Every
//! value is the reference's, bit for bit.

use crate::{K_SCALE_SIZE, Q4K_BLOCK_BYTES, QK_K, read_f16_le};

/// One Q4_K super-block (`block`, 144 bytes) widened into `out` (256 values).
///
/// No caller may take this under `RLX_CPU_PORTABLE`: the staged reference decode
/// is the arm that switch exists to validate against.
pub fn block(block: &[u8; Q4K_BLOCK_BYTES], out: &mut [f32; QK_K]) {
    let d = read_f16_le(&block[..2]);
    let dmin = read_f16_le(&block[2..4]);
    let (scale, min) = scale_min(block);
    let qs: &[u8; QK_K / 2] = block[4 + K_SCALE_SIZE..]
        .try_into()
        .expect("a Q4_K block holds QK_K / 2 nibble bytes");
    let (groups, _) = qs.as_chunks::<32>();
    // Four 32-byte nibble groups, two sub-blocks each: low nibbles even, high odd.
    for (g, (q, x)) in groups.iter().zip(out.chunks_exact_mut(64)).enumerate() {
        let (lo, hi) = x.split_at_mut(32);
        widen::<false>(
            lo,
            d * f32::from(scale[2 * g]),
            dmin * f32::from(min[2 * g]),
            q,
        );
        widen::<true>(
            hi,
            d * f32::from(scale[2 * g + 1]),
            dmin * f32::from(min[2 * g + 1]),
            q,
        );
    }
}

#[inline(always)]
fn widen<const HIGH: bool>(out: &mut [f32], scale: f32, min: f32, q: &[u8; 32]) {
    let (lanes, _) = out.as_chunks_mut::<4>();
    for (qq, lane) in q.as_chunks::<4>().0.iter().zip(lanes) {
        *lane = [
            scale * nibble::<HIGH>(qq[0]) - min,
            scale * nibble::<HIGH>(qq[1]) - min,
            scale * nibble::<HIGH>(qq[2]) - min,
            scale * nibble::<HIGH>(qq[3]) - min,
        ];
    }
}

#[inline(always)]
fn nibble<const HIGH: bool>(b: u8) -> f32 {
    f32::from(if HIGH { b >> 4 } else { b & 0x0F })
}

/// The eight sub-block scales and minima out of the shared 12-byte region: the
/// first eight bytes carry the low six bits, the last four the top two — scale in
/// the low nibble, minimum in the high one (`get_scale_min_k4`).
fn scale_min(block: &[u8; Q4K_BLOCK_BYTES]) -> ([u8; 8], [u8; 8]) {
    let q: &[u8; K_SCALE_SIZE] = block[4..4 + K_SCALE_SIZE]
        .try_into()
        .expect("a Q4_K block holds a K_SCALE_SIZE scale region");
    let (halves, _) = q.as_chunks::<4>();
    let mut scale = [0u8; 8];
    let mut min = [0u8; 8];
    for (i, ((&lo, &mid), &hi)) in halves[0].iter().zip(&halves[1]).zip(&halves[2]).enumerate() {
        scale[i] = lo & 63;
        scale[i + 4] = (hi & 0x0F) | ((lo >> 6) << 4);
        min[i] = mid & 63;
        min[i + 4] = (hi >> 4) | ((mid >> 6) << 4);
    }
    (scale, min)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GgmlType, dequant_q4_k_block, get_scale_min_k4, quantize::quantize};

    fn weights(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let v = ((i as f32 + 7.0) * 0.017).sin();
                if i % 137 == 0 { v * 9.0 } else { v }
            })
            .collect()
    }

    #[test]
    fn every_value_is_the_reference_value() {
        let packed = quantize(&weights(QK_K * 64), GgmlType::Q4K).expect("Q4_K encode");
        let mut want = [0f32; QK_K];
        let mut got = [0f32; QK_K];
        for (i, b) in packed.chunks_exact(Q4K_BLOCK_BYTES).enumerate() {
            dequant_q4_k_block(b, &mut want);
            block(b.try_into().expect("one block"), &mut got);
            for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "block {i} element {k}");
            }
        }
    }

    #[test]
    fn saturated_and_empty_blocks_match_the_reference() {
        let mut want = [0f32; QK_K];
        let mut got = [0f32; QK_K];
        for (d, fill) in [
            (0x3C00u16, 0x00u8),
            (0x3C00, 0xFF),
            (0x0000, 0xFF),
            (0x7BFF, 0x55),
        ] {
            let mut packed = [0u8; Q4K_BLOCK_BYTES];
            packed[..2].copy_from_slice(&d.to_le_bytes());
            packed[2..4].copy_from_slice(&d.to_le_bytes());
            packed[4..].fill(fill);
            dequant_q4_k_block(&packed, &mut want);
            block(&packed, &mut got);
            assert_eq!(
                got.map(f32::to_bits),
                want.map(f32::to_bits),
                "d={d:#06x} fill={fill:#04x}"
            );
        }
    }

    #[test]
    fn the_unpacked_scales_are_the_reference_helpers() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        for round in 0..256 {
            let mut packed = [0u8; Q4K_BLOCK_BYTES];
            for b in &mut packed[4..4 + K_SCALE_SIZE] {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                *b = (state >> 33) as u8;
            }
            let (scale, min) = scale_min(&packed);
            let scales = &packed[4..4 + K_SCALE_SIZE];
            for j in 0..8 {
                assert_eq!(
                    (scale[j], min[j]),
                    get_scale_min_k4(j, scales),
                    "round {round} sub-block {j}"
                );
            }
        }
    }
}
