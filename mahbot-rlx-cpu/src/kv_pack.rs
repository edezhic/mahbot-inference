// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The one statement of a packed key/value row: eight-bit codes and one `f16` scale a block.

use mahbot_rlx_ir::op::KvPack;

/// Pack one row of `pack.kv_heads * pack.head_dim` values into the `pack.row_bytes()` byte row a
/// resident plane holds — each head's codes, then its little-endian `f16` scales, head-major.
///
/// The scale is the block's largest magnitude over 127, rounded through a half before any code is
/// taken, and the codes are the values times its reciprocal, rounded ties-to-even: exactly what the
/// kernels on both backends do, so a seeded row and a written one are the same bytes.
pub fn pack_row(pack: KvPack, src: &[f32], dst: &mut [u8]) {
    let (block, head_dim, heads) = (pack.block, pack.head_dim, pack.kv_heads);
    let head_bytes = pack.head_bytes();
    for head in 0..heads {
        let values = &src[head * head_dim..][..head_dim];
        let at = head * head_bytes;
        for b in 0..head_dim / block {
            let elems = &values[b * block..][..block];
            let amax = elems.iter().fold(0f32, |m, &x| m.max(x.abs()));
            let scale = half::f16::from_f32(amax / 127.0);
            dst[at + head_dim + b * 2..][..2].copy_from_slice(&scale.to_bits().to_le_bytes());
            // A scale that rounds to zero leaves the reciprocal zero, so every code of the block is
            // 0 and no divide by zero is asked for.
            let scale = scale.to_f32();
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            for (i, &x) in elems.iter().enumerate() {
                let code = (x * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                dst[at + b * block + i] = code as u8;
            }
        }
    }
}

/// The exact inverse of [`pack_row`]: each code is read as its signed 8-bit value times the block's
/// f16 scale, the value every packed reader computes for that element.
pub fn unpack_row(pack: KvPack, src: &[u8], dst: &mut [f32]) {
    let (block, head_dim, heads) = (pack.block, pack.head_dim, pack.kv_heads);
    let head_bytes = pack.head_bytes();
    for head in 0..heads {
        let row = &src[head * head_bytes..][..head_bytes];
        for b in 0..head_dim / block {
            let scale = half::f16::from_bits(u16::from_le_bytes([
                row[head_dim + b * 2],
                row[head_dim + b * 2 + 1],
            ]))
            .to_f32();
            for d in b * block..(b + 1) * block {
                let code = row[d] as i8 as f32;
                dst[head * head_dim + d] = code * scale;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One head of two blocks: the first pins the ties-to-even choice, the second a zero amax.
    #[test]
    fn a_row_packs_to_the_bytes_the_kernels_write() {
        let pack = KvPack {
            block: 32,
            head_dim: 64,
            kv_heads: 1,
        };
        let mut src = [0f32; 64];
        // An amax of 127 leaves the scale exactly 1, so the codes are the values themselves rounded.
        src[..7].copy_from_slice(&[127.0, 0.5, 1.5, 2.5, -0.5, -1.5, 3.0]);
        let mut dst = [0u8; 68];
        pack_row(pack, &src, &mut dst);
        assert_eq!(&dst[..7], &[127, 0, 2, 2, 0, 254, 3]);
        assert_eq!(&dst[32..64], &[0u8; 32], "a zero-amax block has no codes");
        // The two scales: 1.0 and 0.0, little-endian.
        assert_eq!(&dst[64..68], &[0x00, 0x3c, 0x00, 0x00]);
    }
}
