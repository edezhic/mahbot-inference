// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! 16 signed int8 products into four int32 lanes — the primitive every packed single-row integer arm
//! (`gguf_q6k`, `gguf_q8_0`, and the Q4_K arm in `gguf_matmul`) accumulates with.

use std::arch::aarch64::*;

/// 16 signed products into four int32 lanes, as one `SDOT`.
#[target_feature(enable = "dotprod")]
#[inline]
pub(crate) unsafe fn dot16_dotprod(a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: the `dotprod` target feature above is the sibling's precondition.
    unsafe { dot16_into_dotprod(vdupq_n_s32(0), a, b) }
}

/// [`dot16_dotprod`] accumulated into `acc`: the caller already has a lane set it wants the products
/// added to, so a group of two 16-element halves costs one zero rather than two and no separate add.
#[target_feature(enable = "dotprod")]
#[inline]
pub(crate) unsafe fn dot16_into_dotprod(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // `vdotq_s32` is safe given the `dotprod` feature above; an `unsafe` block around it would be an
    // `unused_unsafe` failure.
    vdotq_s32(acc, a, b)
}

/// [`dot16_wide`] accumulated into `acc`, for the same caller as [`dot16_into_dotprod`] — so the two
/// arms of an arm pair take one shape.
#[inline(always)]
pub(crate) unsafe fn dot16_into_wide(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: baseline NEON over whole 16-byte vectors the caller loaded.
    unsafe { vaddq_s32(acc, dot16_wide(a, b)) }
}

/// The same 16 products without `dotprod`, grouped exactly as `SDOT` groups them — two pairwise
/// accumulates per half, then one pairwise add across the halves — so a host without the feature
/// multiplies to the same numbers, lane for lane.
#[inline(always)]
pub(crate) unsafe fn dot16_wide(a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: baseline NEON over whole 16-byte vectors the caller loaded.
    unsafe {
        let lo = vpadalq_s16(vdupq_n_s32(0), vmull_s8(vget_low_s8(a), vget_low_s8(b)));
        let hi = vpadalq_s16(vdupq_n_s32(0), vmull_s8(vget_high_s8(a), vget_high_s8(b)));
        vpaddq_s32(lo, hi)
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;

    /// The two forms must be the same four lanes, not merely the same total: an arm that folds the lanes in
    /// f32 (`gguf_q8_0`) sees them individually, so a grouping that differed would make its numbers depend
    /// on whether the host has the instruction.
    #[test]
    fn the_two_forms_agree_lane_for_lane() {
        if !crate::gguf_matmul::aarch64_has_dotprod() {
            return;
        }
        // Signed values over the whole range, including the pairs that overflow a i16 widening multiply's
        // neighbours.
        let mut state = 0x2545_f491_u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 24) as i8
        };
        for _ in 0..256 {
            let a: [i8; 16] = std::array::from_fn(|_| next());
            let b: [i8; 16] = std::array::from_fn(|_| next());
            // SAFETY: both are whole 16-byte vectors and the machine has `dotprod`.
            let (wide, narrow) = unsafe {
                let mut wide = [0i32; 4];
                let mut narrow = [0i32; 4];
                vst1q_s32(
                    wide.as_mut_ptr(),
                    dot16_wide(vld1q_s8(a.as_ptr()), vld1q_s8(b.as_ptr())),
                );
                vst1q_s32(
                    narrow.as_mut_ptr(),
                    dot16_dotprod(vld1q_s8(a.as_ptr()), vld1q_s8(b.as_ptr())),
                );
                (wide, narrow)
            };
            let want: i32 = a
                .iter()
                .zip(&b)
                .map(|(x, y)| i32::from(*x) * i32::from(*y))
                .sum();
            assert_eq!(wide, narrow, "{a:?} · {b:?}");
            assert_eq!(wide.iter().sum::<i32>(), want, "{a:?} · {b:?}");
        }
    }
}
