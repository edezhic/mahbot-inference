// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The single-row (`m == 1`) six-bit GEMV, dotted as integers instead of being dequantised to f32 and
//! multiplied in f32.

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use crate::gguf_m1::{f16_at, q8k_d};
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use mahbot_rlx_gguf::{Q8K_BLOCK_BYTES, QK_K};
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use mahbot_rlx_ir::quant::QuantScheme;

/// Whether this build carries a single-row six-bit integer route — [`gemv`]'s own condition, one place
/// that fact is written down, so the scheme's activation answer cannot claim an arm this target lacks.
pub(crate) const COMPILED: bool = cfg!(any(target_arch = "aarch64", target_arch = "x86_64"));

/// Whether [`gemv`] takes its single-row route on this host: the x86_64 arm needs SSE4.1.
#[inline]
pub(crate) fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        COMPILED && crate::simd::sse41()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        COMPILED
    }
}

/// `RLX_Q6K_EXACT_GEMV=1` — keep the f32-activation route, the way `RLX_Q4K_EXACT_GEMV` does for the
/// neighbouring width; it is the arm this one is measured against.
pub(crate) fn exact_asked() -> bool {
    mahbot_rlx_ir::env::flag("RLX_Q6K_EXACT_GEMV")
}

/// A Q6_K block's packed size, taken from the scheme that defines it.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const Q6K_BLOCK_BYTES: usize = QuantScheme::GgufQ6K.gguf_block_bytes() as usize;

/// `out[n] = W[n,k] . x[k]` for Q6_K with `k` a whole number of super-blocks.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) fn gemv(x: &[f32], w: &[u8], out: &mut [f32], k: usize, parallel: bool) -> bool {
    if exact_asked() || !k.is_multiple_of(QK_K) {
        return false;
    }
    #[cfg(target_arch = "aarch64")]
    let dot: unsafe fn(&[u8], &[u8]) -> f32 = if crate::gguf_matmul::aarch64_has_dotprod() {
        dot_row_dotprod
    } else {
        dot_row_vmull
    };
    #[cfg(target_arch = "x86_64")]
    let dot: unsafe fn(&[u8], &[u8]) -> f32 = if crate::simd::sse41() {
        dot_row_sse41
    } else {
        return false;
    };
    crate::gguf_m1::gemv(x, w, out, k, k / QK_K * Q6K_BLOCK_BYTES, dot, parallel)
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) fn gemv(_x: &[f32], _w: &[u8], _out: &mut [f32], _k: usize, _parallel: bool) -> bool {
    false
}

/// One weight row: every super-block's 16 scale groups, each a 16-element integer dot times its own
/// scale.
#[cfg(target_arch = "aarch64")]
macro_rules! q6k_row {
    ($(#[$attr:meta])* fn $name:ident, $dot:path) => {
        $(#[$attr])*
        unsafe fn $name(row: &[u8], y: &[u8]) -> f32 {
            use std::arch::aarch64::*;
            // SAFETY: the caller checked both slices hold whole blocks and the loads below stay inside them.
            unsafe {
                let mut total = 0f32;
                for (w, yb) in row
                    .as_chunks::<Q6K_BLOCK_BYTES>()
                    .0
                    .iter()
                    .zip(y.as_chunks::<Q8K_BLOCK_BYTES>().0.iter())
                {
                    let d = f16_at(w, 208) * q8k_d(yb);
                    let qs = &yb[4..4 + QK_K];
                    let mut acc = vdupq_n_s32(0);
                    for h in 0..2 {
                        let ql = &w[h * 64..h * 64 + 64];
                        let qh = &w[128 + h * 32..128 + h * 32 + 32];
                        let sc = &w[192 + h * 8..192 + h * 8 + 8];
                        for c in 0..2 {
                            // `l = 16c .. 16c + 15` is one 16-value group per 4-value column, and `c` is that group's scale index.
                            let l = c * 16;
                            let qla = vld1q_u8(ql[l..].as_ptr());
                            let qlb = vld1q_u8(ql[l + 32..].as_ptr());
                            let qhv = vld1q_u8(qh[l..].as_ptr());
                            let lo_a = vandq_u8(qla, vdupq_n_u8(0x0F));
                            let lo_b = vandq_u8(qlb, vdupq_n_u8(0x0F));
                            let hi_a = vshrq_n_u8::<4>(qla);
                            let hi_b = vshrq_n_u8::<4>(qlb);
                            let groups = [
                                (
                                    vorrq_u8(
                                        lo_a,
                                        vshlq_n_u8::<4>(vandq_u8(qhv, vdupq_n_u8(0x03))),
                                    ),
                                    sc[c],
                                    0,
                                ),
                                (
                                    vorrq_u8(
                                        lo_b,
                                        vshlq_n_u8::<2>(vandq_u8(qhv, vdupq_n_u8(0x0C))),
                                    ),
                                    sc[c + 2],
                                    32,
                                ),
                                (
                                    vorrq_u8(hi_a, vandq_u8(qhv, vdupq_n_u8(0x30))),
                                    sc[c + 4],
                                    64,
                                ),
                                (
                                    vorrq_u8(
                                        hi_b,
                                        vshrq_n_u8::<2>(vandq_u8(qhv, vdupq_n_u8(0xC0))),
                                    ),
                                    sc[c + 6],
                                    96,
                                ),
                            ];
                            for (q, scale, off) in groups {
                                let yv = vld1q_s8(qs[h * 128 + l + off..].as_ptr().cast::<i8>());
                                let qz =
                                    vsubq_s8(vreinterpretq_s8_u8(q), vdupq_n_s8(32));
                                acc = vmlaq_s32(
                                    acc,
                                    $dot(qz, yv),
                                    vdupq_n_s32(i32::from(scale as i8)),
                                );
                            }
                        }
                    }
                    total += d * vaddvq_s32(acc) as f32;
                }
                total
            }
        }
    };
}

#[cfg(target_arch = "aarch64")]
q6k_row!(
    #[target_feature(enable = "dotprod")]
    fn dot_row_dotprod,
    crate::intrinsics::int8::dot16_dotprod
);

#[cfg(target_arch = "aarch64")]
q6k_row!(fn dot_row_vmull, crate::intrinsics::int8::dot16_wide);

/// The four 16-value groups of one `(h, c)` slice of a Q6_K block on SSE4.1: zero-centred weight
/// vectors, their scales and the offsets into the Q8_K activation's 256-byte body. Shared by the
/// single-row and batched x86 routes so their unpack cannot drift apart.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[inline]
pub(crate) unsafe fn groups_sse41(
    ql: *const u8,
    qh: *const u8,
    sc: *const u8,
    h: usize,
    c: usize,
) -> [(std::arch::x86_64::__m128i, i32, usize); 4] {
    use std::arch::x86_64::*;
    // SAFETY: the caller passes the block's own pointers (208-byte block) and the loads stay inside.
    unsafe {
        let l = c * 16;
        let qla = _mm_loadu_si128(ql.add(h * 64 + l) as *const __m128i);
        let qlb = _mm_loadu_si128(ql.add(h * 64 + l + 32) as *const __m128i);
        let qhv = _mm_loadu_si128(qh.add(h * 32 + l) as *const __m128i);
        let mask0f = _mm_set1_epi8(0x0F);
        let zero = _mm_set1_epi8(32);
        let lo_a = _mm_and_si128(qla, mask0f);
        let lo_b = _mm_and_si128(qlb, mask0f);
        let hi_a = _mm_and_si128(_mm_srli_epi16(qla, 4), mask0f);
        let hi_b = _mm_and_si128(_mm_srli_epi16(qlb, 4), mask0f);
        [
            (
                _mm_sub_epi8(
                    _mm_or_si128(
                        lo_a,
                        _mm_slli_epi16(_mm_and_si128(qhv, _mm_set1_epi8(0x03)), 4),
                    ),
                    zero,
                ),
                i32::from(*sc.add(h * 8 + c) as i8),
                0usize,
            ),
            (
                _mm_sub_epi8(
                    _mm_or_si128(
                        lo_b,
                        _mm_slli_epi16(_mm_and_si128(qhv, _mm_set1_epi8(0x0C)), 2),
                    ),
                    zero,
                ),
                i32::from(*sc.add(h * 8 + c + 2) as i8),
                32,
            ),
            (
                _mm_sub_epi8(
                    _mm_or_si128(hi_a, _mm_and_si128(qhv, _mm_set1_epi8(0x30))),
                    zero,
                ),
                i32::from(*sc.add(h * 8 + c + 4) as i8),
                64,
            ),
            (
                _mm_sub_epi8(
                    _mm_or_si128(
                        hi_b,
                        _mm_and_si128(_mm_srli_epi16(qhv, 2), _mm_set1_epi8(0x30)),
                    ),
                    zero,
                ),
                i32::from(*sc.add(h * 8 + c + 6) as i8),
                96,
            ),
        ]
    }
}

/// Accumulate one 16-value Q6_K group's exact integer dot (times its scale) into `acc`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[inline]
pub(crate) unsafe fn group_accum_sse41(
    acc: std::arch::x86_64::__m128i,
    qz: std::arch::x86_64::__m128i,
    ys: *const i8,
    off: usize,
    scale: i32,
) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    // SAFETY: `ys + off` is one 16-byte slice of the activation's 256-byte body.
    unsafe {
        let yv = _mm_loadu_si128(ys.add(off) as *const __m128i);
        let lo = _mm_madd_epi16(_mm_cvtepi8_epi16(qz), _mm_cvtepi8_epi16(yv));
        let hi = _mm_madd_epi16(
            _mm_cvtepi8_epi16(_mm_srli_si128::<8>(qz)),
            _mm_cvtepi8_epi16(_mm_srli_si128::<8>(yv)),
        );
        let dot = _mm_add_epi32(lo, hi);
        _mm_add_epi32(acc, _mm_mullo_epi32(dot, _mm_set1_epi32(scale)))
    }
}

/// One weight row on SSE4.1: the same 16 scale groups per super-block as the aarch64 arm, each a
/// 16-element signed integer dot times its own scale, folded in the same super-block order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn dot_row_sse41(row: &[u8], y: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    // SAFETY: the caller checked both slices hold whole blocks and the loads below stay inside them.
    unsafe {
        let mut total = 0f32;
        for (w, yb) in row
            .as_chunks::<Q6K_BLOCK_BYTES>()
            .0
            .iter()
            .zip(y.as_chunks::<Q8K_BLOCK_BYTES>().0.iter())
        {
            let d = f16_at(w, 208) * q8k_d(yb);
            let ql = w.as_ptr();
            let qh = w.as_ptr().add(128);
            let sc = w.as_ptr().add(192);
            let ybase = yb.as_ptr().add(4) as *const i8;
            let mut acc = _mm_setzero_si128();
            for h in 0..2 {
                for c in 0..2 {
                    let groups = groups_sse41(ql, qh, sc, h, c);
                    let ys = ybase.add(h * 128 + c * 16);
                    for &(qz, scale, off) in &groups {
                        acc = group_accum_sse41(acc, qz, ys, off, scale);
                    }
                }
            }
            total += d * crate::intrinsics::hsum_i32_128(acc) as f32;
        }
        total
    }
}

#[cfg(all(test, any(target_arch = "aarch64", target_arch = "x86_64")))]
mod tests {
    use super::*;
    use crate::gguf_m1::fixture::{activation, max_rel_err, packed, reference_dot};

    /// One packed Q6_K weight of `n` rows.
    fn packed_q6k(k: usize, n: usize) -> Vec<u8> {
        packed(mahbot_rlx_gguf::GgmlType::Q6K, k, n)
    }

    /// The integer dot must be exactly the dot of the *quantised* activation: every nibble, high-bit and
    /// scale index in the packed block has one place it can go, and a single wrong one moves this far past
    /// 1e-5.
    #[test]
    fn the_integer_dot_is_exact_for_the_activation_it_is_given() {
        #[cfg(target_arch = "x86_64")]
        if !crate::simd::sse41() {
            eprintln!("skip: no SSE4.1 on this CPU");
            return;
        }
        // Mask the ambient knob: a shell exporting it would hand the route back to the f32 kernel and fail the
        // gate below for a reason that is not the dot.
        let _exact_masked = mahbot_rlx_ir::env::scoped("RLX_Q6K_EXACT_GEMV", "0");
        let (k, n) = (1024usize, 32usize);
        let w = packed_q6k(k, n);
        let x = activation(k);
        let mut got = vec![0f32; n];
        assert!(
            gemv(&x, &w, &mut got, k, true),
            "the route must take this shape"
        );
        // The width's half — these rows walked together — is `gguf_mr`'s
        // `the_six_bit_batch_is_the_one_row_route_run_per_row`.

        let mut y = vec![0u8; k / QK_K * Q8K_BLOCK_BYTES];
        mahbot_rlx_gguf::quantize_q8_k_row(&x, &mut y);
        let row_bytes = k / QK_K * Q6K_BLOCK_BYTES;
        let want: Vec<f32> = (0..n)
            .map(|j| {
                reference_dot(
                    mahbot_rlx_gguf::GgmlType::Q6K,
                    &w[j * row_bytes..(j + 1) * row_bytes],
                    &y,
                    k,
                )
            })
            .collect();
        let err = max_rel_err(&got, &want);
        assert!(
            err < 1e-5,
            "max rel err {err} against the quantised activation"
        );
        #[cfg(target_arch = "x86_64")]
        for j in 0..n {
            let row = &w[j * row_bytes..(j + 1) * row_bytes];
            // SAFETY: whole blocks on both sides, and SSE4.1 is present.
            let direct = unsafe { dot_row_sse41(row, &y) };
            let err = max_rel_err(&[direct], &[want[j]]);
            assert!(
                err < 1e-5,
                "row {j}: max rel err {err} against the quantised activation"
            );
        }

        // A nested guard shadows the masked one for the rest of the test: dropping the outer one would
        // truncate the whole thread-local stack.
        let _exact_on = mahbot_rlx_ir::env::scoped("RLX_Q6K_EXACT_GEMV", "1");
        let took = gemv(&x, &w, &mut got, k, true);
        assert!(
            !took,
            "the exact arm must leave the route to the f32 kernel"
        );
    }
}
