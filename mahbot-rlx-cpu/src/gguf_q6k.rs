// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The single-row (`m == 1`) six-bit GEMV, dotted as integers instead of being dequantised to f32 and
//! multiplied in f32.

#[cfg(target_arch = "aarch64")]
use crate::gguf_m1::{f16_at, q8k_d};
#[cfg(target_arch = "aarch64")]
use mahbot_rlx_gguf::{Q8K_BLOCK_BYTES, QK_K};
#[cfg(target_arch = "aarch64")]
use mahbot_rlx_ir::quant::QuantScheme;

/// Whether this build carries a single-row six-bit integer route — [`gemv`]'s own condition, one place
/// that fact is written down, so the scheme's activation answer cannot claim an arm this target lacks.
pub(crate) const COMPILED: bool = cfg!(target_arch = "aarch64");

/// `RLX_Q6K_EXACT_GEMV=1` — keep the f32-activation route, the way `RLX_Q4K_EXACT_GEMV` does for the
/// neighbouring width; it is the arm this one is measured against.
pub(crate) fn exact_asked() -> bool {
    mahbot_rlx_ir::env::flag("RLX_Q6K_EXACT_GEMV")
}

/// A Q6_K block's packed size, taken from the scheme that defines it.
#[cfg(target_arch = "aarch64")]
const Q6K_BLOCK_BYTES: usize = QuantScheme::GgufQ6K.gguf_block_bytes() as usize;

/// `out[n] = W[n,k] . x[k]` for Q6_K with `k` a whole number of super-blocks.
#[cfg(target_arch = "aarch64")]
pub(crate) fn gemv(x: &[f32], w: &[u8], out: &mut [f32], k: usize, parallel: bool) -> bool {
    if exact_asked() || !k.is_multiple_of(QK_K) {
        return false;
    }
    let dot = if crate::gguf_matmul::aarch64_has_dotprod() {
        dot_row_dotprod
    } else {
        dot_row_vmull
    };
    crate::gguf_m1::gemv(x, w, out, k, k / QK_K * Q6K_BLOCK_BYTES, dot, parallel)
}

#[cfg(not(target_arch = "aarch64"))]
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

#[cfg(all(test, target_arch = "aarch64"))]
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
