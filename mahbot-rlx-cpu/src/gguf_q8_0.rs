// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The single-row (`m == 1`) eight-bit GEMV, dotted as integers instead of being dequantised to f32 and
//! multiplied in f32.

#[cfg(target_arch = "aarch64")]
use crate::gguf_m1::{f16_at, q8k_d};
#[cfg(target_arch = "aarch64")]
use mahbot_rlx_gguf::{Q8K_BLOCK_BYTES, QK_K};
#[cfg(target_arch = "aarch64")]
use mahbot_rlx_ir::quant::QuantScheme;

/// `RLX_Q8_0_EXACT_GEMV=1` — keep the f32-activation route, the way `RLX_Q4K_EXACT_GEMV` and
/// `RLX_Q6K_EXACT_GEMV` do for the neighbouring widths; it is the arm the ratio above compares against.
pub(crate) fn exact_asked() -> bool {
    mahbot_rlx_ir::env::flag("RLX_Q8_0_EXACT_GEMV")
}

/// A Q8_0 block's packed size and element count, taken from the scheme that defines them (34 bytes: an
/// f16 scale, then 32 signed bytes).
#[cfg(target_arch = "aarch64")]
const Q8_0_BLOCK_BYTES: usize = QuantScheme::GgufQ8_0.gguf_block_bytes() as usize;
#[cfg(target_arch = "aarch64")]
const QK8_0: usize = QuantScheme::GgufQ8_0.gguf_block_size() as usize;
/// The packed bytes of one weight row of `k` elements — the stride [`crate::gguf_m1::gemv`] walks and
/// the length [`takes`] requires, written once.
#[cfg(target_arch = "aarch64")]
const fn row_bytes(k: usize) -> usize {
    k / QK8_0 * Q8_0_BLOCK_BYTES
}

/// The weight bytes one Q8_K super-block's activation covers: eight Q8_0 blocks.
#[cfg(target_arch = "aarch64")]
const Q8_0_SUPER_BYTES: usize = row_bytes(QK_K);

/// The gates that ask for the f32 route instead of this one, or that the activation quantiser cannot
/// meet: [`exact_asked`], reproducible mode, and a `k` that is not a whole number of Q8_K super-blocks.
#[cfg(target_arch = "aarch64")]
#[inline]
fn f32_route_asked(k: usize) -> bool {
    exact_asked() || mahbot_rlx_ir::reproducible::reproducible() || !k.is_multiple_of(QK_K)
}

/// Whether a single-row Q8_0 multiply of this shape reaches [`gemv`] on this host — the gates that
/// decide whether the dispatch may pre-empt the dequant cache for it, in one place, so it cannot bypass
/// the cache for a call the arm then refuses (a refused call would fall to the row-parallel generic
/// instead of the cached f32 route it had) and a harness's oracle is the activation the call actually
/// multiplies with.
#[cfg(target_arch = "aarch64")]
pub(crate) fn takes(k: usize, n: usize, w_len: usize) -> bool {
    !f32_route_asked(k)
        && w_len >= n * row_bytes(k)
        && crate::gguf_matmul::m1_packed_takes(crate::gguf_matmul::packed_blocks(
            k,
            n,
            w_len,
            QuantScheme::GgufQ8_0,
        ))
}

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn takes(_k: usize, _n: usize, _w_len: usize) -> bool {
    false
}

/// `out[n] = W[n,k] . x[k]` for Q8_0 with `k` a whole number of Q8_K super-blocks (the activation
/// quantiser's own requirement, and the row length every predictor multiply has).
#[cfg(target_arch = "aarch64")]
pub(crate) fn gemv(x: &[f32], w: &[u8], out: &mut [f32], k: usize, parallel: bool) -> bool {
    if f32_route_asked(k) {
        return false;
    }
    let dot = if crate::gguf_matmul::aarch64_has_dotprod() {
        dot_row_dotprod
    } else {
        dot_row_vmull
    };
    crate::gguf_m1::gemv(x, w, out, k, row_bytes(k), dot, parallel)
}

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn gemv(_x: &[f32], _w: &[u8], _out: &mut [f32], _k: usize, _parallel: bool) -> bool {
    false
}

/// One weight row: each 32-element block's integer dot times its own f16 scale times the scale of the
/// Q8_K super-block that holds it.
#[cfg(target_arch = "aarch64")]
macro_rules! q8_0_row {
    ($(#[$attr:meta])* fn $name:ident, $dot:path) => {
        $(#[$attr])*
        unsafe fn $name(row: &[u8], y: &[u8]) -> f32 {
            use std::arch::aarch64::*;
            // SAFETY: the caller checked both slices hold whole blocks and the loads below stay inside them.
            unsafe {
                let mut total = vdupq_n_f32(0.0);
                for (w, yb) in row
                    .as_chunks::<Q8_0_SUPER_BYTES>()
                    .0
                    .iter()
                    .zip(y.as_chunks::<Q8K_BLOCK_BYTES>().0.iter())
                {
                    // One super-block's activation scale covers the eight blocks below.
                    let da = q8k_d(yb);
                    let qs = &yb[4..4 + QK_K];
                    for (b, wb) in w.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
                        let q = &wb[2..2 + QK8_0];
                        let a = &qs[b * QK8_0..(b + 1) * QK8_0];
                        let lo = $dot(
                            vld1q_s8(q.as_ptr().cast::<i8>()),
                            vld1q_s8(a.as_ptr().cast::<i8>()),
                        );
                        let hi = $dot(
                            vld1q_s8(q[16..].as_ptr().cast::<i8>()),
                            vld1q_s8(a[16..].as_ptr().cast::<i8>()),
                        );
                        total = vfmaq_f32(
                            total,
                            vcvtq_f32_s32(vaddq_s32(lo, hi)),
                            vdupq_n_f32(f16_at(wb, 0) * da),
                        );
                    }
                }
                vaddvq_f32(total)
            }
        }
    };
}

#[cfg(target_arch = "aarch64")]
q8_0_row!(
    #[target_feature(enable = "dotprod")]
    fn dot_row_dotprod,
    crate::intrinsics::int8::dot16_dotprod
);

#[cfg(target_arch = "aarch64")]
q8_0_row!(fn dot_row_vmull, crate::intrinsics::int8::dot16_wide);

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;
    use crate::gguf_m1::fixture::{activation, max_rel_err, packed, reference_dot};

    /// One packed Q8_0 weight of `n` rows.
    fn packed_q8_0(k: usize, n: usize) -> Vec<u8> {
        packed(mahbot_rlx_gguf::GgmlType::Q8_0, k, n)
    }

    /// The integer dot must be exactly the dot of the *quantised* activation: every byte, scale and lane in
    /// the packed block has one place it can go, and a single wrong one moves this far past 1e-5.
    #[test]
    fn the_integer_dot_is_exact_for_the_activation_it_is_given() {
        // Mask the ambient knobs: a shell exporting either would hand the route back to the f32 kernel and
        // fail the gate below for a reason that is not the dot.
        let _reproducible = mahbot_rlx_ir::env::scoped("RLX_REPRODUCIBLE", "0");
        let _exact_masked = mahbot_rlx_ir::env::scoped("RLX_Q8_0_EXACT_GEMV", "0");
        let (k, n) = (1024usize, 32usize);
        let w = packed_q8_0(k, n);
        let x = activation(k);
        let mut got = vec![0f32; n];
        assert!(
            gemv(&x, &w, &mut got, k, true),
            "the route must take this shape"
        );
        // The width's half — these rows walked one after another — is `gguf_matmul`'s
        // `the_packed_single_row_route_is_width_independent`, which covers all three schemes at once.

        let mut y = vec![0u8; k / QK_K * Q8K_BLOCK_BYTES];
        mahbot_rlx_gguf::quantize_q8_k_row(&x, &mut y);
        let stride = row_bytes(k);
        let want: Vec<f32> = (0..n)
            .map(|j| {
                reference_dot(
                    mahbot_rlx_gguf::GgmlType::Q8_0,
                    &w[j * stride..(j + 1) * stride],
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
        let _exact_on = mahbot_rlx_ir::env::scoped("RLX_Q8_0_EXACT_GEMV", "1");
        let took = gemv(&x, &w, &mut got, k, true);
        assert!(
            !took,
            "the exact arm must leave the route to the f32 kernel"
        );
    }
}
