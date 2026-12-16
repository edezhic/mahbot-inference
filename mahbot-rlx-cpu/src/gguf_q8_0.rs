// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The single-row (`m == 1`) eight-bit GEMV, dotted as integers instead of being dequantised to f32 and
//! multiplied in f32.
//!
//! arm64 dots a block with `SDOT`, or with the widening `SMULL` form where the host has no `dotprod`; x86
//! dots it with VNNI's biased `VPDPBUSD`, with the exact SSE4.1 form where the processor has SSE4.1 and no
//! VNNI, and with the scalar mirror below where it has neither. The mirror is a route rather than only an
//! oracle: it answers exactly, so a host with no vector integer form still multiplies in integers instead
//! of widening every weight to f32. All the integer forms ask the same question of the same block layout
//! and get the same exact int32 per block; they differ only in how the block products are folded to f32 —
//! four `vfmaq_f32` lanes on arm64, one scalar accumulator here.
//!
//! The weights stay Q8_0 and the activation is Q8_K — one scale per eight blocks — rather than llama.cpp's
//! per-block Q8_0 activation: Q8_K is the quantiser every packed arm here shares, and its scale multiplies
//! straight into each block's product.
//!
//! The integer route multiplies the Q8_K-rounded activation and the widening route the f32 row as given,
//! so the two differ by that rounding alone — at most half a super-block step, `amax/254`, on any one
//! element, and far less on a summed dot. The product's witnesses are tokens and regions, not floats.
//!
//! Its scope is one row. A prompt pass of many rows is `gguf_mr`'s or `gguf_tiled`'s, so on x86 the
//! generation path's decode step stops widening while its prompt pass keeps the tile route; the graphics
//! backend's host fallback calls this same packed multiply, so its single-row answers move too.
//!
//! The settings are the arm64 route's: `RLX_Q8_0_EXACT_GEMV` and `RLX_REPRODUCIBLE` keep the widening
//! route on both instruction sets, `RLX_Q4K_NO_DOTPROD` picks each set's baseline integer form (`SMULL` on
//! arm64, the mirror here), and `RLX_CPU_PORTABLE` is ignored on both because the arm64 route ignores it.
//! Taking the integer route also means a single-row call of `k * n >= 1024` — `k` a whole number of
//! super-blocks — stops using the f32 dequant cache on x86 as on arm64: intended, and a real change to an
//! x86 host's memory behaviour.

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use crate::gguf_m1::{f16_at, q8k_d};
#[cfg(target_arch = "x86_64")]
use crate::intrinsics::vnni::Form;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use mahbot_rlx_gguf::{Q8K_BLOCK_BYTES, QK_K};
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use mahbot_rlx_ir::quant::QuantScheme;

/// Whether this build carries a single-row eight-bit integer route — [`gemv`]'s own condition, one place
/// that fact is written down, so the scheme's activation answer and the product's note about it cannot
/// disagree with the kernel.
pub(crate) const COMPILED: bool = cfg!(any(target_arch = "aarch64", target_arch = "x86_64"));

/// `RLX_Q8_0_EXACT_GEMV=1` — keep the f32-activation route, the way `RLX_Q4K_EXACT_GEMV` and
/// `RLX_Q6K_EXACT_GEMV` do for the neighbouring widths; it is the arm this one is measured against.
pub(crate) fn exact_asked() -> bool {
    mahbot_rlx_ir::env::flag("RLX_Q8_0_EXACT_GEMV")
}

/// A Q8_0 block's packed size and element count, taken from the scheme that defines them (34 bytes: an
/// f16 scale, then 32 signed bytes).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const Q8_0_BLOCK_BYTES: usize = QuantScheme::GgufQ8_0.gguf_block_bytes() as usize;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const QK8_0: usize = QuantScheme::GgufQ8_0.gguf_block_size() as usize;
/// The packed bytes of one weight row of `k` elements — the stride [`crate::gguf_m1::gemv`] walks and
/// the length [`takes`] requires, written once.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const fn row_bytes(k: usize) -> usize {
    k / QK8_0 * Q8_0_BLOCK_BYTES
}

/// The weight bytes one Q8_K super-block's activation covers: eight Q8_0 blocks.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const Q8_0_SUPER_BYTES: usize = row_bytes(QK_K);

/// The gates that ask for the f32 route instead of this one, or that the activation quantiser cannot
/// meet: [`exact_asked`], reproducible mode, and a `k` that is not a whole number of Q8_K super-blocks.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline]
fn f32_route_asked(k: usize) -> bool {
    exact_asked() || mahbot_rlx_ir::reproducible::reproducible() || !k.is_multiple_of(QK_K)
}

/// Whether a single-row Q8_0 multiply of this shape reaches [`gemv`] on this host — the gates that
/// decide whether the dispatch may pre-empt the dequant cache for it, in one place, so it cannot bypass
/// the cache for a call the route then refuses (a refused call would fall to the row-parallel generic
/// instead of the cached f32 route it had) and a harness's oracle is the activation the call actually
/// multiplies with.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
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

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) fn takes(_k: usize, _n: usize, _w_len: usize) -> bool {
    false
}

/// One weight row against one Q8_K activation row — the shape both instruction sets' routes take, and the
/// decision each [`dot_for_host`] makes.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
type DotRow = unsafe fn(&[u8], &[u8]) -> f32;

/// `out[n] = W[n,k] . x[k]` for Q8_0 with `k` a whole number of Q8_K super-blocks (the activation
/// quantiser's own requirement, and the row length every predictor multiply has).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) fn gemv(x: &[f32], w: &[u8], out: &mut [f32], k: usize, parallel: bool) -> bool {
    if f32_route_asked(k) {
        return false;
    }
    crate::gguf_m1::gemv(x, w, out, k, row_bytes(k), dot_for_host(), parallel)
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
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

/// The arm64 dot this host runs: `SDOT` where the processor advertises `dotprod`, else the widening form.
#[cfg(target_arch = "aarch64")]
fn dot_for_host() -> DotRow {
    if crate::gguf_matmul::aarch64_has_dotprod() {
        dot_row_dotprod
    } else {
        dot_row_vmull
    }
}

/// The x86 row: the same 32-element dot times the same two scales, so both instruction sets answer the
/// same question from the same block layout, and every x86 form below folds the identical f32 sequence.
/// `$dot32` is `unsafe fn(&[u8], &[u8], &[u8]) -> i32` — 32 weight bytes against 32 activation bytes and
/// the block's four `bsums` bytes, which the biased forms read their own correction out of and the exact
/// form does not need, so the sum is never computed on the mirror's path.
#[cfg(target_arch = "x86_64")]
macro_rules! q8_0_row_x86 {
    ($(#[$attr:meta])* fn $name:ident, $dot32:path) => {
        $(#[$attr])*
        unsafe fn $name(row: &[u8], y: &[u8]) -> f32 {
            let mut total = 0f32;
            for (w, yb) in row
                .as_chunks::<Q8_0_SUPER_BYTES>()
                .0
                .iter()
                .zip(y.as_chunks::<Q8K_BLOCK_BYTES>().0.iter())
            {
                let da = q8k_d(yb);
                let qs = &yb[4..4 + QK_K];
                let bsums = &yb[4 + QK_K..];
                for (b, wb) in w.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
                    // SAFETY: the caller checked both slices hold whole blocks, so the bytes below are
                    // inside them, and `$dot32` is the form the host's own probe named.
                    let sum = unsafe {
                        $dot32(
                            &wb[2..2 + QK8_0],
                            &qs[b * QK8_0..(b + 1) * QK8_0],
                            &bsums[b * 4..b * 4 + 4],
                        )
                    };
                    total += sum as f32 * (f16_at(wb, 0) * da);
                }
            }
            total
        }
    };
}

/// The exact integer dot of one 32-element block in plain Rust — the arm a host with no vector integer
/// form runs, and the arithmetic every vector form is pinned against. The third argument is the block's
/// sums, shared with the biased forms so one row loop serves all three; it must stay unread here, because
/// the mirror is a route precisely by being exact and a bias correction would make it a fourth biased form.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn dot32_scalar(w: &[u8], a: &[u8], _: &[u8]) -> i32 {
    w.iter()
        .zip(a)
        .map(|(&q, &x)| i32::from(q as i8) * i32::from(x as i8))
        .sum()
}

/// The exact SSE4.1 dot: each 16-byte half is split into two eights, sign-extended to i16 and
/// multiply-added in pairs, so no pair of bytes can saturate and the result is [`dot32_scalar`]'s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[inline]
unsafe fn dot32_exact_sse41(w: &[u8], a: &[u8], _: &[u8]) -> i32 {
    use std::arch::x86_64::*;
    // SAFETY: whole 32-byte blocks, as the caller checked, and this kernel's target features are on the
    // signature.
    unsafe {
        let mut acc = _mm_setzero_si128();
        for half in [0usize, 16] {
            let wb = _mm_loadu_si128(w.as_ptr().add(half).cast::<__m128i>());
            let ab = _mm_loadu_si128(a.as_ptr().add(half).cast::<__m128i>());
            let lo = _mm_madd_epi16(_mm_cvtepi8_epi16(wb), _mm_cvtepi8_epi16(ab));
            let hi = _mm_madd_epi16(
                _mm_cvtepi8_epi16(_mm_srli_si128::<8>(wb)),
                _mm_cvtepi8_epi16(_mm_srli_si128::<8>(ab)),
            );
            acc = _mm_add_epi32(acc, _mm_add_epi32(lo, hi));
        }
        crate::intrinsics::hsum_i32_128(acc)
    }
}

/// The biased `VPDPBUSD` dot: weights shifted into the unsigned lane the instruction wants, the bias's
/// own contribution — 128 times the activation's sum — taken back out. Nothing saturates: the products
/// accumulate in i32, and a weight byte of -128 is the unsigned 0 this bias makes it rather than a
/// magnitude a 16-bit pair would overflow.
#[cfg(target_arch = "x86_64")]
macro_rules! dot32_biased {
    ($(#[$attr:meta])* fn $name:ident, $dpbusd:path) => {
        $(#[$attr])*
        // `#[inline]` so the row below folds eight blocks into eight back-to-back dots instead of one
        // call per block — the same pairing the crate's other per-block vector primitives use.
        #[inline]
        unsafe fn $name(w: &[u8], a: &[u8], bsums: &[u8]) -> i32 {
            use std::arch::x86_64::*;
            // A Q8_K block's `bsums` are the exact i16 sums of its 16-byte groups, so two of them are
            // this 32-element block's sum without touching its bytes.
            let a_sum = i32::from(i16::from_le_bytes([bsums[0], bsums[1]]))
                + i32::from(i16::from_le_bytes([bsums[2], bsums[3]]));
            // SAFETY: whole 32-byte blocks, as the caller checked, and `$dpbusd`'s own target features
            // are on the signature.
            unsafe {
                let q = _mm256_xor_si256(
                    _mm256_loadu_si256(w.as_ptr().cast::<__m256i>()),
                    _mm256_set1_epi8(-128),
                );
                let x = _mm256_loadu_si256(a.as_ptr().cast::<__m256i>());
                let acc = $dpbusd(_mm256_setzero_si256(), q, x);
                crate::intrinsics::hsum_i32(acc) - 128 * a_sum
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
dot32_biased!(
    #[target_feature(enable = "avx2,avxvnni")]
    fn dot32_vnni,
    _mm256_dpbusd_avx_epi32
);

#[cfg(target_arch = "x86_64")]
dot32_biased!(
    #[target_feature(enable = "avx2,avx512vnni,avx512vl")]
    fn dot32_vnni512,
    _mm256_dpbusd_epi32
);

#[cfg(target_arch = "x86_64")]
q8_0_row_x86!(fn dot_row_scalar, dot32_scalar);
#[cfg(target_arch = "x86_64")]
q8_0_row_x86!(
    #[target_feature(enable = "sse4.1,ssse3")]
    fn dot_row_sse41,
    dot32_exact_sse41
);
#[cfg(target_arch = "x86_64")]
q8_0_row_x86!(
    #[target_feature(enable = "avx2,avxvnni")]
    fn dot_row_vnni,
    dot32_vnni
);
#[cfg(target_arch = "x86_64")]
q8_0_row_x86!(
    #[target_feature(enable = "avx2,avx512vnni,avx512vl")]
    fn dot_row_vnni512,
    dot32_vnni512
);

/// The dot a call of this shape runs: the widest VNNI form the processor advertises, the exact SSE4.1
/// form where it has that and no VNNI, or the mirror when it has neither — and the mirror either way
/// under the knob arm64 reads to drop `SDOT` for its baseline form, which is the same
/// instruction-set-independent request here. Pure, so a test can pin every entry.
#[cfg(target_arch = "x86_64")]
fn pick(form: Form, baseline: bool, sse41: bool) -> DotRow {
    if baseline {
        return dot_row_scalar;
    }
    match form {
        Form::Avx512 => dot_row_vnni512,
        Form::Avx => dot_row_vnni,
        Form::None if sse41 => dot_row_sse41,
        Form::None => dot_row_scalar,
    }
}

/// A translated build advertises no VNNI, so it takes the SSE4.1 form where it has one and the mirror
/// otherwise — a route, not a widening.
#[cfg(target_arch = "x86_64")]
fn dot_for_host() -> DotRow {
    pick(
        crate::simd::vnni_form(),
        crate::gguf_matmul::no_dotprod_asked(),
        crate::simd::sse41(),
    )
}

#[cfg(all(test, any(target_arch = "aarch64", target_arch = "x86_64")))]
mod tests {
    use super::*;
    use crate::gguf_m1::fixture::{activation, max_rel_err, packed, reference_dot};

    /// One packed Q8_0 weight of `n` rows.
    fn packed_q8_0(k: usize, n: usize) -> Vec<u8> {
        packed(mahbot_rlx_gguf::GgmlType::Q8_0, k, n)
    }

    /// The vector form this processor advertises, or `None` where it advertises none — which is what the
    /// vector tests skip on, since no vector form can be executed there.
    #[cfg(target_arch = "x86_64")]
    fn vector_form() -> Option<DotRow> {
        match crate::simd::vnni_form() {
            Form::Avx512 => Some(dot_row_vnni512),
            Form::Avx => Some(dot_row_vnni),
            Form::None if crate::simd::sse41() => Some(dot_row_sse41),
            Form::None => None,
        }
    }

    /// The Q8_K activation the route quantises `x` into.
    fn quantised(x: &[f32]) -> Vec<u8> {
        let mut y = vec![0u8; x.len() / QK_K * Q8K_BLOCK_BYTES];
        mahbot_rlx_gguf::quantize_q8_k_row(x, &mut y);
        y
    }

    /// The reference rows for the same weight and quantised activation.
    fn reference(w: &[u8], y: &[u8], k: usize, n: usize) -> Vec<f32> {
        let stride = row_bytes(k);
        (0..n)
            .map(|j| {
                reference_dot(
                    mahbot_rlx_gguf::GgmlType::Q8_0,
                    &w[j * stride..(j + 1) * stride],
                    y,
                    k,
                )
            })
            .collect()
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
        let err = max_rel_err(&got, &reference(&w, &quantised(&x), k, n));
        assert!(
            err < 1e-5,
            "max rel err {err} against the quantised activation"
        );
    }

    /// The settings the arm64 route already has: a reproducible run, and a run that asked for the exact
    /// gemv, keep the widening route rather than silently taking an integer one.
    #[test]
    fn the_settings_keep_the_widening_route() {
        let (k, n) = (1024usize, 32usize);
        let w = packed_q8_0(k, n);
        let x = activation(k);
        let mut got = vec![0f32; n];
        // The ambient environment must not decide this either: the baseline is the integer route.
        let _reproducible = mahbot_rlx_ir::env::scoped("RLX_REPRODUCIBLE", "0");
        let _exact = mahbot_rlx_ir::env::scoped("RLX_Q8_0_EXACT_GEMV", "0");
        assert!(
            gemv(&x, &w, &mut got, k, true),
            "the route must take this shape"
        );
        // Nested guards shadow the masked ones; each is dropped before the next, because dropping an
        // outer one would truncate the whole thread-local stack.
        {
            let _exact_on = mahbot_rlx_ir::env::scoped("RLX_Q8_0_EXACT_GEMV", "1");
            assert!(
                !gemv(&x, &w, &mut got, k, true),
                "the exact arm must leave the route to the f32 kernel"
            );
        }
        {
            let _reproducible_on = mahbot_rlx_ir::env::scoped("RLX_REPRODUCIBLE", "1");
            assert!(
                !gemv(&x, &w, &mut got, k, true),
                "a reproducible run must leave the route to the widening kernel"
            );
        }
    }

    /// The weight byte the biased form exists for: both quantisers here map `amax` to `+127`, so no fixture
    /// built through them can hold a `-128`, and without this the case is only algebra.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_most_negative_weight_byte_answers_exactly() {
        let (k, n) = (QK_K, 1usize);
        let mut w = packed_q8_0(k, n);
        // The first block: scale 1.0 and every weight byte -128.
        w[0..2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        w[2..2 + QK8_0].fill(0x80);
        let y = quantised(&activation(k));
        let row = &w[..row_bytes(k)];
        // SAFETY: whole blocks on both sides, as `takes` requires of this shape.
        let mirror = unsafe { dot_row_scalar(row, &y) };
        let err = max_rel_err(&[mirror], &reference(&w, &y, k, n));
        assert!(err < 1e-5, "the mirror is {err} from the dequantised dot");
        let Some(vector) = vector_form() else {
            eprintln!("skip the vector form: no VNNI or SSE4.1 on this CPU");
            return;
        };
        // SAFETY: as above, and the form is the one this processor advertises.
        let pinned = unsafe { vector(row, &y) };
        assert_eq!(mirror.to_bits(), pinned.to_bits());
    }

    /// The row reads each block's activation sum out of the Q8_K `bsums` instead of re-summing the bytes,
    /// and on a host with no VNNI nothing else exercises that mapping — so the quantiser's half of it is
    /// pinned here: two consecutive i16 cover exactly one 32-element block.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_quantiser_writes_each_blocks_sum_where_the_row_reads_it() {
        let y = quantised(&activation(QK_K));
        for b in 0..QK_K / QK8_0 {
            let at = 4 + QK_K + b * 4;
            let summed = i32::from(i16::from_le_bytes([y[at], y[at + 1]]))
                + i32::from(i16::from_le_bytes([y[at + 2], y[at + 3]]));
            let bytes: i32 = y[4 + b * QK8_0..4 + (b + 1) * QK8_0]
                .iter()
                .map(|&q| i32::from(q as i8))
                .sum();
            assert_eq!(summed, bytes, "block {b}");
        }
    }

    /// The vector form's arithmetic, pinned through the mirror: every lane, scale and bias correction must
    /// land where the scalar one puts it, bit for bit. Skips where the processor advertises neither VNNI
    /// nor SSE4.1.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_vector_form_answers_the_mirror_bit_for_bit() {
        let Some(vector) = vector_form() else {
            eprintln!("skip: no VNNI or SSE4.1 on this CPU");
            return;
        };
        let (k, n) = (1024usize, 8usize);
        let w = packed_q8_0(k, n);
        let y = quantised(&activation(k));
        let stride = row_bytes(k);
        for j in 0..n {
            let row = &w[j * stride..(j + 1) * stride];
            // SAFETY: whole blocks on both sides, and the form is the one this processor advertises.
            let (mirror, pinned) = unsafe { (dot_row_scalar(row, &y), vector(row, &y)) };
            assert_eq!(mirror.to_bits(), pinned.to_bits(), "row {j}");
        }
    }

    /// The SSE4.1 exact dot's arithmetic, pinned against the scalar mirror including the most negative
    /// weight byte and the widest positive one, where any saturated pairwise vocabulary would diverge.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_sse41_exact_dot_answers_the_scalar_mirror_bit_for_bit() {
        if !crate::simd::sse41() {
            eprintln!("skip: no SSE4.1 on this CPU");
            return;
        }
        let mut seed = 0x9E37_79B9u32;
        let mut byte = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 24) as u8
        };
        for round in 0..500 {
            let mut w: Vec<u8> = (0..32).map(|_| byte()).collect();
            let mut a: Vec<u8> = (0..32).map(|_| byte()).collect();
            if round % 2 == 0 {
                w[round % 32] = 0x80;
                a[(round + 7) % 32] = 0x7F;
            }
            // SAFETY: full 32-byte blocks, and SSE4.1 was checked above.
            let (slow, fast) =
                unsafe { (dot32_scalar(&w, &a, &[]), dot32_exact_sse41(&w, &a, &[])) };
            assert_eq!(fast, slow, "round {round}");
            for &(wv, av) in &[(0x80u8, 0x7Fu8), (0x7F, 0x80), (0x80, 0x80), (0x7F, 0x7F)] {
                let w = [wv; 32];
                let a = [av; 32];
                // SAFETY: as above.
                let (slow, fast) =
                    unsafe { (dot32_scalar(&w, &a, &[]), dot32_exact_sse41(&w, &a, &[])) };
                assert_eq!(fast, slow, "{wv} x {av}");
            }
        }
    }

    /// The dispatch is a decision this machine cannot exercise: a translated x86 build advertises no VNNI.
    /// `pick` is pure, so every entry is pinned instead; [`dot_for_host`] is that table applied to the
    /// probe, the knob and the SSE4.1 capability, and is exercised through `gemv`.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_decision_takes_the_widest_form_and_the_baseline_knob_overrides_it() {
        for (form, sse41, vector) in [
            (Form::Avx512, true, dot_row_vnni512 as DotRow),
            (Form::Avx512, false, dot_row_vnni512 as DotRow),
            (Form::Avx, true, dot_row_vnni as DotRow),
            (Form::Avx, false, dot_row_vnni as DotRow),
            (Form::None, true, dot_row_sse41 as DotRow),
            (Form::None, false, dot_row_scalar as DotRow),
        ] {
            assert!(std::ptr::fn_addr_eq(pick(form, false, sse41), vector));
            // The knob arm64 reads to drop `SDOT` for its baseline form drops this one to the mirror.
            assert!(std::ptr::fn_addr_eq(
                pick(form, true, sse41),
                dot_row_scalar as DotRow
            ));
        }
    }
}
