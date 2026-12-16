// RLX — versatile ML compiler & runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The multi-row packed multiply: one read, and one unpack, of a quantised weight block for a whole
//! batch of activation rows.
//!
//! [`crate::gguf_m1`] is the same dot at one row: every row of the weight is read once and dotted
//! against one Q8_K activation row. A batch of `m` rows walking that route reads the weight `m` times
//! and unpacks each block's nibbles and group scales `m` times. This route unpacks a block once and
//! dots the batch's rows against the registers it already holds, so a batch pays the unpack once and
//! the read once. The per-row dot itself is unchanged — `m` rows still cost `m` integer dots — so the
//! saving is the unpack and the read, and the ratio it buys is a measurement, not a claim.
//!
//! Measured on an M3 Pro (11 cores, 5-worker pool, one-minute load 4.8-11.2 across the takes) on the
//! recognition pair's own packed weights: one row and a batch timed back to back in each round, and the
//! ratio taken as the median of the rounds because a single take on this box moves by a third. Six rows
//! cost 2.4-3.1 one-row passes, and the hand-run kernel gate in `mahbot-inference` accepts a six-row
//! batch below 4.6 on aarch64 and below 5.5 on x86-64 SSE4.1.
//!
//! On x86-64 the batch takes the SSE4.1 integer form, with the same block layouts and per-block fold as
//! the single-row route.
//!
//! The activation stays rounded: each row is quantised to Q8_K exactly as the single-row route does,
//! so a batch's row `r` is that row's one-row answer bit for bit — the integer sums are exact whatever
//! the lane order, and each block folds into its row's accumulator in the same order. One row is not
//! this route's: `refusal` leaves it to the single-row arms, which are untouched, so a one-row
//! caller — the synthesis graphs among them — answers what it answered before.
//!
//! The rows are output rows — `out` is `m x n` row-major and each row is an independent dot against
//! the same weight — which is why the walk is over the weight's rows rather than over the batch.
//!
//! What this is not: it never materialises an f32 image of the weight, never repacks it, and holds no
//! scratch beyond the `m` quantised activation rows and one bounded block of output columns. The f32
//! tile route behind `gguf_tiled` was never run at six rows by the product — the processor had no lane
//! feed before this route existed — and its per-call widening is what `gguf_tiled` prices; a prompt
//! prefill of 47-95 rows rightly takes it, and this route is bounded below it at [`MAX_ROWS`].

use std::sync::atomic::{AtomicU64, Ordering};

use mahbot_rlx_gguf::{Q4K_BLOCK_BYTES, Q8K_BLOCK_BYTES, QK_K};
use mahbot_rlx_ir::quant::QuantScheme;

/// The widest batch the row loop takes: one accumulator per row lives in a register, and past this the
/// pool is a better way to spend the parallelism.
const MAX_ROWS: usize = 8;

/// The fewest elements of weight a call takes this route with: below it the batch's own setup — `m`
/// activation quantisations — is the multiply.
const MIN_WEIGHT_ELEMS: usize = 64 * QK_K;

/// The most scratch the column walk holds at once: one column's `m` values per slot.
const SCRATCH_BYTES: usize = 256 << 10;

/// Whether a vector arm is compiled in — the one place this route's target condition is written down.
/// The portable arm shares the unpack but not the integer dot's vector width, so it is the oracle
/// rather than a route, and no target is admitted on it.
const VECTOR_ARM: bool = cfg!(any(target_arch = "aarch64", target_arch = "x86_64"));

/// Whether the multi-row route takes `(m, k, n)` in `scheme` — [`refusal`]'s conditions, and this is
/// their `is_none`. A caller that decides whether to form a batch asks this per shape, because a batch
/// is only worth forming where every multiply in it takes the route.
pub(crate) fn admits(m: usize, k: usize, n: usize, scheme: QuantScheme) -> bool {
    refusal(m, k, n, scheme).is_none()
}

/// Why the multi-row route does not take `(m, k, n)` in `scheme`, or `None` when it does: one list of
/// conditions, so a harness that reports a skip names the cause that actually held.
pub(crate) fn refusal(m: usize, k: usize, n: usize, scheme: QuantScheme) -> Option<&'static str> {
    if m < 2 {
        Some("a single row is the one-row route's")
    } else if m > MAX_ROWS {
        Some("the batch is wider than the row loop")
    } else if !matches!(scheme, QuantScheme::GgufQ4K | QuantScheme::GgufQ6K) {
        Some("the scheme has no multi-row integer arm")
    } else if !k.is_multiple_of(QK_K) {
        Some("k is not a whole number of super-blocks")
    } else if k.saturating_mul(n) < MIN_WEIGHT_ELEMS {
        Some("the weight is too small to pay for a batch")
    } else {
        host_refusal()
    }
}

/// [`refusal`]'s host conditions, without a shape: the target, the build and the switch.
fn host_refusal() -> Option<&'static str> {
    if !VECTOR_ARM {
        return Some("this target has no measured multi-row arm");
    }
    #[cfg(target_arch = "x86_64")]
    if !crate::simd::sse41() {
        return Some("this processor has no SSE4.1 vector integer form");
    }
    if !mahbot_rlx_ir::env::flag_or("RLX_GGUF_MR", true) {
        return Some("RLX_GGUF_MR=0");
    }
    None
}

static BATCHES: AtomicU64 = AtomicU64::new(0);
static ROWS: AtomicU64 = AtomicU64::new(0);

/// The multi-row multiplies this process has taken and the rows they carried — `(calls, rows)` — so a
/// take can state the occupancy a batch actually reached instead of assuming it.
pub(crate) fn batches() -> (u64, u64) {
    (
        BATCHES.load(Ordering::Relaxed),
        ROWS.load(Ordering::Relaxed),
    )
}

/// `out[m,n] = x[m,k] @ W[n,k]^T` for `W` packed and `k` a whole number of super-blocks: the batch's
/// rows quantised to Q8_K once, then every weight row read once and dotted against all of them.
/// Returns `false`, having written nothing, when [`refusal`] holds or the buffers are short.
pub(crate) fn gemm(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
    parallel: bool,
) -> bool {
    if !admits(m, k, n, scheme)
        || x.len() < m * k
        || out.len() < m * n
        || w_bytes.len() < n * row_bytes(k, scheme)
    {
        return false;
    }
    let blocks = k / QK_K;
    let block = blocks * Q8K_BLOCK_BYTES;
    let mut y = vec![0u8; m * block];
    for r in 0..m {
        mahbot_rlx_gguf::quantize_q8_k_row(
            &x[r * k..(r + 1) * k],
            &mut y[r * block..(r + 1) * block],
        );
    }
    let y: Vec<&[u8]> = y.chunks_exact(block).collect();
    let row_bytes = row_bytes(k, scheme);
    let row = |j: usize| {
        rows(
            &w_bytes[j * row_bytes..(j + 1) * row_bytes],
            &y,
            m,
            blocks,
            scheme,
        )
    };
    walk_columns(out, m, n, parallel, row);
    BATCHES.fetch_add(1, Ordering::Relaxed);
    ROWS.fetch_add(m as u64, Ordering::Relaxed);
    true
}

/// The packed bytes one weight row of `k` elements holds — the scheme's own block size, so a scheme
/// whose block is 32 elements and one whose block is 256 both get the stride their rows really have. Only
/// a GGUF scheme reaches here, and every one of those has a non-zero block.
fn row_bytes(k: usize, scheme: QuantScheme) -> usize {
    k / scheme.gguf_block_size() as usize * scheme.gguf_block_bytes() as usize
}

/// One weight row dotted against the whole batch, in super-block order.
///
/// The width is a constant of the arm rather than an argument: one accumulator per row has to live in
/// a register for the batch to pay anything, and an array indexed by a loop variable is spilled.
fn rows(row: &[u8], y: &[&[u8]], m: usize, blocks: usize, scheme: QuantScheme) -> [f32; MAX_ROWS] {
    match m {
        2 => rows_at::<2>(row, y, blocks, scheme),
        3 => rows_at::<3>(row, y, blocks, scheme),
        4 => rows_at::<4>(row, y, blocks, scheme),
        5 => rows_at::<5>(row, y, blocks, scheme),
        6 => rows_at::<6>(row, y, blocks, scheme),
        7 => rows_at::<7>(row, y, blocks, scheme),
        _ => rows_at::<MAX_ROWS>(row, y, blocks, scheme),
    }
}

/// [`rows`] at one width, in one scheme.
fn rows_at<const M: usize>(
    row: &[u8],
    y: &[&[u8]],
    blocks: usize,
    scheme: QuantScheme,
) -> [f32; MAX_ROWS] {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: both slices hold whole super-blocks, as `gemm` sized them, and the probe picks an arm
        // the host has.
        unsafe {
            match (scheme, crate::gguf_matmul::aarch64_has_dotprod()) {
                (QuantScheme::GgufQ4K, true) => q4k_rows_dotprod::<M>(row, y, blocks),
                (QuantScheme::GgufQ4K, false) => q4k_rows_wide::<M>(row, y, blocks),
                (_, true) => q6k_rows_dotprod::<M>(row, y, blocks),
                (_, false) => q6k_rows_wide::<M>(row, y, blocks),
            }
        }
    }
    // The portable arm shares the unpack but not the vector width, so it is the oracle rather than a
    // route, and no target is admitted on it.
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::sse41() {
            // SAFETY: both slices hold whole super-blocks, as `gemm` sized them, and the probe picked
            // an arm the host has.
            unsafe {
                match scheme {
                    QuantScheme::GgufQ4K => q4k_rows_sse41::<M>(row, y, blocks),
                    _ => q6k_rows_sse41::<M>(row, y, blocks),
                }
            }
        } else {
            match scheme {
                QuantScheme::GgufQ4K => q4k_rows_scalar(row, y, M, blocks),
                _ => q6k_rows_scalar(row, y, M, blocks),
            }
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    match scheme {
        QuantScheme::GgufQ4K => q4k_rows_scalar(row, y, M, blocks),
        _ => q6k_rows_scalar(row, y, M, blocks),
    }
}

/// `m` values per output column, walked across the pool or one after another, then scattered into the
/// `m x n` row-major destination a bounded block of columns at a time — the batch's values for one
/// column are not contiguous there, so the walk holds them apart and writes once. It keeps one bounded
/// scratch for the whole walk where `gguf_matmul`'s `walk_cols` collects a row per column.
fn walk_columns<F>(out: &mut [f32], m: usize, n: usize, parallel: bool, col: F)
where
    F: Fn(usize) -> [f32; MAX_ROWS] + Sync + Send,
{
    let chunk = (SCRATCH_BYTES / (MAX_ROWS * 4)).max(1).min(n);
    // One block per calling thread, kept for that thread's life and shared by the walk's workers:
    // every slot is overwritten before it is read, so a multiply neither allocates nor zeroes its
    // scratch — this sits in the decode loop's per-token path.
    COLUMNS.with(|cell| {
        let mut scratch = cell.borrow_mut();
        if scratch.len() < chunk {
            scratch.resize(chunk, [0f32; MAX_ROWS]);
        }
        for j0 in (0..n).step_by(chunk) {
            let jn = chunk.min(n - j0);
            let buf = &mut scratch[..jn];
            if parallel {
                use rayon::prelude::*;
                buf.par_iter_mut()
                    .enumerate()
                    .for_each(|(i, slot)| *slot = col(j0 + i));
            } else {
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = col(j0 + i);
                }
            }
            for (i, vals) in buf.iter().enumerate() {
                for (r, v) in vals[..m].iter().enumerate() {
                    out[r * n + j0 + i] = *v;
                }
            }
        }
    });
}

thread_local! {
    static COLUMNS: std::cell::RefCell<Vec<[f32; MAX_ROWS]>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

// ── Q4_K ────────────────────────────────────────────────────────────

/// One 32-byte weight run — two adjacent Q4_K groups — unpacked once and dotted against every row of
/// the batch, each group scaled by its own lane of `$scales`.
#[cfg(target_arch = "aarch64")]
macro_rules! q4k_run {
    ($dot:path, $qs:ident, $sum:ident, $y:ident, $m:ident, $b:ident, $p:literal, $scales:ident, $lo:literal) => {{
        const K: usize = 32 * $p;
        const LO: i32 = $lo;
        let mask = vdupq_n_u8(0x0F);
        let run0 = vld1q_u8($qs.add(K));
        let run1 = vld1q_u8($qs.add(K + 16));
        let even_a = vreinterpretq_s8_u8(vandq_u8(run0, mask));
        let even_b = vreinterpretq_s8_u8(vandq_u8(run1, mask));
        let odd_a = vreinterpretq_s8_u8(vshrq_n_u8::<4>(run0));
        let odd_b = vreinterpretq_s8_u8(vshrq_n_u8::<4>(run1));
        for r in 0..$m {
            let ys = $y[r].as_ptr().add($b * Q8K_BLOCK_BYTES + 4 + K * 2) as *const i8;
            let even = $dot(
                $dot(vdupq_n_s32(0), even_a, vld1q_s8(ys)),
                even_b,
                vld1q_s8(ys.add(16)),
            );
            let odd = $dot(
                $dot(vdupq_n_s32(0), odd_a, vld1q_s8(ys.add(32))),
                odd_b,
                vld1q_s8(ys.add(48)),
            );
            $sum[r] = vmlaq_laneq_s32($sum[r], even, $scales, LO);
            $sum[r] = vmlaq_laneq_s32($sum[r], odd, $scales, LO + 1);
        }
    }};
}

/// The two arms of the batch dot differ only in their 16-element dot, so the super-block arithmetic is
/// written once — as the one-row arm's is.
#[cfg(target_arch = "aarch64")]
macro_rules! q4k_rows {
    ($(#[$attr:meta])* fn $name:ident, $dot:path) => {
        $(#[$attr])*
        /// `m` activation rows against one packed weight row, each super-block's nibbles, scales and
        /// minimums unpacked once for the batch.
        unsafe fn $name<const M: usize>(
            row: &[u8],
            y: &[&[u8]],
            blocks: usize,
        ) -> [f32; MAX_ROWS] {
            use std::arch::aarch64::*;
            // SAFETY: `gemm` sized both sides to whole super-blocks and every load below stays inside
            // them; the enabling target feature is on the signature.
            unsafe {
                let mut total = [0f32; MAX_ROWS];
                for b in 0..blocks {
                    let q4 = row.as_ptr().add(b * Q4K_BLOCK_BYTES);
                    let at = b * Q4K_BLOCK_BYTES;
                    let d = crate::gguf_m1::f16_at(row, at);
                    let dmin = crate::gguf_m1::f16_at(row, at + 2);
                    // The eight six-bit scales and the eight six-bit minimums share the twelve bytes at
                    // `q4[4..16]`: the first four hold scales 0..3, the next four minimums 0..3, and the
                    // last four a low nibble per scale and a high nibble per minimum for 4..7, whose top
                    // two bits sit above the first eight.
                    let w = vld1q_u8(q4.add(4));
                    let tops = vshlq_n_u8::<4>(vshrq_n_u8::<6>(w));
                    let six = vandq_u8(w, vdupq_n_u8(0x3F));
                    let scale_hi =
                        vorrq_u8(vandq_u8(vextq_u8::<8>(w, w), vdupq_n_u8(0x0F)), tops);
                    let min_hi = vorrq_u8(vshrq_n_u8::<4>(vextq_u8::<4>(w, w)), tops);
                    let scale8 = vzip1_u32(
                        vget_low_u32(vreinterpretq_u32_u8(six)),
                        vget_low_u32(vreinterpretq_u32_u8(scale_hi)),
                    );
                    let min8 = vzip2_u32(
                        vget_low_u32(vreinterpretq_u32_u8(six)),
                        vget_low_u32(vreinterpretq_u32_u8(min_hi)),
                    );
                    let scale16 = vmovl_u8(vreinterpret_u8_u32(scale8));
                    let scales_lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scale16)));
                    let scales_hi = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scale16)));
                    let mins = vmovl_u8(vreinterpret_u8_u32(min8));
                    let mins_lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(mins)));
                    let mins_hi = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(mins)));

                    // The minimum correction and the activation's own scale are the row's; the unpack
                    // above is the batch's.
                    let mut yd = [0f32; M];
                    let mut min_sum = [0i32; M];
                    for r in 0..M {
                        let q8 = y[r].as_ptr().add(b * Q8K_BLOCK_BYTES);
                        yd[r] = f32::from_le_bytes([*q8, *q8.add(1), *q8.add(2), *q8.add(3)]);
                        let bsums = q8.add(4 + QK_K) as *const i16;
                        let bs_lo = vpadalq_s16(vdupq_n_s32(0), vld1q_s16(bsums));
                        let bs_hi = vpadalq_s16(vdupq_n_s32(0), vld1q_s16(bsums.add(8)));
                        min_sum[r] =
                            vaddvq_s32(vmlaq_s32(vmulq_s32(mins_lo, bs_lo), mins_hi, bs_hi));
                    }

                    let qs = q4.add(16);
                    let mut sum = [vdupq_n_s32(0); M];
                    q4k_run!($dot, qs, sum, y, M, b, 0, scales_lo, 0);
                    q4k_run!($dot, qs, sum, y, M, b, 1, scales_lo, 2);
                    q4k_run!($dot, qs, sum, y, M, b, 2, scales_hi, 0);
                    q4k_run!($dot, qs, sum, y, M, b, 3, scales_hi, 2);
                    for r in 0..M {
                        total[r] += d * yd[r] * vaddvq_s32(sum[r]) as f32
                            - dmin * yd[r] * min_sum[r] as f32;
                    }
                }
                total
            }
        }
    };
}

#[cfg(target_arch = "aarch64")]
q4k_rows!(
    #[target_feature(enable = "dotprod")]
    fn q4k_rows_dotprod,
    crate::intrinsics::int8::dot16_into_dotprod
);

#[cfg(target_arch = "aarch64")]
q4k_rows!(fn q4k_rows_wide, crate::intrinsics::int8::dot16_into_wide);

/// [`q4k_rows`] on x86-64 SSE4.1: each super-block's nibbles, scales and minimums are unpacked once
/// for the batch, and every row folds its integer sums in the single-row route's block order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn q4k_rows_sse41<const M: usize>(
    row: &[u8],
    y: &[&[u8]],
    blocks: usize,
) -> [f32; MAX_ROWS] {
    use std::arch::x86_64::*;
    // SAFETY: `gemm` sized both sides to whole super-blocks and every load below stays inside them;
    // the enabling target features are on the signature.
    unsafe {
        let mut total = [0f32; MAX_ROWS];
        for b in 0..blocks {
            let at = b * Q4K_BLOCK_BYTES;
            let block = crate::gguf_matmul::q4k_unpack_sse41(&row[at..at + Q4K_BLOCK_BYTES]);
            let mut yd = [0f32; M];
            let mut min_sum = [0i32; M];
            for r in 0..M {
                let q8 = y[r].as_ptr().add(b * Q8K_BLOCK_BYTES);
                yd[r] = f32::from_le_bytes([*q8, *q8.add(1), *q8.add(2), *q8.add(3)]);
                let bsums = q8.add(4 + QK_K) as *const i16;
                let mut ms = 0i32;
                for g in 0..8 {
                    let lo = i32::from(bsums.add(2 * g).read_unaligned());
                    let hi = i32::from(bsums.add(2 * g + 1).read_unaligned());
                    ms += block.mins[g] * (lo + hi);
                }
                min_sum[r] = ms;
            }
            let mut sum = [_mm_setzero_si128(); M];
            for p in 0..4usize {
                let [lo0, lo1, hi0, hi1] = block.nibbles[p];
                let (sc0, sc1) = (block.scales[2 * p], block.scales[2 * p + 1]);
                for r in 0..M {
                    let ys = y[r].as_ptr().add(b * Q8K_BLOCK_BYTES + 4 + 64 * p) as *const i8;
                    sum[r] = crate::gguf_matmul::q4k_group_accum_sse41(sum[r], lo0, ys, sc0);
                    sum[r] =
                        crate::gguf_matmul::q4k_group_accum_sse41(sum[r], lo1, ys.add(16), sc0);
                    sum[r] =
                        crate::gguf_matmul::q4k_group_accum_sse41(sum[r], hi0, ys.add(32), sc1);
                    sum[r] =
                        crate::gguf_matmul::q4k_group_accum_sse41(sum[r], hi1, ys.add(48), sc1);
                }
            }
            for r in 0..M {
                let sumi = crate::intrinsics::hsum_i32_128(sum[r]);
                total[r] += block.d * yd[r] * sumi as f32 - block.dmin * yd[r] * min_sum[r] as f32;
            }
        }
        total
    }
}

/// [`q4k_rows`] with the same integer arithmetic and no vector width: the block's nibbles are unpacked
/// once into bytes and every row dots against those.
#[cfg(any(not(target_arch = "aarch64"), test))]
fn q4k_rows_scalar(row: &[u8], y: &[&[u8]], m: usize, blocks: usize) -> [f32; MAX_ROWS] {
    let mut total = [0f32; MAX_ROWS];
    let mut w8 = [0i8; QK_K];
    let mut scales = [0i32; 8];
    let mut mins = [0i32; 8];
    for b in 0..blocks {
        let q4 = &row[b * Q4K_BLOCK_BYTES..(b + 1) * Q4K_BLOCK_BYTES];
        let d = half::f16::from_le_bytes([q4[0], q4[1]]).to_f32();
        let dmin = half::f16::from_le_bytes([q4[2], q4[3]]).to_f32();
        for (g, (scale, min)) in scales.iter_mut().zip(&mut mins).enumerate() {
            let (s, mm) = mahbot_rlx_gguf::scale_min_k4(g, &q4[4..16]);
            *scale = i32::from(s);
            *min = i32::from(mm);
        }
        let qs = &q4[16..Q4K_BLOCK_BYTES];
        for p in 0..4 {
            for l in 0..32 {
                w8[64 * p + l] = (qs[32 * p + l] & 0x0F) as i8;
                w8[64 * p + 32 + l] = (qs[32 * p + l] >> 4) as i8;
            }
        }
        for r in 0..m {
            let q8 = &y[r][b * Q8K_BLOCK_BYTES..(b + 1) * Q8K_BLOCK_BYTES];
            let yd = f32::from_le_bytes([q8[0], q8[1], q8[2], q8[3]]);
            let a = &q8[4..4 + QK_K];
            let bsums = &q8[4 + QK_K..];
            let mut sum = 0i32;
            for g in 0..8 {
                let mut part = 0i32;
                for l in 0..32 {
                    part += i32::from(w8[32 * g + l]) * i32::from(a[32 * g + l] as i8);
                }
                sum += scales[g] * part;
            }
            let mut min_sum = 0i32;
            for g in 0..8 {
                let pair = &bsums[4 * g..4 * g + 4];
                let lo = i16::from_le_bytes([pair[0], pair[1]]);
                let hi = i16::from_le_bytes([pair[2], pair[3]]);
                min_sum += mins[g] * (i32::from(lo) + i32::from(hi));
            }
            total[r] += d * yd * sum as f32 - dmin * yd * min_sum as f32;
        }
    }
    total
}

// ── Q6_K ────────────────────────────────────────────────────────────

/// The two arms of the six-bit batch dot differ only in their 16-element dot, as the one-row arm's do.
#[cfg(target_arch = "aarch64")]
macro_rules! q6k_rows {
    ($(#[$attr:meta])* fn $name:ident, $dot:path) => {
        $(#[$attr])*
        /// `m` activation rows against one packed six-bit weight row, each super-block's 16 groups
        /// unpacked once for the batch.
        unsafe fn $name<const M: usize>(
            row: &[u8],
            y: &[&[u8]],
            blocks: usize,
        ) -> [f32; MAX_ROWS] {
            use std::arch::aarch64::*;
            const BLOCK: usize = QuantScheme::GgufQ6K.gguf_block_bytes() as usize;
            // SAFETY: `gemm` sized both sides to whole super-blocks and every load below stays inside
            // them; the enabling target feature is on the signature.
            unsafe {
                let mut total = [0f32; MAX_ROWS];
                for b in 0..blocks {
                    let at = b * BLOCK;
                    let dw = crate::gguf_m1::f16_at(row, at + 208);
                    // The block's `d` scales the weight; the activation carries its own.
                    let mut dr = [0f32; M];
                    for r in 0..M {
                        let q8 = y[r].as_ptr().add(b * Q8K_BLOCK_BYTES);
                        dr[r] = dw * f32::from_le_bytes([*q8, *q8.add(1), *q8.add(2), *q8.add(3)]);
                    }
                    let ql = row.as_ptr().add(at);
                    let qh = row.as_ptr().add(at + 128);
                    let sc = row.as_ptr().add(at + 192);
                    let mut sum = [vdupq_n_s32(0); M];
                    // Half `h` and column `c` hold four 16-value groups: `c` picks the byte run, the
                    // half the plane, and the group the nibble and the two high bits that extend it.
                    for h in 0..2usize {
                        for c in 0..2usize {
                            let low = ql.add(h * 64 + c * 16);
                            let high = ql.add(h * 64 + c * 16 + 32);
                            let bits = qh.add(h * 32 + c * 16);
                            let zero = vdupq_n_s8(32);
                            let groups = [
                                vsubq_s8(
                                    vreinterpretq_s8_u8(vorrq_u8(
                                        vandq_u8(vld1q_u8(low), vdupq_n_u8(0x0F)),
                                        vshlq_n_u8::<4>(vandq_u8(vld1q_u8(bits), vdupq_n_u8(0x03))),
                                    )),
                                    zero,
                                ),
                                vsubq_s8(
                                    vreinterpretq_s8_u8(vorrq_u8(
                                        vandq_u8(vld1q_u8(high), vdupq_n_u8(0x0F)),
                                        vshlq_n_u8::<2>(vandq_u8(vld1q_u8(bits), vdupq_n_u8(0x0C))),
                                    )),
                                    zero,
                                ),
                                vsubq_s8(
                                    vreinterpretq_s8_u8(vorrq_u8(
                                        vshrq_n_u8::<4>(vld1q_u8(low)),
                                        vandq_u8(vld1q_u8(bits), vdupq_n_u8(0x30)),
                                    )),
                                    zero,
                                ),
                                vsubq_s8(
                                    vreinterpretq_s8_u8(vorrq_u8(
                                        vshrq_n_u8::<4>(vld1q_u8(high)),
                                        vshrq_n_u8::<2>(vandq_u8(vld1q_u8(bits), vdupq_n_u8(0xC0))),
                                    )),
                                    zero,
                                ),
                            ];
                            let scale = sc.add(h * 8 + c);
                            let scales = [
                                vdupq_n_s32(i32::from(*scale as i8)),
                                vdupq_n_s32(i32::from(*scale.add(2) as i8)),
                                vdupq_n_s32(i32::from(*scale.add(4) as i8)),
                                vdupq_n_s32(i32::from(*scale.add(6) as i8)),
                            ];
                            let base = b * Q8K_BLOCK_BYTES + 4 + h * 128 + c * 16;
                            for r in 0..M {
                                let ys = y[r].as_ptr().add(base) as *const i8;
                                for g in 0..4 {
                                    let yv = vld1q_s8(ys.add(32 * g));
                                    sum[r] = vmlaq_s32(sum[r], $dot(groups[g], yv), scales[g]);
                                }
                            }
                        }
                    }
                    for r in 0..M {
                        total[r] += dr[r] * vaddvq_s32(sum[r]) as f32;
                    }
                }
                total
            }
        }
    };
}

#[cfg(target_arch = "aarch64")]
q6k_rows!(
    #[target_feature(enable = "dotprod")]
    fn q6k_rows_dotprod,
    crate::intrinsics::int8::dot16_dotprod
);

#[cfg(target_arch = "aarch64")]
q6k_rows!(fn q6k_rows_wide, crate::intrinsics::int8::dot16_wide);

/// [`q6k_rows`] on x86-64 SSE4.1: each super-block's 16 groups are unpacked once for the batch and
/// each row folds its integer sums in the single-row route's block order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn q6k_rows_sse41<const M: usize>(
    row: &[u8],
    y: &[&[u8]],
    blocks: usize,
) -> [f32; MAX_ROWS] {
    use std::arch::x86_64::*;
    const BLOCK: usize = QuantScheme::GgufQ6K.gguf_block_bytes() as usize;
    // SAFETY: `gemm` sized both sides to whole super-blocks and every load below stays inside them;
    // the enabling target features are on the signature.
    unsafe {
        let mut total = [0f32; MAX_ROWS];
        for b in 0..blocks {
            let at = b * BLOCK;
            let dw = crate::gguf_m1::f16_at(row, at + 208);
            let mut dr = [0f32; M];
            for r in 0..M {
                let q8 = y[r].as_ptr().add(b * Q8K_BLOCK_BYTES);
                dr[r] = dw * f32::from_le_bytes([*q8, *q8.add(1), *q8.add(2), *q8.add(3)]);
            }
            let ql = row.as_ptr().add(at);
            let qh = row.as_ptr().add(at + 128);
            let sc = row.as_ptr().add(at + 192);
            let mut sum = [_mm_setzero_si128(); M];
            for h in 0..2usize {
                for c in 0..2usize {
                    let groups = crate::gguf_q6k::groups_sse41(ql, qh, sc, h, c);
                    for r in 0..M {
                        let ys = y[r]
                            .as_ptr()
                            .add(b * Q8K_BLOCK_BYTES + 4 + h * 128 + c * 16)
                            as *const i8;
                        for &(qz, scale, off) in &groups {
                            sum[r] = crate::gguf_q6k::group_accum_sse41(sum[r], qz, ys, off, scale);
                        }
                    }
                }
            }
            for r in 0..M {
                total[r] += dr[r] * crate::intrinsics::hsum_i32_128(sum[r]) as f32;
            }
        }
        total
    }
}

/// [`q6k_rows`] with the same integer arithmetic and no vector width.
#[cfg(any(not(target_arch = "aarch64"), test))]
fn q6k_rows_scalar(row: &[u8], y: &[&[u8]], m: usize, blocks: usize) -> [f32; MAX_ROWS] {
    const BLOCK: usize = QuantScheme::GgufQ6K.gguf_block_bytes() as usize;
    let mut total = [0f32; MAX_ROWS];
    let mut w8 = [0i8; QK_K];
    let mut scales = [0i32; 16];
    for b in 0..blocks {
        let block = &row[b * BLOCK..(b + 1) * BLOCK];
        let dw = half::f16::from_le_bytes([block[208], block[209]]).to_f32();
        let (ql, qh, sc) = (&block[..128], &block[128..192], &block[192..208]);
        for h in 0..2 {
            for k in 0..8 {
                let high = k / 2 >= 2;
                let run = h * 64 + (k % 2) * 16 + (k / 2 % 2) * 32;
                for l in 0..16 {
                    let byte = ql[run + l];
                    let lo = if high { byte >> 4 } else { byte & 0x0F };
                    let hi = ((qh[h * 32 + (k % 2) * 16 + l] >> (2 * (k / 2))) & 0x03) << 4;
                    w8[(h * 8 + k) * 16 + l] = (lo | hi) as i8 - 32;
                }
                scales[h * 8 + k] = i32::from(sc[h * 8 + k] as i8);
            }
        }
        for r in 0..m {
            let q8 = &y[r][b * Q8K_BLOCK_BYTES..(b + 1) * Q8K_BLOCK_BYTES];
            let yd = f32::from_le_bytes([q8[0], q8[1], q8[2], q8[3]]);
            let a = &q8[4..4 + QK_K];
            let mut sum = 0i32;
            for g in 0..16 {
                let mut part = 0i32;
                for l in 0..16 {
                    part += i32::from(w8[16 * g + l]) * i32::from(a[16 * g + l] as i8);
                }
                sum += scales[g] * part;
            }
            total[r] += dw * yd * sum as f32;
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_m1::fixture::packed;

    /// The stride is a scheme's own block, not the super-block's: an eight-bit row of 256 elements is
    /// eight 34-byte blocks, and reading it as one 34-byte super-block would overlap it with the row above.
    /// No route here asks for eight-bit today — the batch arm refuses the scheme — so this only keeps the
    /// next thing built on the helper from inheriting the wrong stride.
    #[test]
    fn the_stride_is_the_scheme_s_own_block() {
        assert_eq!(row_bytes(QK_K, QuantScheme::GgufQ8_0), 8 * 34);
    }

    /// Whether this host has the vector arm the batch tests hold against the one-row route.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn vector_arm_here() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            crate::simd::sse41()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            VECTOR_ARM
        }
    }

    /// The batch's answer held against the one-row route run once per row — which is what the batch
    /// replaces — and against the portable arm, which is the same integer arithmetic at another width.
    /// Only a host with the vector arm admits a batch, so this is that host's check.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn rows_of(ggml: mahbot_rlx_gguf::GgmlType, scheme: QuantScheme, m: usize) {
        let _on = mahbot_rlx_ir::env::scoped("RLX_GGUF_MR", "1");
        let (k, n) = (1024usize, 40usize);
        let w = packed(ggml, k, n);
        let x: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.011).sin()).collect();
        let mut batched = vec![0f32; m * n];
        assert!(
            gemm(&x, &w, &mut batched, m, k, n, scheme, true),
            "the route must take a {m}-row batch"
        );
        for r in 0..m {
            let mut one = vec![0f32; n];
            crate::gguf_matmul::gguf_matmul_bt(
                &x[r * k..(r + 1) * k],
                &w,
                &mut one,
                1,
                k,
                n,
                scheme,
            );
            for (j, (got, want)) in batched[r * n..(r + 1) * n].iter().zip(&one).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "row {r} column {j}: the batch is not the one-row route's answer"
                );
            }
        }
        let blocks = k / QK_K;
        let block = blocks * Q8K_BLOCK_BYTES;
        let mut y = vec![0u8; m * block];
        for r in 0..m {
            mahbot_rlx_gguf::quantize_q8_k_row(
                &x[r * k..(r + 1) * k],
                &mut y[r * block..(r + 1) * block],
            );
        }
        let y: Vec<&[u8]> = y.chunks_exact(block).collect();
        let row_bytes = row_bytes(k, scheme);
        for j in 0..n {
            let scalar = match scheme {
                QuantScheme::GgufQ4K => q4k_rows_scalar(&w[j * row_bytes..], &y, m, blocks),
                _ => q6k_rows_scalar(&w[j * row_bytes..], &y, m, blocks),
            };
            for r in 0..m {
                assert_eq!(
                    batched[r * n + j].to_bits(),
                    scalar[r].to_bits(),
                    "row {r} column {j}: the vector arm is not the portable arm's answer"
                );
            }
        }
    }

    #[test]
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn the_four_bit_batch_is_the_one_row_route_run_per_row() {
        if !vector_arm_here() {
            eprintln!("skip: no SSE4.1 vector integer form on this CPU");
            return;
        }
        for m in 2..=MAX_ROWS {
            rows_of(mahbot_rlx_gguf::GgmlType::Q4K, QuantScheme::GgufQ4K, m);
        }
    }

    #[test]
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn the_six_bit_batch_is_the_one_row_route_run_per_row() {
        if !vector_arm_here() {
            eprintln!("skip: no SSE4.1 vector integer form on this CPU");
            return;
        }
        for m in 2..=MAX_ROWS {
            rows_of(mahbot_rlx_gguf::GgmlType::Q6K, QuantScheme::GgufQ6K, m);
        }
    }

    #[test]
    fn the_batch_is_refused_outside_its_shape() {
        let _on = mahbot_rlx_ir::env::scoped("RLX_GGUF_MR", "1");
        let (k, n) = (1024usize, 40usize);
        assert_eq!(
            refusal(1, k, n, QuantScheme::GgufQ4K),
            Some("a single row is the one-row route's")
        );
        assert_eq!(
            refusal(MAX_ROWS + 1, k, n, QuantScheme::GgufQ4K),
            Some("the batch is wider than the row loop")
        );
        assert_eq!(
            refusal(2, k, n, QuantScheme::GgufQ8_0),
            Some("the scheme has no multi-row integer arm")
        );
        assert_eq!(
            refusal(2, k + 1, n, QuantScheme::GgufQ4K),
            Some("k is not a whole number of super-blocks")
        );
        assert_eq!(
            refusal(2, QK_K, 1, QuantScheme::GgufQ4K),
            Some("the weight is too small to pay for a batch")
        );
        // Admission follows the host's arm: a target without one — or an x86 processor without SSE4.1 —
        // refuses every shape.
        assert_eq!(
            admits(2, k, n, QuantScheme::GgufQ4K),
            host_refusal().is_none()
        );
    }

    #[test]
    fn a_refused_call_writes_nothing() {
        let (k, n) = (1024usize, 40usize);
        let w = packed(mahbot_rlx_gguf::GgmlType::Q4K, k, n);
        let x = crate::gguf_m1::fixture::activation(k);
        let mut out = vec![f32::NAN; 2 * n];
        assert!(!gemm(
            &x,
            &w,
            &mut out,
            1,
            k,
            n,
            QuantScheme::GgufQ4K,
            false
        ));
        assert!(out.iter().all(|v| v.is_nan()), "a refused call wrote");
    }
}
