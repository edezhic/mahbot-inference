// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Fused GGUF K-quant dequant + matmul without materializing full F32 weights (Tier C.11).
//!
//! A packed weight is row-major `[n, k]` of GGUF blocks: `k` is a whole number of blocks and each row is
//! that many contiguous block bytes.

use std::sync::atomic::{AtomicU64, Ordering};

use mahbot_rlx_gguf::QK_K;
use mahbot_rlx_gguf::q2_dequant::{Q2_0_BLOCK_BYTES, Q8_0_G128_BYTES, QK2_0};
use mahbot_rlx_ir::quant::QuantScheme;

pub(crate) fn dequant_block(scheme: QuantScheme, block: &[u8], out: &mut [f32; QK_K]) {
    match scheme {
        QuantScheme::GgufQ4K => mahbot_rlx_gguf::dequant_q4_k_block(block, out),
        QuantScheme::GgufQ5K => mahbot_rlx_gguf::dequant_q5_k_block(block, out),
        QuantScheme::GgufQ6K => mahbot_rlx_gguf::dequant_q6_k_block(block, out),
        QuantScheme::GgufQ8K => mahbot_rlx_gguf::dequant_q8_k_block(block, out),
        QuantScheme::GgufQ2K => mahbot_rlx_gguf::dequant_q2_k_block(block, out),
        QuantScheme::GgufQ3K => mahbot_rlx_gguf::dequant_q3_k_block(block, out),
        QuantScheme::GgufQ4_0 => {
            mahbot_rlx_gguf::dequant_q4_0_block(block, &mut out[..mahbot_rlx_gguf::QK4_0])
        }
        QuantScheme::GgufQ4_1 => {
            mahbot_rlx_gguf::dequant_q4_1_block(block, &mut out[..32]);
        }
        QuantScheme::GgufQ5_0 => {
            mahbot_rlx_gguf::dequant_q5_0_block(block, &mut out[..32]);
        }
        QuantScheme::GgufQ5_1 => {
            mahbot_rlx_gguf::dequant_q5_1_block(block, &mut out[..32]);
        }
        QuantScheme::GgufQ8_0 => {
            mahbot_rlx_gguf::dequant_q8_0_block(block, &mut out[..mahbot_rlx_gguf::QK8_0])
        }
        // Block-level fast paths for the new schemes that share QK_K.
        QuantScheme::GgufTQ1_0 => mahbot_rlx_gguf::tq_dequant::dequant_tq1_0_block(block, out),
        QuantScheme::GgufTQ2_0 => mahbot_rlx_gguf::tq_dequant::dequant_tq2_0_block(block, out),
        // 128-element 1-bit block (PrismML Bonsai-27B); caller slices `out`.
        QuantScheme::GgufQ1_0 => mahbot_rlx_gguf::q1_dequant::dequant_q1_0_block(
            block,
            (&mut out[..mahbot_rlx_gguf::q1_dequant::QK1_0])
                .try_into()
                .unwrap(),
        ),
        QuantScheme::GgufQ2_0 => mahbot_rlx_gguf::q2_dequant::dequant_q2_0_block(
            block,
            (&mut out[..mahbot_rlx_gguf::q2_dequant::QK2_0])
                .try_into()
                .unwrap(),
        ),
        // Fermion five-value ternary (Neutrino): 256-element blocks == QK_K, so `out` maps 1:1.
        QuantScheme::GgufFV5 => mahbot_rlx_gguf::fv5_dequant::dequant_fv5_block(block, out),
        QuantScheme::GgufFV5B => mahbot_rlx_gguf::fv5_dequant::dequant_fv5b_block(block, out),
        // 32-element exact-ternary block (Doses AI Pestle embed / lm_head).
        QuantScheme::GgufG8_0 => mahbot_rlx_gguf::g8_dequant::dequant_g8_0_block(
            block,
            (&mut out[..mahbot_rlx_gguf::g8_dequant::QKG8_0])
                .try_into()
                .unwrap(),
        ),
        // 128-element base-3 ternary block (PrismML Ternary Bonsai 2).
        QuantScheme::GgufPtq1_0 => mahbot_rlx_gguf::ptq1_dequant::dequant_ptq1_0_block(
            block,
            (&mut out[..mahbot_rlx_gguf::ptq1_dequant::QK_PTQ1_0])
                .try_into()
                .unwrap(),
        ),
        // 32-element blocks: caller slices `out` to the correct length.
        QuantScheme::GgufMXFP4 => mahbot_rlx_gguf::mx_dequant::dequant_mxfp4_block(
            block,
            (&mut out[..mahbot_rlx_gguf::mx_dequant::QK_MXFP4])
                .try_into()
                .unwrap(),
        ),
        QuantScheme::GgufNVFP4 => mahbot_rlx_gguf::mx_dequant::dequant_nvfp4_block(
            block,
            (&mut out[..mahbot_rlx_gguf::mx_dequant::QK_NVFP4])
                .try_into()
                .unwrap(),
        ),
        // IQ-family: no dedicated block-level helper, but the whole-tensor dequant works fine on a single QK_K
        // block — pass the 256-elem slice straight through.
        QuantScheme::GgufIQ4XS => {
            let v = mahbot_rlx_gguf::iq_dequant::dequant_iq4_xs(block, QK_K).expect("IQ4_XS block");
            out.copy_from_slice(&v);
        }
        QuantScheme::GgufIQ2XXS => {
            let v =
                mahbot_rlx_gguf::iq_dequant::dequant_iq2_xxs(block, QK_K).expect("IQ2_XXS block");
            out.copy_from_slice(&v);
        }
        QuantScheme::GgufIQ2XS => {
            let v = mahbot_rlx_gguf::iq_dequant::dequant_iq2_xs(block, QK_K).expect("IQ2_XS block");
            out.copy_from_slice(&v);
        }
        QuantScheme::GgufIQ2S => {
            let v = mahbot_rlx_gguf::iq_dequant::dequant_iq2_s(block, QK_K).expect("IQ2_S block");
            out.copy_from_slice(&v);
        }
        QuantScheme::GgufIQ3XXS => {
            let v =
                mahbot_rlx_gguf::iq_dequant::dequant_iq3_xxs(block, QK_K).expect("IQ3_XXS block");
            out.copy_from_slice(&v);
        }
        QuantScheme::GgufIQ3S => {
            let v = mahbot_rlx_gguf::iq_dequant::dequant_iq3_s(block, QK_K).expect("IQ3_S block");
            out.copy_from_slice(&v);
        }
        QuantScheme::GgufIQ1S => {
            let v = mahbot_rlx_gguf::iq_dequant::dequant_iq1_s(block, QK_K).expect("IQ1_S block");
            out.copy_from_slice(&v);
        }
        QuantScheme::GgufIQ1M => {
            let v = mahbot_rlx_gguf::iq_dequant::dequant_iq1_m(block, QK_K).expect("IQ1_M block");
            out.copy_from_slice(&v);
        }
        // 32-element block schemes that go through dequant_block need the caller to slice `out`; IQ4_NL is the
        // only one not handled above.
        QuantScheme::GgufIQ4NL => {
            mahbot_rlx_gguf::iq_dequant::dequant_iq4_nl(block, mahbot_rlx_gguf::iq_dequant::QK4_NL)
                .map(|v| out[..mahbot_rlx_gguf::iq_dequant::QK4_NL].copy_from_slice(&v))
                .expect("IQ4_NL block")
        }
        // One bf16 per "block": the upper 16 bits of the f32.
        QuantScheme::GgufBF16 => {
            out[0] = f32::from_bits(u32::from(u16::from_le_bytes([block[0], block[1]])) << 16);
        }
        // 128-element FP8 block: f32 scale + 128 codes; caller slices `out`.
        QuantScheme::Fp8E4m3B128 | QuantScheme::Fp8E5m2B128 => {
            let fmt = mahbot_rlx_ir::lowp_codec::fp8_b128::format(scheme).unwrap();
            mahbot_rlx_ir::lowp_codec::fp8_b128::dequant_block(fmt, block, out)
        }
        other => panic!(
            "gguf_matmul: scheme {other:?} has no block-level dequant — use load-time dequant_cache"
        ),
    }
}

/// Fused dequant + `sgemm_bt` — `out` is zeroed then accumulated.
pub fn gguf_matmul_bt(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
) {
    gguf_matmul_bt_ex(
        x, w_bytes, out, m, k, n, scheme, /*allow_parallel=*/ true,
    );
}

/// Like [`gguf_matmul_bt`] but never spawns Rayon inside the `m==1` kernel.
pub fn gguf_matmul_bt_serial(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
) {
    gguf_matmul_bt_ex(
        x, w_bytes, out, m, k, n, scheme, /*allow_parallel=*/ false,
    );
}

fn gguf_matmul_bt_ex(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
    allow_parallel: bool,
) {
    assert_eq!(x.len(), m * k);
    assert_eq!(out.len(), m * n);
    out.fill(0.0);

    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let total_elems = k * n;
    debug_assert!(
        total_elems.is_multiple_of(block_elems),
        "k*n={total_elems} not aligned to GGUF block {block_elems}"
    );
    // A backend can recover (m, k, n) from inferred MLX shapes that can round one dim up by a single block
    // when an intermediate node carries padding; the caller's k*n then implies one more Q4K block than the
    // GGUF actually stored.
    let num_blocks = packed_blocks(k, n, w_bytes.len(), scheme);
    debug_assert_eq!(
        w_bytes.len() / block_bytes,
        total_elems / block_elems,
        "Q4K matmul: caller (k={k}, n={n}) implies {} blocks but w_bytes holds {}",
        total_elems / block_elems,
        w_bytes.len() / block_bytes,
    );

    let mut block_f32 = [0f32; QK_K];

    // The width only picks how independent rows or tiles are walked; the module header states the rule.
    let parallel = crate::pool::num_threads() > 1;

    if m == 1 {
        // No-nesting callers, and every shape below the packed arm's floor, keep the one block fold at every
        // width: the route must not move with the pool.
        if !allow_parallel || !m1_packed_takes(num_blocks) {
            gguf_matmul_bt_m1_sequential(
                x,
                w_bytes,
                out,
                scheme,
                num_blocks,
                block_bytes,
                block_elems,
                k,
            );
            return;
        }
        if gguf_matmul_bt_m1_packed(x, w_bytes, out, k, n, scheme, block_elems, parallel) {
            note_single_row_route(parallel);
            return;
        }
        gguf_matmul_bt_m1_generic(
            x,
            w_bytes,
            out,
            k,
            n,
            scheme,
            num_blocks,
            block_bytes,
            block_elems,
            parallel,
        );
        return;
    }

    if allow_parallel && k.is_multiple_of(block_elems) && block_elems <= QK_K {
        // The crowded multiply: a tile of weight rows dequantised into f32 and handed to the vendor
        // BLAS or, without one, the x86 vector multi-row GEMM; those are the routes here that reach
        // the matrix units.
        if crate::gguf_tiled::admits(m, k, n, scheme) {
            crate::gguf_tiled::matmul_bt(x, w_bytes, out, m, k, n, scheme);
            return;
        }
        gguf_matmul_bt_rows_generic_gemm(
            x,
            w_bytes,
            out,
            m,
            k,
            n,
            scheme,
            block_bytes,
            block_elems,
            parallel,
        );
        return;
    }
    // Rows of whole blocks (every GGUF projection): widen each weight row once, then one contiguous dot
    // per activation row.
    if k.is_multiple_of(block_elems) && num_blocks == k / block_elems * n {
        gguf_matmul_bt_rows_dot(x, w_bytes, out, m, k, n, scheme, block_bytes, block_elems);
        return;
    }
    for bi in 0..num_blocks {
        let off = bi * block_bytes;
        dequant_block(scheme, &w_bytes[off..off + block_bytes], &mut block_f32);
        let idx0 = bi * block_elems;
        for t in 0..block_elems {
            let idx = idx0 + t;
            let j = idx / k;
            let p = idx % k;
            let w_val = block_f32[t];
            for mi in 0..m {
                out[mi * n + j] += x[mi * k + p] * w_val;
            }
        }
    }
}

/// The arm [`dequant_row`] takes: the direct arrangement only when the switch is on *and* the block is
/// the whole super-block.
#[inline]
pub(crate) fn direct_arm(direct: bool, block_elems: usize) -> bool {
    direct && block_elems == QK_K
}

/// Widen one packed weight row into `dst`, one block at a time, for both routes that widen a whole row.
pub(crate) fn dequant_row(
    scheme: QuantScheme,
    row: &[u8],
    dst: &mut [f32],
    block_bytes: usize,
    block_elems: usize,
    blk: &mut [f32; QK_K],
    direct: bool,
) {
    if direct_arm(direct, block_elems) {
        let four_bit = scheme == QuantScheme::GgufQ4K;
        for (b, out) in dst.chunks_exact_mut(QK_K).enumerate() {
            let out: &mut [f32; QK_K] = out.try_into().expect("one super-block");
            let block = &row[b * block_bytes..][..block_bytes];
            if four_bit {
                mahbot_rlx_gguf::q4k_fast::block(block.try_into().expect("one Q4_K block"), out);
            } else {
                dequant_block(scheme, block, out);
            }
        }
    } else {
        for (b, out) in dst.chunks_exact_mut(block_elems).enumerate() {
            dequant_block(scheme, &row[b * block_bytes..][..block_bytes], blk);
            out.copy_from_slice(&blk[..block_elems]);
        }
    }
}

/// Whether a packed weight row takes [`dequant_row`]'s direct arrangement: `RLX_GGUF_ROW_DECODE`
/// (default on), and never under the portable arithmetic, where the staged reference decode is the arm
/// being validated.
#[inline]
pub(crate) fn direct_decode() -> bool {
    !crate::config::portable() && mahbot_rlx_ir::env::flag_or("RLX_GGUF_ROW_DECODE", true)
}

static DIRECT_ROWS: AtomicU64 = AtomicU64::new(0);
static STAGED_ROWS: AtomicU64 = AtomicU64::new(0);

/// The weight rows this process has widened each way — `(direct, staged)` — for a harness that has to
/// prove which arm of `RLX_GGUF_ROW_DECODE` a call took: the two arms write the same values by
/// construction, so a take cannot tell them apart from its answer.
pub fn row_decodes() -> (u64, u64) {
    (
        DIRECT_ROWS.load(Ordering::Relaxed),
        STAGED_ROWS.load(Ordering::Relaxed),
    )
}

/// Record `rows` weight rows decoded by the arm `direct` names.
pub(crate) fn note_rows(direct: bool, rows: usize) {
    let counter = if direct { &DIRECT_ROWS } else { &STAGED_ROWS };
    counter.fetch_add(rows as u64, Ordering::Relaxed);
}

/// `out[mi, j] = x[mi, :] · W[j, :]` with `W` `[n, k]` in GGUF blocks: each weight row widened once
/// into a buffer, then dotted with every activation row.
fn gguf_matmul_bt_rows_dot(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
    block_bytes: usize,
    block_elems: usize,
) {
    let blocks_per_row = k / block_elems;
    let row_bytes = blocks_per_row * block_bytes;
    let mut wrow = vec![0f32; k];
    let mut blk = [0f32; QK_K];
    let direct = direct_decode();
    for j in 0..n {
        let row = &w_bytes[j * row_bytes..(j + 1) * row_bytes];
        dequant_row(
            scheme,
            row,
            &mut wrow,
            block_bytes,
            block_elems,
            &mut blk,
            direct,
        );
        for mi in 0..m {
            out[mi * n + j] = dot_f32(&x[mi * k..(mi + 1) * k], &wrow);
        }
    }
    note_rows(direct_arm(direct, block_elems), n);
}

/// A dot product in eight independent lanes, so it vectorizes without reassociating a single sum.
#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

/// `true` when `RLX_GGUF_MATMUL_LEGACY=1` — skip the cached-f32-BLAS arm.
#[inline]
pub fn gguf_matmul_use_legacy() -> bool {
    matches!(
        mahbot_rlx_ir::env::var("RLX_GGUF_MATMUL_LEGACY").as_deref(),
        Some("1") | Some("true") | Some("TRUE")
    )
}

/// Minimum `k*n` for cached dequant + BLAS (tiny tiles stay on fused path).
const CACHED_BLAS_MIN_WEIGHT_ELEMS: usize = 32 * 32;

/// Crossover `n` above which the parallel int8 Q4_K decode GEMV beats cached-f32-BLAS (Accelerate/AMX).
pub(crate) fn q4k_exact_gemv() -> bool {
    mahbot_rlx_ir::env::flag("RLX_Q4K_EXACT_GEMV")
}

fn q4k_fused_decode_min_n() -> usize {
    mahbot_rlx_ir::env::var("RLX_Q4K_FUSED_MIN_N")
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX)
}

/// The fewest blocks of weight a single-row call takes the packed integer route with.
const M1_PACKED_MIN_BLOCKS: usize = 32;

/// The blocks of weight a call of this shape actually holds — clamped to the bytes stored, as
/// [`gguf_matmul_bt_ex`] needs, so a caller's `k`/`n` that imply more blocks than the GGUF carries is
/// counted at what is there.
#[inline]
pub(crate) fn packed_blocks(k: usize, n: usize, w_len: usize, scheme: QuantScheme) -> usize {
    (k * n / scheme.gguf_block_size() as usize).min(w_len / scheme.gguf_block_bytes() as usize)
}

/// Whether a single-row call with this many blocks of weight takes the packed integer route: at least
/// [`M1_PACKED_MIN_BLOCKS`], and nothing else.
#[inline]
pub(crate) fn m1_packed_takes(blocks: usize) -> bool {
    blocks >= M1_PACKED_MIN_BLOCKS
}

static M1_POOLED: AtomicU64 = AtomicU64::new(0);
static M1_SERIAL: AtomicU64 = AtomicU64::new(0);

/// The single-row multiplies this process has walked across the pool and one row after another —
/// `(pooled, sequential)` — for a harness that has to prove which execution a call took.
pub(crate) fn single_row_routes() -> (u64, u64) {
    (
        M1_POOLED.load(Ordering::Relaxed),
        M1_SERIAL.load(Ordering::Relaxed),
    )
}

/// Record one single-row multiply walked the way `parallel` names.
fn note_single_row_route(parallel: bool) {
    let counter = if parallel { &M1_POOLED } else { &M1_SERIAL };
    counter.fetch_add(1, Ordering::Relaxed);
}

/// Whether an eight-bit single-row call of this shape is taken whatever the dequant cache holds, so its
/// answer cannot depend on cache state and a harness's oracle is that arm's activation rather than the
/// cached f32 route's.
#[inline]
pub(crate) fn q8_0_arm_ignores_cache(
    k: usize,
    n: usize,
    w_len: usize,
    scheme: QuantScheme,
) -> bool {
    scheme == QuantScheme::GgufQ8_0 && crate::gguf_q8_0::takes(k, n, w_len)
}

#[inline]
fn prefer_cached_blas(k: usize, n: usize, m: usize, scheme: QuantScheme) -> bool {
    prefer_cached_route(crate::blas::vendor_blas_allowed(), k, n, m, scheme)
}

#[inline]
fn prefer_cached_route(
    vendor_allowed: bool,
    k: usize,
    n: usize,
    m: usize,
    scheme: QuantScheme,
) -> bool {
    if !vendor_allowed || gguf_matmul_use_legacy() {
        return false;
    }
    // The cached route exists to hand a dequantized f32 slab to a vendor BLAS. Without one the fused
    // route is the vectorized one (including the single-row GGUF GEMV), so the cache is not wanted.
    // Reproducible runs keep one path whatever the memory budget: thrashing is the host's, and the fused
    // kernel sums in another order.
    if mahbot_rlx_ir::reproducible::reproducible() {
        return true;
    }
    // A cache that is switched off cannot serve any of this: the "cached" route dequantises the weight
    // into an f32 slab and hands it to BLAS, and with nothing caching that slab the slab is thrown away
    // and paid for again on the next call.
    if !crate::dequant_cache::cache_enabled() {
        return false;
    }
    // Cache pressure skips the cache for every route whose fused arm leaves the numerics alone: `m > 1`,
    // and every single-row call whose arm keeps f32 activations.
    if crate::dequant_cache::cache_thrashing()
        && (m > 1 || !crate::gguf_activation::fused_m1_quantizes_activation(scheme))
    {
        return false;
    }
    m > 1 || k.saturating_mul(n) >= CACHED_BLAS_MIN_WEIGHT_ELEMS
}

/// Dequant once (cached by weight bytes) + Accelerate/OpenBLAS `sgemm_bt`.
#[cfg(rlx_cpu_blas)]
pub fn gguf_matmul_bt_cached(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
    w_off: usize,
) {
    assert_eq!(x.len(), m * k);
    assert_eq!(out.len(), m * n);
    // Portable runs take the BLAS-less build's path, the fused blocks.
    if crate::config::portable() {
        return gguf_matmul_bt(x, w_bytes, out, m, k, n, scheme);
    }
    let w_f32 = crate::dequant_cache::gguf_weight_f32(w_off, w_bytes, k, n, scheme);
    if m == 1 {
        out.fill(0.0);
        crate::blas::sgemv_nn(w_f32.as_ref(), x, out, n, k, 1.0, 0.0);
    } else {
        crate::blas::sgemm_bt(x, w_f32.as_ref(), out, m, k, n, 1.0);
    }
}

#[cfg(not(rlx_cpu_blas))]
pub fn gguf_matmul_bt_cached(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
    _w_off: usize,
) {
    assert_eq!(x.len(), m * k);
    assert_eq!(out.len(), m * n);
    // No linked BLAS: the portable gemm is slower than the fused kernel, so the fused path is the right
    // default here — and the same schemes are admitted to it as in the BLAS build.
    if m == 1 && scheme == QuantScheme::GgufQ4K && k.is_multiple_of(QK_K) {
        q4k_exact_gemv_rows(x, w_bytes, out, k, crate::pool::num_threads() > 1);
        return;
    }
    gguf_matmul_bt(x, w_bytes, out, m, k, n, scheme);
}

/// Default GGUF matmul entry: a batch of two to eight rows takes the multi-row packed arm
/// ([`crate::gguf_mr`]) wherever that arm admits the shape, one row the single-row arms, and the rest
/// the cached BLAS when it is available or the legacy fused blocks when it is not.
pub fn gguf_matmul_bt_dispatch(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
) {
    gguf_matmul_bt_dispatch_at(x, w_bytes, out, m, k, n, scheme, 0);
}

/// Like [`gguf_matmul_bt_dispatch`] but keys the dequant cache by arena `w_off`.
pub fn gguf_matmul_bt_dispatch_at(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
    w_off: usize,
) {
    // Q2_0 decode GEMV: int8 VNNI/NEON dot (llama.cpp-style) beats dequant→f32→BLAS and stays on the int
    // path even for large `k*n`, so it bypasses `prefer_cached_blas`.
    if m == 1 && scheme == QuantScheme::GgufQ2_0 && k.is_multiple_of(QK2_0) {
        q2_0_gemv_parallel(x, w_bytes, out, k);
        return;
    }
    // Large Q4_K decode GEMV: the int8 (Q8_K-dot) kernel beats cached-f32-BLAS (single-thread AMX) once
    // `n` is big — measured ~3× at n≈128k, ~tie at n≈3k, BLAS ahead below.
    if m == 1
        && scheme == QuantScheme::GgufQ4K
        && k.is_multiple_of(QK_K)
        && n >= q4k_fused_decode_min_n()
        && !mahbot_rlx_ir::reproducible::reproducible()
    {
        gguf_matmul_bt(x, w_bytes, out, m, k, n, scheme);
        return;
    }
    // Q8_0 decode GEMV: taken whatever the cache holds, because it rounds the activation and a route that
    // moved with the cache would answer one call differently from the next in the same process. On arm64
    // the integer dot also beats the f32 unpack on every shape the code predictor has; on x86 the route is
    // unmeasured, so there the determinism is the whole of its case.
    if m == 1 && q8_0_arm_ignores_cache(k, n, w_bytes.len(), scheme) {
        gguf_matmul_bt(x, w_bytes, out, m, k, n, scheme);
        return;
    }
    // A batch of rows against one packed weight: the multi-row arm reads and unpacks each block once for
    // the whole batch, where the tile route behind `gguf_matmul_bt` writes an f32 image of the weight and
    // hands it to the vendor BLAS. It is taken here rather than inside `gguf_matmul_bt` so the graphics
    // backend's host fallback, which reaches that function directly, keeps the route it has. No cache
    // stands behind it, so a reproducible run's answer cannot move with the host's memory budget either.
    if crate::gguf_mr::gemm(
        x,
        w_bytes,
        out,
        m,
        k,
        n,
        scheme,
        crate::pool::num_threads() > 1,
    ) {
        return;
    }
    if prefer_cached_blas(k, n, m, scheme) {
        gguf_matmul_bt_cached(x, w_bytes, out, m, k, n, scheme, w_off);
    } else {
        gguf_matmul_bt(x, w_bytes, out, m, k, n, scheme);
    }
}

/// Fused GGUF dequant + grouped matmul for MoE expert stacks.
pub fn gguf_grouped_matmul_bt(
    x: &[f32],
    w_bytes: &[u8],
    expert_idx: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    scheme: QuantScheme,
) {
    gguf_grouped_matmul_bt_ex(
        x,
        w_bytes,
        expert_idx,
        out,
        m,
        k,
        n,
        num_experts,
        scheme,
        /*cache=*/ true,
    );
}

/// Like [`gguf_grouped_matmul_bt`] but never materializes expert slabs into the process-wide F32
/// dequant cache (required for large MoE packs).
pub fn gguf_grouped_matmul_bt_fused(
    x: &[f32],
    w_bytes: &[u8],
    expert_idx: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    scheme: QuantScheme,
) {
    gguf_grouped_matmul_bt_ex(
        x,
        w_bytes,
        expert_idx,
        out,
        m,
        k,
        n,
        num_experts,
        scheme,
        /*cache=*/ false,
    );
}

fn gguf_grouped_matmul_bt_ex(
    x: &[f32],
    w_bytes: &[u8],
    expert_idx: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    scheme: QuantScheme,
    cache: bool,
) {
    assert_eq!(x.len(), m * k);
    assert_eq!(expert_idx.len(), m);
    assert_eq!(out.len(), m * n);

    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let slab_bytes = (k * n) / block_elems * block_bytes;
    assert_eq!(w_bytes.len(), num_experts * slab_bytes);

    let (packed_in, original_pos, offsets) =
        grouped_moe_sort_plan(x, expert_idx, m, k, num_experts);

    let jobs: Vec<(usize, usize, usize)> = (0..num_experts)
        .filter_map(|e| {
            let count = offsets[e + 1] - offsets[e];
            (count > 0).then_some((e, offsets[e], count))
        })
        .collect();

    let mut packed_out = vec![0f32; m * n];

    if cache {
        for &(e, start, count) in &jobs {
            let in_slice = &packed_in[start * k..(start + count) * k];
            let w_slice = &w_bytes[e * slab_bytes..(e + 1) * slab_bytes];
            let out_slice = &mut packed_out[start * n..(start + count) * n];
            gguf_matmul_bt_dispatch(in_slice, w_slice, out_slice, count, k, n, scheme);
        }
    } else if jobs.len() > 1 {
        // Parallelize over unique experts; serial fused GEMM per group so Rayon is not nested.
        {
            use rayon::prelude::*;
            let chunks: Vec<(usize, Vec<f32>)> = jobs
                .par_iter()
                .map(|&(e, start, count)| {
                    let in_slice = &packed_in[start * k..(start + count) * k];
                    let w_slice = &w_bytes[e * slab_bytes..(e + 1) * slab_bytes];
                    let mut local = vec![0f32; count * n];
                    gguf_matmul_bt_serial(in_slice, w_slice, &mut local, count, k, n, scheme);
                    (start, local)
                })
                .collect();
            for (start, local) in chunks {
                let count = local.len() / n;
                packed_out[start * n..(start + count) * n].copy_from_slice(&local);
            }
        }
    } else {
        // Single expert group: full-width parallel fused GEMM.
        for &(e, start, count) in &jobs {
            let in_slice = &packed_in[start * k..(start + count) * k];
            let w_slice = &w_bytes[e * slab_bytes..(e + 1) * slab_bytes];
            let out_slice = &mut packed_out[start * n..(start + count) * n];
            gguf_matmul_bt(in_slice, w_slice, out_slice, count, k, n, scheme);
        }
    }

    grouped_moe_unpermute_out(&packed_out, &original_pos, out, m, n);
}

/// Dequant an MoE expert stack `[E, K, N]` into GroupedMatMul layout (row-major `[k, n]` slabs per
/// expert).
pub fn dequant_moe_weights_to_grouped_f32(
    packed: &[u8],
    out: &mut [f32],
    num_experts: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
) {
    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let slab_bytes = (k * n) / block_elems * block_bytes;
    assert_eq!(packed.len(), num_experts * slab_bytes);
    assert_eq!(out.len(), num_experts * k * n);
    for e in 0..num_experts {
        let slab = &packed[e * slab_bytes..(e + 1) * slab_bytes];
        let deq = match scheme {
            QuantScheme::GgufQ4K => mahbot_rlx_gguf::dequant_q4_k(slab, k * n),
            QuantScheme::GgufQ5K => mahbot_rlx_gguf::dequant_q5_k(slab, k * n),
            QuantScheme::GgufQ6K => mahbot_rlx_gguf::dequant_q6_k(slab, k * n),
            QuantScheme::GgufQ8K => mahbot_rlx_gguf::dequant_q8_k(slab, k * n),
            QuantScheme::GgufQ2K => mahbot_rlx_gguf::dequant_q2_k(slab, k * n),
            QuantScheme::GgufQ3K => mahbot_rlx_gguf::dequant_q3_k(slab, k * n),
            QuantScheme::GgufQ4_0 => mahbot_rlx_gguf::dequant_q4_0(slab, k * n),
            QuantScheme::GgufQ4_1 => mahbot_rlx_gguf::dequant_q4_1(slab, k * n),
            QuantScheme::GgufQ5_0 => mahbot_rlx_gguf::dequant_q5_0(slab, k * n),
            QuantScheme::GgufQ5_1 => mahbot_rlx_gguf::dequant_q5_1(slab, k * n),
            QuantScheme::GgufQ8_0 => mahbot_rlx_gguf::dequant_q8_0(slab, k * n),
            QuantScheme::GgufIQ4NL => mahbot_rlx_gguf::iq_dequant::dequant_iq4_nl(slab, k * n),
            QuantScheme::GgufIQ4XS => mahbot_rlx_gguf::iq_dequant::dequant_iq4_xs(slab, k * n),
            QuantScheme::GgufIQ2XXS => mahbot_rlx_gguf::iq_dequant::dequant_iq2_xxs(slab, k * n),
            QuantScheme::GgufIQ2XS => mahbot_rlx_gguf::iq_dequant::dequant_iq2_xs(slab, k * n),
            QuantScheme::GgufIQ2S => mahbot_rlx_gguf::iq_dequant::dequant_iq2_s(slab, k * n),
            QuantScheme::GgufIQ3XXS => mahbot_rlx_gguf::iq_dequant::dequant_iq3_xxs(slab, k * n),
            QuantScheme::GgufIQ3S => mahbot_rlx_gguf::iq_dequant::dequant_iq3_s(slab, k * n),
            QuantScheme::GgufIQ1S => mahbot_rlx_gguf::iq_dequant::dequant_iq1_s(slab, k * n),
            QuantScheme::GgufIQ1M => mahbot_rlx_gguf::iq_dequant::dequant_iq1_m(slab, k * n),
            QuantScheme::GgufTQ1_0 => mahbot_rlx_gguf::tq_dequant::dequant_tq1_0(slab, k * n),
            QuantScheme::GgufTQ2_0 => mahbot_rlx_gguf::tq_dequant::dequant_tq2_0(slab, k * n),
            QuantScheme::GgufMXFP4 => mahbot_rlx_gguf::mx_dequant::dequant_mxfp4(slab, k * n),
            QuantScheme::GgufNVFP4 => mahbot_rlx_gguf::mx_dequant::dequant_nvfp4(slab, k * n),
            QuantScheme::GgufQ1_0 => mahbot_rlx_gguf::q1_dequant::dequant_q1_0(slab, k * n),
            QuantScheme::GgufQ2_0 => mahbot_rlx_gguf::q2_dequant::dequant_q2_0(slab, k * n),
            QuantScheme::GgufG8_0 => mahbot_rlx_gguf::g8_dequant::dequant_g8_0(slab, k * n),
            QuantScheme::GgufPtq1_0 => mahbot_rlx_gguf::ptq1_dequant::dequant_ptq1_0(slab, k * n),
            QuantScheme::Fp8E4m3B128 | QuantScheme::Fp8E5m2B128 => Ok(
                mahbot_rlx_ir::lowp_codec::fp8_b128::dequant_scheme(scheme, slab, k * n)
                    .expect("dequant_moe_weights: slab dequant failed"),
            ),
            other => panic!("dequant_moe_weights: unsupported scheme {other:?}"),
        }
        .expect("dequant_moe_weights: slab dequant failed");
        let base = e * k * n;
        for i in 0..k {
            for j in 0..n {
                out[base + i * n + j] = deq[j * k + i];
            }
        }
    }
}

/// Counting-sort tokens by expert (shared by host and GPU prep paths).
pub fn grouped_moe_sort_plan(
    x: &[f32],
    expert_idx: &[f32],
    m: usize,
    k: usize,
    num_experts: usize,
) -> (Vec<f32>, Vec<usize>, Vec<usize>) {
    let mut counts = vec![0usize; num_experts];
    for i in 0..m {
        let e = expert_idx[i] as usize;
        debug_assert!(e < num_experts);
        counts[e] += 1;
    }
    let mut offsets = vec![0usize; num_experts + 1];
    for e in 0..num_experts {
        offsets[e + 1] = offsets[e] + counts[e];
    }
    let mut packed_in = vec![0f32; m * k];
    let mut original_pos = vec![0usize; m];
    let mut write_idx = vec![0usize; num_experts];
    for i in 0..m {
        let e = expert_idx[i] as usize;
        let dst_row = offsets[e] + write_idx[e];
        packed_in[dst_row * k..(dst_row + 1) * k].copy_from_slice(&x[i * k..(i + 1) * k]);
        original_pos[dst_row] = i;
        write_idx[e] += 1;
    }
    (packed_in, original_pos, offsets)
}

pub fn grouped_moe_unpermute_out(
    packed_out: &[f32],
    original_pos: &[usize],
    out: &mut [f32],
    m: usize,
    n: usize,
) {
    for packed_idx in 0..m {
        let i = original_pos[packed_idx];
        out[i * n..(i + 1) * n].copy_from_slice(&packed_out[packed_idx * n..(packed_idx + 1) * n]);
    }
}

/// Parallel fused matmul — delegates to [`gguf_matmul_bt_dispatch`].
pub fn gguf_matmul_bt_parallel(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
) {
    gguf_matmul_bt_dispatch(x, w_bytes, out, m, k, n, scheme);
}

/// Decode GEMV (`m == 1`) for a caller that allows no nesting ([`gguf_matmul_bt_serial`]) and for every
/// shape below the packed arm's floor: one route at every pool width, so its readers — a multi-worker
/// process's MoE groups and a small single-row multiply — keep the route and the answer they have.
fn gguf_matmul_bt_m1_sequential(
    x_row: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    scheme: QuantScheme,
    num_blocks: usize,
    block_bytes: usize,
    block_elems: usize,
    k: usize,
) {
    if scheme == QuantScheme::GgufQ4K && k.is_multiple_of(QK_K) && block_elems == QK_K {
        q4k_gemv_rowmajor(x_row, w_bytes, out, k, false);
        return;
    }
    fold_blocks(
        x_row,
        w_bytes,
        out,
        scheme,
        num_blocks,
        block_bytes,
        block_elems,
        k,
    );
}

/// One dequantised block at a time, folded into `out`: the arm a no-nesting caller keeps at every
/// width, and the one single-row shape no well-formed call reaches.
fn fold_blocks(
    x_row: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    scheme: QuantScheme,
    num_blocks: usize,
    block_bytes: usize,
    block_elems: usize,
    k: usize,
) {
    let mut block_f32 = [0f32; QK_K];
    for bi in 0..num_blocks {
        let off = bi * block_bytes;
        dequant_block(scheme, &w_bytes[off..off + block_bytes], &mut block_f32);
        let idx0 = bi * block_elems;
        for t in 0..block_elems {
            let idx = idx0 + t;
            let j = idx / k;
            let p = idx % k;
            out[j] += x_row[p] * block_f32[t];
        }
    }
}

/// 256-element dot with 4 independent accumulators.
#[inline(always)]
fn dot256(xs: &[f32], blk: &[f32; QK_K]) -> f32 {
    let (mut a0, mut a1, mut a2, mut a3) = (0f32, 0f32, 0f32, 0f32);
    let mut t = 0;
    while t < QK_K {
        a0 += xs[t] * blk[t];
        a1 += xs[t + 1] * blk[t + 1];
        a2 += xs[t + 2] * blk[t + 2];
        a3 += xs[t + 3] * blk[t + 3];
        t += 4;
    }
    (a0 + a1) + (a2 + a3)
}

/// Walk a row-indexed output across the pool or one after another: the only difference between the two
/// executions of a route whose rows are independent, since `row` is the same arithmetic either way.
#[inline]
pub(crate) fn walk_rows<F>(out: &mut [f32], parallel: bool, row: F)
where
    F: Fn(usize) -> f32 + Sync + Send,
{
    if parallel {
        use rayon::prelude::*;
        out.par_iter_mut()
            .enumerate()
            .for_each(|(j, slot)| *slot = row(j));
    } else {
        for (j, slot) in out.iter_mut().enumerate() {
            *slot = row(j);
        }
    }
}

/// The same for a column-indexed `m x n` output: `col(j)` computes column `j`'s `m` values and the walk
/// scatters them into `out` row-major.
#[inline]
fn walk_cols<F>(out: &mut [f32], n: usize, parallel: bool, col: F)
where
    F: Fn(usize) -> Vec<f32> + Sync + Send,
{
    let cols: Vec<Vec<f32>> = if parallel {
        use rayon::prelude::*;
        (0..n).into_par_iter().map(&col).collect()
    } else {
        (0..n).map(&col).collect()
    };
    for (j, acc) in cols.iter().enumerate() {
        for (mi, a) in acc.iter().enumerate() {
            out[mi * n + j] = *a;
        }
    }
}

macro_rules! gguf_qk_kernels {
    ($( $scheme:path => ($gemv:ident, $gemm:ident, $dq:path) ),+ $(,)?) => {
        $(
            /// GEMV (`m == 1`) specialized to one precision: the rows walked across the pool or one after another,
            /// the same block fold either way.
            fn $gemv(
                x_row: &[f32], w_bytes: &[u8], out: &mut [f32], k: usize, block_bytes: usize,
                parallel: bool,
            ) {
                let blocks_per_row = k / QK_K;
                let row_bytes = blocks_per_row * block_bytes;
                let row = |j: usize| -> f32 {
                    let start = j * row_bytes;
                    let Some(row) = w_bytes.get(start..start + row_bytes) else {
                        return 0.0;
                    };
                    let mut blk = [0f32; QK_K];
                    let mut acc = 0f32;
                    for b in 0..blocks_per_row {
                        $dq(&row[b * block_bytes..(b + 1) * block_bytes], &mut blk);
                        acc += dot256(&x_row[b * QK_K..(b + 1) * QK_K], &blk);
                    }
                    acc
                };
                walk_rows(out, parallel, row);
            }

            /// GEMM (`m > 1`) specialized to one precision.
            fn $gemm(
                x: &[f32], w_bytes: &[u8], out: &mut [f32],
                m: usize, k: usize, n: usize, block_bytes: usize, parallel: bool,
            ) {
                let blocks_per_row = k / QK_K;
                let row_bytes = blocks_per_row * block_bytes;
                let col = |j: usize| -> Vec<f32> {
                    let mut acc = vec![0f32; m];
                    let start = j * row_bytes;
                    let Some(row) = w_bytes.get(start..start + row_bytes) else { return acc };
                    let mut blk = [0f32; QK_K];
                    for b in 0..blocks_per_row {
                        $dq(&row[b * block_bytes..(b + 1) * block_bytes], &mut blk);
                        let off = b * QK_K;
                        for (mi, a) in acc.iter_mut().enumerate() {
                            *a += dot256(&x[mi * k + off..mi * k + off + QK_K], &blk);
                        }
                    }
                    acc
                };
                walk_cols(out, n, parallel, col);
            }
        )+

        /// Route to a specialized GEMV when one exists. `false` ⇒ caller falls back.
        fn gguf_gemv_specialized(
            scheme: QuantScheme, x_row: &[f32], w_bytes: &[u8], out: &mut [f32],
            k: usize, block_bytes: usize, parallel: bool,
        ) -> bool {
            match scheme {
                $( $scheme => { $gemv(x_row, w_bytes, out, k, block_bytes, parallel); true } )+
                _ => false,
            }
        }

        /// Route to a specialized GEMM when one exists. `false` ⇒ caller falls back.
        fn gguf_gemm_specialized(
            scheme: QuantScheme, x: &[f32], w_bytes: &[u8], out: &mut [f32],
            m: usize, k: usize, n: usize, block_bytes: usize, parallel: bool,
        ) -> bool {
            match scheme {
                $( $scheme => { $gemm(x, w_bytes, out, m, k, n, block_bytes, parallel); true } )+
                _ => false,
            }
        }
    };
}

// NOTE: `GgufQ8K` is deliberately absent — it is the ACTIVATION quantization format, never a weight
// dtype in these checkpoints, so a weight-GEMV specialization for it would add reassociation risk for
// no gain.
gguf_qk_kernels! {
    QuantScheme::GgufQ2K => (gemv_q2k, gemm_q2k, mahbot_rlx_gguf::dequant_q2_k_block),
    QuantScheme::GgufQ3K => (gemv_q3k, gemm_q3k, mahbot_rlx_gguf::dequant_q3_k_block),
    QuantScheme::GgufQ4K => (gemv_q4k, gemm_q4k, mahbot_rlx_gguf::dequant_q4_k_block),
    QuantScheme::GgufQ5K => (gemv_q5k, gemm_q5k, mahbot_rlx_gguf::dequant_q5_k_block),
    QuantScheme::GgufQ6K => (gemv_q6k, gemm_q6k, mahbot_rlx_gguf::dequant_q6_k_block),
}

/// Generic decode GEMV (`m == 1`) for ANY GGUF scheme with a row-aligned `k`.
fn gguf_matmul_bt_m1_rows_generic(
    x_row: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    k: usize,
    scheme: QuantScheme,
    block_bytes: usize,
    block_elems: usize,
    parallel: bool,
) {
    if block_elems == QK_K
        && gguf_gemv_specialized(scheme, x_row, w_bytes, out, k, block_bytes, parallel)
    {
        return;
    }
    let blocks_per_row = k / block_elems;
    let row_bytes = blocks_per_row * block_bytes;
    let row = |j: usize| -> f32 {
        let start = j * row_bytes;
        let Some(row) = w_bytes.get(start..start + row_bytes) else {
            return 0.0;
        };
        let mut blk = [0f32; QK_K];
        let mut acc = 0f32;
        for b in 0..blocks_per_row {
            dequant_block(
                scheme,
                &row[b * block_bytes..(b + 1) * block_bytes],
                &mut blk,
            );
            let xs = &x_row[b * block_elems..(b + 1) * block_elems];
            for t in 0..block_elems {
                acc += xs[t] * blk[t];
            }
        }
        acc
    };
    walk_rows(out, parallel, row);
}

/// Generic GEMM (`m > 1`) for any GGUF scheme with a row-aligned `k`.
fn gguf_matmul_bt_rows_generic_gemm(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
    block_bytes: usize,
    block_elems: usize,
    parallel: bool,
) {
    if block_elems == QK_K
        && gguf_gemm_specialized(scheme, x, w_bytes, out, m, k, n, block_bytes, parallel)
    {
        return;
    }
    let blocks_per_row = k / block_elems;
    let row_bytes = blocks_per_row * block_bytes;
    let col = |j: usize| -> Vec<f32> {
        let mut acc = vec![0f32; m];
        let start = j * row_bytes;
        let Some(row) = w_bytes.get(start..start + row_bytes) else {
            return acc;
        };
        let mut blk = [0f32; QK_K];
        for b in 0..blocks_per_row {
            dequant_block(
                scheme,
                &row[b * block_bytes..(b + 1) * block_bytes],
                &mut blk,
            );
            let off = b * block_elems;
            for (mi, a) in acc.iter_mut().enumerate() {
                let xs = &x[mi * k + off..mi * k + off + block_elems];
                let mut s = 0f32;
                for t in 0..block_elems {
                    s += xs[t] * blk[t];
                }
                *a += s;
            }
        }
        acc
    };
    walk_cols(out, n, parallel, col);
}

/// The packed single-row route (`m == 1`) a decode step reads: Q4_K, Q6_K and Q8_0 quantise the
/// activation row once and dot each packed weight row against it, as integers where that kernel is
/// compiled in.
fn gguf_matmul_bt_m1_packed(
    x_row: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    k: usize,
    n: usize,
    scheme: QuantScheme,
    block_elems: usize,
    parallel: bool,
) -> bool {
    if scheme == QuantScheme::GgufQ4K && k.is_multiple_of(QK_K) && block_elems == QK_K {
        // Independent output rows — no n-wide partial reduction.
        if q4k_exact_gemv() {
            q4k_exact_gemv_rows(x_row, w_bytes, out, k, parallel);
        } else {
            q4k_gemv_rowmajor(x_row, w_bytes, out, k, parallel);
        }
        return true;
    }
    // Q6_K: the output head and every `ffn_down`, dotted as integers against one Q8_K-quantised activation
    // row instead of being unpacked to f32 in scalar code.
    if scheme == QuantScheme::GgufQ6K
        && k.is_multiple_of(QK_K)
        && block_elems == QK_K
        && out.len() == n
        && crate::gguf_q6k::gemv(x_row, w_bytes, out, k, parallel)
    {
        return true;
    }
    // Q8_0: the code predictor's every multiply, dotted as integers against one Q8_K-quantised activation
    // row instead of 32 elements at a time through a f32 unpack.
    if scheme == QuantScheme::GgufQ8_0
        && out.len() == n
        && crate::gguf_q8_0::gemv(x_row, w_bytes, out, k, parallel)
    {
        return true;
    }
    false
}

/// The single-row route for every scheme the packed arm does not take: the specialised monomorphic GEMV
/// where one exists, else the division-free row loop, else — for a `k` that is not a whole number of
/// the scheme's blocks — [`fold_blocks`], which is the one single-row shape no well-formed call
/// reaches.
#[allow(clippy::too_many_arguments)]
fn gguf_matmul_bt_m1_generic(
    x_row: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    k: usize,
    n: usize,
    scheme: QuantScheme,
    num_blocks: usize,
    block_bytes: usize,
    block_elems: usize,
    parallel: bool,
) {
    // Every other scheme (Q5_K / Q2_K / Q3_K / IQ*): division-free generic GEMV whenever `k` is a whole
    // number of blocks.
    if k.is_multiple_of(block_elems) && block_elems <= QK_K && out.len() == n {
        gguf_matmul_bt_m1_rows_generic(
            x_row,
            w_bytes,
            out,
            k,
            scheme,
            block_bytes,
            block_elems,
            parallel,
        );
        return;
    }
    fold_blocks(
        x_row,
        w_bytes,
        out,
        scheme,
        num_blocks,
        block_bytes,
        block_elems,
        k,
    );
}

/// One Q4_K row of an exact decode GEMV: each super-block dequantized on the fly and dotted against the
/// *unquantized* activation.
#[inline]
fn q4k_exact_row_dot(x_row: &[f32], row: &[u8], blocks_per_row: usize) -> f32 {
    let bb = mahbot_rlx_gguf::Q4K_BLOCK_BYTES;
    let mut acc = 0f32;
    for b in 0..blocks_per_row {
        acc += mahbot_rlx_gguf::q4_k_dot_f32(
            &row[b * bb..(b + 1) * bb],
            &x_row[b * QK_K..(b + 1) * QK_K],
        );
    }
    acc
}

/// Exact Q4_K decode GEMV (`m == 1`, `k` a multiple of [`QK_K`]) — row-parallel, packed bytes read in
/// place, activation kept in f32.
fn q4k_exact_gemv_rows(x_row: &[f32], w_bytes: &[u8], out: &mut [f32], k: usize, parallel: bool) {
    let blocks_per_row = k / QK_K;
    let row_bytes = blocks_per_row * mahbot_rlx_gguf::Q4K_BLOCK_BYTES;
    debug_assert!(w_bytes.len() >= out.len() * row_bytes);
    let row = |j: usize| -> f32 {
        q4k_exact_row_dot(
            x_row,
            &w_bytes[j * row_bytes..(j + 1) * row_bytes],
            blocks_per_row,
        )
    };
    walk_rows(out, parallel, row);
}

/// `C[n] = x[k] @ W[n,k]^T` for Q4_K with `k` a multiple of [`QK_K`].
fn q4k_gemv_rowmajor(x: &[f32], w_bytes: &[u8], out: &mut [f32], k: usize, parallel: bool) {
    let n = out.len();
    let blocks_per_row = k / QK_K;
    let row_bytes = blocks_per_row * mahbot_rlx_gguf::Q4K_BLOCK_BYTES;
    debug_assert!(x.len() >= k);
    debug_assert!(w_bytes.len() >= n * row_bytes);
    let mut x_q8 = vec![0u8; blocks_per_row * mahbot_rlx_gguf::Q8K_BLOCK_BYTES];
    mahbot_rlx_gguf::quantize_q8_k_row(&x[..k], &mut x_q8);
    let row = |j: usize| -> f32 {
        q4k_dot_row_q8(
            &w_bytes[j * row_bytes..(j + 1) * row_bytes],
            &x_q8,
            blocks_per_row,
        )
    };
    walk_rows(out, parallel, row);
}

/// One weight row of `blocks_per_row` Q4_K super-blocks dotted against the Q8_K activation row, in
/// super-block order.
#[inline]
fn q4k_dot_row_q8(row_bytes: &[u8], x_q8: &[u8], blocks_per_row: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        // The arms read both slices with raw pointers, so the bound they rely on is stated here rather than
        // re-checked per block.
        debug_assert!(row_bytes.len() >= blocks_per_row * mahbot_rlx_gguf::Q4K_BLOCK_BYTES);
        debug_assert!(x_q8.len() >= blocks_per_row * mahbot_rlx_gguf::Q8K_BLOCK_BYTES);
        // SAFETY: both slices hold whole blocks, as just stated, and the probe picks an arm the host has.
        unsafe {
            if aarch64_has_dotprod() {
                q4k_dot_row_q8_dotprod(row_bytes, x_q8, blocks_per_row)
            } else {
                q4k_dot_row_q8_wide(row_bytes, x_q8, blocks_per_row)
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let bb = mahbot_rlx_gguf::Q4K_BLOCK_BYTES;
        let qb = mahbot_rlx_gguf::Q8K_BLOCK_BYTES;
        let mut acc = 0.0f32;
        for b in 0..blocks_per_row {
            let q4 = &row_bytes[b * bb..(b + 1) * bb];
            let q8 = &x_q8[b * qb..(b + 1) * qb];
            acc += q4k_dot_q8_block(q4, q8);
        }
        acc
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn q4k_dot_q8_block(q4: &[u8], q8: &[u8]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2() {
        // SAFETY: gated on the capped AVX2 accessor; slabs are full blocks.
        return unsafe { q4k_dot_q8_block_avx2(q4, q8) };
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::sse41() {
        // SAFETY: gated on the capped SSE4.1 accessor; slabs are full blocks.
        return unsafe { q4k_dot_q8_block_sse41(q4, q8) };
    }
    mahbot_rlx_gguf::q4_k_dot_q8_k(q4, q8)
}

/// BOTH nibble halves of one 32-byte Q4 group, from a SINGLE load.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q4k_group32_q8_maddubs_avx2(
    qs: *const u8,
    q8_lo: *const i8,
) -> (std::arch::x86_64::__m256i, std::arch::x86_64::__m256i) {
    use std::arch::x86_64::*;
    unsafe {
        let qbytes = _mm256_loadu_si256(qs as *const __m256i);
        let mask = _mm256_set1_epi8(0x0F);
        let nib_lo = _mm256_and_si256(qbytes, mask);
        let nib_hi = _mm256_and_si256(_mm256_srli_epi16(qbytes, 4), mask);
        let y_lo = _mm256_loadu_si256(q8_lo as *const __m256i);
        let y_hi = _mm256_loadu_si256(q8_lo.add(32) as *const __m256i);
        (
            _mm256_maddubs_epi16(nib_lo, y_lo),
            _mm256_maddubs_epi16(nib_hi, y_hi),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q4k_dot_q8_block_avx2(q4: &[u8], q8: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let d = half::f16::from_le_bytes([q4[0], q4[1]]).to_f32();
        let dmin = half::f16::from_le_bytes([q4[2], q4[3]]).to_f32();
        let scales = &q4[4..16];
        let qs = q4.as_ptr().add(16);
        let yd = f32::from_le_bytes([q8[0], q8[1], q8[2], q8[3]]);
        let q8s = q8.as_ptr().add(4) as *const i8;
        let bsums = q8.as_ptr().add(4 + QK_K);

        let mut sumi_min = 0i32;
        for j in 0..16 {
            let (_, m) = mahbot_rlx_gguf::scale_min_k4(j / 2, scales);
            let bs = i16::from_le_bytes([*bsums.add(j * 2), *bsums.add(j * 2 + 1)]) as i32;
            sumi_min += m as i32 * bs;
        }

        // Scale each group in-register (`madd` against the broadcast 6-bit scale) and reduce once per block.
        let mut acc = _mm256_setzero_si256();
        let mut is = 0usize;
        let mut yi = 0usize;
        for j in (0..8).step_by(2) {
            let (sc0, _) = mahbot_rlx_gguf::scale_min_k4(j, scales);
            let (sc1, _) = mahbot_rlx_gguf::scale_min_k4(j + 1, scales);
            let (p0, p1) = q4k_group32_q8_maddubs_avx2(qs.add(is), q8s.add(yi));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p0, _mm256_set1_epi16(sc0 as i16)));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p1, _mm256_set1_epi16(sc1 as i16)));
            yi += 64;
            is += 32;
        }
        let sumi = crate::intrinsics::hsum_i32(acc);
        d * yd * sumi as f32 - dmin * yd * sumi_min as f32
    }
}

/// A Q4_K super-block unpacked for SSE4.1: its scales, minimums and, for each of the four 32-byte
/// groups, the low/high nibble vectors of both halves. Shared by the single-row and batched x86
/// routes so their unpack cannot drift apart.
#[cfg(target_arch = "x86_64")]
pub(crate) struct Q4kBlockSse41 {
    pub d: f32,
    pub dmin: f32,
    pub scales: [i16; 8],
    pub mins: [i32; 8],
    pub nibbles: [[std::arch::x86_64::__m128i; 4]; 4],
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[inline]
pub(crate) unsafe fn q4k_unpack_sse41(q4: &[u8]) -> Q4kBlockSse41 {
    use std::arch::x86_64::*;
    // SAFETY: `q4` is one full Q4_K block and every load below stays inside it.
    unsafe {
        let d = half::f16::from_le_bytes([q4[0], q4[1]]).to_f32();
        let dmin = half::f16::from_le_bytes([q4[2], q4[3]]).to_f32();
        let scales_raw = &q4[4..16];
        let mut scales = [0i16; 8];
        let mut mins = [0i32; 8];
        for g in 0..8 {
            let (s, m) = mahbot_rlx_gguf::scale_min_k4(g, scales_raw);
            scales[g] = i16::from(s);
            mins[g] = i32::from(m);
        }
        let qs = q4.as_ptr().add(16);
        let mask = _mm_set1_epi8(0x0F);
        let mut nibbles = [[_mm_setzero_si128(); 4]; 4];
        for p in 0..4 {
            let qbytes0 = _mm_loadu_si128(qs.add(32 * p) as *const __m128i);
            let qbytes1 = _mm_loadu_si128(qs.add(32 * p + 16) as *const __m128i);
            nibbles[p] = [
                _mm_and_si128(qbytes0, mask),
                _mm_and_si128(qbytes1, mask),
                _mm_and_si128(_mm_srli_epi16(qbytes0, 4), mask),
                _mm_and_si128(_mm_srli_epi16(qbytes1, 4), mask),
            ];
        }
        Q4kBlockSse41 {
            d,
            dmin,
            scales,
            mins,
            nibbles,
        }
    }
}

/// Accumulate one 16-nibble Q4_K group's exact integer dot (times its 6-bit scale) into `acc`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[inline]
pub(crate) unsafe fn q4k_group_accum_sse41(
    acc: std::arch::x86_64::__m128i,
    nibbles: std::arch::x86_64::__m128i,
    y: *const i8,
    scale: i16,
) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    // SAFETY: `y` points at one 16-byte slice of the activation's 256-byte body.
    unsafe {
        let yv = _mm_loadu_si128(y as *const __m128i);
        let p = _mm_maddubs_epi16(nibbles, yv);
        _mm_add_epi32(acc, _mm_madd_epi16(p, _mm_set1_epi16(scale)))
    }
}

/// The exact integer block dot on SSE4.1: the same sums as [`q4k_dot_q8_block_avx2`] and
/// [`mahbot_rlx_gguf::q4_k_dot_q8_k`], folded in the same order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[inline]
unsafe fn q4k_dot_q8_block_sse41(q4: &[u8], q8: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    // SAFETY: the caller passes full blocks, so every load below stays inside them.
    unsafe {
        let block = q4k_unpack_sse41(q4);
        let yd = f32::from_le_bytes([q8[0], q8[1], q8[2], q8[3]]);
        let q8s = q8.as_ptr().add(4) as *const i8;
        let bsums = q8.as_ptr().add(4 + QK_K) as *const i16;

        let mut sumi_min = 0i32;
        for g in 0..8 {
            let lo = i32::from(std::ptr::read_unaligned(bsums.add(2 * g)));
            let hi = i32::from(std::ptr::read_unaligned(bsums.add(2 * g + 1)));
            sumi_min += block.mins[g] * (lo + hi);
        }

        let mut acc = _mm_setzero_si128();
        for p in 0..4 {
            let [lo0, lo1, hi0, hi1] = block.nibbles[p];
            let (sc0, sc1) = (block.scales[2 * p], block.scales[2 * p + 1]);
            let ys = q8s.add(64 * p);
            acc = q4k_group_accum_sse41(acc, lo0, ys, sc0);
            acc = q4k_group_accum_sse41(acc, lo1, ys.add(16), sc0);
            acc = q4k_group_accum_sse41(acc, hi0, ys.add(32), sc1);
            acc = q4k_group_accum_sse41(acc, hi1, ys.add(48), sc1);
        }
        let sumi = crate::intrinsics::hsum_i32_128(acc);
        block.d * yd * sumi as f32 - block.dmin * yd * sumi_min as f32
    }
}

/// The two arms of the block dot differ only in their 16-element dot, so the super-block arithmetic is
/// written once here.
#[cfg(target_arch = "aarch64")]
macro_rules! q4k_row_q8 {
    ($(#[$attr:meta])* fn $name:ident, $dot:path) => {
        $(#[$attr])*
        /// One weight row dotted against a whole Q8_K activation row.
        unsafe fn $name(row_bytes: &[u8], x_q8: &[u8], blocks_per_row: usize) -> f32 {
            use std::arch::aarch64::*;
            // SAFETY: whole blocks, as the caller checked; every load below stays inside them.
            unsafe {
                let mut acc = 0.0f32;
                for b in 0..blocks_per_row {
                    let q4 = row_bytes.as_ptr().add(b * mahbot_rlx_gguf::Q4K_BLOCK_BYTES);
                    let q8 = x_q8.as_ptr().add(b * mahbot_rlx_gguf::Q8K_BLOCK_BYTES);
                    let d = half::f16::from_le_bytes([*q4, *q4.add(1)]).to_f32();
                    let dmin = half::f16::from_le_bytes([*q4.add(2), *q4.add(3)]).to_f32();
                    let yd = f32::from_le_bytes([*q8, *q8.add(1), *q8.add(2), *q8.add(3)]);

                    // The eight six-bit scales and the eight six-bit minimums share the twelve bytes at `q4[4..16]`: the
                    // first four hold scales 0..3, the next four minimums 0..3, and the last four a low nibble per scale
                    // and a high nibble per minimum for 4..7, whose top two bits sit above the first eight.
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

                    // The minimum correction: one product per group, over the block's own 16-element activation sums taken
                    // pairwise, so sixteen terms fold to eight with nothing narrower than i32 in between.
                    let bsums = q8.add(4 + QK_K) as *const i16;
                    let bs_lo = vpadalq_s16(vdupq_n_s32(0), vld1q_s16(bsums));
                    let bs_hi = vpadalq_s16(vdupq_n_s32(0), vld1q_s16(bsums.add(8)));
                    let sumi_min = vaddvq_s32(vmlaq_s32(
                        vmulq_s32(
                            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(mins))),
                            bs_lo,
                        ),
                        vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(mins))),
                        bs_hi,
                    ));

                    // The product: two groups per 32-byte weight run — the low nibbles are the even group's, the high
                    // nibbles the odd one's — each scaled by its own lane of the unpacked scales and folded into one of
                    // two accumulators so the chain is four deep rather than eight.
                    let qs = q4.add(16);
                    let ys = q8.add(4) as *const i8;
                    let mut sum_lo = vdupq_n_s32(0);
                    let mut sum_hi = vdupq_n_s32(0);
                    q4k_group_pair!($dot, qs, ys, scales_lo, sum_lo, 0);
                    q4k_group_pair!($dot, qs, ys, scales_lo, sum_lo, 1);
                    q4k_group_pair!($dot, qs, ys, scales_hi, sum_hi, 2);
                    q4k_group_pair!($dot, qs, ys, scales_hi, sum_hi, 3);
                    let sumi = vaddvq_s32(vaddq_s32(sum_lo, sum_hi));

                    acc += d * yd * sumi as f32 - dmin * yd * sumi_min as f32;
                }
                acc
            }
        }
    };
}

/// One 32-byte weight run — two adjacent Q4_K groups — against the two 32-element activation runs they
/// pair with, each scaled by its own lane of `$scales` and added to `$acc`.
#[cfg(target_arch = "aarch64")]
macro_rules! q4k_group_pair {
    ($dot:path, $qs:ident, $ys:ident, $scales:ident, $acc:ident, $pair:literal) => {{
        const K: usize = 32 * $pair;
        const LO: i32 = 2 * ($pair % 2);
        const HI: i32 = LO + 1;
        let mask = vdupq_n_u8(0x0F);
        let run0 = vld1q_u8($qs.add(K));
        let run1 = vld1q_u8($qs.add(K + 16));
        let even = $dot(
            $dot(
                vdupq_n_s32(0),
                vreinterpretq_s8_u8(vandq_u8(run0, mask)),
                vld1q_s8($ys.add(K * 2)),
            ),
            vreinterpretq_s8_u8(vandq_u8(run1, mask)),
            vld1q_s8($ys.add(K * 2 + 16)),
        );
        let odd = $dot(
            $dot(
                vdupq_n_s32(0),
                vreinterpretq_s8_u8(vshrq_n_u8::<4>(run0)),
                vld1q_s8($ys.add(K * 2 + 32)),
            ),
            vreinterpretq_s8_u8(vshrq_n_u8::<4>(run1)),
            vld1q_s8($ys.add(K * 2 + 48)),
        );
        $acc = vmlaq_laneq_s32($acc, even, $scales, LO);
        $acc = vmlaq_laneq_s32($acc, odd, $scales, HI);
    }};
}

#[cfg(target_arch = "aarch64")]
q4k_row_q8!(
    #[target_feature(enable = "dotprod")]
    fn q4k_dot_row_q8_dotprod,
    crate::intrinsics::int8::dot16_into_dotprod
);

#[cfg(target_arch = "aarch64")]
q4k_row_q8!(
    fn q4k_dot_row_q8_wide,
    crate::intrinsics::int8::dot16_into_wide
);

/// `RLX_Q4K_NO_DOTPROD` — each single-row arm's baseline integer form. Read once, so a mid-process
/// `env::set` cannot re-route half a run; `Some("0")` counts, as it always has.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) fn no_dotprod_asked() -> bool {
    use std::sync::OnceLock;
    static NO: OnceLock<bool> = OnceLock::new();
    *NO.get_or_init(|| mahbot_rlx_ir::env::var_os("RLX_Q4K_NO_DOTPROD").is_some())
}

/// Cached `dotprod` (ARMv8.2-A) availability — Cortex-A76 (Raspberry Pi 5) / Apple Silicon / Graviton2+
/// / most ARM servers have it; Cortex-A72 (Pi 4) does not.
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn aarch64_has_dotprod() -> bool {
    !no_dotprod_asked() && std::arch::is_aarch64_feature_detected!("dotprod")
}

/// One `Q2_0` weight block (34 B) dotted with one packed int8 activation block.
#[cfg(target_arch = "x86_64")]
#[inline]
fn q2_0_dot_q8_block(w: &[u8], a: &[u8]) -> f32 {
    crate::intrinsics::vnni::q2_0_dot_q8_g128(w, a)
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn q2_0_dot_q8_block(w: &[u8], a: &[u8]) -> f32 {
    q2_0_dot_q8_block_neon(w, a)
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline]
fn q2_0_dot_q8_block(w: &[u8], a: &[u8]) -> f32 {
    mahbot_rlx_gguf::q2_dequant::q2_0_dot_q8_g128(w, a)
}

#[inline]
fn q2_0_dot_row_q8(row: &[u8], x_q8: &[u8], blocks_per_row: usize) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..blocks_per_row {
        let w = &row[b * Q2_0_BLOCK_BYTES..(b + 1) * Q2_0_BLOCK_BYTES];
        let a = &x_q8[b * Q8_0_G128_BYTES..(b + 1) * Q8_0_G128_BYTES];
        acc += q2_0_dot_q8_block(w, a);
    }
    acc
}

/// `C[n] = x[k] @ W[n,k]^T` for `Q2_0` with `k` a multiple of [`QK2_0`].
fn q2_0_gemv_parallel(x: &[f32], w_bytes: &[u8], out: &mut [f32], k: usize) {
    let n = out.len();
    let blocks_per_row = k / QK2_0;
    let row_bytes = blocks_per_row * Q2_0_BLOCK_BYTES;
    debug_assert!(x.len() >= k);
    debug_assert!(w_bytes.len() >= n * row_bytes);

    let mut x_q8 = vec![0u8; blocks_per_row * Q8_0_G128_BYTES];
    mahbot_rlx_gguf::q2_dequant::quantize_q8_0_g128_row(&x[..k], &mut x_q8);

    {
        use rayon::prelude::*;
        out.par_iter_mut().enumerate().for_each(|(j, slot)| {
            let row = &w_bytes[j * row_bytes..(j + 1) * row_bytes];
            *slot = q2_0_dot_row_q8(row, &x_q8, blocks_per_row);
        });
    }
}

/// NEON `Q2_0 × int8` block dot (aarch64).
#[cfg(target_arch = "aarch64")]
#[inline]
fn q2_0_dot_q8_block_neon(w: &[u8], a: &[u8]) -> f32 {
    use std::arch::aarch64::*;
    // SAFETY: fixed-size Q2_0 (34 B) / Q8_0_G128 blocks; NEON baseline on aarch64.
    unsafe {
        let d = half::f16::from_le_bytes([w[0], w[1]]).to_f32();
        let dx = f32::from_le_bytes([a[0], a[1], a[2], a[3]]);
        let qs = w.as_ptr().add(2);
        let acts = a.as_ptr().add(4) as *const i8;
        let mask = vdupq_n_u8(0x03);
        let one = vdupq_n_s8(1);
        let mut acc = vdupq_n_s32(0);
        // 128 codes = 32 packed bytes; 16 packed bytes (64 codes) per iter.
        for blk in 0..2 {
            let pk = vld1q_u8(qs.add(blk * 16)); // 16 bytes → 64 codes
            // Code (q−1) at natural position 4i+r for r = 0..3.
            let w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk, mask)), one);
            let w1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(pk, 2), mask)), one);
            let w2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(pk, 4), mask)), one);
            let w3 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(pk, 6), mask)), one);
            // vld4 deinterleaves: av.i[j] = acts[4j+i] — matches wi ordering.
            let av = vld4q_s8(acts.add(blk * 64));
            for (wr, ar) in [(w0, av.0), (w1, av.1), (w2, av.2), (w3, av.3)] {
                let lo = vmull_s8(vget_low_s8(wr), vget_low_s8(ar));
                let hi = vmull_s8(vget_high_s8(wr), vget_high_s8(ar));
                acc = vpadalq_s16(acc, lo);
                acc = vpadalq_s16(acc, hi);
            }
        }
        d * dx * vaddvq_s32(acc) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cached_route_yields_without_a_vendor_library() {
        let _cache = mahbot_rlx_ir::env::scoped("RLX_DEQUANT_CACHE", "1");
        let _legacy = mahbot_rlx_ir::env::scoped_remove("RLX_GGUF_MATMUL_LEGACY");
        let _vendor = mahbot_rlx_ir::env::scoped("RLX_CPU_VENDOR_BLAS", "0");
        assert!(!prefer_cached_blas(2048, 512, 1, QuantScheme::GgufQ4K));
        assert!(!prefer_cached_blas(2048, 512, 4, QuantScheme::GgufQ4K));
    }

    #[test]
    fn the_cached_route_requires_an_allowed_vendor_library_and_follows_the_other_switches() {
        let _legacy = mahbot_rlx_ir::env::scoped_remove("RLX_GGUF_MATMUL_LEGACY");
        let _repro = mahbot_rlx_ir::env::scoped("RLX_REPRODUCIBLE", "1");
        assert!(prefer_cached_route(
            true,
            2048,
            512,
            1,
            QuantScheme::GgufQ4K
        ));
        assert!(prefer_cached_route(
            true,
            2048,
            512,
            4,
            QuantScheme::GgufQ4K
        ));
        assert!(!prefer_cached_route(
            false,
            2048,
            512,
            1,
            QuantScheme::GgufQ4K
        ));
        assert!(!prefer_cached_route(
            false,
            2048,
            512,
            4,
            QuantScheme::GgufQ4K
        ));
    }

    #[test]
    fn q2_0_gemv_matches_f32_reference() {
        let k = 256; // 2 groups of 128
        let n = 48;
        let w: Vec<f32> = (0..k * n)
            .map(|i| (((i * 3) % 3) as i32 - 1) as f32 * ((i % 5) as f32 * 0.1 + 0.1))
            .collect();
        let packed = mahbot_rlx_gguf::q2_dequant::quantize_q2_0(&w).unwrap();
        let x: Vec<f32> = (0..k).map(|i| (i as f32 * 0.017).sin() * 2.0).collect();

        let mut got = vec![0f32; n];
        gguf_matmul_bt_dispatch(&x, &packed, &mut got, 1, k, n, QuantScheme::GgufQ2_0);

        let wd = mahbot_rlx_gguf::q2_dequant::dequant_q2_0(&packed, k * n).unwrap();
        for j in 0..n {
            let mut acc = 0f32;
            for p in 0..k {
                acc += x[p] * wd[j * k + p];
            }
            assert!(
                (got[j] - acc).abs() < 2e-2 * (1.0 + acc.abs()),
                "row {j}: {} vs {acc}",
                got[j]
            );
        }
    }

    #[test]
    fn exact_q4k_decode_gemv_beats_the_q8k_arm_on_accuracy() {
        use crate::dequant_cache::clear_dequant_cache;
        let k = 512;
        let n = 96;
        let w: Vec<f32> = (0..k * n)
            .map(|i| {
                let t = (i as f32 * 0.017).sin();
                if i % 137 == 0 { 9.0 * t } else { t }
            })
            .collect();
        let packed = mahbot_rlx_gguf::quantize(&w, mahbot_rlx_gguf::GgmlType::Q4K).unwrap();
        let x: Vec<f32> = (0..k)
            .map(|i| {
                let t = (i as f32 * 0.031).cos();
                if i % 61 == 0 { 12.0 * t } else { t }
            })
            .collect();

        let run = |exact: bool| {
            let _exact =
                mahbot_rlx_ir::env::scoped("RLX_Q4K_EXACT_GEMV", if exact { "1" } else { "0" });
            clear_dequant_cache();
            let mut out = vec![0f32; n];
            gguf_matmul_bt(&x, &packed, &mut out, 1, k, n, QuantScheme::GgufQ4K);
            out
        };
        let q8 = run(false);
        let exact = run(true);

        clear_dequant_cache();
        let w_f32 = crate::dequant_cache::gguf_weight_f32(0, &packed, k, n, QuantScheme::GgufQ4K);
        let reference: Vec<f32> = (0..n)
            .map(|j| {
                let row = &w_f32[j * k..(j + 1) * k];
                row.iter()
                    .zip(&x)
                    .map(|(w, a)| f64::from(*w) * f64::from(*a))
                    .sum::<f64>() as f32
            })
            .collect();

        let err = |v: &[f32]| -> f32 {
            v.iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max)
        };
        let (e_exact, e_q8) = (err(&exact), err(&q8));
        assert!(
            e_exact < e_q8,
            "exact arm should be closer to the f64 oracle: exact={e_exact} q8={e_q8}"
        );
        let scale = reference.iter().fold(0f32, |a, b| a.max(b.abs())).max(1.0);
        assert!(
            e_exact < 1e-4 * scale,
            "exact arm drifted from the f64 oracle: {e_exact} (scale {scale})"
        );
    }

    #[test]
    fn the_q4k_routes_agree() {
        use crate::dequant_cache::clear_dequant_cache;
        clear_dequant_cache();
        let (k, n) = (256usize, 64usize);
        let w: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.001).sin()).collect();
        let packed = mahbot_rlx_gguf::quantize(&w, mahbot_rlx_gguf::GgmlType::Q4K).unwrap();
        let x: Vec<f32> = (0..k).map(|i| 0.02 * i as f32).collect();
        let mut fused = vec![0f32; n];
        let mut cached = vec![0f32; n];
        gguf_matmul_bt(&x, &packed, &mut fused, 1, k, n, QuantScheme::GgufQ4K);
        gguf_matmul_bt_cached(&x, &packed, &mut cached, 1, k, n, QuantScheme::GgufQ4K, 0);
        for i in 0..n {
            let scale = cached[i].abs().max(1.0);
            assert!(
                (fused[i] - cached[i]).abs() < 1e-2 * scale,
                "i={i}: fused={} cached={}",
                fused[i],
                cached[i]
            );
        }

        let (k, n) = (2048usize, 512usize);
        let w: Vec<f32> = (0..k * n)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.01)
            .collect();
        let packed = mahbot_rlx_gguf::quantize(&w, mahbot_rlx_gguf::GgmlType::Q4K).unwrap();
        let x: Vec<f32> = (0..k).map(|i| 0.001 * i as f32 - 0.5).collect();
        let mut fast = vec![0f32; n];
        gguf_matmul_bt_serial(&x, &packed, &mut fast, 1, k, n, QuantScheme::GgufQ4K);
        let bpr = k / QK_K;
        let mut x_q8 = vec![0u8; bpr * mahbot_rlx_gguf::Q8K_BLOCK_BYTES];
        mahbot_rlx_gguf::quantize_q8_k_row(&x, &mut x_q8);
        let bb = mahbot_rlx_gguf::Q4K_BLOCK_BYTES;
        let qb = mahbot_rlx_gguf::Q8K_BLOCK_BYTES;
        let mut max_err = 0.0f32;
        for j in 0..n {
            let mut acc = 0.0f32;
            for b in 0..bpr {
                let q4 = &packed[(j * bpr + b) * bb..(j * bpr + b + 1) * bb];
                acc += mahbot_rlx_gguf::q4_k_dot_q8_k(q4, &x_q8[b * qb..(b + 1) * qb]);
            }
            max_err = max_err.max((fast[j] - acc).abs());
        }
        assert!(max_err < 1e-3, "max_err={max_err}");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q4k_avx2_block_dot_is_bit_exact() {
        if !crate::simd::avx2() {
            return;
        }
        let mut seed = 11u64;
        let mut byte = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as u8
        };
        for _ in 0..200 {
            let mut q4: Vec<u8> = (0..mahbot_rlx_gguf::Q4K_BLOCK_BYTES)
                .map(|_| byte())
                .collect();
            q4[..2].copy_from_slice(&half::f16::from_f32(0.0123).to_le_bytes());
            q4[2..4].copy_from_slice(&half::f16::from_f32(0.0045).to_le_bytes());
            let x: Vec<f32> = (0..QK_K).map(|_| byte() as f32 / 128.0 - 1.0).collect();
            let mut q8 = vec![0u8; mahbot_rlx_gguf::Q8K_BLOCK_BYTES];
            mahbot_rlx_gguf::quantize_q8_k_row(&x, &mut q8);
            // SAFETY: AVX2 checked above; full blocks.
            let fast = unsafe { q4k_dot_q8_block_avx2(&q4, &q8) };
            let slow = mahbot_rlx_gguf::q4_k_dot_q8_k(&q4, &q8);
            assert_eq!(fast.to_bits(), slow.to_bits(), "{fast} vs {slow}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q4k_sse41_block_dot_is_bit_exact() {
        if !crate::simd::sse41() {
            eprintln!("skip: no SSE4.1 on this CPU");
            return;
        }
        let mut seed = 11u64;
        let mut byte = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as u8
        };
        for _ in 0..200 {
            let mut q4: Vec<u8> = (0..mahbot_rlx_gguf::Q4K_BLOCK_BYTES)
                .map(|_| byte())
                .collect();
            q4[..2].copy_from_slice(&half::f16::from_f32(0.0123).to_le_bytes());
            q4[2..4].copy_from_slice(&half::f16::from_f32(0.0045).to_le_bytes());
            let x: Vec<f32> = (0..QK_K).map(|_| byte() as f32 / 128.0 - 1.0).collect();
            let mut q8 = vec![0u8; mahbot_rlx_gguf::Q8K_BLOCK_BYTES];
            mahbot_rlx_gguf::quantize_q8_k_row(&x, &mut q8);
            // SAFETY: SSE4.1 checked above; full blocks.
            let fast = unsafe { q4k_dot_q8_block_sse41(&q4, &q8) };
            let slow = mahbot_rlx_gguf::q4_k_dot_q8_k(&q4, &q8);
            assert_eq!(fast.to_bits(), slow.to_bits(), "{fast} vs {slow}");
        }
    }

    #[test]
    fn the_tiled_route_agrees_with_the_fused_one() {
        let (k, n, m) = (1024usize, 8usize, 2usize);
        let x: Vec<f32> = (0..m * k).map(|i| 0.01 * i as f32).collect();
        for (scheme, ggml) in [
            (QuantScheme::GgufQ4K, mahbot_rlx_gguf::GgmlType::Q4K),
            (QuantScheme::GgufQ5K, mahbot_rlx_gguf::GgmlType::Q5K),
            (QuantScheme::GgufQ6K, mahbot_rlx_gguf::GgmlType::Q6K),
            (QuantScheme::GgufQ8K, mahbot_rlx_gguf::GgmlType::Q8K),
            (QuantScheme::GgufQ8_0, mahbot_rlx_gguf::GgmlType::Q8_0),
        ] {
            let w: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.013).sin()).collect();
            let packed = mahbot_rlx_gguf::quantize(&w, ggml).expect("pack the weight");
            let mut fused = vec![0f32; m * n];
            let mut tiled = vec![0f32; m * n];
            let _fused_only = mahbot_rlx_ir::env::scoped("RLX_GGUF_TILED_BLAS", "0");
            gguf_matmul_bt(&x, &packed, &mut fused, m, k, n, scheme);
            let _tiled_only = mahbot_rlx_ir::env::scoped("RLX_GGUF_TILED_BLAS", "1");
            if crate::gguf_tiled::refusal(m, k, n, scheme).is_some() {
                continue;
            }
            gguf_matmul_bt(&x, &packed, &mut tiled, m, k, n, scheme);
            for i in 0..fused.len() {
                assert!(
                    (fused[i] - tiled[i]).abs() <= 1e-4 * fused[i].abs().max(1.0),
                    "{scheme:?} i={i}: fused {} vs tiled {}",
                    fused[i],
                    tiled[i]
                );
            }
        }
    }

    #[test]
    fn the_fused_multiply_matches_the_dequantised_reference() {
        let (k, n) = (256usize, 8usize);
        let x: Vec<f32> = (0..3 * k).map(|i| 0.01 * i as f32 - 0.3).collect();

        let check = |scheme: QuantScheme, packed: &[u8], w_ref: &[f32]| {
            for m in [1usize, 3] {
                let x = &x[..m * k];
                let mut want = vec![0f32; m * n];
                for mi in 0..m {
                    for row in 0..n {
                        want[mi * n + row] =
                            (0..k).map(|p| x[mi * k + p] * w_ref[row * k + p]).sum();
                    }
                }
                let mut got = vec![0f32; m * n];
                gguf_matmul_bt(x, packed, &mut got, m, k, n, scheme);
                for (a, b) in want.iter().zip(&got) {
                    assert!((a - b).abs() < 1e-3, "{scheme:?} m={m}: ref={a} fused={b}");
                }
            }
        };

        {
            use mahbot_rlx_gguf::q1_dequant::QK1_0;
            let mut packed = Vec::new();
            let mut w_ref = vec![0f32; n * k];
            for row in 0..n {
                for b in 0..k / QK1_0 {
                    let d =
                        half::f16::from_f32(0.1 + 0.05 * (row * (k / QK1_0) + b) as f32).to_f32();
                    packed.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                    let mut bits = [0u8; QK1_0 / 8];
                    for j in 0..QK1_0 {
                        let elem = b * QK1_0 + j;
                        let positive = !(row + elem).is_multiple_of(3);
                        if positive {
                            bits[j / 8] |= 1 << (j % 8);
                        }
                        w_ref[row * k + elem] = if positive { d } else { -d };
                    }
                    packed.extend_from_slice(&bits);
                }
            }
            assert_eq!(
                mahbot_rlx_gguf::q1_dequant::dequant_q1_0(&packed, n * k).unwrap(),
                w_ref
            );
            check(QuantScheme::GgufQ1_0, &packed, &w_ref);
        }

        {
            use mahbot_rlx_gguf::ptq1_dequant::QK_PTQ1_0;
            let mut w_ref = vec![0f32; n * k];
            for row in 0..n {
                for b in 0..k / QK_PTQ1_0 {
                    let d = half::f16::from_f32(0.1 + 0.05 * (row * 2 + b) as f32).to_f32();
                    for j in 0..QK_PTQ1_0 {
                        let elem = b * QK_PTQ1_0 + j;
                        w_ref[row * k + elem] = (((row + elem) % 3) as f32 - 1.0) * d;
                    }
                }
            }
            let packed = mahbot_rlx_gguf::ptq1_dequant::quantize_ptq1_0(&w_ref).unwrap();
            assert_eq!(
                mahbot_rlx_gguf::ptq1_dequant::dequant_ptq1_0(&packed, n * k).unwrap(),
                w_ref
            );
            check(QuantScheme::GgufPtq1_0, &packed, &w_ref);
        }
    }

    #[test]
    fn a_packed_q8k_multiply_matches_a_full_dequant() {
        let (k, n, m) = (256usize, 4usize, 2usize);
        let mut packed = Vec::new();
        for _ in 0..n {
            packed.extend_from_slice(&0.5f32.to_le_bytes());
            for i in 0..QK_K {
                packed.push(((i as i32 - 128).clamp(-128, 127) as i8) as u8);
            }
            for _ in 0..(QK_K / 16) {
                packed.extend_from_slice(&0i16.to_le_bytes());
            }
        }
        let w_ref = mahbot_rlx_gguf::dequant_q8_k(&packed, k * n).unwrap();
        let x: Vec<f32> = (0..m * k).map(|i| 0.01 * i as f32).collect();
        let mut fused = vec![0f32; m * n];
        gguf_matmul_bt(&x, &packed, &mut fused, m, k, n, QuantScheme::GgufQ8K);
        for r in 0..m {
            for c in 0..n {
                let want: f32 = (0..k).map(|i| x[r * k + i] * w_ref[c * k + i]).sum();
                let got = fused[r * n + c];
                assert!(
                    (got - want).abs() <= 1e-5 * want.abs().max(1.0),
                    "{r},{c}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn the_single_row_routes_agree() {
        let _q4k = mahbot_rlx_ir::env::scoped("RLX_Q4K_EXACT_GEMV", "0");
        let _q6k = mahbot_rlx_ir::env::scoped("RLX_Q6K_EXACT_GEMV", "0");
        let _q8_0 = mahbot_rlx_ir::env::scoped("RLX_Q8_0_EXACT_GEMV", "0");
        let _reproducible = mahbot_rlx_ir::env::scoped("RLX_REPRODUCIBLE", "0");
        let (k, n) = (512usize, 128usize);
        let scale = 0.5f32;
        let mut packed = Vec::new();
        for _ in 0..n {
            for _ in 0..(k / QK_K) {
                packed.extend_from_slice(&scale.to_le_bytes());
                for i in 0..QK_K {
                    packed.push(((i as i32 - 128).clamp(-128, 127) as i8) as u8);
                }
                for _ in 0..(QK_K / 16) {
                    packed.extend_from_slice(&0i16.to_le_bytes());
                }
            }
        }
        let x: Vec<f32> = (0..k).map(|i| 0.01 * i as f32).collect();
        let scheme = QuantScheme::GgufQ8K;
        let block_elems = scheme.gguf_block_size() as usize;
        let block_bytes = scheme.gguf_block_bytes() as usize;
        let num_blocks = packed_blocks(k, n, packed.len(), scheme);
        let mut gemv = vec![0f32; n];
        let mut fold = vec![0f32; n];
        gguf_matmul_bt_m1_generic(
            &x,
            &packed,
            &mut gemv,
            k,
            n,
            scheme,
            num_blocks,
            block_bytes,
            block_elems,
            false,
        );
        gguf_matmul_bt_m1_sequential(
            &x,
            &packed,
            &mut fold,
            scheme,
            num_blocks,
            block_bytes,
            block_elems,
            k,
        );
        for i in 0..n {
            let tol = gemv[i].abs().max(1.0) * 1e-5 + 1e-3;
            assert!(
                (gemv[i] - fold[i]).abs() <= tol,
                "the two single-row routes disagree at {i}: {} vs {} (tol {tol})",
                gemv[i],
                fold[i]
            );
        }

        let (k, n) = (512usize, 64usize);
        let mut schemes = vec![mahbot_rlx_gguf::GgmlType::Q4K];
        if crate::gguf_q6k::available() {
            schemes.push(mahbot_rlx_gguf::GgmlType::Q6K);
        }
        if crate::gguf_q8_0::COMPILED {
            schemes.push(mahbot_rlx_gguf::GgmlType::Q8_0);
        }
        for ggml in schemes {
            let w: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.013).sin()).collect();
            let packed = mahbot_rlx_gguf::quantize(&w, ggml).expect("pack the weight");
            let scheme = crate::gguf_scheme::quant_scheme_for_ggml(ggml).expect("a scheme");
            let block_elems = scheme.gguf_block_size() as usize;
            let x: Vec<f32> = (0..k).map(|i| (i as f32 * 0.007).cos()).collect();
            let mut pooled = vec![0f32; n];
            let mut serial = vec![0f32; n];
            assert!(gguf_matmul_bt_m1_packed(
                &x,
                &packed,
                &mut pooled,
                k,
                n,
                scheme,
                block_elems,
                true,
            ));
            assert!(gguf_matmul_bt_m1_packed(
                &x,
                &packed,
                &mut serial,
                k,
                n,
                scheme,
                block_elems,
                false,
            ));
            assert_eq!(pooled, serial, "{ggml:?}: the width moved the answer");
        }
    }

    #[test]
    fn grouped_q8k_matches_per_expert_reference() {
        let k = 256;
        let n = 4;
        let m = 3;
        let num_experts = 2;
        let scale = 0.5f32;
        let mut packed = Vec::new();
        for _ in 0..(num_experts * n) {
            packed.extend_from_slice(&scale.to_le_bytes());
            for i in 0..QK_K {
                let q = (i as i32 - 128).clamp(-128, 127) as i8;
                packed.push(q as u8);
            }
            for _ in 0..(QK_K / 16) {
                packed.extend_from_slice(&0i16.to_le_bytes());
            }
        }
        let x: Vec<f32> = (0..m * k).map(|i| 0.01 * i as f32).collect();
        let expert_idx = vec![0f32, 1.0, 0.0];
        let mut grouped = vec![0f32; m * n];
        gguf_grouped_matmul_bt(
            &x,
            &packed,
            &expert_idx,
            &mut grouped,
            m,
            k,
            n,
            num_experts,
            QuantScheme::GgufQ8K,
        );
        let slab = (k * n) / QK_K * QuantScheme::GgufQ8K.gguf_block_bytes() as usize;
        let mut expected = vec![0f32; m * n];
        for row in 0..m {
            let e = expert_idx[row] as usize;
            let w_ref =
                mahbot_rlx_gguf::dequant_q8_k(&packed[e * slab..(e + 1) * slab], k * n).unwrap();
            for col in 0..n {
                let mut acc = 0f32;
                for i in 0..k {
                    acc += x[row * k + i] * w_ref[col * k + i];
                }
                expected[row * n + col] = acc;
            }
        }
        for i in 0..grouped.len() {
            let tol = 1e-2 + 1e-4 * expected[i].abs();
            assert!(
                (grouped[i] - expected[i]).abs() <= tol,
                "i={i}: {} vs {} (tol {tol})",
                grouped[i],
                expected[i]
            );
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q4k_block_dot_is_bit_exact() {
        let mut seed = 0x1234_5678u32;
        let mut byte = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 24) as u8
        };
        let mut arms: Vec<(&str, unsafe fn(&[u8], &[u8], usize) -> f32)> =
            vec![("wide", super::q4k_dot_row_q8_wide)];
        if super::aarch64_has_dotprod() {
            arms.insert(0, ("dotprod", super::q4k_dot_row_q8_dotprod));
        }
        let blocks = 3;
        for round in 0..1024 {
            let mut q4: Vec<u8> = (0..blocks * mahbot_rlx_gguf::Q4K_BLOCK_BYTES)
                .map(|_| byte())
                .collect();
            for b in 0..blocks {
                let at = b * mahbot_rlx_gguf::Q4K_BLOCK_BYTES;
                q4[at..at + 2].copy_from_slice(&half::f16::from_f32(0.0123).to_le_bytes());
                q4[at + 2..at + 4].copy_from_slice(&half::f16::from_f32(0.0045).to_le_bytes());
            }
            let x: Vec<f32> = (0..blocks * QK_K)
                .map(|_| byte() as f32 / 128.0 - 1.0)
                .collect();
            let mut q8 = vec![0u8; blocks * mahbot_rlx_gguf::Q8K_BLOCK_BYTES];
            mahbot_rlx_gguf::quantize_q8_k_row(&x, &mut q8);
            let want: f32 = (0..blocks)
                .map(|b| {
                    mahbot_rlx_gguf::q4_k_dot_q8_k(
                        &q4[b * mahbot_rlx_gguf::Q4K_BLOCK_BYTES..],
                        &q8[b * mahbot_rlx_gguf::Q8K_BLOCK_BYTES..],
                    )
                })
                .fold(0.0f32, |acc, v| acc + v);
            for &(label, arm) in &arms {
                // SAFETY: whole blocks, and the arm was selected by the host's features.
                let got = unsafe { arm(&q4, &q8, blocks) };
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "round {round}: {label} arm {got} vs reference {want}"
                );
            }
        }
    }
}

#[cfg(test)]
mod rows_dot_tests {
    use super::*;

    #[test]
    fn rows_dot_matches_dequant_then_matmul_q8_0() {
        let (m, k, n) = (5, 96, 7);
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 61.0)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) / 9.0)
            .collect();
        let wq = mahbot_rlx_gguf::quantize::quantize_q8_0(&w).unwrap();
        let scheme = QuantScheme::GgufQ8_0;
        let (bb, be) = (
            scheme.gguf_block_bytes() as usize,
            scheme.gguf_block_size() as usize,
        );
        let mut wf = vec![0f32; n * k];
        let mut blk = [0f32; QK_K];
        for (bi, dst) in wf.chunks_exact_mut(be).enumerate() {
            dequant_block(scheme, &wq[bi * bb..(bi + 1) * bb], &mut blk);
            dst.copy_from_slice(&blk[..be]);
        }
        let mut want = vec![0f32; m * n];
        for mi in 0..m {
            for j in 0..n {
                want[mi * n + j] = (0..k).map(|p| x[mi * k + p] * wf[j * k + p]).sum();
            }
        }
        let mut got = vec![0f32; m * n];
        gguf_matmul_bt_rows_dot(&x, &wq, &mut got, m, k, n, scheme, bb, be);
        for (a, b) in want.iter().zip(&got) {
            assert!((a - b).abs() <= 1e-4 * (1.0 + a.abs()), "{a} vs {b}");
        }
    }
}

#[cfg(test)]
mod dequant_row_tests {
    use super::*;

    #[test]
    fn the_direct_row_decode_is_the_staged_one() {
        for (ggml, scheme) in [
            (mahbot_rlx_gguf::GgmlType::Q4K, QuantScheme::GgufQ4K),
            (mahbot_rlx_gguf::GgmlType::Q6K, QuantScheme::GgufQ6K),
        ] {
            let (k, n) = (1024usize, 8usize);
            let w: Vec<f32> = (0..n * k)
                .map(|i| {
                    let v = ((i as f32 + 3.0) * 0.011).sin();
                    if i % 89 == 0 { v * 7.0 } else { v }
                })
                .collect();
            let packed = mahbot_rlx_gguf::quantize(&w, ggml).expect("encode");
            let (bb, be) = (
                scheme.gguf_block_bytes() as usize,
                scheme.gguf_block_size() as usize,
            );
            let row_bytes = k / be * bb;
            let mut direct = vec![0f32; k];
            let mut staged = vec![0f32; k];
            let mut blk = [0f32; QK_K];
            for j in 0..n {
                let row = &packed[j * row_bytes..(j + 1) * row_bytes];
                dequant_row(scheme, row, &mut direct, bb, be, &mut blk, true);
                dequant_row(scheme, row, &mut staged, bb, be, &mut blk, false);
                for (a, b) in direct.iter().zip(&staged) {
                    assert_eq!(a.to_bits(), b.to_bits(), "{ggml:?} row {j}");
                }
            }
        }
    }
}
