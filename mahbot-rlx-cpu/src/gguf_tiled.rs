// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tiled dequantise-then-BLAS: a packed GGUF weight against several activation rows, which is what a
//! prompt prefill and an audio encoder run.
//!
//! A stripe count is chosen to keep every worker's f32 image under `MAX_SCRATCH_BYTES`.
//!
//! Two costs, one per call and one per row: widening the packed weight and streaming it into the
//! BLAS is what a call pays whatever its row count, and the multiply is what it pays per row.
//!
//! The route is what a *crowded* multiply takes. A batch of two to eight rows is `gguf_mr`'s — one
//! read and one unpack of each block, no f32 image — because at those row counts this route's per-call
//! widening is the larger half, and `gguf_mr` prices that batch against the one-row route on the same
//! weights. The product never ran this route at six rows — the processor had no lane feed before
//! `gguf_mr` existed — so there is no product figure for it here. From the prompt's 47-95 rows this
//! route is more than twenty times faster per multiply than the one-row route and the widening is
//! amortised, which is why it stays.

use std::sync::atomic::{AtomicU64, Ordering};

use mahbot_rlx_gguf::QK_K;
use mahbot_rlx_ir::quant::QuantScheme;

/// The f32 image one worker materialises at a time.
const TILE_BYTES: usize = 2 << 20;

/// The most scratch a striped call may hold at once, across every worker: the 96 MiB this route is
/// allowed to add, and an absolute cap rather than a floor of one stripe — [`admits`] refuses a shape
/// whose single stripe would exceed it.
const MAX_SCRATCH_BYTES: usize = 96 << 20;

/// Bytes one stripe holds: its weight tile plus its `m x rows` output tile.
fn per_stripe_bytes(m: usize, k: usize, n: usize) -> usize {
    tile_rows(k, n) * (k + m) * 4
}

/// Rows of weight one tile holds at width `k` for a weight of `n` rows: bounded in bytes, never fewer
/// than one — a `k` wider than a whole tile still gets a row — and never more than the `n` rows there
/// are.
fn tile_rows(k: usize, n: usize) -> usize {
    (TILE_BYTES / (k * 4)).max(1).min(n)
}

/// How many stripes a call runs at once: the pool width, clamped to the tiles there are and to the
/// stripes [`MAX_SCRATCH_BYTES`] pays for.
fn stripes_for(m: usize, k: usize, n: usize) -> usize {
    crate::pool::num_threads()
        .min(n.div_ceil(tile_rows(k, n)))
        .min(MAX_SCRATCH_BYTES / per_stripe_bytes(m, k, n))
}

/// Whether the tiled route takes `(m, k, n)` in `scheme`: [`refusal`]'s conditions, and this is their
/// `is_none`.
pub(crate) fn admits(m: usize, k: usize, n: usize, scheme: QuantScheme) -> bool {
    refusal(m, k, n, scheme).is_none()
}

/// Why the tiled route does not take `(m, k, n)` in `scheme`, or `None` when it does: the one list of
/// conditions behind the admission, so a caller that reports a skip can name the cause that actually
/// held instead of the first one that comes to mind.
pub(crate) fn refusal(m: usize, k: usize, n: usize, scheme: QuantScheme) -> Option<&'static str> {
    if m <= 1 || k == 0 || n == 0 {
        Some("the shape is not a multi-row multiply")
    } else if scheme.gguf_block_bytes() == 0 {
        Some("the scheme has no block layout")
    } else if !k.is_multiple_of(scheme.gguf_block_size() as usize) {
        Some("k is not a whole number of blocks")
    } else if per_stripe_bytes(m, k, n) > MAX_SCRATCH_BYTES {
        Some("one stripe of this shape is over the scratch cap")
    } else {
        host_refusal()
    }
}

/// [`refusal`]'s host conditions, without a shape: the build, the run mode and the switch.
fn host_refusal() -> Option<&'static str> {
    if crate::config::portable() {
        return Some("this is a portable run");
    }
    let vector_x86 = {
        #[cfg(rlx_cpu_x86)]
        {
            crate::simd::sse41()
        }
        #[cfg(not(rlx_cpu_x86))]
        {
            false
        }
    };
    if !crate::blas::vendor_blas_allowed() && !vector_x86 {
        return Some({
            #[cfg(rlx_cpu_x86)]
            {
                if crate::blas::linked_blas().is_some() {
                    "the vendor BLAS is disabled and this x86 host has no SSE4.1 vector route"
                } else {
                    "this x86 host has no SSE4.1 vector route (and this build has no vendor BLAS)"
                }
            }
            #[cfg(not(rlx_cpu_x86))]
            {
                if crate::blas::linked_blas().is_some() {
                    "the vendor BLAS is disabled"
                } else {
                    "this build has no vendor BLAS"
                }
            }
        });
    }
    if !mahbot_rlx_ir::env::flag_or("RLX_GGUF_TILED_BLAS", true) {
        Some("RLX_GGUF_TILED_BLAS=0")
    } else {
        None
    }
}

/// Whether this host has the tiled route at all, whatever the shape — what a harness asks before it
/// holds a width comparison to the route.
pub(crate) fn available() -> bool {
    host_refusal().is_none()
}

static TILED_POOLED: AtomicU64 = AtomicU64::new(0);
static TILED_SERIAL: AtomicU64 = AtomicU64::new(0);

/// The tiled multiplies this process has walked across the pool and one after another — `(pooled,
/// sequential)`, one count per call whatever its stripe count — the instrument that pins a width claim
/// for the multi-row route, as [`crate::gguf_matmul::single_row_routes`] does for the single-row one.
pub(crate) fn tiled_routes() -> (u64, u64) {
    (
        TILED_POOLED.load(Ordering::Relaxed),
        TILED_SERIAL.load(Ordering::Relaxed),
    )
}

/// `C[m,n] = A[m,k] @ B^T` with `B` packed `[n,k]`, dequantised a tile at a time and multiplied by the
/// vendor BLAS.
pub(crate) fn matmul_bt(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
) {
    matmul_bt_striped(x, w_bytes, out, m, k, n, scheme, stripes_for(m, k, n));
}

/// [`matmul_bt`] at an explicit stripe count: `stripes` workers run at once, each taking every
/// `stripes`-th tile, and a one-worker pool walks those stripes one after another through the same
/// closure.
fn matmul_bt_striped(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
    stripes: usize,
) {
    use rayon::prelude::*;

    assert_eq!(out.len(), m * n, "the destination is the whole product");
    if m == 0 || k == 0 || n == 0 {
        out.fill(0.0);
        return;
    }
    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let blocks_per_row = k / block_elems;
    let row_bytes = blocks_per_row * block_bytes;
    let rows = tile_rows(k, n);
    let tiles = n.div_ceil(rows);
    let stripes = stripes.clamp(1, tiles);

    // One allocation each for the weight tiles and the output tiles, so a striped call does not pay a heap
    // trip per tile.
    let mut weights = vec![0f32; stripes * rows * k];
    let mut cols = vec![0f32; stripes * m * rows];
    // One arm for the whole call: the switch is process-global, so reading it once here rather than per
    // row in a worker keeps every stripe on the same arm.
    let direct = crate::gguf_matmul::direct_decode();
    // Each stripe writes a disjoint band of `out`'s columns, so the shared destination is sound even
    // though the closure cannot see that.
    let dst = out.as_mut_ptr() as usize;
    let stripe_pass = |s: usize, wbuf: &mut [f32], obuf: &mut [f32]| {
        let mut blk = [0f32; QK_K];
        let mut widened = 0usize;
        let mut tile = s;
        while tile < tiles {
            let j0 = tile * rows;
            let jn = (j0 + rows).min(n) - j0;
            for j in 0..jn {
                let start = (j0 + j) * row_bytes;
                let Some(row) = w_bytes.get(start..start + row_bytes) else {
                    // Short weight: leave the tile zero, as the fused route's per-row `get` does.
                    wbuf[j * k..(j + 1) * k].fill(0.0);
                    continue;
                };
                crate::gguf_matmul::dequant_row(
                    scheme,
                    row,
                    &mut wbuf[j * k..(j + 1) * k],
                    block_bytes,
                    block_elems,
                    &mut blk,
                    direct,
                );
                widened += 1;
            }
            let ot = &mut obuf[..m * jn];
            crate::blas::sgemm_bt(x, &wbuf[..jn * k], ot, m, k, jn, 1.0);
            // `out` is `[m, n]` row-major and a tile is a band of columns, so the tile lands strided.
            for r in 0..m {
                // SAFETY: this stripe owns columns `j0..j0 + jn` of every row, and no other stripe touches them.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        ot[r * jn..].as_ptr(),
                        (dst as *mut f32).add(r * n + j0),
                        jn,
                    );
                }
            }
            tile += stripes;
        }
        crate::gguf_matmul::note_rows(crate::gguf_matmul::direct_arm(direct, block_elems), widened);
    };
    // The pool walks the stripes at once; one worker walks them one after another with the same tiles and
    // the same answer.
    if stripes > 1 {
        TILED_POOLED.fetch_add(1, Ordering::Relaxed);
        weights
            .par_chunks_mut(rows * k)
            .zip(cols.par_chunks_mut(m * rows))
            .enumerate()
            .for_each(|(s, (wbuf, obuf))| stripe_pass(s, wbuf, obuf));
    } else {
        TILED_SERIAL.fetch_add(1, Ordering::Relaxed);
        for (s, (wbuf, obuf)) in weights
            .chunks_mut(rows * k)
            .zip(cols.chunks_mut(m * rows))
            .enumerate()
        {
            stripe_pass(s, wbuf, obuf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_stripe_count_lands_the_same_columns() {
        let (m, k, n) = (3usize, 1024usize, 3200usize);
        assert!(
            n % tile_rows(k, n) != 0,
            "the last tile must be partial for this test to be about it"
        );
        let w: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.013).sin()).collect();
        let packed =
            mahbot_rlx_gguf::quantize(&w, mahbot_rlx_gguf::GgmlType::Q8_0).expect("pack Q8_0");
        let x: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.007).cos()).collect();
        let dq = mahbot_rlx_gguf::dequant_typed(
            mahbot_rlx_gguf::GgmlType::Q8_0,
            &packed,
            k * n,
            "tiled",
        )
        .expect("dequant the weight");
        let mut want = vec![0f32; m * n];
        let mut mag = vec![0f32; m * n];
        for r in 0..m {
            for j in 0..n {
                let (mut acc, mut abs) = (0f64, 0f64);
                for p in 0..k {
                    let term = f64::from(dq[j * k + p]) * f64::from(x[r * k + p]);
                    acc += term;
                    abs += term.abs();
                }
                want[r * n + j] = acc as f32;
                mag[r * n + j] = abs as f32;
            }
        }
        let run = |stripes: usize| {
            let mut got = vec![f32::NAN; m * n];
            matmul_bt_striped(
                &x,
                &packed,
                &mut got,
                m,
                k,
                n,
                QuantScheme::GgufQ8_0,
                stripes,
            );
            got
        };
        let (one, three) = (run(1), run(3));
        for i in 0..m * n {
            assert!(
                (one[i] - three[i]).abs() <= 1e-6 * one[i].abs().max(1.0),
                "i={i}: one stripe {} vs three {}",
                one[i],
                three[i]
            );
            let err = (one[i] - want[i]).abs() / mag[i].max(1.0);
            assert!(err < 1e-5, "i={i}: {} vs {} ({err})", one[i], want[i]);
        }

        let packed = mahbot_rlx_gguf::quantize(&[0.5f32; 32], mahbot_rlx_gguf::GgmlType::Q8_0)
            .expect("pack");
        for (m, k, n) in [(0usize, 1024usize, 4usize), (2, 0, 4), (2, 1024, 0)] {
            let x = vec![1f32; m * k];
            let mut out = vec![f32::NAN; m * n];
            matmul_bt_striped(&x, &packed, &mut out, m, k, n, QuantScheme::GgufQ8_0, 1);
            assert!(
                out.iter().all(|value| *value == 0.0),
                "m={m} k={k} n={n}: {out:?}"
            );
        }
    }

    #[test]
    fn the_stripe_count_stays_inside_the_scratch_cap() {
        for (m, k, n) in [
            (79usize, 2048usize, 6144usize),
            (64, 1024, 4096),
            (768, 2048, 6144),
            (20_000, 1024, 8192),
        ] {
            let per_stripe = per_stripe_bytes(m, k, n);
            let stripes = stripes_for(m, k, n);
            assert!(stripes >= 1, "m={m} k={k} n={n}: no stripe at all");
            assert!(stripes <= n.div_ceil(tile_rows(k, n)), "m={m} k={k} n={n}");
            assert!(
                stripes * per_stripe <= MAX_SCRATCH_BYTES,
                "m={m} k={k} n={n}: {stripes} stripes of {per_stripe} B"
            );
        }
        let (m, k, n) = (20_000usize, 1024usize, 8192usize);
        assert!(
            MAX_SCRATCH_BYTES / per_stripe_bytes(m, k, n) < n.div_ceil(tile_rows(k, n)),
            "the shape must be tile-rich"
        );
        let (m, k, n) = (100_000usize, 1024usize, 8192usize);
        assert!(
            per_stripe_bytes(m, k, n) > MAX_SCRATCH_BYTES,
            "the shape must be over the cap"
        );
        assert_eq!(stripes_for(m, k, n), 0, "the cap must leave no stripe");
        assert_eq!(
            refusal(m, k, n, QuantScheme::GgufQ8_0),
            Some("one stripe of this shape is over the scratch cap"),
        );
    }

    #[test]
    fn a_valid_shape_follows_the_host_s_gemm() {
        if crate::config::portable() {
            eprintln!("skip: portable run");
            return;
        }
        let _on = mahbot_rlx_ir::env::scoped("RLX_GGUF_TILED_BLAS", "1");
        let host_has_gemm = {
            #[cfg(rlx_cpu_x86)]
            {
                crate::blas::vendor_blas_allowed() || crate::simd::sse41()
            }
            #[cfg(not(rlx_cpu_x86))]
            {
                crate::blas::vendor_blas_allowed()
            }
        };
        assert_eq!(
            refusal(2, 1024, 40, QuantScheme::GgufQ4K).is_none(),
            host_has_gemm,
            "admission must follow the host's GEMM: an allowed vendor BLAS or x86 SSE4.1"
        );
    }
}
