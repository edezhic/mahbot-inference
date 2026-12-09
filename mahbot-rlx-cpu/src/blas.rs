// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Direct BLAS FFI — zero abstraction overhead.
//!
//! Calls cblas_sgemm directly without going through ndarray, faer, or any
//! wrapper. This is the same approach that gave a 2× speedup
//! over Burn's NdArray backend.
//!
//! Whether a real CBLAS is linked is decided by `build.rs`, which sets the
//! `rlx_cpu_blas` cfg (used throughout this file) only when it actually links
//! one: the target must have a BLAS — Accelerate on Apple, OpenBLAS/MKL on
//! x86_64, or wherever `OPENBLAS_LIB_DIR` points. On targets with no BLAS
//! (aarch64 Linux — Raspberry Pi / cross / QEMU), `rlx_cpu_blas` is unset and
//! the extern is replaced by a portable scalar/SIMD gemm with the same calling
//! convention, so every consumer here keeps working (slower, correct).

/// Which CBLAS vendor is linked into this build, if any.
///
/// - `"accelerate"` — Apple Accelerate (macOS / iOS)
/// - `"openblas"` — OpenBLAS
/// - `"cblas"` — generic CBLAS (rare)
/// - `None` — portable scalar/SIMD fallback (no system BLAS)
#[must_use]
pub fn linked_blas() -> Option<&'static str> {
    if cfg!(rlx_cpu_blas_accelerate) {
        Some("accelerate")
    } else if cfg!(rlx_cpu_blas_openblas) {
        Some("openblas")
    } else if cfg!(rlx_cpu_blas) {
        Some("cblas")
    } else {
        None
    }
}

#[cfg(rlx_cpu_blas)]
unsafe extern "C" {
    #[link_name = "cblas_sgemm"]
    fn cblas_sgemm_raw(
        order: i32,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );

    #[link_name = "cblas_sgemv"]
    fn vendor_cblas_sgemv(
        order: i32,
        trans: i32,
        m: i32,
        n: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        x: *const f32,
        incx: i32,
        beta: f32,
        y: *mut f32,
        incy: i32,
    );

    #[link_name = "cblas_sger"]
    fn vendor_cblas_sger(
        order: i32,
        m: i32,
        n: i32,
        alpha: f32,
        x: *const f32,
        incx: i32,
        y: *const f32,
        incy: i32,
        a: *mut f32,
        lda: i32,
    );

    #[link_name = "cblas_sscal"]
    fn vendor_cblas_sscal(n: i32, alpha: f32, x: *mut f32, incx: i32);
}

// ── Vendor / portable dispatch ─────────────────────────────────────────

// Each vendor CBLAS entry point, as a function of the same name that
// takes the portable fallback (`fb_*`) under `crate::config::portable()`, so
// the call sites are the same with and without a vendor BLAS linked.
#[cfg(rlx_cpu_blas)]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn cblas_sgemv(
    order: i32,
    trans: i32,
    m: i32,
    n: i32,
    alpha: f32,
    a: *const f32,
    lda: i32,
    x: *const f32,
    incx: i32,
    beta: f32,
    y: *mut f32,
    incy: i32,
) {
    if crate::config::portable() {
        unsafe { fb_cblas_sgemv(order, trans, m, n, alpha, a, lda, x, incx, beta, y, incy) }
    } else {
        unsafe { vendor_cblas_sgemv(order, trans, m, n, alpha, a, lda, x, incx, beta, y, incy) }
    }
}
#[cfg(rlx_cpu_blas)]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn cblas_sger(
    order: i32,
    m: i32,
    n: i32,
    alpha: f32,
    x: *const f32,
    incx: i32,
    y: *const f32,
    incy: i32,
    a: *mut f32,
    lda: i32,
) {
    if crate::config::portable() {
        unsafe { fb_cblas_sger(order, m, n, alpha, x, incx, y, incy, a, lda) }
    } else {
        unsafe { vendor_cblas_sger(order, m, n, alpha, x, incx, y, incy, a, lda) }
    }
}
#[cfg(rlx_cpu_blas)]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn cblas_sscal(n: i32, alpha: f32, x: *mut f32, incx: i32) {
    if crate::config::portable() {
        unsafe { fb_cblas_sscal(n, alpha, x, incx) }
    } else {
        unsafe { vendor_cblas_sscal(n, alpha, x, incx) }
    }
}
#[cfg(rlx_cpu_blas)]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn cblas_dgemm(
    order: i32,
    transa: i32,
    transb: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: f64,
    a: *const f64,
    lda: i32,
    b: *const f64,
    ldb: i32,
    beta: f64,
    c: *mut f64,
    ldc: i32,
) {
    if crate::config::portable() {
        unsafe {
            fb_cblas_dgemm(
                order, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
            )
        }
    } else {
        unsafe {
            vendor_cblas_dgemm(
                order, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
            )
        }
    }
}
#[cfg(not(rlx_cpu_blas))]
use self::{
    fb_cblas_dgemm as cblas_dgemm, fb_cblas_sgemm as cblas_sgemm, fb_cblas_sgemv as cblas_sgemv,
    fb_cblas_sger as cblas_sger, fb_cblas_sscal as cblas_sscal,
};

/// Empty-dim-guarded wrapper over vendor `cblas_sgemm`. Vendor BLAS rejects a
/// zero contraction (`lda=0` when `K=0`) with "Parameter 9 had an invalid
/// value", but an empty matmul is well-defined: `K=0` ⇒ the `A·B` term is a sum
/// over nothing (0), so `C = beta·C`; `M==0`/`N==0` ⇒ `C` is empty (nothing to
/// write). Handle those here without calling BLAS. This is reachable now that
/// the importer emits genuinely empty tensors (0-length dims) instead of
/// promoting them to `[1]` — e.g. supertonic's ConstantOfShape-derived operand
/// hit `cblas_sgemm K=0` and crashed the whole CPU run. The scalar fallback
/// (`cfg(not(rlx_cpu_blas))`) already degenerates correctly for `K=0`, so this
/// wrapper only guards the vendor path. Signature matches the old extern, so
/// every `cblas_sgemm(...)` call site is covered unchanged.
#[cfg(rlx_cpu_blas)]
#[allow(non_snake_case, clippy::too_many_arguments)]
#[inline]
unsafe fn cblas_sgemm(
    order: i32,
    transa: i32,
    transb: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: f32,
    a: *const f32,
    lda: i32,
    b: *const f32,
    ldb: i32,
    beta: f32,
    c: *mut f32,
    ldc: i32,
) {
    if crate::config::portable() {
        unsafe {
            fb_cblas_sgemm(
                order, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
            )
        };
        return;
    }
    if m <= 0 || n <= 0 {
        return;
    }
    if k <= 0 {
        let (mm, nn, ldc) = (m as usize, n as usize, ldc as usize);
        for i in 0..mm {
            for j in 0..nn {
                let cp = unsafe { c.add(i * ldc + j) };
                unsafe { *cp *= beta };
            }
        }
        return;
    }
    unsafe {
        cblas_sgemm_raw(
            order, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
        );
    }
}

/// Cap BLAS's own thread pool when Rayon owns outer parallelism.
///
/// Nested OpenBLAS/MKL × Rayon oversubscription (N² threads) is catastrophic
/// for CNN training: wall time jumps from ~1–2 min/epoch to tens of minutes.
/// Called once when the Rayon pool starts (and from `RLX_FAST_CONV`). Honours
/// an explicit user override via `OPENBLAS_NUM_THREADS` / `OMP_NUM_THREADS` /
/// `MKL_NUM_THREADS` / `VECLIB_MAXIMUM_THREADS`.
pub fn limit_inner_threads() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let user_set = [
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ]
        .iter()
        .any(|k| mahbot_rlx_ir::env::read_os(k).is_some());
        if user_set {
            return;
        }
        set_blas_num_threads(1);
    });
}

/// Set the vendor BLAS thread pool size (OpenBLAS / MKL / Accelerate).
///
/// Prefer keeping this at 1 while Rayon owns outer loops; briefly raise it
/// for a single huge GEMM on the main thread (see [`sgemm_auto`]).
/// No-ops when the requested size already matches the last set value.
pub fn set_blas_num_threads(n: i32) {
    let n = n.max(1);
    use std::sync::atomic::{AtomicI32, Ordering};
    // Sentinel `0` (not a valid thread count) so the *first* pin actually calls
    // into the vendor BLAS. Starting at `1` wrongly assumes OpenBLAS/MKL boot
    // single-threaded — the OpenBLAS pthread build defaults to all cores, so a
    // no-op first call left it oversubscribed (N rayon workers × N BLAS threads).
    static LAST: AtomicI32 = AtomicI32::new(0);
    if LAST.swap(n, Ordering::SeqCst) == n {
        return;
    }
    #[cfg(rlx_cpu_blas_accelerate)]
    {
        // SAFETY: env read by Accelerate at first use / next GEMM.
        unsafe {
            std::env::set_var("VECLIB_MAXIMUM_THREADS", n.to_string());
        }
    }
    #[cfg(rlx_cpu_blas_openblas)]
    {
        unsafe extern "C" {
            fn openblas_set_num_threads(n: i32);
        }
        unsafe {
            openblas_set_num_threads(n);
        }
    }
    let _ = n; // no-op when no BLAS linked
}

/// Ensure BLAS is at `n` threads (idempotent). Used so consecutive huge
/// GEMMs avoid OpenBLAS set/teardown thrash, while Rayon entry points pin
/// back to 1.
#[inline]
pub fn ensure_blas_threads(n: i32) {
    set_blas_num_threads(n);
}

/// Run `f` with a temporary BLAS thread count, then restore to 1.
///
/// Only safe off the Rayon pool (nested MT BLAS × Rayon oversubscribes).
#[inline]
pub fn with_blas_threads<R>(n: i32, f: impl FnOnce() -> R) -> R {
    if n <= 1 || rayon::current_thread_index().is_some() {
        return f();
    }
    set_blas_num_threads(n);
    let out = f();
    set_blas_num_threads(1);
    out
}

#[allow(non_snake_case, clippy::too_many_arguments)]
#[inline]
unsafe fn fb_cblas_sgemm(
    _order: i32,
    transa: i32,
    transb: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: f32,
    a: *const f32,
    lda: i32,
    b: *const f32,
    ldb: i32,
    beta: f32,
    c: *mut f32,
    ldc: i32,
) {
    // Row-major fallback. _order is ignored — every call site in this file
    // passes ROW_MAJOR (101). Supports both NoTrans/Trans on either operand
    // and arbitrary positive lda/ldb/ldc.
    let m = m as usize;
    let n = n as usize;
    let k = k as usize;
    let lda = lda as usize;
    let ldb = ldb as usize;
    let ldc = ldc as usize;
    let trans_a = transa != NO_TRANS;
    let trans_b = transb != NO_TRANS;

    // `portable`: the in-order fused-multiply-add chain per element.
    if crate::config::portable() {
        unsafe {
            sgemm_fused(
                m, n, k, alpha, a, lda, trans_a, b, ldb, trans_b, beta, c, ldc,
            )
        };
        return;
    }

    #[allow(unreachable_code)]
    unsafe {
        sgemm_loops(
            m, n, k, alpha, a, lda, trans_a, b, ldb, trans_b, beta, c, ldc,
        )
    };
}

/// `cblas_sgemm` under `portable`: every element of C is the in-order
/// fused-multiply-add chain. Untransposed, C starts as
/// `beta·C` (0 when `beta == 0`) and takes `fma(alpha·a, b, ·)` for each `k`
/// whose `alpha·a` is nonzero; transposed, an FMA chain from 0 finished as
/// `alpha·acc (+ beta·C)`. Rows stream B (packed row-major when transposed)
/// so the column loop vectorizes into fused lanes, which round each lane as
/// the scalar chain does.
///
/// # Safety
/// Same contract as `cblas_sgemm`: the pointers cover the strided extents.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sgemm_fused(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: *const f32,
    lda: usize,
    trans_a: bool,
    b: *const f32,
    ldb: usize,
    trans_b: bool,
    beta: f32,
    c: *mut f32,
    ldc: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: FMA just checked; `mul_add` lowers to `vfmadd` here.
        unsafe {
            sgemm_fused_x86(
                m, n, k, alpha, a, lda, trans_a, b, ldb, trans_b, beta, c, ldc,
            )
        };
        return;
    }
    unsafe {
        sgemm_fused_body(
            m, n, k, alpha, a, lda, trans_a, b, ldb, trans_b, beta, c, ldc,
        )
    };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn sgemm_fused_x86(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: *const f32,
    lda: usize,
    trans_a: bool,
    b: *const f32,
    ldb: usize,
    trans_b: bool,
    beta: f32,
    c: *mut f32,
    ldc: usize,
) {
    unsafe {
        sgemm_fused_body(
            m, n, k, alpha, a, lda, trans_a, b, ldb, trans_b, beta, c, ldc,
        )
    };
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn sgemm_fused_body(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: *const f32,
    lda: usize,
    trans_a: bool,
    b: *const f32,
    ldb: usize,
    trans_b: bool,
    beta: f32,
    c: *mut f32,
    ldc: usize,
) {
    if !trans_a && !trans_b {
        for i in 0..m {
            let crow = unsafe { std::slice::from_raw_parts_mut(c.add(i * ldc), n) };
            if beta == 0.0 {
                crow.fill(0.0);
            } else if beta != 1.0 {
                for v in crow.iter_mut() {
                    *v *= beta;
                }
            }
            for p in 0..k {
                let av = alpha * unsafe { *a.add(i * lda + p) };
                if av == 0.0 {
                    continue;
                }
                let brow = unsafe { std::slice::from_raw_parts(b.add(p * ldb), n) };
                for (cv, &bv) in crow.iter_mut().zip(brow) {
                    *cv = av.mul_add(bv, *cv);
                }
            }
        }
        return;
    }
    let mut bp = vec![0f32; k * n];
    for p in 0..k {
        for (j, v) in bp[p * n..(p + 1) * n].iter_mut().enumerate() {
            *v = unsafe {
                if trans_b {
                    *b.add(j * ldb + p)
                } else {
                    *b.add(p * ldb + j)
                }
            };
        }
    }
    let mut acc = vec![0f32; n];
    for i in 0..m {
        acc.fill(0.0);
        for p in 0..k {
            let av = unsafe {
                if trans_a {
                    *a.add(p * lda + i)
                } else {
                    *a.add(i * lda + p)
                }
            };
            for (s, &bv) in acc.iter_mut().zip(&bp[p * n..(p + 1) * n]) {
                *s = av.mul_add(bv, *s);
            }
        }
        let crow = unsafe { std::slice::from_raw_parts_mut(c.add(i * ldc), n) };
        // CBLAS: `beta == 0` does not read C (as the in-order chain's finish).
        if beta == 0.0 {
            for (cv, &s) in crow.iter_mut().zip(&acc) {
                *cv = alpha * s;
            }
        } else {
            for (cv, &s) in crow.iter_mut().zip(&acc) {
                *cv = alpha * s + beta * *cv;
            }
        }
    }
}

/// The portable loops behind the `cblas_sgemm` fallback (and the reference
/// the fused chain is tested against).
///
/// # Safety
/// Same contract as `cblas_sgemm`: the pointers cover the strided extents.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sgemm_loops(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: *const f32,
    lda: usize,
    trans_a: bool,
    b: *const f32,
    ldb: usize,
    trans_b: bool,
    beta: f32,
    c: *mut f32,
    ldc: usize,
) {
    // Fast path: the common NoTrans×NoTrans case, reordered i→p→j so the
    // inner j-loop is unit-stride in both B and C. The compiler
    // auto-vectorizes it (NEON / AVX) and it stays cache-resident — several×
    // to an order of magnitude over the naive p-innermost loop (whose B
    // access strides by ldb) on a BLAS-less Pi-class CPU. This is a
    // different summation order than the scalar path below, but every GEMM
    // caller here already tolerates the vendor-BLAS order too. Transposed
    // cases (rare in-tree) fall through to the general scalar loop.
    if !trans_a && !trans_b {
        for i in 0..m {
            let crow = unsafe { c.add(i * ldc) };
            if beta == 0.0 {
                for j in 0..n {
                    unsafe { *crow.add(j) = 0.0 };
                }
            } else if beta != 1.0 {
                for j in 0..n {
                    unsafe { *crow.add(j) *= beta };
                }
            }
            for p in 0..k {
                let aip = alpha * unsafe { *a.add(i * lda + p) };
                if aip == 0.0 {
                    continue;
                }
                let brow = unsafe { b.add(p * ldb) };
                for j in 0..n {
                    unsafe { *crow.add(j) += aip * *brow.add(j) };
                }
            }
        }
        return;
    }

    // `Aᵀ·B`: the scalar loop below walks both A and B with a stride in its
    // `p`-innermost loop. Pack B row-major instead so the inner loop runs over
    // contiguous `j` (vectorizable), one accumulator per output column. Each C
    // element still sees exactly the scalar loop's arithmetic — `acc` from 0,
    // `acc += a·b` in `p` order, then `alpha·acc (+ beta·c)` — so the result is
    // bit-identical to it. (With `trans_b` the scalar loop is already a
    // contiguous dot product; packing would only add a copy.)
    if trans_a && !trans_b {
        let mut bp = vec![0f32; k * n];
        for p in 0..k {
            let row = &mut bp[p * n..(p + 1) * n];
            for (j, v) in row.iter_mut().enumerate() {
                *v = if trans_b {
                    unsafe { *b.add(j * ldb + p) }
                } else {
                    unsafe { *b.add(p * ldb + j) }
                };
            }
        }
        let mut acc = vec![0f32; n];
        for i in 0..m {
            acc.fill(0.0);
            for p in 0..k {
                let av = if trans_a {
                    unsafe { *a.add(p * lda + i) }
                } else {
                    unsafe { *a.add(i * lda + p) }
                };
                let row = &bp[p * n..(p + 1) * n];
                for (s, &bv) in acc.iter_mut().zip(row) {
                    *s += av * bv;
                }
            }
            let crow = unsafe { std::slice::from_raw_parts_mut(c.add(i * ldc), n) };
            // CBLAS: `beta == 0` means C is not read, so stale NaN/Inf in a
            // reused arena slot must not leak through `0 * NaN`.
            if beta == 0.0 {
                for (cv, &s) in crow.iter_mut().zip(&acc) {
                    *cv = alpha * s;
                }
            } else {
                for (cv, &s) in crow.iter_mut().zip(&acc) {
                    *cv = alpha * s + beta * *cv;
                }
            }
        }
        return;
    }

    for i in 0..m {
        for j in 0..n {
            let mut acc: f32 = 0.0;
            for p in 0..k {
                let av = if trans_a {
                    unsafe { *a.add(p * lda + i) }
                } else {
                    unsafe { *a.add(i * lda + p) }
                };
                let bv = if trans_b {
                    unsafe { *b.add(j * ldb + p) }
                } else {
                    unsafe { *b.add(p * ldb + j) }
                };
                acc += av * bv;
            }
            let cp = unsafe { c.add(i * ldc + j) };
            // CBLAS: `beta == 0` means C is not read, so stale NaN/Inf in a
            // reused arena slot must not leak through `0 * NaN`.
            unsafe {
                *cp = if beta == 0.0 {
                    alpha * acc
                } else {
                    alpha * acc + beta * *cp
                };
            }
        }
    }
}

#[allow(non_snake_case, clippy::too_many_arguments)]
#[inline]
unsafe fn fb_cblas_sgemv(
    _order: i32,
    trans: i32,
    m: i32,
    n: i32,
    alpha: f32,
    a: *const f32,
    lda: i32,
    x: *const f32,
    _incx: i32,
    beta: f32,
    y: *mut f32,
    _incy: i32,
) {
    let m = m as usize;
    let n = n as usize;
    let lda = lda as usize;
    let trans_a = trans != NO_TRANS;
    for i in 0..m {
        let mut acc = 0f32;
        for j in 0..n {
            let av = if trans_a {
                unsafe { *a.add(j * lda + i) }
            } else {
                unsafe { *a.add(i * lda + j) }
            };
            acc += av * unsafe { *x.add(j) };
        }
        let yp = unsafe { y.add(i) };
        // CBLAS: `beta == 0` means y is not read (see `cblas_sgemm`).
        unsafe {
            *yp = if beta == 0.0 {
                alpha * acc
            } else {
                alpha * acc + beta * *yp
            };
        }
    }
}

#[allow(non_snake_case, clippy::too_many_arguments)]
#[inline]
unsafe fn fb_cblas_sger(
    _order: i32,
    m: i32,
    n: i32,
    alpha: f32,
    x: *const f32,
    _incx: i32,
    y: *const f32,
    _incy: i32,
    a: *mut f32,
    lda: i32,
) {
    let m = m as usize;
    let n = n as usize;
    let lda = lda as usize;
    for i in 0..m {
        let xi = unsafe { *x.add(i) };
        for j in 0..n {
            let yj = unsafe { *y.add(j) };
            let ap = unsafe { a.add(i * lda + j) };
            unsafe {
                *ap += alpha * xi * yj;
            }
        }
    }
}

#[inline]
unsafe fn fb_cblas_sscal(n: i32, alpha: f32, x: *mut f32, _incx: i32) {
    for i in 0..n as usize {
        let xp = unsafe { x.add(i) };
        unsafe {
            *xp *= alpha;
        }
    }
}

// ── f64 BLAS ──────────────────────────────────────────────────
//
// Accelerate's vecLib (macOS) and OpenBLAS (Linux/Win) both export
// these. They follow the exact same calling conventions as the f32
// variants — only the element type changes.

#[cfg(rlx_cpu_blas)]
unsafe extern "C" {
    #[link_name = "cblas_dgemm"]
    fn vendor_cblas_dgemm(
        order: i32,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );
}

#[allow(non_snake_case, clippy::too_many_arguments)]
#[inline]
unsafe fn fb_cblas_dgemm(
    _order: i32,
    transa: i32,
    transb: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: f64,
    a: *const f64,
    lda: i32,
    b: *const f64,
    ldb: i32,
    beta: f64,
    c: *mut f64,
    ldc: i32,
) {
    let m = m as usize;
    let n = n as usize;
    let k = k as usize;
    let lda = lda as usize;
    let ldb = ldb as usize;
    let ldc = ldc as usize;
    let trans_a = transa != NO_TRANS;
    let trans_b = transb != NO_TRANS;
    for i in 0..m {
        for j in 0..n {
            let mut acc: f64 = 0.0;
            for p in 0..k {
                let av = if trans_a {
                    unsafe { *a.add(p * lda + i) }
                } else {
                    unsafe { *a.add(i * lda + p) }
                };
                let bv = if trans_b {
                    unsafe { *b.add(j * ldb + p) }
                } else {
                    unsafe { *b.add(p * ldb + j) }
                };
                acc += av * bv;
            }
            let cp = unsafe { c.add(i * ldc + j) };
            // CBLAS: `beta == 0` means C is not read, so stale NaN/Inf in a
            // reused arena slot must not leak through `0 * NaN`.
            unsafe {
                *cp = if beta == 0.0 {
                    alpha * acc
                } else {
                    alpha * acc + beta * *cp
                };
            }
        }
    }
}

/// f64 GEMM. C = A @ B, all row-major, A: [m, k], B: [k, n], C: [m, n].
#[inline]
/// `C = A @ Bᵀ` for `f64`, row-major, with `B` stored as `[n, k]` — the f64 twin of
/// [`sgemm_bt`].
///
/// This is the shape `numpy` uses for `np.dot(x, x.T)`: it passes the *same* buffer twice
/// with `TransB` set rather than materialising the transpose, so reproducing a numpy Gram
/// matrix bit-for-bit needs this entry point and not `dgemm` on a transposed copy.
/// Measured on a 6x400 Gram matrix: `TransB` gives 36 of 36 entries bit-identical where a
/// materialised transpose gives 12 and a non-BLAS loop gives 7.
pub fn dgemm_bt(a: &[f64], b: &[f64], c: &mut [f64], m: usize, k: usize, n: usize, alpha: f64) {
    alias_check("dgemm_bt", a, b, c, m, k, n);
    unsafe {
        cblas_dgemm(
            ROW_MAJOR,
            NO_TRANS,
            TRANS,
            m as i32,
            n as i32,
            k as i32,
            alpha,
            a.as_ptr(),
            k as i32,
            b.as_ptr(),
            k as i32, // B is [n, k], transposed to [k, n]
            0.0,
            c.as_mut_ptr(),
            n as i32,
        );
    }
}

pub fn dgemm(a: &[f64], b: &[f64], c: &mut [f64], m: usize, k: usize, n: usize) {
    unsafe {
        cblas_dgemm(
            ROW_MAJOR,
            NO_TRANS,
            NO_TRANS,
            m as i32,
            n as i32,
            k as i32,
            1.0,
            a.as_ptr(),
            k as i32,
            b.as_ptr(),
            n as i32,
            0.0,
            c.as_mut_ptr(),
            n as i32,
        );
    }
}

const ROW_MAJOR: i32 = 101;
const NO_TRANS: i32 = 111;
const TRANS: i32 = 112;

/// `RLX_CPU_MATMUL_F64_ACCUM` — read once.
fn f64_accum_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| mahbot_rlx_ir::env_registry::flag("RLX_CPU_MATMUL_F64_ACCUM"))
}

/// `C = A@B` (or `C += A@B` when `accumulate`) with the K-reduction done in f64.
/// Promote → vendor `dgemm` → narrow; the accumulate add is also f64 so an
/// existing f32 `C` is folded in without a second rounding of the running sum.
fn dgemm_f32_precise(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    accumulate: bool,
) {
    if m == 0 || n == 0 {
        return;
    }
    let a64: Vec<f64> = a.iter().map(|&x| x as f64).collect();
    let b64: Vec<f64> = b.iter().map(|&x| x as f64).collect();
    let mut c64 = vec![0f64; m * n];
    dgemm(&a64, &b64, &mut c64, m, k, n);
    if accumulate {
        for (dst, &v) in c.iter_mut().zip(c64.iter()) {
            *dst = (*dst as f64 + v) as f32;
        }
    } else {
        for (dst, &v) in c.iter_mut().zip(c64.iter()) {
            *dst = v as f32;
        }
    }
}

/// Report a GEMM whose destination overlaps an operand, when
/// `RLX_BLAS_ALIAS_CHECK=1`.
///
/// Every BLAS call site is supposed to detour through a scratch buffer when an
/// operand lands inside the destination — arena slot reuse makes that routine,
/// not exotic. A site that forgets streams an operand it is simultaneously
/// overwriting, which corrupts whichever rows the kernel reached first: a
/// nondeterministic band of output that `RLX_ARENA_NO_REUSE=1` makes disappear
/// and no amount of staring at the graph explains. Auditing call sites by hand
/// does not scale, so this catches them centrally and names the shape.
#[inline]
pub(crate) fn alias_check<T>(site: &str, a: &[T], b: &[T], c: &[T], m: usize, k: usize, n: usize) {
    // Read once: this runs on every GEMM, and an uncached read costs a key
    // allocation, a lock and a `getenv` scan — ~20% of a small-matrix step
    // went here. A debug knob set before the process starts.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| mahbot_rlx_ir::env::flag("RLX_BLAS_ALIAS_CHECK")) {
        return;
    }
    let span = |x: &[T]| {
        let p = x.as_ptr() as usize;
        (p, p + std::mem::size_of_val(x))
    };
    let (c0, c1) = span(c);
    for (name, operand) in [("a", a), ("b", b)] {
        let (o0, o1) = span(operand);
        if o0 < c1 && c0 < o1 {
            eprintln!(
                "[blas-alias] {site}: operand {name} [{o0:#x},{o1:#x}) overlaps dest \
                 [{c0:#x},{c1:#x}) — m={m} k={k} n={n}"
            );
        }
    }
}

/// B: [k, n] row-major
/// C: [m, n] row-major
#[inline]
pub fn sgemm(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    alias_check("sgemm", a, b, c, m, k, n);
    if f64_accum_enabled() {
        dgemm_f32_precise(a, b, c, m, k, n, false);
        return;
    }
    unsafe {
        cblas_sgemm(
            ROW_MAJOR,
            NO_TRANS,
            NO_TRANS,
            m as i32,
            n as i32,
            k as i32,
            1.0,
            a.as_ptr(),
            k as i32,
            b.as_ptr(),
            n as i32,
            0.0,
            c.as_mut_ptr(),
            n as i32,
        );
    }
}

/// C += alpha * A @ B (accumulate into existing C)
#[inline]
pub fn sgemm_accumulate(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    alias_check("sgemm_accumulate", a, b, c, m, k, n);
    if f64_accum_enabled() {
        dgemm_f32_precise(a, b, c, m, k, n, true);
        return;
    }
    unsafe {
        cblas_sgemm(
            ROW_MAJOR,
            NO_TRANS,
            NO_TRANS,
            m as i32,
            n as i32,
            k as i32,
            1.0,
            a.as_ptr(),
            k as i32,
            b.as_ptr(),
            n as i32,
            1.0,
            c.as_mut_ptr(),
            n as i32,
        );
    }
}

/// Like [`sgemm_accumulate`] with the same Rayon-split dispatch as [`sgemm_auto`].
#[inline]
pub fn sgemm_accumulate_auto(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    alias_check("sgemm_accumulate_auto", a, b, c, m, k, n);
    // Precision mode wins over the parallel dispatch: the f64-accum path is
    // serial (vendor `dgemm`), so route straight to it and skip `par_sgemm`.
    if f64_accum_enabled() {
        sgemm_accumulate(a, b, c, m, k, n);
        return;
    }
    // Defined below with `par_sgemm`; call via the public name once both are
    // in scope (same module — order-independent). Prefer parallel when large.
    if prefer_par_sgemm(m, k, n) {
        crate::blas::par_sgemm_accumulate(a, b, c, m, k, n);
    } else {
        sgemm_accumulate(a, b, c, m, k, n);
    }
}

/// C = A @ B^T (B transposed — useful for SDPA Q@K^T)
#[inline]
pub fn sgemm_bt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, alpha: f32) {
    alias_check("sgemm_bt", a, b, c, m, k, n);
    unsafe {
        cblas_sgemm(
            ROW_MAJOR,
            NO_TRANS,
            TRANS,
            m as i32,
            n as i32,
            k as i32,
            alpha,
            a.as_ptr(),
            k as i32,
            b.as_ptr(),
            k as i32, // B is [n, k], transposed to [k, n]
            0.0,
            c.as_mut_ptr(),
            n as i32,
        );
    }
}

/// `y = alpha * A @ x + beta * y` with `A` row-major `[n, k]` (`lda = k`).
#[inline]
pub fn sgemv_nn(a: &[f32], x: &[f32], y: &mut [f32], n: usize, k: usize, alpha: f32, beta: f32) {
    unsafe {
        cblas_sgemv(
            ROW_MAJOR,
            NO_TRANS,
            n as i32,
            k as i32,
            alpha,
            a.as_ptr(),
            k as i32,
            x.as_ptr(),
            1,
            beta,
            y.as_mut_ptr(),
            1,
        );
    }
}

/// `y = alpha * A^T @ x + beta * y` with `A` stored row-major `[n,n]`.
#[inline]
pub fn sgemv_at(a: &[f32], x: &[f32], y: &mut [f32], n: usize, alpha: f32, beta: f32) {
    unsafe {
        cblas_sgemv(
            ROW_MAJOR,
            TRANS,
            n as i32,
            n as i32,
            alpha,
            a.as_ptr(),
            n as i32,
            x.as_ptr(),
            1,
            beta,
            y.as_mut_ptr(),
            1,
        );
    }
}

/// Rank-1 update: `A += alpha * x @ y^T`, `A` row-major `[n,n]`.
#[inline]
pub fn sger(a: &mut [f32], x: &[f32], y: &[f32], n: usize, alpha: f32) {
    unsafe {
        cblas_sger(
            ROW_MAJOR,
            n as i32,
            n as i32,
            alpha,
            x.as_ptr(),
            1,
            y.as_ptr(),
            1,
            a.as_mut_ptr(),
            n as i32,
        );
    }
}

/// In-place scale: `x *= alpha`.
#[inline]
pub fn sscal(x: &mut [f32], alpha: f32) {
    if x.is_empty() {
        return;
    }
    unsafe {
        cblas_sscal(x.len() as i32, alpha, x.as_mut_ptr(), 1);
    }
}

/// C = A @ B with custom strides (for reading interleaved data).
/// lda = stride between rows of A, ldc = stride between rows of C.
#[inline]
pub fn sgemm_strided(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    lda: usize,
    ldc: usize,
) {
    alias_check("sgemm_strided", a, b, c, m, k, n);
    unsafe {
        cblas_sgemm(
            ROW_MAJOR,
            NO_TRANS,
            NO_TRANS,
            m as i32,
            n as i32,
            k as i32,
            1.0,
            a.as_ptr(),
            lda as i32,
            b.as_ptr(),
            n as i32,
            0.0,
            c.as_mut_ptr(),
            ldc as i32,
        );
    }
}

/// NEON-vectorized bias addition in-place.
#[cfg(rlx_cpu_neon)]
pub fn bias_add(data: &mut [f32], bias: &[f32], m: usize, n: usize) {
    use std::arch::aarch64::*;
    let chunks = n / 4;
    unsafe {
        for row in 0..m {
            let base = row * n;
            for c in 0..chunks {
                let off = base + c * 4;
                let v = vld1q_f32(data.as_ptr().add(off));
                let b = vld1q_f32(bias.as_ptr().add(c * 4));
                vst1q_f32(data.as_mut_ptr().add(off), vaddq_f32(v, b));
            }
            for i in (chunks * 4)..n {
                data[base + i] += bias[i];
            }
        }
    }
}

#[cfg(not(rlx_cpu_neon))]
pub fn bias_add(data: &mut [f32], bias: &[f32], m: usize, n: usize) {
    for row in 0..m {
        let base = row * n;
        for i in 0..n {
            data[base + i] += bias[i];
        }
    }
}

/// General sgemm with full control over transposition and strides.
/// C = alpha * op(A) @ op(B) + beta * C
/// op(X) = X if trans=false, X^T if trans=true
///
/// For row-major:
/// - NoTrans A: M×K with lda ≥ K
/// - Trans A:   stored K×M with lda ≥ M
/// - NoTrans B: K×N with ldb ≥ N
/// - Trans B:   stored N×K with ldb ≥ K
///
/// # Safety
/// Caller must ensure pointers are valid and output region is writable.
#[inline]
pub unsafe fn sgemm_general(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    beta: f32,
    lda: usize,
    ldb: usize,
    ldc: usize,
    trans_a: bool,
    trans_b: bool,
) {
    unsafe {
        cblas_sgemm(
            ROW_MAJOR,
            if trans_a { TRANS } else { NO_TRANS },
            if trans_b { TRANS } else { NO_TRANS },
            m as i32,
            n as i32,
            k as i32,
            alpha,
            a,
            lda as i32,
            b,
            ldb as i32,
            beta,
            c,
            ldc as i32,
        );
    }
}

/// sgemm + bias addition in one call. C = A @ B + bias (broadcast per row).
/// Auto-dispatches: NEON for tiny matrices, BLAS for everything else.
#[inline]
pub fn sgemm_bias(a: &[f32], b: &[f32], bias: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    alias_check("sgemm_bias", a, b, c, m, k, n);
    // Cost model decides: NEON when BLAS overhead dominates the compute.
    if m <= 8 && crate::cost::hw_model().prefer_neon_sgemm(m, k, n) {
        crate::kernels::neon_sgemm_bias_small(a, b, bias, c, m, k, n);
    } else if prefer_par_sgemm(m, k, n) {
        par_sgemm_bias(a, b, bias, c, m, k, n);
    } else {
        sgemm(a, b, c, m, k, n);
        bias_add(c, bias, m, n);
    }
}

/// sgemm with a generic epilogue closure (plan #1).
///
/// `C = epilogue(A @ B)`. The closure runs element-wise after the
/// matmul. Generics + `#[inline]` make the closure body monomorphize
/// per call site, so adding a new fusion type (matmul+scale, matmul+
/// clamp, matmul+gelu, etc.) is a new closure at the call site —
/// not a new `Thunk` variant + a new dispatch arm + a new boxed
/// function. Borrowed from MAX's `elementwise_lambda_fn` parameter
/// pattern on matmul; the Rust spelling is `impl Fn(f32) -> f32`.
///
/// For shapes where NEON beats BLAS, this routes through the NEON
/// path and applies the epilogue inline. Otherwise it does sgemm
/// then a single elementwise pass — still one less round-trip
/// through memory than sgemm + bias_add + activation.
#[inline]
pub fn sgemm_epilogue<E: Fn(f32) -> f32>(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    epilogue: E,
) {
    alias_check("sgemm_epilogue", a, b, c, m, k, n);
    sgemm(a, b, c, m, k, n);
    for v in c.iter_mut() {
        *v = epilogue(*v);
    }
}

/// sgemm + per-row bias + arbitrary post-activation in one call.
/// `C[i, j] = activation(A[i,:] @ B[:,j] + bias[j])`.
///
/// Mirrors `sgemm_bias` but the activation can be any closure.
/// `FusedMatMulBiasAct` could be reimplemented on top of this
/// instead of carrying its own dispatch logic.
#[inline]
pub fn sgemm_bias_epilogue<E: Fn(f32) -> f32>(
    a: &[f32],
    b: &[f32],
    bias: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    activation: E,
) {
    alias_check("sgemm_bias_epilogue", a, b, c, m, k, n);
    sgemm(a, b, c, m, k, n);
    // Fuse bias + activation in one pass over C.
    for i in 0..m {
        let row = &mut c[i * n..(i + 1) * n];
        for (j, v) in row.iter_mut().enumerate() {
            *v = activation(*v + bias[j]);
        }
    }
}

/// sgemm with auto-dispatch: NEON for tiny m, Rayon-split BLAS for
/// medium/large shapes, sequential BLAS otherwise.
///
/// `limit_inner_threads()` pins OpenBLAS/MKL/Accelerate to 1 thread so
/// Rayon owns outer parallelism. Large DiT/CNN GEMMs go through [`par_sgemm`].
#[inline]
pub fn sgemm_auto(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    alias_check("sgemm_auto", a, b, c, m, k, n);
    // `neon_sgemm_small` has a fixed `acc[8]` accumulator so m must be
    // ≤ 8. The cost model prefers NEON whenever its FLOP rate beats
    // BLAS-plus-overhead, which can fire for m up to thousands at
    // small k·n — we'd OOB on `acc[i]`. Cap explicitly.
    if m <= 8 && crate::cost::hw_model().prefer_neon_sgemm(m, k, n) {
        crate::kernels::neon_sgemm_small(a, b, c, m, k, n);
        return;
    }
    let flops = (m as u64).saturating_mul(k as u64).saturating_mul(n as u64);
    // Prefer Rayon-split single-thread BLAS. Vendor MT BLAS for these DiT
    // shapes was slower on OpenBLAS (NFE=8 ~23s vs ~15s) and sticky MT
    // oversubscribed Rayon elementwise (BinaryFull ~5×). Keep
    // `with_blas_threads` for explicit callers.
    let _ = flops;
    if prefer_par_sgemm(m, k, n) {
        par_sgemm(a, b, c, m, k, n);
    } else {
        sgemm(a, b, c, m, k, n);
    }
}

/// Enough FLOPs + a wide enough split axis to pay for Rayon hand-off. Never
/// under [`mahbot_rlx_ir::reproducible`]: the split follows the core count, and each
/// piece is a BLAS call of a different shape.
///
/// On Apple Silicon the single-call Accelerate GEMM already saturates the AMX
/// units (~1.5 TFLOP/s f32 measured on the reference host), so splitting a GEMM
/// whose operands fit the caches is hand-off cost with nothing to win: measured
/// 1.1–2.6× *slower* than the one call from (64,192,768) up to (4096,4096,4096),
/// at every width. What the split does buy is memory-level parallelism on a
/// *streaming* GEMM — a skinny `m` against a B panel far larger than the P
/// cluster's L2 (16 MiB here) — where it measured 1.3–2.0× faster, e.g.
/// (64,16384,1024) 3.7 ms → 2.5 ms. So Apple is gated on that regime; other
/// hosts keep the historical rule untouched.
#[inline]
fn prefer_par_sgemm(m: usize, k: usize, n: usize) -> bool {
    let workers = crate::pool::num_threads();
    if workers <= 1 || mahbot_rlx_ir::reproducible::reproducible() {
        return false;
    }
    let flops = (m as u64).saturating_mul(k as u64).saturating_mul(n as u64);
    if flops < 1_000_000 {
        return false;
    }
    // Split the wider output axis; need ≥8 cols/rows per worker.
    if m.max(n) < workers.saturating_mul(8) {
        return false;
    }
    if cfg!(all(target_arch = "aarch64", target_vendor = "apple")) {
        // Streaming only: a skinny `m` with a B panel that spills the P-cluster
        // caches. Parity sits at ~32 MiB of panel and the win grows with it
        // (1.3–2.0× past 64 MiB); at 16 MiB the split is marginal, and below
        // that — or at `m ≥ 256`, where the output rows are filled from cache —
        // it loses (up to 1.6×), so this gate errs wide.
        return m <= PAR_SGEMM_STREAM_MAX_M && k.saturating_mul(n) >= PAR_SGEMM_STREAM_PANEL;
    }
    true
}

/// Streaming-split gates for [`prefer_par_sgemm`] on Apple Silicon: the ask must
/// be skinny (`m`), and the B panel (`k × n`) must be large enough to spill the
/// P cluster's caches — 8 M f32 elements ≈ 32 MiB, against a 16 MiB L2.
const PAR_SGEMM_STREAM_MAX_M: usize = 128;
const PAR_SGEMM_STREAM_PANEL: usize = 8 << 20;

/// Parallel sgemm: split across Rayon workers, each calling single-threaded
/// CBLAS (see [`limit_inner_threads`]).
///
/// A wide-`m` GEMM `prefer_par_sgemm` admits is split as a 2-D tile grid (DiT
/// FFN shape); otherwise the wider output axis is split — columns when `n >= m`,
/// rows otherwise. Apple Silicon admits only the skinny-`m` streaming regime, so
/// it never reaches the grid.
pub fn par_sgemm(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    alias_check("par_sgemm", a, b, c, m, k, n);
    let workers = crate::pool::num_threads();
    if !prefer_par_sgemm(m, k, n) {
        sgemm(a, b, c, m, k, n);
        return;
    }
    let a_addr = a.as_ptr() as usize;
    let b_addr = b.as_ptr() as usize;
    let c_addr = c.as_mut_ptr() as usize;
    let flops = (m as u64).saturating_mul(k as u64).saturating_mul(n as u64);

    // 2-D tiling when both output axes are wide enough for a grid. Not reachable
    // on Apple Silicon, where `prefer_par_sgemm` admits only a skinny `m` (a
    // wide-`m` split measured slower than the single call), but live on every
    // other host — Intel Macs included.
    if m >= 256 && n >= 256 && flops >= 200_000_000 {
        let tiles_m = ((workers as f64).sqrt().round() as usize).clamp(2, 8);
        let tiles_n = (workers / tiles_m).max(2);
        let n_tiles = tiles_m * tiles_n;
        let m_chunk = m.div_ceil(tiles_m);
        let n_chunk = n.div_ceil(tiles_n);
        crate::pool::par_for(n_tiles, 1, &|off, cnt| {
            for t in off..off + cnt {
                let tm = t / tiles_n;
                let tn = t % tiles_n;
                let m0 = tm * m_chunk;
                let n0 = tn * n_chunk;
                if m0 >= m || n0 >= n {
                    continue;
                }
                let local_m = (m0 + m_chunk).min(m) - m0;
                let local_n = (n0 + n_chunk).min(n) - n0;
                unsafe {
                    cblas_sgemm(
                        101,
                        111,
                        111,
                        local_m as i32,
                        local_n as i32,
                        k as i32,
                        1.0,
                        (a_addr as *const f32).add(m0 * k),
                        k as i32,
                        (b_addr as *const f32).add(n0),
                        n as i32,
                        0.0,
                        (c_addr as *mut f32).add(m0 * n + n0),
                        n as i32,
                    );
                }
            }
        });
        return;
    }

    if n >= m {
        // Split columns of C / B.
        let chunk = n.div_ceil(workers);
        crate::pool::par_for(workers, 1, &|off, cnt| {
            for w in off..off + cnt {
                let n_start = w * chunk;
                if n_start >= n {
                    continue;
                }
                let n_end = (n_start + chunk).min(n);
                let local_n = n_end - n_start;
                unsafe {
                    cblas_sgemm(
                        101,
                        111,
                        111,
                        m as i32,
                        local_n as i32,
                        k as i32,
                        1.0,
                        a_addr as *const f32,
                        k as i32,
                        (b_addr as *const f32).add(n_start),
                        n as i32,
                        0.0,
                        (c_addr as *mut f32).add(n_start),
                        n as i32,
                    );
                }
            }
        });
    } else {
        // Split rows of C / A.
        let chunk = m.div_ceil(workers);
        crate::pool::par_for(workers, 1, &|off, cnt| {
            for w in off..off + cnt {
                let m_start = w * chunk;
                if m_start >= m {
                    continue;
                }
                let m_end = (m_start + chunk).min(m);
                let local_m = m_end - m_start;
                unsafe {
                    cblas_sgemm(
                        101,
                        111,
                        111,
                        local_m as i32,
                        n as i32,
                        k as i32,
                        1.0,
                        (a_addr as *const f32).add(m_start * k),
                        k as i32,
                        b_addr as *const f32,
                        n as i32,
                        0.0,
                        (c_addr as *mut f32).add(m_start * n),
                        n as i32,
                    );
                }
            }
        });
    }
}

/// Parallel accumulate GEMM: same split as [`par_sgemm`] but β = 1 (add into C).
pub fn par_sgemm_accumulate(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    alias_check("par_sgemm_accumulate", a, b, c, m, k, n);
    let workers = crate::pool::num_threads();
    if !prefer_par_sgemm(m, k, n) {
        sgemm_accumulate(a, b, c, m, k, n);
        return;
    }
    let a_addr = a.as_ptr() as usize;
    let b_addr = b.as_ptr() as usize;
    let c_addr = c.as_mut_ptr() as usize;
    let flops = (m as u64).saturating_mul(k as u64).saturating_mul(n as u64);

    if m >= 256 && n >= 256 && flops >= 200_000_000 {
        let tiles_m = ((workers as f64).sqrt().round() as usize).clamp(2, 8);
        let tiles_n = (workers / tiles_m).max(2);
        let n_tiles = tiles_m * tiles_n;
        let m_chunk = m.div_ceil(tiles_m);
        let n_chunk = n.div_ceil(tiles_n);
        crate::pool::par_for(n_tiles, 1, &|off, cnt| {
            for t in off..off + cnt {
                let tm = t / tiles_n;
                let tn = t % tiles_n;
                let m0 = tm * m_chunk;
                let n0 = tn * n_chunk;
                if m0 >= m || n0 >= n {
                    continue;
                }
                let local_m = (m0 + m_chunk).min(m) - m0;
                let local_n = (n0 + n_chunk).min(n) - n0;
                unsafe {
                    cblas_sgemm(
                        101,
                        111,
                        111,
                        local_m as i32,
                        local_n as i32,
                        k as i32,
                        1.0,
                        (a_addr as *const f32).add(m0 * k),
                        k as i32,
                        (b_addr as *const f32).add(n0),
                        n as i32,
                        1.0,
                        (c_addr as *mut f32).add(m0 * n + n0),
                        n as i32,
                    );
                }
            }
        });
        return;
    }

    if n >= m {
        let chunk = n.div_ceil(workers);
        crate::pool::par_for(workers, 1, &|off, cnt| {
            for w in off..off + cnt {
                let n_start = w * chunk;
                if n_start >= n {
                    continue;
                }
                let n_end = (n_start + chunk).min(n);
                let local_n = n_end - n_start;
                unsafe {
                    cblas_sgemm(
                        101,
                        111,
                        111,
                        m as i32,
                        local_n as i32,
                        k as i32,
                        1.0,
                        a_addr as *const f32,
                        k as i32,
                        (b_addr as *const f32).add(n_start),
                        n as i32,
                        1.0,
                        (c_addr as *mut f32).add(n_start),
                        n as i32,
                    );
                }
            }
        });
    } else {
        let chunk = m.div_ceil(workers);
        crate::pool::par_for(workers, 1, &|off, cnt| {
            for w in off..off + cnt {
                let m_start = w * chunk;
                if m_start >= m {
                    continue;
                }
                let m_end = (m_start + chunk).min(m);
                let local_m = m_end - m_start;
                unsafe {
                    cblas_sgemm(
                        101,
                        111,
                        111,
                        local_m as i32,
                        n as i32,
                        k as i32,
                        1.0,
                        (a_addr as *const f32).add(m_start * k),
                        k as i32,
                        b_addr as *const f32,
                        n as i32,
                        1.0,
                        (c_addr as *mut f32).add(m_start * n),
                        n as i32,
                    );
                }
            }
        });
    }
}

/// Parallelized sgemm + bias: splits across the wider of m/n via Rayon,
/// each slice using single-threaded CBLAS ([`limit_inner_threads`]).
///
/// For each worker thread: computes a row or column slice of C.
pub fn par_sgemm_bias(
    a: &[f32],
    b: &[f32],
    bias: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    alias_check("par_sgemm_bias", a, b, c, m, k, n);
    let workers = crate::pool::num_threads();
    if !prefer_par_sgemm(m, k, n) {
        sgemm_bias(a, b, bias, c, m, k, n);
        return;
    }

    let a_addr = a.as_ptr() as usize;
    let b_addr = b.as_ptr() as usize;
    let bias_addr = bias.as_ptr() as usize;
    let c_addr = c.as_mut_ptr() as usize;

    if n >= m {
        let chunk = n.div_ceil(workers);
        crate::pool::par_for(workers, 1, &|off, cnt| {
            for w in off..off + cnt {
                let n_start = w * chunk;
                if n_start >= n {
                    continue;
                }
                let n_end = (n_start + chunk).min(n);
                let local_n = n_end - n_start;
                unsafe {
                    cblas_sgemm(
                        101,
                        111,
                        111,
                        m as i32,
                        local_n as i32,
                        k as i32,
                        1.0,
                        a_addr as *const f32,
                        k as i32,
                        (b_addr as *const f32).add(n_start),
                        n as i32,
                        0.0,
                        (c_addr as *mut f32).add(n_start),
                        n as i32,
                    );
                    let local_bias =
                        std::slice::from_raw_parts((bias_addr as *const f32).add(n_start), local_n);
                    let local_c =
                        std::slice::from_raw_parts_mut((c_addr as *mut f32).add(n_start), m * n);
                    for row in 0..m {
                        let base = row * n;
                        for i in 0..local_n {
                            local_c[base + i] += local_bias[i];
                        }
                    }
                }
            }
        });
    } else {
        let chunk = m.div_ceil(workers);
        crate::pool::par_for(workers, 1, &|off, cnt| {
            for w in off..off + cnt {
                let m_start = w * chunk;
                if m_start >= m {
                    continue;
                }
                let m_end = (m_start + chunk).min(m);
                let local_m = m_end - m_start;
                unsafe {
                    cblas_sgemm(
                        101,
                        111,
                        111,
                        local_m as i32,
                        n as i32,
                        k as i32,
                        1.0,
                        (a_addr as *const f32).add(m_start * k),
                        k as i32,
                        b_addr as *const f32,
                        n as i32,
                        0.0,
                        (c_addr as *mut f32).add(m_start * n),
                        n as i32,
                    );
                    let bias_sl = std::slice::from_raw_parts(bias_addr as *const f32, n);
                    let local_c = std::slice::from_raw_parts_mut(
                        (c_addr as *mut f32).add(m_start * n),
                        local_m * n,
                    );
                    for row in 0..local_m {
                        let base = row * n;
                        for i in 0..n {
                            local_c[base + i] += bias_sl[i];
                        }
                    }
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sgemm_identity() {
        // A = [[1,0],[0,1]], B = [[3,4],[5,6]]
        let a = [1.0, 0.0, 0.0, 1.0f32];
        let b = [3.0, 4.0, 5.0, 6.0f32];
        let mut c = [0.0f32; 4];
        sgemm(&a, &b, &mut c, 2, 2, 2);
        assert_eq!(c, [3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn sgemm_rectangular() {
        // [2,3] @ [3,2] = [2,2]
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0f32]; // [2,3]
        let b = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0f32]; // [3,2]
        let mut c = [0.0f32; 4];
        sgemm(&a, &b, &mut c, 2, 3, 2);
        // [1*1+2*0+3*1, 1*0+2*1+3*0] = [4, 2]
        // [4*1+5*0+6*1, 4*0+5*1+6*0] = [10, 5]
        assert_eq!(c, [4.0, 2.0, 10.0, 5.0]);
    }

    #[test]
    fn sgemm_bias_test() {
        let a = [1.0, 0.0, 0.0, 1.0f32]; // identity [2,2]
        let b = [3.0, 4.0, 5.0, 6.0f32]; // [2,2]
        let bias = [10.0, 20.0f32]; // [2]
        let mut c = [0.0f32; 4];
        sgemm_bias(&a, &b, &bias, &mut c, 2, 2, 2);
        assert_eq!(c, [13.0, 24.0, 15.0, 26.0]);
    }

    #[test]
    fn dgemm_identity() {
        let a = [1.0, 0.0, 0.0, 1.0f64];
        let b = [3.0, 4.0, 5.0, 6.0f64];
        let mut c = [0.0f64; 4];
        dgemm(&a, &b, &mut c, 2, 2, 2);
        assert_eq!(c, [3.0, 4.0, 5.0, 6.0]);
    }

    /// `RLX_CPU_MATMUL_F64_ACCUM` precise path (#6): the f64-accumulating GEMM
    /// must reproduce an independent f64 reference bit-exactly after narrowing.
    #[test]
    fn dgemm_f32_precise_matches_f64_reference() {
        // A few shapes incl. a long K (where f32 accumulation drifts most).
        for &(m, k, n) in &[(2usize, 3usize, 4usize), (3, 512, 2), (1, 4096, 1)] {
            let mut s: u32 = 0x1234_5678 ^ (k as u32);
            let mut rng = || {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32) - 0.5
            };
            let a: Vec<f32> = (0..m * k).map(|_| rng()).collect();
            let b: Vec<f32> = (0..k * n).map(|_| rng()).collect();
            // Independent f64 oracle, narrowed to f32.
            let mut want = vec![0f32; m * n];
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0f64;
                    for p in 0..k {
                        acc += a[i * k + p] as f64 * b[p * n + j] as f64;
                    }
                    want[i * n + j] = acc as f32;
                }
            }
            let mut got = vec![0f32; m * n];
            dgemm_f32_precise(&a, &b, &mut got, m, k, n, false);
            assert_eq!(got, want, "precise GEMM != f64 oracle at ({m},{k},{n})");
        }
    }

    /// Catastrophic cancellation: the true result (1.0) is representable in f32
    /// but a left-to-right f32 partial sum annihilates it (`2^24 + 1 - 2^24`).
    /// The f64-accum path recovers it; this is the precision the knob buys.
    #[test]
    fn dgemm_f32_precise_survives_cancellation() {
        let big = 16_777_216.0f32; // 2^24, where f32 ULP == 2
        let a = [big, 1.0, -big]; // [1, 3]
        let b = [1.0f32, 1.0, 1.0]; // [3, 1]
        let mut c = [0.0f32];
        dgemm_f32_precise(&a, &b, &mut c, 1, 3, 1, false);
        assert_eq!(c[0], 1.0, "f64 accumulation should recover the exact 1.0");
        // Accumulate mode folds an existing C in at f64 precision too.
        let mut c2 = [10.0f32];
        dgemm_f32_precise(&a, &b, &mut c2, 1, 3, 1, true);
        assert_eq!(c2[0], 11.0);
    }

    #[test]
    fn sgemm_bt_test() {
        // Q@K^T: Q=[2,3], K=[2,3], result=[2,2]
        let q = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0f32]; // [2,3]
        let k = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0f32]; // [2,3]
        let mut scores = [0.0f32; 4];
        sgemm_bt(&q, &k, &mut scores, 2, 3, 2, 1.0);
        // Q@K^T = [[1,0],[0,1]] (dot products of rows)
        assert_eq!(scores, [1.0, 0.0, 0.0, 1.0]);
    }

    /// Plan #1: epilogue closure runs after the matmul. Identity
    /// closure must match plain sgemm; relu closure must match the
    /// hand-fused reference.
    #[test]
    fn sgemm_epilogue_matches_post_pass() {
        let a = [1.0f32, -2.0, 3.0, -4.0]; // [2, 2]
        let b = [1.0f32, 0.0, 0.0, 1.0]; // [2, 2]  (identity)
        let mut c1 = [0f32; 4];
        let mut c2 = [0f32; 4];
        // identity epilogue == plain sgemm
        sgemm(&a, &b, &mut c1, 2, 2, 2);
        sgemm_epilogue(&a, &b, &mut c2, 2, 2, 2, |x| x);
        assert_eq!(c1, c2);

        // relu epilogue zeros negative outputs
        let mut c3 = [0f32; 4];
        sgemm_epilogue(&a, &b, &mut c3, 2, 2, 2, |x| x.max(0.0));
        assert_eq!(c3, [1.0, 0.0, 3.0, 0.0]);
    }

    #[test]
    fn sgemm_bias_epilogue_matches_reference() {
        let a = [1.0f32, 2.0, 3.0, 4.0]; // [2, 2]
        let b = [1.0f32, 0.0, 0.0, 1.0]; // [2, 2]
        let bias = [10.0f32, 100.0];
        // Reference: A@B + bias, then activation
        // A@B = [[1, 2], [3, 4]]; +bias = [[11, 102], [13, 104]]; relu = same
        let mut c = [0f32; 4];
        sgemm_bias_epilogue(&a, &b, &bias, &mut c, 2, 2, 2, |x| x.max(0.0));
        assert_eq!(c, [11.0, 102.0, 13.0, 104.0]);
    }
}

/// bf16 bit-pattern → f32 (bf16 is the high 16 bits of an f32).
/// (Only the non-aarch64 SAXPY fallback uses this scalar form; NEON inlines it.)
#[inline]
#[allow(dead_code)]
fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// GEMM `C[m,n] = A[m,k] · Bᵀ` with a **B-transposed BF16** right-hand: `B` is
/// `[N, K]` row-major (each output row `n` is a CONTIGUOUS `K`-vector — the raw HF
/// `[vocab, hidden]` LM-head layout, so no transpose on load). `A`/`C` are f32.
/// Dequants `B` on the fly (f32 accumulate), reading HALF the weight bytes of an
/// f32 GEMM. Parallel over outputs `n`; each is an independent dot product
/// `C[m,n] = Σ_k A[m,k]·bf16(B[n,k])` — `A` stays hot in cache, `B[n,:]` streams.
/// The inner dot uses a 4-lane manual accumulator so the compiler can vectorize
/// the FMA (the bf16→f32 widen is a single shift). Precision-approximate (bf16
/// weights), NOT bit-exact to an f32 head.
/// `acc[nn] += scale · bf16(b[nn])` over a contiguous BF16 row — the SAXPY inner of
/// [`sgemm_bf16_rhs`]. NEON on aarch64: widen 8 `u16→u32`, shift left 16 (bf16 IS
/// the high half of an f32), FMA into the accumulator, so the dequant vectorizes.
#[inline]
fn saxpy_bf16(scale: f32, b: &[u16], acc: &mut [f32]) {
    #[cfg(rlx_cpu_neon)]
    unsafe {
        use std::arch::aarch64::*;
        let n = acc.len();
        let sv = vdupq_n_f32(scale);
        let mut nn = 0;
        while nn + 8 <= n {
            let bh = vld1q_u16(b.as_ptr().add(nn));
            let lo = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(bh))));
            let hi = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_high_u16(bh)));
            let a0 = vld1q_f32(acc.as_ptr().add(nn));
            let a1 = vld1q_f32(acc.as_ptr().add(nn + 4));
            vst1q_f32(acc.as_mut_ptr().add(nn), vfmaq_f32(a0, sv, lo));
            vst1q_f32(acc.as_mut_ptr().add(nn + 4), vfmaq_f32(a1, sv, hi));
            nn += 8;
        }
        while nn < n {
            acc[nn] += scale * f32::from_bits((b[nn] as u32) << 16);
            nn += 1;
        }
    }
    #[cfg(not(rlx_cpu_neon))]
    for (v, &bw) in acc.iter_mut().zip(b) {
        *v += scale * bf16_bits_to_f32(bw);
    }
}

/// GEMM `C[m,n] = A[m,k] · B[k,n]` with a **BF16** right-hand `B` in the standard
/// `[K, N]` (row-major) layout — the SAME tensor every backend's native matmul
/// consumes, so this is portable (not a CPU-only transposed reinterpret). `A`/`C`
/// are f32; `B` is dequant-on-the-fly (f32 accumulate), reading HALF the weight
/// bytes of an f32 GEMM. For the head GEMV (`m==1`) it splits `K` across threads —
/// each streams a CONTIGUOUS `B` slab (rows `k0..k1`) as a NEON SAXPY into a private
/// `[N]` partial, then reduces. NOTE: on Apple the f32 path runs on the AMX
/// coprocessor (Accelerate) and still wins; this helps non-AMX CPUs + is the
/// reference the GPU/ANE backends' native BF16 matmuls match. Precision-approximate.
/// Rows from which a half-weight GEMM widens `B` once and calls [`sgemm`]
/// instead of a SAXPY sweep per row. The sweep re-reads and re-converts all of
/// `B` for every row — a 200-token prefill read each weight 200 times, 8.5x
/// slower end to end than f32 weights on d1-3B. Below this, decode-shaped
/// calls keep the sweep (no widen pass, half the bytes read).
const HALF_RHS_WIDEN_MIN_M: usize = 4;

thread_local! {
    /// Reused f32 copy of the widened weight (one weight at a time, per thread).
    static HALF_RHS_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `C = A · widen(B)` through BLAS, `B` widened once into a thread-local
/// scratch. Exact: widening bf16 / f16 to f32 loses nothing, so this equals an
/// f32 GEMM over the same rounded weights.
fn sgemm_half_rhs_widened(
    a: &[f32],
    b: &[u16],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    widen: fn(u16) -> f32,
) {
    use rayon::prelude::*;
    HALF_RHS_SCRATCH.with(|cell| {
        let mut w = cell.borrow_mut();
        w.clear();
        w.resize(k * n, 0.0);
        w.par_chunks_mut(64 * 1024)
            .zip(b[..k * n].par_chunks(64 * 1024))
            .for_each(|(dst, src)| {
                for (d, &x) in dst.iter_mut().zip(src) {
                    *d = widen(x);
                }
            });
        sgemm(a, &w, c, m, k, n);
    });
}

/// Runs inline when the pool width is 1 (no usable pool — see [`crate::pool`]).
pub fn sgemm_bf16_rhs(a: &[f32], b: &[u16], c: &mut [f32], m: usize, k: usize, n: usize) {
    use rayon::prelude::*;
    if m >= HALF_RHS_WIDEN_MIN_M {
        sgemm_half_rhs_widened(a, b, c, m, k, n, |x| f32::from_bits((x as u32) << 16));
        return;
    }
    let threads = crate::pool::num_threads();
    if m == 1 && threads > 1 {
        let kchunk = k.div_ceil(threads).max(1);
        let partials: Vec<Vec<f32>> = (0..threads)
            .into_par_iter()
            .map(|t| {
                let (k0, k1) = ((t * kchunk).min(k), ((t + 1) * kchunk).min(k));
                let mut acc = vec![0f32; n];
                for kk in k0..k1 {
                    saxpy_bf16(a[kk], &b[kk * n..kk * n + n], &mut acc);
                }
                acc
            })
            .collect();
        c.par_iter_mut().enumerate().for_each(|(j, cj)| {
            *cj = partials.iter().map(|p| p[j]).sum();
        });
        return;
    }
    // One output row from `A`'s scalar and `B`'s row — the `m == 1` shape is a
    // single chunk. Width 1 means no usable pool (a foreign `build_global`
    // failure leaves Rayon's registry unset, where every Rayon call panics), so
    // the same rows run inline, as [`crate::pool::par_for`] does.
    let row = |i: usize, crow: &mut [f32]| {
        crow.iter_mut().for_each(|v| *v = 0.0);
        for kk in 0..k {
            saxpy_bf16(a[i * k + kk], &b[kk * n..kk * n + n], crow);
        }
    };
    if threads > 1 {
        c.par_chunks_mut(n)
            .enumerate()
            .for_each(|(i, crow)| row(i, crow));
    } else {
        c.chunks_mut(n)
            .enumerate()
            .for_each(|(i, crow)| row(i, crow));
    }
}

/// `acc[nn] += scale · f16(b[nn])` over a contiguous IEEE-half row — the SAXPY
/// inner of [`sgemm_f16_rhs`]. f16→f32 widen accumulates in f32 (exact promotion).
#[inline]
fn saxpy_f16(scale: f32, b: &[u16], acc: &mut [f32]) {
    for (v, &bw) in acc.iter_mut().zip(b) {
        *v += scale * half::f16::from_bits(bw).to_f32();
    }
}

/// GEMM `C[m,n] = A[m,k](f32) · B[k,n](F16)`, the IEEE-half twin of
/// [`sgemm_bf16_rhs`]. `B` is a `k*n` `u16` (f16-bit) buffer in the standard
/// `[K, N]` row-major layout every backend's native matmul consumes; `A`/`C` are
/// f32; `B` is dequant-on-the-fly with f32 accumulate (so bit-parity with an f32
/// GEMM over the same f16-valued weights). Fixes generic `Op::MatMul` reading an
/// F16 weight as f32 garbage (there was only a BF16 path before).
/// Runs inline when the pool width is 1 (no usable pool — see [`crate::pool`]).
pub fn sgemm_f16_rhs(a: &[f32], b: &[u16], c: &mut [f32], m: usize, k: usize, n: usize) {
    use rayon::prelude::*;
    if m >= HALF_RHS_WIDEN_MIN_M {
        sgemm_half_rhs_widened(a, b, c, m, k, n, |x| half::f16::from_bits(x).to_f32());
        return;
    }
    let threads = crate::pool::num_threads();
    if m == 1 && threads > 1 {
        let kchunk = k.div_ceil(threads).max(1);
        let partials: Vec<Vec<f32>> = (0..threads)
            .into_par_iter()
            .map(|t| {
                let (k0, k1) = ((t * kchunk).min(k), ((t + 1) * kchunk).min(k));
                let mut acc = vec![0f32; n];
                for kk in k0..k1 {
                    saxpy_f16(a[kk], &b[kk * n..kk * n + n], &mut acc);
                }
                acc
            })
            .collect();
        c.par_iter_mut().enumerate().for_each(|(j, cj)| {
            *cj = partials.iter().map(|p| p[j]).sum();
        });
        return;
    }
    // See [`sgemm_bf16_rhs`]: one row per chunk, inline at width 1.
    let row = |i: usize, crow: &mut [f32]| {
        crow.iter_mut().for_each(|v| *v = 0.0);
        for kk in 0..k {
            saxpy_f16(a[i * k + kk], &b[kk * n..kk * n + n], crow);
        }
    };
    if threads > 1 {
        c.par_chunks_mut(n)
            .enumerate()
            .for_each(|(i, crow)| row(i, crow));
    } else {
        c.chunks_mut(n)
            .enumerate()
            .for_each(|(i, crow)| row(i, crow));
    }
}

#[cfg(test)]
mod bf16_gemm_tests {
    use super::*;
    #[test]
    fn sgemm_bf16_rhs_matches_f32_rounded() {
        // B is [K, N] (standard): out[i,j] = Σ_k a[i,k]·bf16(b[k,j]).
        for &(m, k, n) in &[(1usize, 128usize, 64usize), (3, 96, 40), (8, 96, 40)] {
            let a: Vec<f32> = (0..m * k)
                .map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.1)
                .collect();
            let bf: Vec<f32> = (0..k * n)
                .map(|i| ((i * 5 % 11) as f32 - 5.0) * 0.1)
                .collect();
            let b16: Vec<u16> = bf.iter().map(|&x| (x.to_bits() >> 16) as u16).collect();
            let brnd: Vec<f32> = b16
                .iter()
                .map(|&w| f32::from_bits((w as u32) << 16))
                .collect();
            let mut cref = vec![0f32; m * n];
            sgemm(&a, &brnd, &mut cref, m, k, n);
            let mut cbf = vec![0f32; m * n];
            sgemm_bf16_rhs(&a, &b16, &mut cbf, m, k, n);
            let worst = cref
                .iter()
                .zip(&cbf)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f32::max);
            assert!(worst < 1e-4, "bf16 gemm ({m}x{k}x{n}) mismatch {worst:.2e}");
        }
    }
}

#[cfg(test)]
mod bf16_bench {
    use super::*;
    use std::time::Instant;
    #[test]
    #[ignore = "benchmark; run with --ignored --nocapture"]
    fn bench_head_bf16_vs_f32() {
        let (m, k, n) = (1usize, 7168usize, 163840usize); // real LM-head GEMV
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.01)
            .collect();
        let bf: Vec<f32> = (0..k * n)
            .map(|i| ((i % 101) as f32 - 50.0) * 0.01)
            .collect();
        let b16: Vec<u16> = bf.iter().map(|&x| (x.to_bits() >> 16) as u16).collect(); // [K,N]
        let bf32_kn: Vec<f32> = b16
            .iter()
            .map(|&w| f32::from_bits((w as u32) << 16))
            .collect();
        let mut c = vec![0f32; m * n];
        for _ in 0..2 {
            sgemm(&a, &bf32_kn, &mut c, m, k, n);
        } // warm
        let t = Instant::now();
        for _ in 0..5 {
            sgemm(&a, &bf32_kn, &mut c, m, k, n);
        }
        let f32_ms = t.elapsed().as_secs_f64() * 1000.0 / 5.0;
        for _ in 0..2 {
            sgemm_bf16_rhs(&a, &b16, &mut c, m, k, n);
        }
        let t = Instant::now();
        for _ in 0..5 {
            sgemm_bf16_rhs(&a, &b16, &mut c, m, k, n);
        }
        let bf16_ms = t.elapsed().as_secs_f64() * 1000.0 / 5.0;
        eprintln!(
            "HEAD GEMV [1,{k}]x[{k},{n}]: cblas-f32 {f32_ms:.1}ms  bf16-neon {bf16_ms:.1}ms  ({:.2}x)",
            f32_ms / bf16_ms
        );
    }
}

#[cfg(test)]
mod linalg_fallback_tests {
    use super::*;

    /// The no-BLAS `sgemm` fast path (i→p→j) must agree with a naive `ijk`
    /// reference on a non-trivial shape with non-unit `alpha`/`beta`, and
    /// (when `rlx_cpu_blas` is unset) be markedly faster. Correctness
    /// runs always; the timing print is informational.
    #[test]
    fn sgemm_fallback_ikj_matches_and_timing() {
        let (m, k, n) = (96usize, 128usize, 112usize);
        let mut s: u32 = 0x9e37_79b9;
        let mut rng = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32) - 0.5
        };
        let a: Vec<f32> = (0..m * k).map(|_| rng()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rng()).collect();
        // Naive ijk reference: C = A·B.
        let mut want = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0f32;
                for p in 0..k {
                    acc += a[i * k + p] * b[p * n + j];
                }
                want[i * n + j] = acc;
            }
        }
        let mut got = vec![0f32; m * n];
        sgemm(&a, &b, &mut got, m, k, n);
        // Same math, possibly a different summation order → allow a small
        // relative slack rather than bit-exactness.
        for idx in 0..m * n {
            let tol = 1e-4 * (1.0 + want[idx].abs());
            assert!(
                (got[idx] - want[idx]).abs() <= tol,
                "sgemm[{idx}]={} want {}",
                got[idx],
                want[idx]
            );
        }

        // Informational A/B (only meaningful in a no-BLAS build; on a
        // vendor-BLAS build `sgemm` dispatches to Accelerate/OpenBLAS/MKL).
        // Times the fast `sgemm` fallback vs the naive p-innermost loop on
        // the same shape so the reorder's win is visible directly.
        use std::time::Instant;
        let (bm, bk, bn) = (256usize, 256usize, 256usize);
        let ba: Vec<f32> = (0..bm * bk).map(|_| rng()).collect();
        let bb: Vec<f32> = (0..bk * bn).map(|_| rng()).collect();
        let mut bc = vec![0f32; bm * bn];
        let flop = 2.0 * bm as f64 * bk as f64 * bn as f64;
        let naive = |a: &[f32], b: &[f32], c: &mut [f32]| {
            for i in 0..bm {
                for j in 0..bn {
                    let mut acc = 0f32;
                    for p in 0..bk {
                        acc += a[i * bk + p] * b[p * bn + j];
                    }
                    c[i * bn + j] = acc;
                }
            }
        };
        for _ in 0..2 {
            sgemm(&ba, &bb, &mut bc, bm, bk, bn);
            naive(&ba, &bb, &mut bc);
        }
        let iters = 20;
        let tf = Instant::now();
        for _ in 0..iters {
            sgemm(&ba, &bb, &mut bc, bm, bk, bn);
        }
        let fast_ms = tf.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let tn = Instant::now();
        for _ in 0..iters {
            naive(&ba, &bb, &mut bc);
        }
        let naive_ms = tn.elapsed().as_secs_f64() * 1e3 / iters as f64;
        eprintln!(
            "SGEMM [{bm}x{bk}x{bn}]: fast {fast_ms:.2}ms ({:.2} GFLOP/s)  naive-ijk {naive_ms:.2}ms ({:.2} GFLOP/s)  speedup {:.1}x",
            flop / (fast_ms * 1e-3) / 1e9,
            flop / (naive_ms * 1e-3) / 1e9,
            naive_ms / fast_ms
        );
    }
}

/// Widen a packed half buffer (`u16` bits, BF16 or IEEE-F16) to f32.
///
/// A half tensor is stored packed at 2 B/elem in some arena slots and widened
/// to 4 B in others; every f32 kernel that reads such a slot must go through
/// this, or it reinterprets two halves as one f32 (silent NaN/garbage).
pub fn widen_half_vec(src: &[u16], bf16: bool) -> Vec<f32> {
    if bf16 {
        src.iter()
            .map(|&w| f32::from_bits((w as u32) << 16))
            .collect()
    } else {
        src.iter()
            .map(|&w| half::f16::from_bits(w).to_f32())
            .collect()
    }
}

/// Round f32 back into a packed half buffer — inverse of [`widen_half_vec`].
pub fn round_half_into(src: &[f32], dst: &mut [u16], bf16: bool) {
    if bf16 {
        for (d, &v) in dst.iter_mut().zip(src) {
            // round-to-nearest-even on the truncated mantissa, matching the
            // Cast lowering (plain truncation drifts on long accumulations).
            let bits = v.to_bits();
            let round = ((bits >> 16) & 1) + 0x7fff;
            *d = ((bits.wrapping_add(round)) >> 16) as u16;
        }
    } else {
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = half::f16::from_f32(v).to_bits();
        }
    }
}

/// The no-BLAS `cblas_sgemm`'s transposed path packs op(B) for a contiguous
/// inner loop; it must stay bit-identical to the scalar loop it replaced.
#[cfg(all(test, not(rlx_cpu_blas)))]
mod fallback_gemm_tests {
    use super::*;

    /// The scalar loop the packed path replaced, verbatim in its arithmetic.
    #[allow(clippy::too_many_arguments)]
    fn scalar_ref(
        ta: bool,
        tb: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
        beta: f32,
        c: &mut [f32],
        ldc: usize,
    ) {
        for i in 0..m {
            for j in 0..n {
                let mut acc: f32 = 0.0;
                for p in 0..k {
                    let av = if ta { a[p * lda + i] } else { a[i * lda + p] };
                    let bv = if tb { b[j * ldb + p] } else { b[p * ldb + j] };
                    acc += av * bv;
                }
                let cv = &mut c[i * ldc + j];
                *cv = if beta == 0.0 {
                    alpha * acc
                } else {
                    alpha * acc + beta * *cv
                };
            }
        }
    }

    #[test]
    fn transposed_fallback_matches_the_scalar_loop_bit_for_bit() {
        let mut x = 0x2545_f491u32;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let mut cases = 0;
        for &(m, n, k) in &[
            (1, 1, 1),
            (3, 5, 7),
            (8, 33, 17),
            (16, 129, 64),
            (5, 2, 300),
        ] {
            for (ta, tb) in [(true, false), (false, true), (true, true)] {
                for &(alpha, beta) in &[(1.0f32, 0.0f32), (1.0, 1.0), (0.5, -2.0), (1.0, 0.0)] {
                    let (lda, ldb, ldc) = (
                        if ta { m + 1 } else { k + 2 },
                        if tb { k + 3 } else { n + 1 },
                        n + 2,
                    );
                    let a: Vec<f32> = (0..(if ta { k } else { m }) * lda).map(|_| rnd()).collect();
                    let b: Vec<f32> = (0..(if tb { n } else { k }) * ldb).map(|_| rnd()).collect();
                    // beta == 0 must not read C: seed it with NaN
                    let c0: Vec<f32> = (0..m * ldc)
                        .map(|_| if beta == 0.0 { f32::NAN } else { rnd() })
                        .collect();
                    let (mut want, mut got) = (c0.clone(), c0.clone());
                    scalar_ref(
                        ta, tb, m, n, k, alpha, &a, lda, &b, ldb, beta, &mut want, ldc,
                    );
                    unsafe {
                        cblas_sgemm(
                            ROW_MAJOR,
                            if ta { TRANS } else { NO_TRANS },
                            if tb { TRANS } else { NO_TRANS },
                            m as i32,
                            n as i32,
                            k as i32,
                            alpha,
                            a.as_ptr(),
                            lda as i32,
                            b.as_ptr(),
                            ldb as i32,
                            beta,
                            got.as_mut_ptr(),
                            ldc as i32,
                        )
                    };
                    for i in 0..m {
                        for j in 0..n {
                            let (w, g) = (want[i * ldc + j], got[i * ldc + j]);
                            assert_eq!(
                                w.to_bits(),
                                g.to_bits(),
                                "m{m} n{n} k{k} ta{ta} tb{tb} a{alpha} b{beta} [{i},{j}]: {w} vs {g}"
                            );
                        }
                    }
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 60);
    }
}
