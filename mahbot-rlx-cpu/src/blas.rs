// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Direct BLAS FFI — zero abstraction overhead.
//!
//! Row-major throughout, and `sgemm_bt` takes its right-hand side as `[n, k]` (the `Q·Kᵀ` convention).

/// Which CBLAS vendor is linked into this build, if any.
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

/// Whether a vendor library (BLAS or Accelerate vForce) may serve a call: none is linked in this
/// build, a portable run keeps its arithmetic, the x86-64 baseline cap cannot be promised by a
/// vendor library, and `RLX_CPU_VENDOR_BLAS=0` takes the vendor library out of the way altogether.
#[inline]
pub fn vendor_blas_allowed() -> bool {
    cfg!(rlx_cpu_blas)
        && !crate::config::portable()
        && mahbot_rlx_ir::env::flag_or("RLX_CPU_VENDOR_BLAS", true)
        && !mahbot_rlx_ir::cpu_features::capped_baseline()
}

// Each vendor CBLAS entry point, as a function of the same name that takes the portable fallback
// (`fb_*`) whenever [`vendor_blas_allowed`] is false, so the call sites are the same with and without
// a vendor BLAS linked.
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
    if vendor_blas_allowed() {
        unsafe { vendor_cblas_sgemv(order, trans, m, n, alpha, a, lda, x, incx, beta, y, incy) }
    } else {
        unsafe { fb_cblas_sgemv(order, trans, m, n, alpha, a, lda, x, incx, beta, y, incy) }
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
    if vendor_blas_allowed() {
        unsafe { vendor_cblas_sger(order, m, n, alpha, x, incx, y, incy, a, lda) }
    } else {
        unsafe { fb_cblas_sger(order, m, n, alpha, x, incx, y, incy, a, lda) }
    }
}

#[cfg(rlx_cpu_blas)]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn cblas_sscal(n: i32, alpha: f32, x: *mut f32, incx: i32) {
    if vendor_blas_allowed() {
        unsafe { vendor_cblas_sscal(n, alpha, x, incx) }
    } else {
        unsafe { fb_cblas_sscal(n, alpha, x, incx) }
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
    if vendor_blas_allowed() {
        unsafe {
            vendor_cblas_dgemm(
                order, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
            )
        }
    } else {
        unsafe {
            fb_cblas_dgemm(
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

/// Empty-dim-guarded wrapper over vendor `cblas_sgemm`.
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
    if !vendor_blas_allowed() {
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
pub fn set_blas_num_threads(n: i32) {
    let n = n.max(1);
    use std::sync::atomic::{AtomicI32, Ordering};
    // Sentinel `0` (not a valid thread count) so the *first* pin actually calls into the vendor BLAS.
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

/// Ensure BLAS is at `n` threads (idempotent).
#[inline]
pub fn ensure_blas_threads(n: i32) {
    set_blas_num_threads(n);
}

/// Run `f` with a temporary BLAS thread count, then restore to 1.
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
    // Row-major fallback. _order is ignored — every call site in this file passes ROW_MAJOR (101).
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

    #[cfg(rlx_cpu_x86)]
    if crate::simd::sse41() {
        // SAFETY: the pointers cover the strided extents, as for `sgemm_loops`.
        if unsafe {
            sgemm_x86(
                m, n, k, alpha, a, lda, trans_a, b, ldb, trans_b, beta, c, ldc,
            )
        } {
            return;
        }
    }

    #[allow(unreachable_code)]
    unsafe {
        sgemm_loops(
            m, n, k, alpha, a, lda, trans_a, b, ldb, trans_b, beta, c, ldc,
        )
    };
}

/// `cblas_sgemm` under `portable`: every element of C is the in-order fused-multiply-add chain.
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
    if crate::simd::fma() {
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
#[target_feature(enable = "fma")]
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

/// The portable loops behind the `cblas_sgemm` fallback (and the reference the fused chain is
/// tested against).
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
    // Fast path: the common NoTrans×NoTrans case, reordered i→p→j so the inner j-loop is unit-stride in
    // both B and C.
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

    // `Aᵀ·B`: the scalar loop below walks both A and B with a stride in its `p`-innermost loop.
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
            // CBLAS: `beta == 0` means C is not read, so stale NaN/Inf in a reused arena slot must not leak
            // through `0 * NaN`.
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
            // CBLAS: `beta == 0` means C is not read, so stale NaN/Inf in a reused arena slot must not leak
            // through `0 * NaN`.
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

// ── x86 vector SGEMM (no vendor BLAS) ──────────────────────────────────

#[cfg(rlx_cpu_x86)]
mod x86_gemm {
    use crate::simd::{x86_ops_avx, x86_ops_avx_fma, x86_ops_sse};

    thread_local! {
        /// The calling thread's packed-B panel scratch, reused across SGEMM calls instead of
        /// reallocating on every stripe; [`release`] drops an oversized one after the call.
        static SCRATCH: std::cell::UnsafeCell<Vec<f32>> =
            const { std::cell::UnsafeCell::new(Vec::new()) };
    }

    /// Scratch above this many floats (256 KiB) is released after the call instead of staying
    /// resident on the worker thread.
    const RETAINED_SCRATCH: usize = 64 * 1024;

    /// Resize the calling thread's scratch to at least `len` floats and return its pointer; it stays
    /// valid until the next call on the same thread.
    pub(super) unsafe fn scratch(len: usize) -> *mut f32 {
        SCRATCH.with(|cell| {
            // SAFETY: the calling thread is the only one that accesses its own scratch, and a call
            // does not resize it again while the returned pointer is in use.
            let buf = unsafe { &mut *cell.get() };
            if buf.len() < len {
                buf.resize(len, 0.0);
            }
            buf.as_mut_ptr()
        })
    }

    /// Drop the calling thread's scratch when the call grew it past [`RETAINED_SCRATCH`].
    pub(super) fn release() {
        SCRATCH.with(|cell| {
            // SAFETY: the calling thread is the only one that accesses its own scratch, and the
            // pointer handed out by `scratch` is no longer in use.
            let buf = unsafe { &mut *cell.get() };
            if buf.capacity() > RETAINED_SCRATCH {
                *buf = Vec::new();
            }
        });
    }

    /// Pack the four B columns at `j0` of row-major `[k, n]` into `sp` as four rows of `k`.
    unsafe fn pack_nn(k: usize, b: *const f32, ldb: usize, j0: usize, sp: *mut f32) {
        unsafe {
            use std::arch::x86_64::*;
            let p4 = k - k % 4;
            let mut p = 0usize;
            while p < p4 {
                let r0 = _mm_loadu_ps(b.add(p * ldb + j0));
                let r1 = _mm_loadu_ps(b.add((p + 1) * ldb + j0));
                let r2 = _mm_loadu_ps(b.add((p + 2) * ldb + j0));
                let r3 = _mm_loadu_ps(b.add((p + 3) * ldb + j0));
                let t0 = _mm_unpacklo_ps(r0, r1);
                let t1 = _mm_unpackhi_ps(r0, r1);
                let t2 = _mm_unpacklo_ps(r2, r3);
                let t3 = _mm_unpackhi_ps(r2, r3);
                _mm_storeu_ps(sp.add(p), _mm_movelh_ps(t0, t2));
                _mm_storeu_ps(sp.add(k + p), _mm_movehl_ps(t2, t0));
                _mm_storeu_ps(sp.add(2 * k + p), _mm_movelh_ps(t1, t3));
                _mm_storeu_ps(sp.add(3 * k + p), _mm_movehl_ps(t3, t1));
                p += 4;
            }
            for r in 0..4 {
                for p in p4..k {
                    *sp.add(r * k + p) = *b.add(p * ldb + j0 + r);
                }
            }
        }
    }

    /// Scalar dot products for the trailing fewer-than-four B rows of a panel.
    #[allow(clippy::too_many_arguments)]
    unsafe fn scalar_tail(
        m: usize,
        k: usize,
        alpha: f32,
        a: *const f32,
        lda: usize,
        b: *const f32,
        ldb: usize,
        trans_b: bool,
        beta: f32,
        c: *mut f32,
        ldc: usize,
        j0: usize,
        cols: usize,
    ) {
        unsafe {
            for i in 0..m {
                for r in 0..cols {
                    let mut acc = 0f32;
                    for p in 0..k {
                        let bv = if trans_b {
                            *b.add((j0 + r) * ldb + p)
                        } else {
                            *b.add(p * ldb + j0 + r)
                        };
                        acc += *a.add(i * lda + p) * bv;
                    }
                    let cp = c.add(i * ldc + j0 + r);
                    // CBLAS: `beta == 0` means C is not read, so stale NaN/Inf must not leak.
                    *cp = if beta == 0.0 {
                        alpha * acc
                    } else {
                        alpha * acc + beta * *cp
                    };
                }
            }
        }
    }

    /// K-vectorised dot microkernel: two A rows by four B rows, each B row contiguous along k.
    macro_rules! sgemm_x86_kernel {
        (
            $name:ident,
            $feat:literal,
            $w:expr,
            $vty:ty,
            $ops:ident
        ) => {
            #[target_feature(enable = $feat)]
            #[allow(clippy::too_many_arguments)]
            pub(super) unsafe fn $name(
                m: usize,
                n: usize,
                k: usize,
                alpha: f32,
                a: *const f32,
                lda: usize,
                b: *const f32,
                ldb: usize,
                trans_b: bool,
                beta: f32,
                c: *mut f32,
                ldc: usize,
                sp: *mut f32,
            ) {
                unsafe {
                    const W: usize = $w;
                    let kvec = k - k % W;
                    // NN with a single A row still walks B row-major in column tiles, but accumulates
                    // each output in the same lane order as the multi-row panels so a batch row and a
                    // single row agree bit for bit.
                    if !trans_b && m == 1 {
                        const TILE: usize = 64;
                        let full_cols = n - n % 4;
                        let mut j0 = 0usize;
                        while j0 < full_cols {
                            let cols = (full_cols - j0).min(TILE);
                            let mut acc = [[0f32; TILE]; 8];
                            let mut p = 0usize;
                            while p < kvec {
                                let mut l = 0usize;
                                while l < W {
                                    let av = *a.add(p + l);
                                    let avv: $vty = $ops!(set1 av);
                                    let brow = b.add((p + l) * ldb + j0);
                                    let row = &mut acc[l];
                                    let ap = row.as_mut_ptr();
                                    let mut j = 0usize;
                                    while j + W <= cols {
                                        let accv: $vty = $ops!(load ap.add(j));
                                        let bv: $vty = $ops!(load brow.add(j));
                                        $ops!(store ap.add(j), $ops!(madd avv, bv, accv));
                                        j += W;
                                    }
                                    while j < cols {
                                        row[j] += av * *brow.add(j);
                                        j += 1;
                                    }
                                    l += 1;
                                }
                                p += W;
                            }
                            let mut j = 0usize;
                            while j < cols {
                                let mut s = 0f32;
                                for lane in &acc[..W] {
                                    s += lane[j];
                                }
                                for p in kvec..k {
                                    s += *a.add(p) * *b.add(p * ldb + j0 + j);
                                }
                                let cp = c.add(j0 + j);
                                *cp = if beta == 0.0 {
                                    alpha * s
                                } else {
                                    alpha * s + beta * *cp
                                };
                                j += 1;
                            }
                            j0 += TILE;
                        }
                        if full_cols < n {
                            scalar_tail(
                                1,
                                k,
                                alpha,
                                a,
                                lda,
                                b,
                                ldb,
                                trans_b,
                                beta,
                                c,
                                ldc,
                                full_cols,
                                n - full_cols,
                            );
                        }
                        return;
                    }
                    let mut j0 = 0usize;
                    while j0 + 4 <= n {
                        let bp: *const f32;
                        let bs: usize;
                        if trans_b {
                            bp = b.add(j0 * ldb);
                            bs = ldb;
                        } else {
                            pack_nn(k, b, ldb, j0, sp);
                            bp = sp as *const f32;
                            bs = k;
                        }
                        let b0p = bp;
                        let b1p = bp.add(bs);
                        let b2p = bp.add(2 * bs);
                        let b3p = bp.add(3 * bs);
                        let mut i = 0usize;
                        while i + 1 < m {
                            let a0p = a.add(i * lda);
                            let a1p = a.add((i + 1) * lda);
                            let mut acc00: $vty = $ops!(zero);
                            let mut acc01: $vty = $ops!(zero);
                            let mut acc02: $vty = $ops!(zero);
                            let mut acc03: $vty = $ops!(zero);
                            let mut acc10: $vty = $ops!(zero);
                            let mut acc11: $vty = $ops!(zero);
                            let mut acc12: $vty = $ops!(zero);
                            let mut acc13: $vty = $ops!(zero);
                            let mut p = 0usize;
                            while p < kvec {
                                let a0v: $vty = $ops!(load a0p.add(p));
                                let a1v: $vty = $ops!(load a1p.add(p));
                                let b0v: $vty = $ops!(load b0p.add(p));
                                let b1v: $vty = $ops!(load b1p.add(p));
                                let b2v: $vty = $ops!(load b2p.add(p));
                                let b3v: $vty = $ops!(load b3p.add(p));
                                acc00 = $ops!(madd a0v, b0v, acc00);
                                acc01 = $ops!(madd a0v, b1v, acc01);
                                acc02 = $ops!(madd a0v, b2v, acc02);
                                acc03 = $ops!(madd a0v, b3v, acc03);
                                acc10 = $ops!(madd a1v, b0v, acc10);
                                acc11 = $ops!(madd a1v, b1v, acc11);
                                acc12 = $ops!(madd a1v, b2v, acc12);
                                acc13 = $ops!(madd a1v, b3v, acc13);
                                p += W;
                            }
                            let mut buf = [0f32; W];
                            $ops!(store buf.as_mut_ptr(), acc00);
                            let mut s00: f32 = buf.iter().sum();
                            $ops!(store buf.as_mut_ptr(), acc01);
                            let mut s01: f32 = buf.iter().sum();
                            $ops!(store buf.as_mut_ptr(), acc02);
                            let mut s02: f32 = buf.iter().sum();
                            $ops!(store buf.as_mut_ptr(), acc03);
                            let mut s03: f32 = buf.iter().sum();
                            $ops!(store buf.as_mut_ptr(), acc10);
                            let mut s10: f32 = buf.iter().sum();
                            $ops!(store buf.as_mut_ptr(), acc11);
                            let mut s11: f32 = buf.iter().sum();
                            $ops!(store buf.as_mut_ptr(), acc12);
                            let mut s12: f32 = buf.iter().sum();
                            $ops!(store buf.as_mut_ptr(), acc13);
                            let mut s13: f32 = buf.iter().sum();
                            for p in kvec..k {
                                let x0 = *a0p.add(p);
                                let x1 = *a1p.add(p);
                                let y0 = *b0p.add(p);
                                let y1 = *b1p.add(p);
                                let y2 = *b2p.add(p);
                                let y3 = *b3p.add(p);
                                s00 += x0 * y0;
                                s01 += x0 * y1;
                                s02 += x0 * y2;
                                s03 += x0 * y3;
                                s10 += x1 * y0;
                                s11 += x1 * y1;
                                s12 += x1 * y2;
                                s13 += x1 * y3;
                            }
                            let c0 = c.add(i * ldc + j0);
                            let c1 = c.add((i + 1) * ldc + j0);
                            let row0 = [s00, s01, s02, s03];
                            let row1 = [s10, s11, s12, s13];
                            for r in 0..4 {
                                let cp = c0.add(r);
                                *cp = if beta == 0.0 {
                                    alpha * row0[r]
                                } else {
                                    alpha * row0[r] + beta * *cp
                                };
                            }
                            for r in 0..4 {
                                let cp = c1.add(r);
                                *cp = if beta == 0.0 {
                                    alpha * row1[r]
                                } else {
                                    alpha * row1[r] + beta * *cp
                                };
                            }
                            i += 2;
                        }
                        if i < m {
                            let a0p = a.add(i * lda);
                            let mut acc0: $vty = $ops!(zero);
                            let mut acc1: $vty = $ops!(zero);
                            let mut acc2: $vty = $ops!(zero);
                            let mut acc3: $vty = $ops!(zero);
                            let mut p = 0usize;
                            while p < kvec {
                                let a0v: $vty = $ops!(load a0p.add(p));
                                let b0v: $vty = $ops!(load b0p.add(p));
                                let b1v: $vty = $ops!(load b1p.add(p));
                                let b2v: $vty = $ops!(load b2p.add(p));
                                let b3v: $vty = $ops!(load b3p.add(p));
                                acc0 = $ops!(madd a0v, b0v, acc0);
                                acc1 = $ops!(madd a0v, b1v, acc1);
                                acc2 = $ops!(madd a0v, b2v, acc2);
                                acc3 = $ops!(madd a0v, b3v, acc3);
                                p += W;
                            }
                            let mut buf = [0f32; W];
                            $ops!(store buf.as_mut_ptr(), acc0);
                            let mut s0: f32 = buf.iter().sum();
                            $ops!(store buf.as_mut_ptr(), acc1);
                            let mut s1: f32 = buf.iter().sum();
                            $ops!(store buf.as_mut_ptr(), acc2);
                            let mut s2: f32 = buf.iter().sum();
                            $ops!(store buf.as_mut_ptr(), acc3);
                            let mut s3: f32 = buf.iter().sum();
                            for p in kvec..k {
                                let x = *a0p.add(p);
                                s0 += x * *b0p.add(p);
                                s1 += x * *b1p.add(p);
                                s2 += x * *b2p.add(p);
                                s3 += x * *b3p.add(p);
                            }
                            let cp = c.add(i * ldc + j0);
                            let row = [s0, s1, s2, s3];
                            for r in 0..4 {
                                let cpr = cp.add(r);
                                *cpr = if beta == 0.0 {
                                    alpha * row[r]
                                } else {
                                    alpha * row[r] + beta * *cpr
                                };
                            }
                        }
                        j0 += 4;
                    }
                    if j0 < n {
                        scalar_tail(
                            m,
                            k,
                            alpha,
                            a,
                            lda,
                            b,
                            ldb,
                            trans_b,
                            beta,
                            c,
                            ldc,
                            j0,
                            n - j0,
                        );
                    }
                }
            }
        };
    }

    sgemm_x86_kernel!(
        avx_fma,
        "avx,fma",
        8,
        std::arch::x86_64::__m256,
        x86_ops_avx_fma
    );
    sgemm_x86_kernel!(avx, "avx", 8, std::arch::x86_64::__m256, x86_ops_avx);
    sgemm_x86_kernel!(
        sse,
        "sse4.1,ssse3",
        4,
        std::arch::x86_64::__m128,
        x86_ops_sse
    );
}

/// Vectorised x86 f32 SGEMM: NN and NT (B `[n, k]`), dispatching AVX+FMA, AVX1 or SSE4.1 by runtime
/// capability. Returns `false` for a transposed left operand or a host without SSE4.1.
#[cfg(rlx_cpu_x86)]
#[allow(clippy::too_many_arguments)]
unsafe fn sgemm_x86(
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
) -> bool {
    if trans_a || !crate::simd::sse41() {
        return false;
    }
    if m == 0 || n == 0 {
        return true;
    }
    // SAFETY: the chosen kernel's ISA was just checked at runtime, and the pointers cover the strided
    // extents the callers pass.
    unsafe {
        let sp = if trans_b || m == 1 {
            std::ptr::null_mut()
        } else {
            x86_gemm::scratch(4 * k)
        };
        if crate::simd::avx() && crate::simd::fma() {
            x86_gemm::avx_fma(m, n, k, alpha, a, lda, b, ldb, trans_b, beta, c, ldc, sp);
        } else if crate::simd::avx() {
            x86_gemm::avx(m, n, k, alpha, a, lda, b, ldb, trans_b, beta, c, ldc, sp);
        } else {
            x86_gemm::sse(m, n, k, alpha, a, lda, b, ldb, trans_b, beta, c, ldc, sp);
        }
        x86_gemm::release();
    }
    true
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
            // CBLAS: `beta == 0` means C is not read, so stale NaN/Inf in a reused arena slot must not leak
            // through `0 * NaN`.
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
/// `C = A @ Bᵀ` for `f64`, row-major, with `B` stored as `[n, k]` — the f64 twin of [`sgemm_bt`].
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

/// Report a GEMM whose destination overlaps an operand, when `RLX_BLAS_ALIAS_CHECK=1`.
#[inline]
pub(crate) fn alias_check<T>(site: &str, a: &[T], b: &[T], c: &[T], m: usize, k: usize, n: usize) {
    // Read once: this runs on every GEMM, and an uncached read costs a key allocation, a lock and a
    // `getenv` scan — ~20% of a small-matrix step went here.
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

/// B: [k, n] row-major C: [m, n] row-major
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
    // Precision mode wins over the parallel dispatch: the f64-accum path is serial (vendor `dgemm`), so
    // route straight to it and skip `par_sgemm`.
    if f64_accum_enabled() {
        sgemm_accumulate(a, b, c, m, k, n);
        return;
    }
    // Defined below with `par_sgemm`; call via the public name once both are in scope (same module —
    // order-independent).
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

/// `C = alpha·op(A)·op(B) + beta·C`, with `op(X) = X` or `Xᵀ`.
///
/// Row-major extents: NoTrans A is `M×K` with `lda ≥ K`, Trans A stored `K×M` with `lda ≥ M`;
/// NoTrans B is `K×N` with `ldb ≥ N`, Trans B stored `N×K` with `ldb ≥ K`.
///
/// # Safety
/// The pointers must cover those strided extents and the output region must be writable.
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

/// sgemm with auto-dispatch: NEON for tiny m, Rayon-split BLAS for medium/large shapes, sequential BLAS
/// otherwise.
#[inline]
pub fn sgemm_auto(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    alias_check("sgemm_auto", a, b, c, m, k, n);
    // `neon_sgemm_small` has a fixed `acc[8]` accumulator so m must be ≤ 8.
    if m <= 8 && crate::cost::hw_model().prefer_neon_sgemm(m, k, n) {
        crate::kernels::neon_sgemm_small(a, b, c, m, k, n);
        return;
    }
    let flops = (m as u64).saturating_mul(k as u64).saturating_mul(n as u64);
    // Prefer Rayon-split single-thread BLAS.
    let _ = flops;
    if prefer_par_sgemm(m, k, n) {
        par_sgemm(a, b, c, m, k, n);
    } else {
        sgemm(a, b, c, m, k, n);
    }
}

/// Enough FLOPs + a wide enough split axis to pay for Rayon hand-off.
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
        // Streaming only: a skinny `m` with a B panel that spills the P-cluster caches.
        return m <= PAR_SGEMM_STREAM_MAX_M && k.saturating_mul(n) >= PAR_SGEMM_STREAM_PANEL;
    }
    true
}

/// Streaming-split gates for [`prefer_par_sgemm`] on Apple Silicon: the ask must be skinny (`m`), and
/// the B panel (`k × n`) must be large enough to spill the P cluster's caches — 8 M f32 elements ≈ 32
/// MiB, against a 16 MiB L2.
const PAR_SGEMM_STREAM_MAX_M: usize = 128;
const PAR_SGEMM_STREAM_PANEL: usize = 8 << 20;

/// Parallel sgemm: split across Rayon workers, each calling single-threaded CBLAS (see
/// [`limit_inner_threads`]).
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

    // 2-D tiling when both output axes are wide enough for a grid.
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

/// Parallelized sgemm + bias: splits across the wider of m/n via Rayon, each slice using
/// single-threaded CBLAS ([`limit_inner_threads`]).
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

/// bf16 bit-pattern → f32 (bf16 is the high 16 bits of an f32).
#[inline]
#[allow(dead_code)]
fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// GEMM `C[m,n] = A[m,k] · Bᵀ` with a **B-transposed BF16** right-hand: `B` is `[N, K]` row-major (each
/// output row `n` is a CONTIGUOUS `K`-vector — the raw HF `[vocab, hidden]` LM-head layout, so no
/// transpose on load).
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

/// GEMM `C[m,n] = A[m,k] · B[k,n]` with a **BF16** right-hand `B` in the standard `[K, N]` (row-major)
/// layout — the SAME tensor every backend's native matmul consumes, so this is portable (not a CPU-only
/// transposed reinterpret).
const HALF_RHS_WIDEN_MIN_M: usize = 4;

thread_local! {
    /// Reused f32 copy of the widened weight (one weight at a time, per thread).
    static HALF_RHS_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `C = A · widen(B)` through BLAS, `B` widened once into a thread-local scratch.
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
    // One output row from `A`'s scalar and `B`'s row — the `m == 1` shape is a single chunk.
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

/// `acc[nn] += scale · f16(b[nn])` over a contiguous IEEE-half row — the SAXPY inner of
/// [`sgemm_f16_rhs`].
#[inline]
fn saxpy_f16(scale: f32, b: &[u16], acc: &mut [f32]) {
    for (v, &bw) in acc.iter_mut().zip(b) {
        *v += scale * half::f16::from_bits(bw).to_f32();
    }
}

/// GEMM `C[m,n] = A[m,k](f32) · B[k,n](F16)`, the IEEE-half twin of [`sgemm_bf16_rhs`].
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

pub fn round_half_into(src: &[f32], dst: &mut [u16], bf16: bool) {
    if bf16 {
        for (d, &v) in dst.iter_mut().zip(src) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_small_gemms_match_their_hand_computed_products() {
        let (id, b) = ([1.0, 0.0, 0.0, 1.0f32], [3.0, 4.0, 5.0, 6.0f32]);
        let mut c = [0.0f32; 4];
        sgemm(&id, &b, &mut c, 2, 2, 2);
        assert_eq!(c, [3.0, 4.0, 5.0, 6.0]);

        let mut c = [0.0f32; 4];
        sgemm(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
            &mut c,
            2,
            3,
            2,
        );
        assert_eq!(c, [4.0, 2.0, 10.0, 5.0]);

        let mut c = [0.0f32; 4];
        sgemm_bias(&id, &b, &[10.0, 20.0], &mut c, 2, 2, 2);
        assert_eq!(c, [13.0, 24.0, 15.0, 26.0]);

        let mut c = [0.0f64; 4];
        dgemm(
            &[1.0, 0.0, 0.0, 1.0f64],
            &[3.0, 4.0, 5.0, 6.0f64],
            &mut c,
            2,
            2,
            2,
        );
        assert_eq!(c, [3.0, 4.0, 5.0, 6.0]);

        let mut scores = [0.0f32; 4];
        sgemm_bt(
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            &mut scores,
            2,
            3,
            2,
            1.0,
        );
        assert_eq!(scores, [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn the_epilogues_run_after_the_matmul() {
        let (a, b) = ([1.0f32, -2.0, 3.0, -4.0], [1.0f32, 0.0, 0.0, 1.0]);
        let mut c1 = [0f32; 4];
        let mut c2 = [0f32; 4];
        sgemm(&a, &b, &mut c1, 2, 2, 2);
        sgemm_epilogue(&a, &b, &mut c2, 2, 2, 2, |x| x);
        assert_eq!(c1, c2);

        let mut c3 = [0f32; 4];
        sgemm_epilogue(&a, &b, &mut c3, 2, 2, 2, |x| x.max(0.0));
        assert_eq!(c3, [1.0, 0.0, 3.0, 0.0]);

        let mut c = [0f32; 4];
        sgemm_bias_epilogue(
            &[1.0f32, 2.0, 3.0, 4.0],
            &b,
            &[10.0f32, 100.0],
            &mut c,
            2,
            2,
            2,
            |x| x.max(0.0),
        );
        assert_eq!(c, [11.0, 102.0, 13.0, 104.0]);
    }

    #[test]
    fn dgemm_f32_precise_matches_f64_reference() {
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

    #[test]
    fn dgemm_f32_precise_survives_cancellation() {
        let big = 16_777_216.0f32;
        let a = [big, 1.0, -big];
        let b = [1.0f32, 1.0, 1.0];
        let mut c = [0.0f32];
        dgemm_f32_precise(&a, &b, &mut c, 1, 3, 1, false);
        assert_eq!(c[0], 1.0);
        let mut c2 = [10.0f32];
        dgemm_f32_precise(&a, &b, &mut c2, 1, 3, 1, true);
        assert_eq!(c2[0], 11.0);
    }
}

#[cfg(all(test, not(rlx_cpu_blas)))]
mod fallback_gemm_tests {
    use super::*;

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

#[cfg(all(test, target_arch = "x86_64"))]
mod x86_sgemm_tests {
    use super::*;

    fn next_f32(x: &mut u32) -> f32 {
        *x ^= *x << 13;
        *x ^= *x >> 17;
        *x ^= *x << 5;
        (*x as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    #[allow(clippy::too_many_arguments)]
    fn check_sgemm_case(
        seed: &mut u32,
        m: usize,
        n: usize,
        k: usize,
        trans_b: bool,
        alpha: f32,
        beta: f32,
    ) {
        let lda = k + 2;
        let ldb = if trans_b { k + 3 } else { n + 2 };
        let ldc = n + 2;
        let a: Vec<f32> = (0..m * lda).map(|_| next_f32(seed)).collect();
        let b: Vec<f32> = (0..(if trans_b { n } else { k }) * ldb)
            .map(|_| next_f32(seed))
            .collect();
        let c0: Vec<f32> = (0..m * ldc)
            .map(|_| {
                if beta == 0.0 {
                    f32::NAN
                } else {
                    next_f32(seed)
                }
            })
            .collect();
        let (mut want, mut got) = (c0.clone(), c0.clone());
        let ok = unsafe {
            sgemm_loops(
                m,
                n,
                k,
                alpha,
                a.as_ptr(),
                lda,
                false,
                b.as_ptr(),
                ldb,
                trans_b,
                beta,
                want.as_mut_ptr(),
                ldc,
            );
            sgemm_x86(
                m,
                n,
                k,
                alpha,
                a.as_ptr(),
                lda,
                false,
                b.as_ptr(),
                ldb,
                trans_b,
                beta,
                got.as_mut_ptr(),
                ldc,
            )
        };
        assert!(ok, "the x86 SGEMM must take NN and NT");
        for i in 0..m {
            for j in 0..n {
                let idx = i * ldc + j;
                let err = (got[idx] - want[idx]).abs();
                assert!(
                    err <= 1e-4 * want[idx].abs().max(1.0),
                    "tb={trans_b} m={m} n={n} k={k} a={alpha} b={beta} ({i},{j}): {} vs {}",
                    got[idx],
                    want[idx]
                );
            }
        }
    }

    #[test]
    fn the_x86_vector_sgemm_matches_the_scalar_loops() {
        if !crate::simd::sse41() {
            eprintln!("skip: no SSE4.1 on this CPU");
            return;
        }
        let mut seed = 0x1357_9bdfu32;
        let ab = [
            (1.0f32, 0.0f32),
            (1.0, 1.0),
            (0.5, -2.0),
            (0.0, 0.0),
            (2.0, 0.0),
        ];
        for trans_b in [false, true] {
            for m in 1..=9 {
                for n in 1..=17 {
                    let k = 1 + (m * 13 + n * 7) % 37;
                    for &(alpha, beta) in &ab {
                        check_sgemm_case(&mut seed, m, n, k, trans_b, alpha, beta);
                    }
                }
            }
            for k in 1..=37 {
                for (m, n) in [(9usize, 17usize), (1, 5)] {
                    for &(alpha, beta) in &ab {
                        check_sgemm_case(&mut seed, m, n, k, trans_b, alpha, beta);
                    }
                }
            }
        }
    }

    #[test]
    fn a_single_row_sgemm_matches_the_dot_products_for_one_to_five_columns() {
        if !crate::simd::sse41() {
            eprintln!("skip: no SSE4.1 on this CPU");
            return;
        }
        let k = 13usize;
        let a: Vec<f32> = (0..k).map(|p| (p as f32) * 0.25 - 1.5).collect();
        for n in 1..=5 {
            let b_bt: Vec<f32> = (0..n * k)
                .map(|i| (((i * 7) % 11) as f32) * 0.125 - 0.5)
                .collect();
            let mut b_nn = vec![0f32; k * n];
            for j in 0..n {
                for p in 0..k {
                    b_nn[p * n + j] = b_bt[j * k + p];
                }
            }
            let want: Vec<f32> = (0..n)
                .map(|j| (0..k).map(|p| a[p] * b_bt[j * k + p]).sum())
                .collect();
            let mut got_bt = vec![0f32; n];
            let mut got_nn = vec![0f32; n];
            let ok_bt = unsafe {
                sgemm_x86(
                    1,
                    n,
                    k,
                    1.0,
                    a.as_ptr(),
                    k,
                    false,
                    b_bt.as_ptr(),
                    k,
                    true,
                    0.0,
                    got_bt.as_mut_ptr(),
                    n,
                )
            };
            let ok_nn = unsafe {
                sgemm_x86(
                    1,
                    n,
                    k,
                    1.0,
                    a.as_ptr(),
                    k,
                    false,
                    b_nn.as_ptr(),
                    n,
                    false,
                    0.0,
                    got_nn.as_mut_ptr(),
                    n,
                )
            };
            assert!(ok_bt && ok_nn);
            for j in 0..n {
                let tol = 1e-4 * want[j].abs().max(1.0);
                assert!(
                    (got_bt[j] - want[j]).abs() <= tol,
                    "BT n={n} j={j}: {} vs {}",
                    got_bt[j],
                    want[j]
                );
                assert!(
                    (got_nn[j] - want[j]).abs() <= tol,
                    "NN n={n} j={j}: {} vs {}",
                    got_nn[j],
                    want[j]
                );
            }
        }
    }

    #[test]
    fn a_single_row_nn_sgemm_matches_a_batch_row_bit_for_bit() {
        if !crate::simd::sse41() {
            eprintln!("skip: no SSE4.1 on this CPU");
            return;
        }
        let mut seed = 0x2468_ace1u32;
        for (n, k) in [
            (1usize, 1usize),
            (3, 7),
            (4, 16),
            (5, 17),
            (17, 37),
            (66, 65),
            (70, 67),
        ] {
            let lda = k + 2;
            let ldb = n + 3;
            let a: Vec<f32> = (0..2 * lda).map(|_| next_f32(&mut seed)).collect();
            let b: Vec<f32> = (0..k * ldb).map(|_| next_f32(&mut seed)).collect();
            for &(alpha, beta) in &[(1.0f32, 0.0f32), (0.5, -2.0)] {
                let mut one = vec![0f32; n];
                let mut two = vec![0f32; 2 * n];
                for j in 0..n {
                    let init = if beta == 0.0 {
                        f32::NAN
                    } else {
                        next_f32(&mut seed)
                    };
                    one[j] = init;
                    two[j] = init;
                }
                for value in &mut two[n..] {
                    *value = next_f32(&mut seed);
                }
                let ok_one = unsafe {
                    sgemm_x86(
                        1,
                        n,
                        k,
                        alpha,
                        a.as_ptr(),
                        lda,
                        false,
                        b.as_ptr(),
                        ldb,
                        false,
                        beta,
                        one.as_mut_ptr(),
                        n,
                    )
                };
                let ok_two = unsafe {
                    sgemm_x86(
                        2,
                        n,
                        k,
                        alpha,
                        a.as_ptr(),
                        lda,
                        false,
                        b.as_ptr(),
                        ldb,
                        false,
                        beta,
                        two.as_mut_ptr(),
                        n,
                    )
                };
                assert!(ok_one && ok_two);
                for j in 0..n {
                    assert_eq!(
                        one[j].to_bits(),
                        two[j].to_bits(),
                        "n={n} k={k} alpha={alpha} beta={beta} col={j}: {} vs {}",
                        one[j],
                        two[j]
                    );
                }
            }
        }
    }

    #[test]
    fn the_x86_vector_sgemm_leaves_a_transposed_left_operand_to_the_loops() {
        if !crate::simd::sse41() {
            eprintln!("skip: no SSE4.1 on this CPU");
            return;
        }
        let (a, b) = ([1.0f32, 0.0, 0.0, 1.0], [1.0f32, 2.0, 3.0, 4.0]);
        let mut c = [0f32; 4];
        let handled = unsafe {
            sgemm_x86(
                2,
                2,
                2,
                1.0,
                a.as_ptr(),
                2,
                true,
                b.as_ptr(),
                2,
                false,
                0.0,
                c.as_mut_ptr(),
                2,
            )
        };
        assert!(!handled);
    }

    #[test]
    fn concurrent_sgemm_calls_keep_their_own_scratch() {
        if !crate::simd::sse41() {
            eprintln!("skip: no SSE4.1 on this CPU");
            return;
        }
        std::thread::scope(|scope| {
            for t in 0..4usize {
                scope.spawn(move || {
                    let mut seed = 0x1357_9bdfu32 ^ (t as u32).wrapping_mul(0x9e37_79b9);
                    for case in 0..8usize {
                        let m = 2 + (t + case) % 7;
                        let n = 5 + (t * 3 + case) % 13;
                        let k = 1 + (t * 5 + case * 7) % 31;
                        check_sgemm_case(&mut seed, m, n, k, case % 2 == 0, 1.0, 1.0);
                    }
                });
            }
        });
    }
}
