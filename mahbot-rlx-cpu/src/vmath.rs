// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Vector transcendentals — RLX equivalents of Accelerate vForce `vvexpf` / `vvtanhf` / `vvrecf` /
//! `vvlogf` / `vvsqrtf` / `vvrsqrtf`.
//!
//! The `_poly` arms are the portable kernels; the vector entries fall back to libm past `TRIG_FAST_MAX`.

#[cfg(rlx_cpu_x86)]
use crate::simd::{x86_ops_avx, x86_ops_sse};

/// Select accurate CPU vector math instead of the default SIMD exp/tanh path.
#[inline]
pub fn vmath_accurate() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| mahbot_rlx_ir::env::flag("RLX_VMATH_ACCURATE"))
}

// The accurate scalar tier outside Accelerate: mahbot-rlx-cpu's `fastmath`.
#[inline(always)]
pub(crate) fn acc_expf(x: f32) -> f32 {
    crate::fastmath::exp(x)
}

#[inline(always)]
pub(crate) fn acc_tanhf(x: f32) -> f32 {
    crate::fastmath::tanh(x)
}

/// `y[i] = exp(x[i])`. Lengths must match. Aliasing OK.
pub fn vvexpf(y: &mut [f32], x: &[f32]) {
    assert_eq!(y.len(), x.len());
    #[cfg(target_vendor = "apple")]
    if crate::blas::vendor_blas_allowed() {
        let n = y.len() as i32;
        unsafe {
            accelerate::vvexpf(y.as_mut_ptr(), x.as_ptr(), &n);
        }
        return;
    }
    crate::fastmath::exp_slice(y, x);
}

/// In-place `y[i] = exp(y[i])`.
#[inline]
pub fn vvexpf_inplace(y: &mut [f32]) {
    #[cfg(target_vendor = "apple")]
    if crate::blas::vendor_blas_allowed() {
        let n = y.len() as i32;
        unsafe {
            accelerate::vvexpf(y.as_mut_ptr(), y.as_ptr(), &n);
        }
        return;
    }
    crate::fastmath::exp_inplace(y);
}

/// Scalar mirror of [`crate::kernels::avx2_exp8`] — same Cody–Waite ln2 split, same degree-6 Taylor
/// series, same `2^n` exponent-bias trick, so the vectorized and portable arms compute the *same*
/// function.
#[inline(always)]
#[allow(clippy::excessive_precision)]
// see `avx2_exp8`: literals are deliberate Dead on aarch64 by design: NEON is baseline there, so
// `vvexpf_fast` always takes `vvexpf_neon` and never reaches this.
#[cfg_attr(rlx_cpu_neon, allow(dead_code))]
pub(crate) fn exp_poly(x: f32) -> f32 {
    // Clamp first: the exponent-bias trick below has no overflow handling.
    let x = x.clamp(-87.3, 88.7);
    // n = round(x / ln2) to nearest-even, matching AVX2's `_MM_FROUND_TO_NEAREST_INT`.
    const MAGIC: f32 = 12582912.0; // 1.5 * 2^23
    let v = x * std::f32::consts::LOG2_E;
    let n = (v + MAGIC) - MAGIC;
    // r = x − n·ln2_hi − n·ln2_lo
    let r = x - n * 0.693145751953125 - n * 1.428606765330187e-6;
    let mut p = 0.001388888888888889f32;
    p = p * r + 0.008333333333333333;
    p = p * r + 0.041666666666666664;
    p = p * r + 0.16666666666666666;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    // 2^n by adding n to the f32 exponent field.
    f32::from_bits(p.to_bits().wrapping_add((n as i32 as u32) << 23))
}

/// Portable `ln(1 + u)` for `u >= 0`, accurate across the whole range.
#[cfg_attr(rlx_cpu_neon, allow(dead_code))]
#[inline(always)]
pub(crate) fn ln_1p_poly(u: f32) -> f32 {
    let s = 1.0 + u;
    let err = (s - 1.0) - u;
    log_poly(s) - err / s
}

/// Portable `softplus(x) = ln(1 + e^x)`, in the numerically stable form `max(x, 0) + ln(1 + e^-|x|)`.
#[cfg_attr(rlx_cpu_neon, allow(dead_code))]
#[inline(always)]
pub(crate) fn softplus_poly(x: f32) -> f32 {
    x.max(0.0) + ln_1p_poly(exp_poly(-x.abs()))
}

/// Portable fast `ln` (~1 ULP), the counterpart to [`exp_poly`].
#[inline(always)]
#[allow(clippy::excessive_precision)] // cephes constants, verbatim
pub(crate) fn log_poly(x: f32) -> f32 {
    const LN2_HI: f32 = 0.693359375;
    const LN2_LO: f32 = -2.12194440e-4;
    // Denormals have no usable exponent field; scale them up and subtract the scale back off at the end.
    let denorm = x > 0.0 && x < f32::MIN_POSITIVE;
    let xs = if denorm { x * 16_777_216.0 } else { x };

    let bits = xs.to_bits();
    let mut e = ((bits >> 23) & 0xff) as i32 - 127;
    // Mantissa forced into [1, 2).
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    // Re-center to [sqrt(0.5), sqrt(2)) so the polynomial stays near zero.
    if m > std::f32::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let y = m - 1.0;
    let z = y * y;
    let mut p = 7.0376836292e-2f32;
    p = p * y - 1.1514610310e-1;
    p = p * y + 1.1676998740e-1;
    p = p * y - 1.2420140846e-1;
    p = p * y + 1.4249322787e-1;
    p = p * y - 1.6668057665e-1;
    p = p * y + 2.0000714765e-1;
    p = p * y - 2.4999993993e-1;
    p = p * y + 3.3333331174e-1;
    let ef = e as f32;
    // Cody-Waite ln2 split keeps the exponent term from dominating the error.
    let r = (p * y * z - 0.5 * z + y) + ef * LN2_LO + ef * LN2_HI;
    let r = if denorm {
        r - 24.0 * std::f32::consts::LN_2
    } else {
        r
    };
    if x == 0.0 {
        f32::NEG_INFINITY
    } else if x.is_nan() || x < 0.0 {
        // The NaN test is NOT redundant. `x < 0.0` is false for NaN, so without it a NaN falls through to `r`
        // — and `r` is FINITE there, computed from the NaN payload's mantissa bits reinterpreted as a number
        // in [1, 2).
        f32::NAN
    } else {
        r
    }
}

/// Portable fast `tanh`, as `(e^2x − 1) / (e^2x + 1)` over [`exp_poly`] — the same formulation as
/// [`vvtanhf_avx2`] and the NEON arm, so all three agree.
#[cfg_attr(rlx_cpu_neon, allow(dead_code))]
#[inline(always)]
pub(crate) fn tanh_poly(x: f32) -> f32 {
    let e = exp_poly(2.0 * x);
    (e - 1.0) / (e + 1.0)
}

#[cfg(rlx_cpu_x86)]
macro_rules! exp_poly_elem_body {
    ($ops:ident, $x:ident) => {{
        let xv = $x;
        let lo = $ops!(set1 -87.3f32);
        let hi = $ops!(set1 88.7f32);
        let log2e = $ops!(set1 std::f32::consts::LOG2_E);
        let magic = $ops!(set1 12582912.0f32);
        let ln2_hi = $ops!(set1 0.693145751953125f32);
        let ln2_lo = $ops!(set1 1.428606765330187e-6f32);
        let c5 = $ops!(set1 0.001388888888888889f32);
        let c4 = $ops!(set1 0.008333333333333333f32);
        let c3 = $ops!(set1 0.041666666666666664f32);
        let c2 = $ops!(set1 0.16666666666666666f32);
        let c1 = $ops!(set1 0.5f32);
        let one = $ops!(set1 1.0f32);
        let xv = $ops!(max lo, xv);
        let xv = $ops!(min hi, xv);
        let v = $ops!(mul xv, log2e);
        let t = $ops!(add v, magic);
        let nf = $ops!(sub t, magic);
        let nx_hi = $ops!(mul nf, ln2_hi);
        let nx_lo = $ops!(mul nf, ln2_lo);
        let r = $ops!(sub $ops!(sub xv, nx_hi), nx_lo);
        let mut p = $ops!(mul c5, r);
        p = $ops!(add p, c4);
        p = $ops!(mul p, r);
        p = $ops!(add p, c3);
        p = $ops!(mul p, r);
        p = $ops!(add p, c2);
        p = $ops!(mul p, r);
        p = $ops!(add p, c1);
        p = $ops!(mul p, r);
        p = $ops!(add p, one);
        p = $ops!(mul p, r);
        p = $ops!(add p, one);
        $ops!(exp_scale p, nf)
    }};
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "avx")]
#[allow(unsafe_op_in_unsafe_fn, clippy::excessive_precision)]
pub(crate) unsafe fn exp_poly_avx8(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    exp_poly_elem_body!(x86_ops_avx, x)
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "sse4.1")]
#[allow(unsafe_op_in_unsafe_fn, clippy::excessive_precision)]
pub(crate) unsafe fn exp_poly_sse4(x: std::arch::x86_64::__m128) -> std::arch::x86_64::__m128 {
    exp_poly_elem_body!(x86_ops_sse, x)
}

/// Vector `log` on the softplus domain `x >= 1`: same cephes polynomial and range split as
/// [`log_poly`], with NaN propagation, but no zero/negative/denormal handling.
#[cfg(rlx_cpu_x86)]
macro_rules! log_poly_ge1_elem_body {
    ($ops:ident, $x:ident) => {{
        let xv = $x;
        let zero = $ops!(set1 0.0f32);
        let one = $ops!(set1 1.0f32);
        let half = $ops!(set1 0.5f32);
        let sqrt2 = $ops!(set1 std::f32::consts::SQRT_2);
        let ln2_hi = $ops!(set1 0.693359375f32);
        let ln2_lo = $ops!(set1 -2.12194440e-4f32);
        let k0 = $ops!(set1 7.0376836292e-2f32);
        let k1 = $ops!(set1 -1.1514610310e-1f32);
        let k2 = $ops!(set1 1.1676998740e-1f32);
        let k3 = $ops!(set1 -1.2420140846e-1f32);
        let k4 = $ops!(set1 1.4249322787e-1f32);
        let k5 = $ops!(set1 -1.6668057665e-1f32);
        let k6 = $ops!(set1 2.0000714765e-1f32);
        let k7 = $ops!(set1 -2.4999993993e-1f32);
        let k8 = $ops!(set1 3.3333331174e-1f32);
        let ef = $ops!(log_exp_field xv);
        let mut m = $ops!(log_mantissa xv);
        let hi = $ops!(cmp_gt m, sqrt2);
        m = $ops!(blend m, $ops!(mul m, half), hi);
        let ef = $ops!(add ef, $ops!(blend zero, one, hi));
        let y = $ops!(sub m, one);
        let z = $ops!(mul y, y);
        let mut p = k0;
        p = $ops!(add $ops!(mul p, y), k1);
        p = $ops!(add $ops!(mul p, y), k2);
        p = $ops!(add $ops!(mul p, y), k3);
        p = $ops!(add $ops!(mul p, y), k4);
        p = $ops!(add $ops!(mul p, y), k5);
        p = $ops!(add $ops!(mul p, y), k6);
        p = $ops!(add $ops!(mul p, y), k7);
        p = $ops!(add $ops!(mul p, y), k8);
        let r = $ops!(add $ops!(sub $ops!(mul $ops!(mul p, y), z), $ops!(mul half, z)), y);
        let r = $ops!(add r, $ops!(mul ef, ln2_lo));
        let r = $ops!(add r, $ops!(mul ef, ln2_hi));
        let bad = $ops!(cmp_unord xv, xv);
        $ops!(blend r, xv, bad)
    }};
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "avx")]
#[allow(unsafe_op_in_unsafe_fn, clippy::excessive_precision)]
pub(crate) unsafe fn log_poly_ge1_avx8(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    log_poly_ge1_elem_body!(x86_ops_avx, x)
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "sse4.1")]
#[allow(unsafe_op_in_unsafe_fn, clippy::excessive_precision)]
pub(crate) unsafe fn log_poly_ge1_sse4(x: std::arch::x86_64::__m128) -> std::arch::x86_64::__m128 {
    log_poly_ge1_elem_body!(x86_ops_sse, x)
}

/// Portable fast `exp` over a slice. Auto-vectorizes; see [`exp_poly`].
#[cfg_attr(not(rlx_cpu_x86), allow(dead_code))]
fn vvexpf_poly(y: &mut [f32], x: &[f32]) {
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi = exp_poly(xi);
    }
}

/// Fast SIMD `exp` (~2e-7 relative). Prefer [`vvexpf`] when ULPs matter.
pub fn vvexpf_fast(y: &mut [f32], x: &[f32]) {
    assert_eq!(y.len(), x.len());
    #[cfg(rlx_cpu_neon)]
    if !crate::config::portable() {
        vvexpf_neon(y, x);
        return;
    }
    #[cfg(rlx_cpu_x86)]
    if !crate::config::portable() {
        return crate::simd::x86_best!(
            avx2: unsafe { vvexpf_avx2(y, x) },
            avx: unsafe { vvexpf_poly_avx(y, x) },
            sse41: unsafe { vvexpf_poly_sse41(y, x) },
            scalar: vvexpf_poly(y, x),
        );
    }
    // wasm / riscv / portable: the AVX2 kernel's arithmetic, so they round like Linux x86-64.
    crate::avx2_mirror::vvexpf(y, x, acc_expf);
}

/// Runs the out-of-place kernel `f` in place.
#[inline(always)]
fn in_place(y: &mut [f32], f: impl Fn(&mut [f32], &[f32])) {
    const IN_PLACE_BLOCK: usize = 256;
    let mut buf = [0f32; IN_PLACE_BLOCK];
    for c in y.chunks_mut(IN_PLACE_BLOCK) {
        let x = &mut buf[..c.len()];
        x.copy_from_slice(c);
        f(c, x);
    }
}

/// In-place fast SIMD `exp`.
#[inline]
pub fn vvexpf_fast_inplace(y: &mut [f32]) {
    in_place(y, vvexpf_fast);
}

/// `exp` selected for CPU activation hot paths.
#[inline]
pub fn vvexpf_hot(y: &mut [f32], x: &[f32]) {
    if vmath_accurate() {
        vvexpf(y, x);
    } else {
        vvexpf_fast(y, x);
    }
}

/// In-place `exp` selected for CPU activation hot paths.
#[inline]
pub fn vvexpf_hot_inplace(y: &mut [f32]) {
    if vmath_accurate() {
        vvexpf_inplace(y);
    } else {
        vvexpf_fast_inplace(y);
    }
}

/// Largest |x| for which [`sin_poly`] / [`cos_poly`] stay accurate.
pub(crate) const TRIG_FAST_MAX: f32 = 1.0e6;

/// `(sin(r), cos(r), quadrant)` for `x` reduced onto `[-π/4, π/4]`.
#[inline(always)]
#[allow(clippy::excessive_precision)] // cephes constants, verbatim
fn sincos_reduce(x: f32) -> (f32, f32, i32) {
    // n = round(x · 2/π) via the magic-number round in f64 (see `exp_poly`: `round_ties_even` would lower
    // to SSE4.1 `roundsd` or a libm call and stop the loop vectorizing).
    const MAGIC_D: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52
    const TWO_OVER_PI_D: f64 = std::f64::consts::FRAC_2_PI;
    const PIO2_D: f64 = std::f64::consts::FRAC_PI_2;
    let xd = x as f64; // exact
    let nd = (xd * TWO_OVER_PI_D + MAGIC_D) - MAGIC_D;
    let r = (xd - nd * PIO2_D) as f32;

    let zz = r * r;
    // cephes sinf minimax on [-π/4, π/4]
    let mut sp = -1.9515295891e-4f32;
    sp = sp * zz + 8.3321608736e-3;
    sp = sp * zz - 1.6666654611e-1;
    let s = r + r * zz * sp;
    // cephes cosf minimax on [-π/4, π/4]
    let mut cp = 2.443315711809948e-5f32;
    cp = cp * zz - 1.388731625493765e-3;
    cp = cp * zz + 4.166664568298827e-2;
    let c = 1.0 - 0.5 * zz + zz * zz * cp;

    (s, c, nd as i32)
}

/// Portable fast `sin` for |x| <= [`TRIG_FAST_MAX`]. Branchless.
#[inline(always)]
pub(crate) fn sin_poly(x: f32) -> f32 {
    let (s, c, q) = sincos_reduce(x);
    let v = if q & 1 != 0 { c } else { s };
    if q & 2 != 0 { -v } else { v }
}

/// Portable fast `cos` for |x| <= [`TRIG_FAST_MAX`].
#[inline(always)]
pub(crate) fn cos_poly(x: f32) -> f32 {
    let (s, c, q) = sincos_reduce(x);
    let q = q + 1;
    let v = if q & 1 != 0 { c } else { s };
    if q & 2 != 0 { -v } else { v }
}

/// Portable fast `tan` for |x| <= [`TRIG_FAST_MAX`].
#[inline(always)]
#[allow(clippy::excessive_precision)] // cephes constants, verbatim
pub(crate) fn tan_poly(x: f32) -> f32 {
    const MAGIC_D: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52
    let xd = x as f64; // exact
    let nd = (xd * std::f64::consts::FRAC_2_PI + MAGIC_D) - MAGIC_D;
    let r = (xd - nd * std::f64::consts::FRAC_PI_2) as f32;
    let zz = r * r;
    // cephes tanf minimax on [-π/4, π/4]
    let mut p = 9.38540185543e-3f32;
    p = p * zz + 3.11992232697e-3;
    p = p * zz + 2.44301354525e-2;
    p = p * zz + 5.34112807005e-2;
    p = p * zz + 1.33387994085e-1;
    p = p * zz + 3.33331568548e-1;
    let t = r + r * zz * p;
    // Odd quadrant: tan(r + π/2) = -cot(r).
    if (nd as i32) & 1 != 0 { -1.0 / t } else { t }
}

/// Fast `tan` over a slice, range-guarded exactly as [`vvsinf_fast`].
pub fn vvtanf_fast_inplace(y: &mut [f32]) {
    if max_abs4(y) <= TRIG_FAST_MAX {
        for yi in y.iter_mut() {
            *yi = tan_poly(*yi);
        }
    } else {
        for yi in y.iter_mut() {
            *yi = yi.tan();
        }
    }
}

/// Portable `atan`. Needs no range guard — every finite input folds onto `[0, tan(π/8)]`, so there is
/// no large-argument cliff like sin/cos have.
#[inline(always)]
#[allow(clippy::excessive_precision)] // cephes constants, verbatim
pub(crate) fn atan_poly(x: f32) -> f32 {
    const TAN_3PI_8: f32 = 2.414_213_6;
    const TAN_PI_8: f32 = 0.414_213_57;
    let sign = if x < 0.0 { -1.0f32 } else { 1.0 };
    let a = x.abs();
    let big = a > TAN_3PI_8;
    let mid = !big && a > TAN_PI_8;
    // Selects, not branches, so the loop still vectorizes.
    let z = if big {
        -1.0 / a
    } else if mid {
        (a - 1.0) / (a + 1.0)
    } else {
        a
    };
    let offset = if big {
        std::f32::consts::FRAC_PI_2
    } else if mid {
        std::f32::consts::FRAC_PI_4
    } else {
        0.0
    };
    let zz = z * z;
    let mut p = 8.05374449538e-2f32;
    p = p * zz - 1.38776856032e-1;
    p = p * zz + 1.99777106478e-1;
    p = p * zz - 3.33329491539e-1;
    sign * (offset + z + z * zz * p)
}

/// Largest |x| in a slice, over four accumulators so it vectorizes (a float reduction is not
/// reassociable, so a plain `fold` stays serial).
#[inline]
fn max_abs4(x: &[f32]) -> f32 {
    let mut acc = [0f32; 4];
    let (chunks, rem) = x.as_chunks::<4>();
    for ch in chunks {
        for i in 0..4 {
            acc[i] = acc[i].max(ch[i].abs());
        }
    }
    let mut m = acc[0].max(acc[1]).max(acc[2].max(acc[3]));
    for &v in rem {
        m = m.max(v.abs());
    }
    m
}

/// Fast `sin` over a slice, with a range guard.
pub fn vvsinf_fast(y: &mut [f32], x: &[f32]) {
    assert_eq!(y.len(), x.len());
    if max_abs4(x) <= TRIG_FAST_MAX {
        for (yi, &xi) in y.iter_mut().zip(x.iter()) {
            *yi = sin_poly(xi);
        }
    } else {
        for (yi, &xi) in y.iter_mut().zip(x.iter()) {
            *yi = xi.sin();
        }
    }
}

/// In-place [`vvsinf_fast`].
pub fn vvsinf_fast_inplace(y: &mut [f32]) {
    if max_abs4(y) <= TRIG_FAST_MAX {
        for yi in y.iter_mut() {
            *yi = sin_poly(*yi);
        }
    } else {
        for yi in y.iter_mut() {
            *yi = yi.sin();
        }
    }
}

/// Fast `cos` over a slice, range-guarded exactly as [`vvsinf_fast`].
pub fn vvcosf_fast(y: &mut [f32], x: &[f32]) {
    assert_eq!(y.len(), x.len());
    if max_abs4(x) <= TRIG_FAST_MAX {
        for (yi, &xi) in y.iter_mut().zip(x.iter()) {
            *yi = cos_poly(xi);
        }
    } else {
        for (yi, &xi) in y.iter_mut().zip(x.iter()) {
            *yi = xi.cos();
        }
    }
}

/// In-place [`vvcosf_fast`].
pub fn vvcosf_fast_inplace(y: &mut [f32]) {
    if max_abs4(y) <= TRIG_FAST_MAX {
        for yi in y.iter_mut() {
            *yi = cos_poly(*yi);
        }
    } else {
        for yi in y.iter_mut() {
            *yi = yi.cos();
        }
    }
}

/// In-place fast `atan`. No range guard needed — `atan_poly` folds `|x| > 1` onto `[0, 1]`, so every
/// finite input is in range.
pub fn vvatanf_fast_inplace(y: &mut [f32]) {
    for yi in y.iter_mut() {
        *yi = atan_poly(*yi);
    }
}

/// Fast `ln` (~1 ULP). Prefer [`vvlogf`] when ULPs matter.
pub fn vvlogf_fast(y: &mut [f32], x: &[f32]) {
    assert_eq!(y.len(), x.len());
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi = log_poly(xi);
    }
}

/// In-place fast `ln`.
#[inline]
pub fn vvlogf_fast_inplace(y: &mut [f32]) {
    for yi in y.iter_mut() {
        *yi = log_poly(*yi);
    }
}

/// `ln` selected for CPU activation hot paths: fast by default, accurate under `RLX_VMATH_ACCURATE=1`.
#[inline]
pub fn vvlogf_hot(y: &mut [f32], x: &[f32]) {
    if vmath_accurate() {
        vvlogf(y, x);
    } else {
        vvlogf_fast(y, x);
    }
}

/// In-place `ln` for CPU activation hot paths.
#[inline]
pub fn vvlogf_hot_inplace(y: &mut [f32]) {
    if vmath_accurate() {
        vvlogf_inplace(y);
    } else {
        vvlogf_fast_inplace(y);
    }
}

/// `y[i] = tanh(x[i])`. Lengths must match. Aliasing OK.
pub fn vvtanhf(y: &mut [f32], x: &[f32]) {
    assert_eq!(y.len(), x.len());
    #[cfg(target_vendor = "apple")]
    if crate::blas::vendor_blas_allowed() {
        let n = y.len() as i32;
        unsafe {
            accelerate::vvtanhf(y.as_mut_ptr(), x.as_ptr(), &n);
        }
        return;
    }
    crate::fastmath::tanh_slice(y, x);
}

/// In-place `y[i] = tanh(y[i])`.
#[inline]
pub fn vvtanhf_inplace(y: &mut [f32]) {
    #[cfg(target_vendor = "apple")]
    if crate::blas::vendor_blas_allowed() {
        let n = y.len() as i32;
        unsafe {
            accelerate::vvtanhf(y.as_mut_ptr(), y.as_ptr(), &n);
        }
        return;
    }
    crate::fastmath::tanh_inplace(y);
}

/// Fast SIMD `tanh` via `exp(2x)` poly. Prefer [`vvtanhf`] when ULPs matter.
pub fn vvtanhf_fast(y: &mut [f32], x: &[f32]) {
    assert_eq!(y.len(), x.len());
    #[cfg(rlx_cpu_neon)]
    if !crate::config::portable() {
        vvtanhf_neon(y, x);
        return;
    }
    #[cfg(rlx_cpu_x86)]
    if !crate::config::portable() {
        return crate::simd::x86_best!(
            avx2: unsafe { vvtanhf_avx2(y, x) },
            avx: unsafe { vvtanhf_poly_avx(y, x) },
            sse41: unsafe { vvtanhf_poly_sse41(y, x) },
            scalar: vvtanhf_poly_scalar(y, x),
        );
    }
    // wasm / riscv / portable: the AVX2 kernel's arithmetic.
    crate::avx2_mirror::vvtanhf(y, x, acc_tanhf);
}

/// In-place fast SIMD `tanh`.
#[inline]
pub fn vvtanhf_fast_inplace(y: &mut [f32]) {
    in_place(y, vvtanhf_fast);
}

/// `tanh` selected for CPU activation hot paths.
#[inline]
pub fn vvtanhf_hot(y: &mut [f32], x: &[f32]) {
    if vmath_accurate() {
        vvtanhf(y, x);
    } else {
        vvtanhf_fast(y, x);
    }
}

/// In-place `tanh` selected for CPU activation hot paths.
#[inline]
pub fn vvtanhf_hot_inplace(y: &mut [f32]) {
    if vmath_accurate() {
        vvtanhf_inplace(y);
    } else {
        vvtanhf_fast_inplace(y);
    }
}

/// `y[i] = 1 / x[i]`. Lengths must match. Aliasing OK.
pub fn vvrecf(y: &mut [f32], x: &[f32]) {
    assert_eq!(y.len(), x.len());
    #[cfg(rlx_cpu_neon)]
    if !crate::config::portable() {
        vvrecf_neon(y, x);
        return;
    }
    #[cfg(rlx_cpu_x86)]
    if !crate::config::portable() {
        return crate::simd::x86_best!(
            avx2_only: unsafe { vvrecf_avx2(y, x) },
            avx: unsafe { vvrecf_poly_avx(y, x) },
            sse41: unsafe { vvrecf_poly_sse41(y, x) },
            scalar: vvrecf_poly_scalar(y, x),
        );
    }
    vvrecf_poly_scalar(y, x);
}

/// In-place `y[i] = 1 / y[i]`.
#[inline]
pub fn vvrecf_inplace(y: &mut [f32]) {
    in_place(y, vvrecf);
}

/// `y[i] = ln(x[i])`. Lengths must match. Aliasing OK.
pub fn vvlogf(y: &mut [f32], x: &[f32]) {
    assert_eq!(y.len(), x.len());
    #[cfg(target_vendor = "apple")]
    if crate::blas::vendor_blas_allowed() {
        let n = y.len() as i32;
        unsafe {
            accelerate::vvlogf(y.as_mut_ptr(), x.as_ptr(), &n);
        }
        return;
    }
    crate::fastmath::log_slice(y, x);
}

/// In-place `y[i] = ln(y[i])`.
#[inline]
pub fn vvlogf_inplace(y: &mut [f32]) {
    #[cfg(target_vendor = "apple")]
    if crate::blas::vendor_blas_allowed() {
        let n = y.len() as i32;
        unsafe {
            accelerate::vvlogf(y.as_mut_ptr(), y.as_ptr(), &n);
        }
        return;
    }
    crate::fastmath::log_inplace(y);
}

/// `y[i] = sqrt(x[i])`. Lengths must match. Aliasing OK.
pub fn vvsqrtf(y: &mut [f32], x: &[f32]) {
    assert_eq!(y.len(), x.len());
    #[cfg(target_vendor = "apple")]
    if vmath_accurate() && crate::blas::vendor_blas_allowed() {
        let n = y.len() as i32;
        unsafe {
            accelerate::vvsqrtf(y.as_mut_ptr(), x.as_ptr(), &n);
        }
        return;
    }
    vvsqrtf_simd(y, x);
}

/// In-place `y[i] = sqrt(y[i])`.
#[inline]
pub fn vvsqrtf_inplace(y: &mut [f32]) {
    #[cfg(target_vendor = "apple")]
    if vmath_accurate() && crate::blas::vendor_blas_allowed() {
        let n = y.len() as i32;
        unsafe {
            accelerate::vvsqrtf(y.as_mut_ptr(), y.as_ptr(), &n);
        }
        return;
    }
    in_place(y, vvsqrtf_simd);
}

/// `y[i] = 1 / sqrt(x[i])`. Lengths must match. Aliasing OK.
pub fn vvrsqrtf(y: &mut [f32], x: &[f32]) {
    assert_eq!(y.len(), x.len());
    #[cfg(target_vendor = "apple")]
    if vmath_accurate() && crate::blas::vendor_blas_allowed() {
        let n = y.len() as i32;
        unsafe {
            accelerate::vvrsqrtf(y.as_mut_ptr(), x.as_ptr(), &n);
        }
        return;
    }
    vvrsqrtf_simd(y, x);
}

/// In-place `y[i] = 1 / sqrt(y[i])`.
#[inline]
pub fn vvrsqrtf_inplace(y: &mut [f32]) {
    #[cfg(target_vendor = "apple")]
    if vmath_accurate() && crate::blas::vendor_blas_allowed() {
        let n = y.len() as i32;
        unsafe {
            accelerate::vvrsqrtf(y.as_mut_ptr(), y.as_ptr(), &n);
        }
        return;
    }
    in_place(y, vvrsqrtf_simd);
}

/// `y[i] = 1 / (1 + exp(-x[i]))` (logistic sigmoid).
pub fn vvsigmoidf(y: &mut [f32], x: &[f32]) {
    assert_eq!(y.len(), x.len());
    let mut tmp = vec![0.0f32; x.len()];
    for (t, &xi) in tmp.iter_mut().zip(x.iter()) {
        *t = -xi;
    }
    vvexpf_hot_inplace(&mut tmp);
    for t in tmp.iter_mut() {
        *t += 1.0;
    }
    vvrecf(y, &tmp);
}

#[cfg(target_vendor = "apple")]
mod accelerate {
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        pub fn vvexpf(y: *mut f32, x: *const f32, n: *const i32);
        pub fn vvtanhf(y: *mut f32, x: *const f32, n: *const i32);
        pub fn vvlogf(y: *mut f32, x: *const f32, n: *const i32);
        pub fn vvsqrtf(y: *mut f32, x: *const f32, n: *const i32);
        pub fn vvrsqrtf(y: *mut f32, x: *const f32, n: *const i32);
    }
}

fn vvsqrtf_scalar(y: &mut [f32], x: &[f32]) {
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi = xi.sqrt();
    }
}

fn vvsqrtf_simd(y: &mut [f32], x: &[f32]) {
    #[cfg(rlx_cpu_neon)]
    if !crate::config::portable() {
        vvsqrtf_neon(y, x);
        return;
    }
    #[cfg(rlx_cpu_x86)]
    if !crate::config::portable() {
        return crate::simd::x86_best!(
            avx: unsafe { vvsqrtf_avx(y, x) },
            sse41: unsafe { vvsqrtf_sse41(y, x) },
            scalar: vvsqrtf_scalar(y, x),
        );
    }
    vvsqrtf_scalar(y, x);
}

fn vvrsqrtf_scalar(y: &mut [f32], x: &[f32]) {
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi = 1.0 / xi.sqrt();
    }
}

fn vvrsqrtf_simd(y: &mut [f32], x: &[f32]) {
    #[cfg(rlx_cpu_neon)]
    if !crate::config::portable() {
        vvrsqrtf_neon(y, x);
        return;
    }
    #[cfg(rlx_cpu_x86)]
    if !crate::config::portable() {
        return crate::simd::x86_best!(
            avx: unsafe { vvrsqrtf_avx(y, x) },
            sse41: unsafe { vvrsqrtf_sse41(y, x) },
            scalar: vvrsqrtf_scalar(y, x),
        );
    }
    vvrsqrtf_scalar(y, x);
}

#[cfg(rlx_cpu_neon)]
fn vvexpf_neon(y: &mut [f32], x: &[f32]) {
    use crate::kernels::neon_exp4;
    use std::arch::aarch64::*;
    let n = x.len();
    let chunks = n / 4;
    unsafe {
        for c in 0..chunks {
            let off = c * 4;
            let v = vld1q_f32(x.as_ptr().add(off));
            vst1q_f32(y.as_mut_ptr().add(off), neon_exp4(v));
        }
    }
    for i in chunks * 4..n {
        y[i] = acc_expf(x[i]);
    }
}

#[cfg(rlx_cpu_neon)]
fn vvtanhf_neon(y: &mut [f32], x: &[f32]) {
    use crate::kernels::neon_exp4;
    use std::arch::aarch64::*;
    let n = x.len();
    let chunks = n / 4;
    unsafe {
        let two = vdupq_n_f32(2.0);
        let one = vdupq_n_f32(1.0);
        for c in 0..chunks {
            let off = c * 4;
            let v = vld1q_f32(x.as_ptr().add(off));
            // tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
            let e = neon_exp4(vmulq_f32(v, two));
            let num = vsubq_f32(e, one);
            let den = vaddq_f32(e, one);
            vst1q_f32(y.as_mut_ptr().add(off), vdivq_f32(num, den));
        }
    }
    for i in chunks * 4..n {
        y[i] = acc_tanhf(x[i]);
    }
}

#[cfg(rlx_cpu_neon)]
fn vvrecf_neon(y: &mut [f32], x: &[f32]) {
    use std::arch::aarch64::*;
    let n = x.len();
    let chunks = n / 4;
    unsafe {
        let one = vdupq_n_f32(1.0);
        for c in 0..chunks {
            let off = c * 4;
            let v = vld1q_f32(x.as_ptr().add(off));
            vst1q_f32(y.as_mut_ptr().add(off), vdivq_f32(one, v));
        }
    }
    for i in chunks * 4..n {
        y[i] = 1.0 / x[i];
    }
}

#[cfg(rlx_cpu_neon)]
fn vvsqrtf_neon(y: &mut [f32], x: &[f32]) {
    use std::arch::aarch64::*;
    let n = x.len();
    let chunks = n / 4;
    unsafe {
        for c in 0..chunks {
            let off = c * 4;
            let v = vld1q_f32(x.as_ptr().add(off));
            vst1q_f32(y.as_mut_ptr().add(off), vsqrtq_f32(v));
        }
    }
    for i in chunks * 4..n {
        y[i] = x[i].sqrt();
    }
}

#[cfg(rlx_cpu_neon)]
fn vvrsqrtf_neon(y: &mut [f32], x: &[f32]) {
    use std::arch::aarch64::*;
    let n = x.len();
    let chunks = n / 4;
    unsafe {
        let one = vdupq_n_f32(1.0);
        for c in 0..chunks {
            let off = c * 4;
            let v = vld1q_f32(x.as_ptr().add(off));
            vst1q_f32(y.as_mut_ptr().add(off), vdivq_f32(one, vsqrtq_f32(v)));
        }
    }
    for i in chunks * 4..n {
        y[i] = 1.0 / x[i].sqrt();
    }
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn vvexpf_avx2(y: &mut [f32], x: &[f32]) {
    use crate::kernels::avx2_exp8;
    use std::arch::x86_64::*;
    let n = x.len();
    let chunks = n / 8;
    for c in 0..chunks {
        let off = c * 8;
        let v = _mm256_loadu_ps(x.as_ptr().add(off));
        _mm256_storeu_ps(y.as_mut_ptr().add(off), avx2_exp8(v));
    }
    for i in chunks * 8..n {
        y[i] = acc_expf(x[i]);
    }
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn vvtanhf_avx2(y: &mut [f32], x: &[f32]) {
    use crate::kernels::avx2_exp8;
    use std::arch::x86_64::*;
    let n = x.len();
    let chunks = n / 8;
    let two = _mm256_set1_ps(2.0);
    let one = _mm256_set1_ps(1.0);
    for c in 0..chunks {
        let off = c * 8;
        let v = _mm256_loadu_ps(x.as_ptr().add(off));
        let e = avx2_exp8(_mm256_mul_ps(v, two));
        let num = _mm256_sub_ps(e, one);
        let den = _mm256_add_ps(e, one);
        _mm256_storeu_ps(y.as_mut_ptr().add(off), _mm256_div_ps(num, den));
    }
    for i in chunks * 8..n {
        y[i] = acc_tanhf(x[i]);
    }
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn vvrecf_avx2(y: &mut [f32], x: &[f32]) {
    use std::arch::x86_64::*;
    let n = x.len();
    let chunks = n / 8;
    let one = _mm256_set1_ps(1.0);
    for c in 0..chunks {
        let off = c * 8;
        let v = _mm256_loadu_ps(x.as_ptr().add(off));
        _mm256_storeu_ps(y.as_mut_ptr().add(off), _mm256_div_ps(one, v));
    }
    for i in chunks * 8..n {
        y[i] = 1.0 / x[i];
    }
}

#[cfg(rlx_cpu_x86)]
macro_rules! vvexpf_vec_body {
    ($ops:ident, $y :ident, $x :ident) => {
        let n = $x.len();
        let lanes = $ops!(lanes);
        let chunks = n / lanes;
        let xp = $x.as_ptr();
        let yp = $y.as_mut_ptr();
        let mut c = 0usize;
        while c < chunks {
            let off = c * lanes;
            let v = $ops!(load xp.add(off));
            $ops!(store yp.add(off), $ops!(exp_poly v));
            c += 1;
        }
        for i in chunks * lanes..n {
            *yp.add(i) = exp_poly(*xp.add(i));
        }
    };
}

#[cfg(rlx_cpu_x86)]
crate::simd::x86_vec_levels!(
    avx = vvexpf_poly_avx,
    sse41 = vvexpf_poly_sse41,
    body = vvexpf_vec_body,
    (y: &mut [f32], x: &[f32])
);

#[cfg(rlx_cpu_x86)]
macro_rules! vvtanhf_vec_body {
    ($ops:ident, $y :ident, $x :ident) => {
        let n = $x.len();
        let lanes = $ops!(lanes);
        let chunks = n / lanes;
        let xp = $x.as_ptr();
        let yp = $y.as_mut_ptr();
        let two = $ops!(set1 2.0f32);
        let one = $ops!(set1 1.0f32);
        let mut c = 0usize;
        while c < chunks {
            let off = c * lanes;
            let v = $ops!(load xp.add(off));
            let e = $ops!(exp_poly $ops!(mul v, two));
            let num = $ops!(sub e, one);
            let den = $ops!(add e, one);
            $ops!(store yp.add(off), $ops!(div num, den));
            c += 1;
        }
        for i in chunks * lanes..n {
            *yp.add(i) = tanh_poly(*xp.add(i));
        }
    };
}

#[cfg(rlx_cpu_x86)]
crate::simd::x86_vec_levels!(
    avx = vvtanhf_poly_avx,
    sse41 = vvtanhf_poly_sse41,
    body = vvtanhf_vec_body,
    (y: &mut [f32], x: &[f32])
);

#[cfg(rlx_cpu_x86)]
fn vvtanhf_poly_scalar(y: &mut [f32], x: &[f32]) {
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi = tanh_poly(xi);
    }
}

fn vvrecf_poly_scalar(y: &mut [f32], x: &[f32]) {
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi = 1.0 / xi;
    }
}

#[cfg(rlx_cpu_x86)]
crate::simd::x86_levels!(
    avx = vvrecf_poly_avx,
    sse41 = vvrecf_poly_sse41,
    (y: &mut [f32], x: &[f32]),
    {
        for (yi, &xi) in y.iter_mut().zip(x.iter()) {
            *yi = 1.0 / xi;
        }
    }
);

#[cfg(rlx_cpu_x86)]
macro_rules! vvsqrtf_vec_body {
    ($ops:ident, $y :ident, $x :ident) => {
        let n = $x.len();
        let lanes = $ops!(lanes);
        let chunks = n / lanes;
        let xp = $x.as_ptr();
        let yp = $y.as_mut_ptr();
        let mut c = 0usize;
        while c < chunks {
            let off = c * lanes;
            let v = $ops!(load xp.add(off));
            $ops!(store yp.add(off), $ops!(sqrt v));
            c += 1;
        }
        for i in chunks * lanes..n {
            *yp.add(i) = (*xp.add(i)).sqrt();
        }
    };
}

#[cfg(rlx_cpu_x86)]
crate::simd::x86_vec_levels!(
    avx = vvsqrtf_avx,
    sse41 = vvsqrtf_sse41,
    body = vvsqrtf_vec_body,
    (y: &mut [f32], x: &[f32])
);

#[cfg(rlx_cpu_x86)]
macro_rules! vvrsqrtf_vec_body {
    ($ops:ident, $y :ident, $x :ident) => {
        let n = $x.len();
        let lanes = $ops!(lanes);
        let chunks = n / lanes;
        let xp = $x.as_ptr();
        let yp = $y.as_mut_ptr();
        let one = $ops!(set1 1.0f32);
        let mut c = 0usize;
        while c < chunks {
            let off = c * lanes;
            let v = $ops!(load xp.add(off));
            $ops!(store yp.add(off), $ops!(div one, $ops!(sqrt v)));
            c += 1;
        }
        for i in chunks * lanes..n {
            *yp.add(i) = 1.0 / (*xp.add(i)).sqrt();
        }
    };
}

#[cfg(rlx_cpu_x86)]
crate::simd::x86_vec_levels!(
    avx = vvrsqrtf_avx,
    sse41 = vvrsqrtf_sse41,
    body = vvrsqrtf_vec_body,
    (y: &mut [f32], x: &[f32])
);

#[cfg(test)]
mod tests {
    use super::*;

    fn sweep_rel(
        lo: f32,
        hi: f32,
        step: f32,
        f: impl Fn(f32) -> f32,
        want: impl Fn(f32) -> f32,
    ) -> (f32, f32) {
        let (mut worst, mut at, mut x) = (0f32, lo, lo);
        while x <= hi {
            let w = want(x);
            if w.is_finite() && w != 0.0 {
                let d = ((f(x) - w) / w).abs();
                if d > worst {
                    worst = d;
                    at = x;
                }
            }
            x += step;
        }
        (worst, at)
    }

    fn sweep(
        lo: f32,
        hi: f32,
        step: f32,
        f: impl Fn(f32) -> f32,
        want: impl Fn(f32) -> f32,
    ) -> (f32, f32) {
        let (mut worst, mut at, mut x) = (0f32, lo, lo);
        while x <= hi {
            let d = (f(x) - want(x)).abs();
            if d > worst {
                worst = d;
                at = x;
            }
            x += step;
        }
        (worst, at)
    }

    #[test]
    #[cfg(rlx_cpu_x86)]
    fn avx1_and_sse41_vmath_poly_arms_match_the_scalar_poly() {
        let n = 131usize;
        let x: Vec<f32> = (0..n)
            .map(|i| ((i * 19) % 67) as f32 * 0.31 - 10.0)
            .collect();
        let pos: Vec<f32> = (0..n).map(|i| 0.05 + i as f32 * 0.37).collect();
        let want = |vals: &[f32], f: fn(f32) -> f32| vals.iter().map(|&v| f(v)).collect::<Vec<_>>();
        let want_exp = want(&x, exp_poly);
        let want_tanh = want(&x, tanh_poly);
        let want_rec = want(&x, |v| 1.0 / v);
        let want_sqrt = want(&pos, f32::sqrt);
        let want_rsqrt = want(&pos, |v| 1.0 / v.sqrt());
        let (avx, sse) = (crate::simd::avx(), crate::simd::sse41());
        if !avx && !sse {
            eprintln!("skip: no AVX or SSE4.1 on this CPU");
            return;
        }
        for level in [0u8, 1u8] {
            if (level == 0 && !avx) || (level == 1 && !sse) {
                continue;
            }
            let (mut ge, mut gt, mut gr) = (vec![0f32; n], vec![0f32; n], vec![0f32; n]);
            let (mut gs, mut gq) = (vec![0f32; n], vec![0f32; n]);
            // SAFETY: `level` is only reached when its feature bit is set.
            unsafe {
                if level == 0 {
                    vvexpf_poly_avx(&mut ge, &x);
                    vvtanhf_poly_avx(&mut gt, &x);
                    vvrecf_poly_avx(&mut gr, &x);
                    vvsqrtf_avx(&mut gs, &pos);
                    vvrsqrtf_avx(&mut gq, &pos);
                } else {
                    vvexpf_poly_sse41(&mut ge, &x);
                    vvtanhf_poly_sse41(&mut gt, &x);
                    vvrecf_poly_sse41(&mut gr, &x);
                    vvsqrtf_sse41(&mut gs, &pos);
                    vvrsqrtf_sse41(&mut gq, &pos);
                }
            }
            let same =
                |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
            assert!(same(&ge, &want_exp), "exp level {level}");
            assert!(same(&gt, &want_tanh), "tanh level {level}");
            assert!(same(&gr, &want_rec), "rec level {level}");
            assert!(same(&gs, &want_sqrt), "sqrt level {level}");
            assert!(same(&gq, &want_rsqrt), "rsqrt level {level}");
        }
    }

    #[test]
    fn exp_poly_matches_libm_and_the_simd_arm() {
        let (worst_rel, at) = sweep_rel(-87.0, 88.0, 0.013, exp_poly, |x| x.exp());
        assert!(worst_rel < 5e-7, "exp_poly rel err {worst_rel:e} at x={at}");

        assert_eq!(exp_poly(-1000.0), exp_poly(-87.3));
        assert_eq!(exp_poly(1000.0), exp_poly(88.7));

        assert!(exp_poly(f32::NAN).is_nan(), "exp_poly swallowed a NaN");
        assert!(tanh_poly(f32::NAN).is_nan(), "tanh_poly swallowed a NaN");
        assert!(softplus_poly(f32::NAN).is_nan(), "softplus swallowed a NaN");
        assert!(log_poly(f32::NAN).is_nan(), "log_poly swallowed a NaN");
        assert!(atan_poly(f32::NAN).is_nan(), "atan_poly swallowed a NaN");
        assert!(sin_poly(f32::NAN).is_nan(), "sin_poly swallowed a NaN");

        #[cfg(rlx_cpu_x86)]
        if crate::simd::avx2_fma() {
            let x: Vec<f32> = (0..64).map(|i| i as f32 * 2.3 - 70.0).collect();
            let mut simd = vec![0f32; x.len()];
            let mut poly = vec![0f32; x.len()];
            // SAFETY: `avx2_fma()` confirmed AVX2 and FMA above.
            unsafe { vvexpf_avx2(&mut simd, &x) };
            vvexpf_poly(&mut poly, &x);
            let worst = simd
                .iter()
                .zip(&poly)
                .map(|(a, b)| ((a - b) / b.max(f32::MIN_POSITIVE)).abs())
                .fold(0f32, f32::max);
            assert!(worst < 1e-6, "exp arms diverge by {worst:e} relative");
        }
    }

    #[test]
    fn tanh_poly_matches_libm_and_saturates() {
        let (worst, at) = sweep(-20.0, 20.0, 0.0017, tanh_poly, f32::tanh);
        assert!(worst < 1e-6, "tanh_poly abs err {worst:e} at x={at}");
        assert_eq!(tanh_poly(50.0), 1.0);
        assert_eq!(tanh_poly(-50.0), -1.0);
        assert_eq!(tanh_poly(0.0), 0.0);
    }

    #[test]
    fn log_poly_matches_libm() {
        let mut worst = 0f32;
        let mut at = 0f32;
        for k in -30i32..=30 {
            let scale = 2f32.powi(k);
            let mut t = 1.0f32;
            while t < 2.0 {
                let x = t * scale;
                if x > 0.0 && x.is_finite() {
                    let rel = ((log_poly(x) - x.ln()) / x.ln().abs().max(1.0)).abs();
                    if rel > worst {
                        worst = rel;
                        at = x;
                    }
                }
                t += 0.0007;
            }
        }
        assert!(worst < 1e-6, "log_poly rel err {worst:e} at x={at}");
        let d = f32::from_bits(1);
        assert!(
            (log_poly(d) - d.ln()).abs() / d.ln().abs() < 1e-6,
            "log_poly denormal: {} vs {}",
            log_poly(d),
            d.ln()
        );
        assert_eq!(log_poly(1.0), 0.0);
        assert_eq!(log_poly(0.0), f32::NEG_INFINITY);
        assert!(log_poly(-1.0).is_nan());
    }

    #[test]
    fn softplus_family_matches_libm_including_the_tail() {
        let (worst, at) = sweep(-40.0, 40.0, 0.0031, softplus_poly, |x: f32| {
            (-(x.abs())).exp().ln_1p() + x.max(0.0)
        });
        assert!(worst < 2e-6, "softplus rel err {worst:e} at x={at}");

        for &x in &[-10.0f32, -20.0, -30.0] {
            let got = softplus_poly(x);
            let want = x.exp().ln_1p();
            assert!(got > 0.0, "softplus({x}) collapsed to {got}");
            assert!(
                (got - want).abs() / want < 1e-4,
                "softplus({x}) = {got}, want {want}"
            );
        }
        assert!((ln_1p_poly(0.0) - 0.0).abs() < 1e-9);
    }

    #[test]
    fn sin_cos_poly_matches_libm_in_range() {
        let trig = |x: f32| {
            (sin_poly(x) - x.sin())
                .abs()
                .max((cos_poly(x) - x.cos()).abs())
        };
        let (worst, at) = sweep(-TRIG_FAST_MAX, TRIG_FAST_MAX, 0.937, trig, |_| 0.0);
        assert!(worst < 5e-7, "sin/cos abs err {worst:e} at x={at}");
        let (worst_near, _) = sweep(-6.3, 6.3, 0.0003, trig, |_| 0.0);
        assert!(worst_near < 2e-7, "sin/cos near origin {worst_near:e}");
        let (worst_atan, _) = sweep(-200.0, 200.0, 0.0017, atan_poly, f32::atan);
        assert!(worst_atan < 1e-6, "atan abs err {worst_atan:e}");
        assert_eq!(atan_poly(0.0), 0.0);

        let big = [TRIG_FAST_MAX * 4.0, -1e7, 3e8];
        let mut y = big;
        vvsinf_fast_inplace(&mut y);
        for (i, &b) in big.iter().enumerate() {
            assert_eq!(y[i], b.sin(), "guard did not fall back to libm at {b}");
        }
    }

    #[test]
    fn tan_poly_matches_libm_including_at_the_poles() {
        let (worst, at) = sweep_rel(-30.0, 30.0, 0.00037, tan_poly, f32::tan);
        assert!(worst < 1e-5, "tan rel err {worst:e} at x={at}");

        for k in -3i32..=3 {
            let pole = std::f32::consts::FRAC_PI_2 + (k as f32) * std::f32::consts::PI;
            for &d in &[1e-3f32, 1e-4, 1e-5, 0.0, -1e-5, -1e-4, -1e-3] {
                let x = pole + d;
                let want = x.tan();
                let got = tan_poly(x);
                assert!(got.is_finite(), "tan_poly({x}) = {got}");
                let rel = ((got - want) / want).abs();
                assert!(
                    rel < 1e-5,
                    "near pole x={x} (k={k}, d={d}): got {got}, want {want}, rel {rel:e}"
                );
            }
        }
        let at_pole = tan_poly(std::f32::consts::FRAC_PI_2);
        assert!(
            at_pole.is_finite() && at_pole.abs() > 1e6,
            "at pole: {at_pole}"
        );
        assert_eq!(tan_poly(0.0), 0.0);
    }

    #[test]
    fn the_vector_entry_points_match_libm() {
        let x: Vec<f32> = (1..100).map(|i| i as f32 * 0.13).collect();
        let mut y = vec![0.0f32; x.len()];
        let cases: [(&str, fn(&mut [f32], &[f32]), fn(&mut [f32]), fn(f32) -> f32); 5] = [
            ("vvlogf", vvlogf, vvlogf_inplace, f32::ln),
            ("vvsqrtf", vvsqrtf, vvsqrtf_inplace, f32::sqrt),
            ("vvrsqrtf", vvrsqrtf, vvrsqrtf_inplace, |v| 1.0 / v.sqrt()),
            ("vvexpf", vvexpf, vvexpf_inplace, f32::exp),
            ("vvtanhf", vvtanhf, vvtanhf_inplace, f32::tanh),
        ];
        let worst = |got: &[f32], want: &[f32]| {
            got.iter()
                .zip(want)
                .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
                .fold(0f32, f32::max)
        };
        for (name, out, inp, scalar) in cases {
            let want: Vec<f32> = x.iter().map(|&v| scalar(v)).collect();
            out(&mut y, &x);
            assert!(worst(&y, &want) < 1e-4, "{name} vs libm");
            let mut inplace = x.clone();
            inp(&mut inplace);
            assert!(worst(&inplace, &want) < 1e-4, "{name} in place");
        }
    }

    #[test]
    fn vvrecf_and_vvsigmoidf_match_their_scalar_forms() {
        let x = vec![0.5f32, 1.0, 2.0, 4.0, -1.0];
        let mut y = vec![0.0f32; x.len()];
        vvrecf(&mut y, &x);
        assert!((y[1] - 1.0).abs() < 1e-6);
        assert!((y[2] - 0.5).abs() < 1e-6);
        let mut recip_inplace = x.clone();
        vvrecf_inplace(&mut recip_inplace);
        assert_eq!(recip_inplace, y);

        let x = vec![0.0f32, 10.0, -10.0];
        let mut y = vec![0.0f32; 3];
        vvsigmoidf(&mut y, &x);
        assert!((y[0] - 0.5).abs() < 1e-5);
        assert!(y[1] > 0.999);
        assert!(y[2] < 0.001);
    }

    #[test]
    fn inplace_matches_out_of_place_bitwise() {
        type K = (fn(&mut [f32], &[f32]), fn(&mut [f32]));
        let kernels: [(&str, K); 5] = [
            ("exp_fast", (vvexpf_fast, vvexpf_fast_inplace)),
            ("tanh_fast", (vvtanhf_fast, vvtanhf_fast_inplace)),
            ("rec", (vvrecf, vvrecf_inplace)),
            ("sqrt", (vvsqrtf, vvsqrtf_inplace)),
            ("rsqrt", (vvrsqrtf, vvrsqrtf_inplace)),
        ];
        for n in [1usize, 3, 255, 256, 257, 1027] {
            let x: Vec<f32> = (0..n)
                .map(|i| 0.01 + (i as f32 * 0.37).sin().abs() * 4.0)
                .collect();
            for (name, (out, inp)) in kernels {
                let mut want = vec![0.0; n];
                out(&mut want, &x);
                let mut got = x.clone();
                inp(&mut got);
                let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&want), "{name} n={n}");
            }
        }
    }
}
