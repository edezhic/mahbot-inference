// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! x86-64 vector capability helpers, capped through `mahbot_rlx_ir::cpu_features`.

pub(crate) use mahbot_rlx_ir::cpu_features::{avx, avx2, avx2_fma, fma, sse41, vnni_form};

/// Collapse the runtime x86 dispatch chain; branch expressions are evaluated lazily.
macro_rules! x86_best {
    (avx2: $avx2:expr, avx: $avx:expr, sse41: $sse:expr, scalar: $scalar:expr $(,)?) => {{
        if $crate::simd::avx2_fma() {
            $avx2
        } else if $crate::simd::avx() {
            $avx
        } else if $crate::simd::sse41() {
            $sse
        } else {
            $scalar
        }
    }};
    (avx2_only: $avx2:expr, avx: $avx:expr, sse41: $sse:expr, scalar: $scalar:expr $(,)?) => {{
        if $crate::simd::avx2() {
            $avx2
        } else if $crate::simd::avx() {
            $avx
        } else if $crate::simd::sse41() {
            $sse
        } else {
            $scalar
        }
    }};
    (avx: $avx:expr, sse41: $sse:expr, scalar: $scalar:expr $(,)?) => {{
        if $crate::simd::avx() {
            $avx
        } else if $crate::simd::sse41() {
            $sse
        } else {
            $scalar
        }
    }};
}

pub(crate) use x86_best;

/// Generate the AVX1, SSE4.1 and optionally scalar copies of one kernel from a single body.
macro_rules! x86_levels {
    (
        avx = $avx:ident,
        sse41 = $sse:ident,
        scalar = $scalar:ident,
        ($($arg:ident : $ty:ty),* $(,)?),
        $body:block
    ) => {
        $crate::simd::x86_levels!(@avx $avx, ($($arg : $ty),*), $body);
        $crate::simd::x86_levels!(@sse $sse, ($($arg : $ty),*), $body);
        pub(crate) fn $scalar($($arg: $ty),*) $body
    };
    (
        avx = $avx:ident,
        sse41 = $sse:ident,
        ($($arg:ident : $ty:ty),* $(,)?),
        $body:block
    ) => {
        $crate::simd::x86_levels!(@avx $avx, ($($arg : $ty),*), $body);
        $crate::simd::x86_levels!(@sse $sse, ($($arg : $ty),*), $body);
    };
    (@avx $name:ident, ($($arg:ident : $ty:ty),*), $body:block) => {
        #[target_feature(enable = "avx")]
        pub(crate) unsafe fn $name($($arg: $ty),*) $body
    };
    (@sse $name:ident, ($($arg:ident : $ty:ty),*), $body:block) => {
        #[target_feature(enable = "sse4.1")]
        pub(crate) unsafe fn $name($($arg: $ty),*) $body
    };
}

pub(crate) use x86_levels;

/// Generate the AVX1 and SSE4.1 copies of one explicit-intrinsic kernel from one body macro.
macro_rules! x86_vec_levels {
    (
        avx = $avx:ident,
        sse41 = $sse:ident,
        body = $body:ident,
        ($($arg:ident : $ty:ty),* $(,)?)
    ) => {
        #[target_feature(enable = "avx")]
        #[allow(unsafe_op_in_unsafe_fn)]
        pub(crate) unsafe fn $avx($($arg: $ty),*) {
            $body!(x86_ops_avx, $($arg),*);
        }
        #[target_feature(enable = "sse4.1")]
        #[allow(unsafe_op_in_unsafe_fn)]
        pub(crate) unsafe fn $sse($($arg: $ty),*) {
            $body!(x86_ops_sse, $($arg),*);
        }
    };
}

pub(crate) use x86_vec_levels;

#[cfg(rlx_cpu_x86)]
macro_rules! x86_ops_avx {
    (lanes) => {
        8usize
    };
    (zero) => {
        std::arch::x86_64::_mm256_setzero_ps()
    };
    (set1 $v:expr) => {
        std::arch::x86_64::_mm256_set1_ps($v)
    };
    (load $p:expr) => {
        std::arch::x86_64::_mm256_loadu_ps($p)
    };
    (store $p:expr, $v:expr) => {
        std::arch::x86_64::_mm256_storeu_ps($p, $v)
    };
    (add $a:expr, $b:expr) => {
        std::arch::x86_64::_mm256_add_ps($a, $b)
    };
    (sub $a:expr, $b:expr) => {
        std::arch::x86_64::_mm256_sub_ps($a, $b)
    };
    (mul $a:expr, $b:expr) => {
        std::arch::x86_64::_mm256_mul_ps($a, $b)
    };
    (div $a:expr, $b:expr) => {
        std::arch::x86_64::_mm256_div_ps($a, $b)
    };
    (madd $a:expr, $b:expr, $c:expr) => {
        std::arch::x86_64::_mm256_add_ps($c, std::arch::x86_64::_mm256_mul_ps($a, $b))
    };
    (sqrt $a:expr) => {
        std::arch::x86_64::_mm256_sqrt_ps($a)
    };
    (max $a:expr, $b:expr) => {
        std::arch::x86_64::_mm256_max_ps($a, $b)
    };
    (min $a:expr, $b:expr) => {
        std::arch::x86_64::_mm256_min_ps($a, $b)
    };
    (neg $a:expr) => {
        std::arch::x86_64::_mm256_sub_ps(std::arch::x86_64::_mm256_setzero_ps(), $a)
    };
    (abs $a:expr) => {
        $crate::simd::abs_avx8($a)
    };
    (cmp_ge $a:expr, $b:expr) => {
        std::arch::x86_64::_mm256_cmp_ps::<{ std::arch::x86_64::_CMP_GE_OQ }>($a, $b)
    };
    (cmp_gt $a:expr, $b:expr) => {
        std::arch::x86_64::_mm256_cmp_ps::<{ std::arch::x86_64::_CMP_GT_OQ }>($a, $b)
    };
    (cmp_unord $a:expr, $b:expr) => {
        std::arch::x86_64::_mm256_cmp_ps::<{ std::arch::x86_64::_CMP_UNORD_Q }>($a, $b)
    };
    (blend $a:expr, $b:expr, $m:expr) => {
        std::arch::x86_64::_mm256_blendv_ps($a, $b, $m)
    };
    (hsum $v:expr) => {
        $crate::simd::hsum_avx8($v)
    };
    (hmax $v:expr) => {
        $crate::simd::hmax_avx8($v)
    };
    (exp_poly $x:expr) => {
        $crate::vmath::exp_poly_avx8($x)
    };
    (log_poly_ge1 $x:expr) => {
        $crate::vmath::log_poly_ge1_avx8($x)
    };
    (exp_scale $p:expr, $n:expr) => {
        $crate::simd::exp_scale_avx8($p, $n)
    };
    (log_exp_field $x:expr) => {
        $crate::simd::log_exp_field_avx8($x)
    };
    (log_mantissa $x:expr) => {
        $crate::simd::log_mantissa_avx8($x)
    };
}

#[cfg(rlx_cpu_x86)]
pub(crate) use x86_ops_avx;

/// The 8-lane op set with a fused `madd` (`_mm256_fmadd_ps`, needs AVX and FMA — not AVX2); every
/// other op is [`x86_ops_avx`].
#[cfg(rlx_cpu_x86)]
macro_rules! x86_ops_avx_fma {
    (madd $a:expr, $b:expr, $c:expr) => {
        std::arch::x86_64::_mm256_fmadd_ps($a, $b, $c)
    };
    ($($op:tt)*) => {
        $crate::simd::x86_ops_avx!($($op)*)
    };
}

#[cfg(rlx_cpu_x86)]
pub(crate) use x86_ops_avx_fma;

#[cfg(rlx_cpu_x86)]
macro_rules! x86_ops_sse {
    (lanes) => {
        4usize
    };
    (zero) => {
        std::arch::x86_64::_mm_setzero_ps()
    };
    (set1 $v:expr) => {
        std::arch::x86_64::_mm_set1_ps($v)
    };
    (load $p:expr) => {
        std::arch::x86_64::_mm_loadu_ps($p)
    };
    (store $p:expr, $v:expr) => {
        std::arch::x86_64::_mm_storeu_ps($p, $v)
    };
    (add $a:expr, $b:expr) => {
        std::arch::x86_64::_mm_add_ps($a, $b)
    };
    (sub $a:expr, $b:expr) => {
        std::arch::x86_64::_mm_sub_ps($a, $b)
    };
    (mul $a:expr, $b:expr) => {
        std::arch::x86_64::_mm_mul_ps($a, $b)
    };
    (div $a:expr, $b:expr) => {
        std::arch::x86_64::_mm_div_ps($a, $b)
    };
    (madd $a:expr, $b:expr, $c:expr) => {
        std::arch::x86_64::_mm_add_ps($c, std::arch::x86_64::_mm_mul_ps($a, $b))
    };
    (sqrt $a:expr) => {
        std::arch::x86_64::_mm_sqrt_ps($a)
    };
    (max $a:expr, $b:expr) => {
        std::arch::x86_64::_mm_max_ps($a, $b)
    };
    (min $a:expr, $b:expr) => {
        std::arch::x86_64::_mm_min_ps($a, $b)
    };
    (neg $a:expr) => {
        std::arch::x86_64::_mm_sub_ps(std::arch::x86_64::_mm_setzero_ps(), $a)
    };
    (abs $a:expr) => {
        $crate::simd::abs_sse4($a)
    };
    (cmp_ge $a:expr, $b:expr) => {
        std::arch::x86_64::_mm_cmp_ps::<{ std::arch::x86_64::_CMP_GE_OQ }>($a, $b)
    };
    (cmp_gt $a:expr, $b:expr) => {
        std::arch::x86_64::_mm_cmp_ps::<{ std::arch::x86_64::_CMP_GT_OQ }>($a, $b)
    };
    (cmp_unord $a:expr, $b:expr) => {
        std::arch::x86_64::_mm_cmp_ps::<{ std::arch::x86_64::_CMP_UNORD_Q }>($a, $b)
    };
    (blend $a:expr, $b:expr, $m:expr) => {
        std::arch::x86_64::_mm_blendv_ps($a, $b, $m)
    };
    (hsum $v:expr) => {
        $crate::simd::hsum_sse4($v)
    };
    (hmax $v:expr) => {
        $crate::simd::hmax_sse4($v)
    };
    (exp_poly $x:expr) => {
        $crate::vmath::exp_poly_sse4($x)
    };
    (log_poly_ge1 $x:expr) => {
        $crate::vmath::log_poly_ge1_sse4($x)
    };
    (exp_scale $p:expr, $n:expr) => {
        $crate::simd::exp_scale_sse4($p, $n)
    };
    (log_exp_field $x:expr) => {
        $crate::simd::log_exp_field_sse4($x)
    };
    (log_mantissa $x:expr) => {
        $crate::simd::log_mantissa_sse4($x)
    };
}

#[cfg(rlx_cpu_x86)]
pub(crate) use x86_ops_sse;

#[cfg(rlx_cpu_x86)]
#[inline(always)]
unsafe fn exp_scale_half(
    p: std::arch::x86_64::__m128,
    n: std::arch::x86_64::__m128,
) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    unsafe {
        let ni = _mm_cvttps_epi32(n);
        let shifted = _mm_slli_epi32::<23>(ni);
        _mm_castsi128_ps(_mm_add_epi32(_mm_castps_si128(p), shifted))
    }
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "avx")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn exp_scale_avx8(
    p: std::arch::x86_64::__m256,
    n: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let lo = exp_scale_half(_mm256_castps256_ps128(p), _mm256_castps256_ps128(n));
    let hi = exp_scale_half(_mm256_extractf128_ps::<1>(p), _mm256_extractf128_ps::<1>(n));
    _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lo), hi)
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "sse4.1")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn exp_scale_sse4(
    p: std::arch::x86_64::__m128,
    n: std::arch::x86_64::__m128,
) -> std::arch::x86_64::__m128 {
    exp_scale_half(p, n)
}

#[cfg(rlx_cpu_x86)]
#[inline(always)]
unsafe fn log_exp_field_half(v: std::arch::x86_64::__m128) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    unsafe {
        let bits = _mm_castps_si128(v);
        let e = _mm_and_si128(_mm_srli_epi32::<23>(bits), _mm_set1_epi32(0xff));
        _mm_cvtepi32_ps(_mm_sub_epi32(e, _mm_set1_epi32(127)))
    }
}

#[cfg(rlx_cpu_x86)]
#[inline(always)]
unsafe fn log_mantissa_half(v: std::arch::x86_64::__m128) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    unsafe {
        let bits = _mm_castps_si128(v);
        let mant = _mm_or_si128(
            _mm_and_si128(bits, _mm_set1_epi32(0x007f_ffff)),
            _mm_set1_epi32(0x3f80_0000),
        );
        _mm_castsi128_ps(mant)
    }
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "avx")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn log_exp_field_avx8(v: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let lo = log_exp_field_half(_mm256_castps256_ps128(v));
    let hi = log_exp_field_half(_mm256_extractf128_ps::<1>(v));
    _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lo), hi)
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "sse4.1")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn log_exp_field_sse4(v: std::arch::x86_64::__m128) -> std::arch::x86_64::__m128 {
    log_exp_field_half(v)
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "avx")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn log_mantissa_avx8(v: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let lo = log_mantissa_half(_mm256_castps256_ps128(v));
    let hi = log_mantissa_half(_mm256_extractf128_ps::<1>(v));
    _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lo), hi)
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "sse4.1")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn log_mantissa_sse4(v: std::arch::x86_64::__m128) -> std::arch::x86_64::__m128 {
    log_mantissa_half(v)
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "avx")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn abs_avx8(v: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let m128 = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
    let mask = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(m128), m128);
    _mm256_and_ps(v, mask)
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "sse4.1")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn abs_sse4(v: std::arch::x86_64::__m128) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    _mm_and_ps(v, _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff)))
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "avx")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn hsum_avx8(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let s4 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
    _mm_cvtss_f32(s1)
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "sse4.1")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn hsum_sse4(v: std::arch::x86_64::__m128) -> f32 {
    use std::arch::x86_64::*;
    let s2 = _mm_add_ps(v, _mm_movehl_ps(v, v));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
    _mm_cvtss_f32(s1)
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "avx")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn hmax_avx8(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let s4 = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s2 = _mm_max_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_max_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
    _mm_cvtss_f32(s1)
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "sse4.1")]
#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn hmax_sse4(v: std::arch::x86_64::__m128) -> f32 {
    use std::arch::x86_64::*;
    let s2 = _mm_max_ps(v, _mm_movehl_ps(v, v));
    let s1 = _mm_max_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
    _mm_cvtss_f32(s1)
}
