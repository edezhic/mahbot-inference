// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! SIMD kernels for fused operations. These are the production fused CPU kernels.

use crate::pool;
#[cfg(rlx_cpu_x86)]
use crate::simd::{x86_ops_avx, x86_ops_sse};

// ── NEON vectorized exp ─────────────────────────────────────────────────

/// NEON vectorized exp(x) for 4 floats.
#[cfg(rlx_cpu_neon)]
#[inline(always)]
#[allow(unsafe_op_in_unsafe_fn)]
pub unsafe fn neon_exp4(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let x = vmaxq_f32(x, vdupq_n_f32(-87.3));
    let x = vminq_f32(x, vdupq_n_f32(88.7));
    let inv_ln2 = vdupq_n_f32(std::f32::consts::LOG2_E);
    let ln2_hi = vdupq_n_f32(0.693_145_75);
    let ln2_lo = vdupq_n_f32(1.428_606_8e-6);
    let n = vrndnq_f32(vmulq_f32(x, inv_ln2));
    let r = vfmsq_f32(vfmsq_f32(x, n, ln2_hi), n, ln2_lo);
    let c1 = vdupq_n_f32(1.0);
    let mut p = vdupq_n_f32(0.001_388_888_9);
    p = vfmaq_f32(vdupq_n_f32(0.008_333_334), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.041_666_668), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.166_666_67), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5), p, r);
    p = vfmaq_f32(c1, p, r);
    p = vfmaq_f32(c1, p, r);
    let ni = vcvtq_s32_f32(n);
    vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(ni, 23)))
}

/// AVX2+FMA vectorised exp(x) for 8 floats.
#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "avx2", enable = "fma")]
// Cody–Waite ln2 split (`ln2_hi`/`ln2_lo`) and the Taylor coefficients below are written at full
// precision on purpose — each rounds to the intended nearest-f32, and truncating the literals would
// move the hand-tuned polynomial. Silence the pedantic precision lint rather than degrade the
// approximation.
#[allow(unsafe_op_in_unsafe_fn, clippy::excessive_precision)]
pub unsafe fn avx2_exp8(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x = _mm256_max_ps(x, _mm256_set1_ps(-87.3));
    let x = _mm256_min_ps(x, _mm256_set1_ps(88.7));
    let inv_ln2 = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693145751953125);
    let ln2_lo = _mm256_set1_ps(1.428606765330187e-6);
    // n = round(x / ln2)  (round-to-nearest-even)
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        x, inv_ln2,
    ));
    // r = x − n·ln2_hi − n·ln2_lo
    let r = _mm256_fnmadd_ps(n, ln2_lo, _mm256_fnmadd_ps(n, ln2_hi, x));
    let c1 = _mm256_set1_ps(1.0);
    let mut p = _mm256_set1_ps(0.001388888888888889);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.008333333333333333));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.041666666666666664));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.16666666666666666));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, r, c1);
    p = _mm256_fmadd_ps(p, r, c1);
    // 2^n via integer-bias trick on the f32 exponent field.
    let ni = _mm256_cvtps_epi32(n);
    let shifted = _mm256_slli_epi32::<23>(ni);
    _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), shifted))
}

// ── Fused bias + GELU ───────────────────────────────────────────────────

/// Fused bias addition + GELU activation on a [m, n] buffer.
#[cfg(rlx_cpu_neon)]
pub fn bias_gelu(data: &mut [f32], bias: &[f32], m: usize, n: usize) {
    if crate::config::portable() {
        return portable_bias_gelu(data, bias, m, n);
    }
    use std::arch::aarch64::*;
    let chunks = n / 4;
    unsafe {
        let half = vdupq_n_f32(0.5);
        let one = vdupq_n_f32(1.0);
        let inv_sqrt2 = vdupq_n_f32(std::f32::consts::FRAC_1_SQRT_2);
        let p = vdupq_n_f32(0.3275911);
        let a1 = vdupq_n_f32(0.254_829_6);
        let a2 = vdupq_n_f32(-0.284_496_72);
        let a3 = vdupq_n_f32(1.421_413_8);
        let a4 = vdupq_n_f32(-1.453_152_1);
        let a5 = vdupq_n_f32(1.061_405_4);
        let neg_one = vdupq_n_f32(-1.0);
        let zero = vdupq_n_f32(0.0);

        for row in 0..m {
            let base = row * n;
            for c in 0..chunks {
                let off = base + c * 4;
                let ptr = data.as_mut_ptr().add(off);
                let x = vaddq_f32(vld1q_f32(ptr), vld1q_f32(bias.as_ptr().add(c * 4)));
                let erf_arg = vmulq_f32(x, inv_sqrt2);
                let xa = vabsq_f32(erf_arg);
                let sign = vbslq_f32(vcgeq_f32(erf_arg, zero), one, neg_one);
                let denom = vfmaq_f32(one, p, xa);
                let t = vdivq_f32(one, denom);
                let mut y = a5;
                y = vfmaq_f32(a4, y, t);
                y = vfmaq_f32(a3, y, t);
                y = vfmaq_f32(a2, y, t);
                y = vfmaq_f32(a1, y, t);
                y = vmulq_f32(y, t);
                let exp_val = neon_exp4(vnegq_f32(vmulq_f32(xa, xa)));
                let erf_val = vmulq_f32(sign, vfmsq_f32(one, y, exp_val));
                vst1q_f32(ptr, vmulq_f32(x, vmulq_f32(half, vaddq_f32(one, erf_val))));
            }
            for i in (chunks * 4)..n {
                let x = data[base + i] + bias[i];
                data[base + i] = scalar_gelu(x);
            }
        }
    }
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::excessive_precision)]
pub(crate) unsafe fn bias_gelu_avx2(data: &mut [f32], bias: &[f32], m: usize, n: usize) {
    use std::arch::x86_64::*;
    let chunks = n / 8;
    unsafe {
        let half = _mm256_set1_ps(0.5);
        let one = _mm256_set1_ps(1.0);
        let inv_sqrt2 = _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2);
        let p = _mm256_set1_ps(0.3275911);
        let a1 = _mm256_set1_ps(0.254829592);
        let a2 = _mm256_set1_ps(-0.284496736);
        let a3 = _mm256_set1_ps(1.421413741);
        let a4 = _mm256_set1_ps(-1.453152027);
        let a5 = _mm256_set1_ps(1.061405429);
        let neg_one = _mm256_set1_ps(-1.0);
        let zero = _mm256_set1_ps(0.0);
        // Sign bit mask for fabs via AND with 0x7fffffff.
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));

        for row in 0..m {
            let base = row * n;
            for c in 0..chunks {
                let off = base + c * 8;
                let ptr = data.as_mut_ptr().add(off);
                let x = _mm256_add_ps(
                    _mm256_loadu_ps(ptr),
                    _mm256_loadu_ps(bias.as_ptr().add(c * 8)),
                );
                let erf_arg = _mm256_mul_ps(x, inv_sqrt2);
                let xa = _mm256_and_ps(erf_arg, abs_mask);
                // sign = (erf_arg >= 0) ? 1 : -1
                let ge0 = _mm256_cmp_ps::<_CMP_GE_OQ>(erf_arg, zero);
                let sign = _mm256_blendv_ps(neg_one, one, ge0);
                let denom = _mm256_fmadd_ps(p, xa, one);
                let t = _mm256_div_ps(one, denom);
                let mut y = a5;
                y = _mm256_fmadd_ps(y, t, a4);
                y = _mm256_fmadd_ps(y, t, a3);
                y = _mm256_fmadd_ps(y, t, a2);
                y = _mm256_fmadd_ps(y, t, a1);
                y = _mm256_mul_ps(y, t);
                let exp_val = avx2_exp8(_mm256_sub_ps(zero, _mm256_mul_ps(xa, xa)));
                // erf = sign * (1 - y*exp(-xa^2))
                let erf_val = _mm256_mul_ps(sign, _mm256_fnmadd_ps(y, exp_val, one));
                _mm256_storeu_ps(
                    ptr,
                    _mm256_mul_ps(x, _mm256_mul_ps(half, _mm256_add_ps(one, erf_val))),
                );
            }
            for i in (chunks * 8)..n {
                let x = data[base + i] + bias[i];
                data[base + i] = scalar_gelu(x);
            }
        }
    }
}

#[cfg(rlx_cpu_x86)]
macro_rules! bias_gelu_vec_body {
    ($ops:ident, $data :ident, $bias :ident, $m :ident, $n :ident) => {
        let lanes = $ops!(lanes);
        let chunks = $n / lanes;
        let data_ptr = $data.as_mut_ptr();
        let bias_ptr = $bias.as_ptr();
        let half = $ops!(set1 0.5f32);
        let one = $ops!(set1 1.0f32);
        let inv_sqrt2 = $ops!(set1 std::f32::consts::FRAC_1_SQRT_2);
        let p = $ops!(set1 0.3275911f32);
        let a1 = $ops!(set1 0.2548296f32);
        let a2 = $ops!(set1 -0.28449672f32);
        let a3 = $ops!(set1 1.4214138f32);
        let a4 = $ops!(set1 -1.4531521f32);
        let a5 = $ops!(set1 1.0614054f32);
        let neg_one = $ops!(set1 -1.0f32);
        let zero = $ops!(set1 0.0f32);
        let mut row = 0usize;
        while row < $m {
            let base = row * $n;
            let mut c = 0usize;
            while c < chunks {
                let off = base + c * lanes;
                let ptr = data_ptr.add(off);
                let x = $ops!(add $ops!(load ptr), $ops!(load bias_ptr.add(c * lanes)));
                let erf_arg = $ops!(mul x, inv_sqrt2);
                let xa = $ops!(abs erf_arg);
                let ge0 = $ops!(cmp_ge erf_arg, zero);
                let sign = $ops!(blend neg_one, one, ge0);
                let denom = $ops!(add one, $ops!(mul p, xa));
                let t = $ops!(div one, denom);
                let mut y = $ops!(mul t, a5);
                y = $ops!(add y, a4);
                y = $ops!(mul t, y);
                y = $ops!(add y, a3);
                y = $ops!(mul t, y);
                y = $ops!(add y, a2);
                y = $ops!(mul t, y);
                y = $ops!(add y, a1);
                y = $ops!(mul t, y);
                let exp_val = $ops!(exp_poly $ops!(mul $ops!(neg xa), xa));
                let erf = $ops!(mul sign, $ops!(sub one, $ops!(mul y, exp_val)));
                let out = $ops!(mul $ops!(mul x, half), $ops!(add one, erf));
                $ops!(store ptr, out);
                c += 1;
            }
            for i in chunks * lanes..$n {
                let idx = base + i;
                *data_ptr.add(idx) = scalar_gelu(*data_ptr.add(idx) + *bias_ptr.add(i));
            }
            row += 1;
        }
    };
}

#[cfg(rlx_cpu_x86)]
crate::simd::x86_vec_levels!(
    avx = bias_gelu_avx,
    sse41 = bias_gelu_sse41,
    body = bias_gelu_vec_body,
    (data: &mut [f32], bias: &[f32], m: usize, n: usize)
);

/// Portable bias + erf-GELU: x86-64's runtime fallback, so one binary covers AVX2 hosts and pre-AVX
/// ones (every Atom through Tremont) without recompiling.
#[cfg(rlx_cpu_x86)]
fn bias_gelu_scalar(data: &mut [f32], bias: &[f32], m: usize, n: usize) {
    for row in 0..m {
        let base = row * n;
        for i in 0..n {
            let x = data[base + i] + bias[i];
            data[base + i] = scalar_gelu(x);
        }
    }
}

/// x86-64 bias + GELU. Dispatched on CPUID at runtime rather than on `cfg(target_feature)`: a
/// compile-time gate meant the portable build lost the AVX2 kernel entirely and the only way to get it
/// was a `-C target-cpu=native` artifact that SIGILLs on an Atom.
#[cfg(rlx_cpu_x86)]
pub fn bias_gelu(data: &mut [f32], bias: &[f32], m: usize, n: usize) {
    if crate::config::portable() {
        return portable_bias_gelu(data, bias, m, n);
    }
    crate::simd::x86_best!(
        avx2: unsafe { bias_gelu_avx2(data, bias, m, n) },
        avx: unsafe { bias_gelu_avx(data, bias, m, n) },
        sse41: unsafe { bias_gelu_sse41(data, bias, m, n) },
        scalar: bias_gelu_scalar(data, bias, m, n),
    );
}

/// The AVX2 kernel's arithmetic ([`crate::avx2_mirror`]), so a wasm run rounds like Linux x86-64.
#[cfg(not(any(rlx_cpu_neon, rlx_cpu_x86)))]
pub use self::portable_bias_gelu as bias_gelu;

pub fn portable_bias_gelu(data: &mut [f32], bias: &[f32], m: usize, n: usize) {
    crate::avx2_mirror::bias_gelu(data, bias, m, n);
}

/// SwiGLU over `outer` rows: `out[i] = up[i] · silu(gate[i])`, where each input row holds the two
/// halves concatenated (`gate_first` says which comes first).
pub fn swiglu_rows(inp: &[f32], out: &mut [f32], outer: usize, n: usize, gate_first: bool) {
    debug_assert!(inp.len() >= outer * 2 * n && out.len() >= outer * n);
    #[cfg(rlx_cpu_x86)]
    if !crate::config::portable() {
        crate::simd::x86_best!(
            avx: unsafe { swiglu_rows_avx(inp, out, outer, n, gate_first) },
            sse41: unsafe { swiglu_rows_sse41(inp, out, outer, n, gate_first) },
            scalar: swiglu_rows_scalar(inp, out, outer, n, gate_first),
        );
        return;
    }
    swiglu_rows_scalar(inp, out, outer, n, gate_first);
}

#[inline(always)]
fn swiglu_one(g: f32, up: f32) -> f32 {
    up * (g / (1.0 + crate::vmath::exp_poly(-g)))
}

fn swiglu_rows_scalar(inp: &[f32], out: &mut [f32], outer: usize, n: usize, gate_first: bool) {
    for o in 0..outer {
        let in_row = &inp[o * 2 * n..(o + 1) * 2 * n];
        let out_row = &mut out[o * n..(o + 1) * n];
        let (gate, up) = if gate_first {
            (&in_row[..n], &in_row[n..])
        } else {
            (&in_row[n..], &in_row[..n])
        };
        for i in 0..n {
            out_row[i] = swiglu_one(gate[i], up[i]);
        }
    }
}

#[cfg(rlx_cpu_x86)]
macro_rules! swiglu_vec_body {
    ($ops:ident, $inp :ident, $out :ident, $outer :ident, $n :ident, $gate_first :ident) => {
        let lanes = $ops!(lanes);
        let chunks = $n / lanes;
        let inp_ptr = $inp.as_ptr();
        let out_ptr = $out.as_mut_ptr();
        let one = $ops!(set1 1.0f32);
        let mut o = 0usize;
        while o < $outer {
            let base = o * 2 * $n;
            let out_base = o * $n;
            let (gate_base, up_base) = if $gate_first {
                (base, base + $n)
            } else {
                (base + $n, base)
            };
            let mut c = 0usize;
            while c < chunks {
                let off = c * lanes;
                let g = $ops!(load inp_ptr.add(gate_base + off));
                let up = $ops!(load inp_ptr.add(up_base + off));
                let denom = $ops!(add one, $ops!(exp_poly $ops!(neg g)));
                let silu = $ops!(div g, denom);
                $ops!(store out_ptr.add(out_base + off), $ops!(mul up, silu));
                c += 1;
            }
            for i in chunks * lanes..$n {
                let g = *inp_ptr.add(gate_base + i);
                let up = *inp_ptr.add(up_base + i);
                *out_ptr.add(out_base + i) = swiglu_one(g, up);
            }
            o += 1;
        }
    };
}

#[cfg(rlx_cpu_x86)]
crate::simd::x86_vec_levels!(
    avx = swiglu_rows_avx,
    sse41 = swiglu_rows_sse41,
    body = swiglu_vec_body,
    (
        inp: &[f32],
        out: &mut [f32],
        outer: usize,
        n: usize,
        gate_first: bool
    )
);

/// Parallel bias + GELU across thread pool.
pub fn par_bias_gelu(data: &mut [f32], bias: &[f32], m: usize, n: usize) {
    let cfg = crate::config::RuntimeConfig::global();
    if m * n < cfg.par_threshold || m < cfg.min_rows_per_thread {
        bias_gelu(data, bias, m, n);
        return;
    }
    let data_ptr = data.as_mut_ptr() as usize;
    let bias_ptr = bias.as_ptr() as usize;
    pool::par_for(m, cfg.min_rows_per_thread, &|off, cnt| unsafe {
        let d = std::slice::from_raw_parts_mut((data_ptr as *mut f32).add(off * n), cnt * n);
        let b = std::slice::from_raw_parts(bias_ptr as *const f32, n);
        bias_gelu(d, b, cnt, n);
    });
}

// ── Fused SiLU ──────────────────────────────────────────────────────────

/// SiLU (Swish) in-place: x / (1 + exp(-x))
#[cfg(rlx_cpu_neon)]
pub fn silu_inplace(data: &mut [f32]) {
    if crate::config::portable() {
        return portable_silu_inplace(data);
    }
    use std::arch::aarch64::*;
    let chunks = data.len() / 4;
    unsafe {
        let one = vdupq_n_f32(1.0);
        for c in 0..chunks {
            let ptr = data.as_mut_ptr().add(c * 4);
            let x = vld1q_f32(ptr);
            let exp_neg = neon_exp4(vnegq_f32(x));
            let sigmoid = vdivq_f32(one, vaddq_f32(one, exp_neg));
            vst1q_f32(ptr, vmulq_f32(x, sigmoid));
        }
    }
    for i in (chunks * 4)..data.len() {
        let x = data[i];
        data[i] = x / (1.0 + (-x).exp());
    }
}

/// SiLU via AVX2+FMA. Caller selected it via `crate::simd::avx2_fma()`.
#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn silu_inplace_avx2(data: &mut [f32]) {
    use std::arch::x86_64::*;
    let chunks = data.len() / 8;
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_set1_ps(0.0);
    for c in 0..chunks {
        let off = c * 8;
        let ptr = data.as_mut_ptr().add(off);
        let x = _mm256_loadu_ps(ptr);
        // silu(x) = x / (1 + exp(-x))
        let neg_x = _mm256_sub_ps(zero, x);
        let denom = _mm256_add_ps(one, avx2_exp8(neg_x));
        _mm256_storeu_ps(ptr, _mm256_div_ps(x, denom));
    }
    for i in (chunks * 8)..data.len() {
        let x = data[i];
        data[i] = x / (1.0 + (-x).exp());
    }
}

#[cfg(rlx_cpu_x86)]
#[inline(always)]
fn silu_one(x: f32) -> f32 {
    x / (1.0 + crate::vmath::exp_poly(-x))
}

#[cfg(rlx_cpu_x86)]
fn silu_inplace_scalar(data: &mut [f32]) {
    for v in data.iter_mut() {
        *v = silu_one(*v);
    }
}

#[cfg(rlx_cpu_x86)]
macro_rules! silu_vec_body {
    ($ops:ident, $data :ident) => {
        let lanes = $ops!(lanes);
        let chunks = $data.len() / lanes;
        let ptr = $data.as_mut_ptr();
        let one = $ops!(set1 1.0f32);
        let mut c = 0usize;
        while c < chunks {
            let off = c * lanes;
            let p = ptr.add(off);
            let x = $ops!(load p);
            let denom = $ops!(add one, $ops!(exp_poly $ops!(neg x)));
            $ops!(store p, $ops!(div x, denom));
            c += 1;
        }
        for i in chunks * lanes..$data.len() {
            *ptr.add(i) = silu_one(*ptr.add(i));
        }
    };
}

#[cfg(rlx_cpu_x86)]
crate::simd::x86_vec_levels!(
    avx = silu_inplace_avx,
    sse41 = silu_inplace_sse41,
    body = silu_vec_body,
    (data: &mut [f32])
);

#[cfg(rlx_cpu_x86)]
pub fn silu_inplace(data: &mut [f32]) {
    if crate::config::portable() {
        return portable_silu_inplace(data);
    }
    crate::simd::x86_best!(
        avx2: unsafe { silu_inplace_avx2(data) },
        avx: unsafe { silu_inplace_avx(data) },
        sse41: unsafe { silu_inplace_sse41(data) },
        scalar: silu_inplace_scalar(data),
    );
}

/// The AVX2 kernel's arithmetic ([`crate::avx2_mirror`]).
#[cfg(not(any(rlx_cpu_neon, rlx_cpu_x86)))]
pub use self::portable_silu_inplace as silu_inplace;

pub fn portable_silu_inplace(data: &mut [f32]) {
    crate::avx2_mirror::silu_inplace(data);
}

// ── LayerNorm (2-pass) ──────────────────────────────────────────────────

/// Single-row LayerNorm: out = (x - mean) * inv_std * gamma + beta.
#[cfg(rlx_cpu_neon)]
pub fn layer_norm_row(
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
    h: usize,
    eps: f32,
) {
    if crate::config::portable() {
        return portable_layer_norm_row(input, gamma, beta, output, h, eps);
    }
    use std::arch::aarch64::*;
    let inv_hf = 1.0 / h as f32;
    let chunks = h / 4;
    unsafe {
        // Pass 1: mean.
        let mut vsum = vdupq_n_f32(0.0);
        for c in 0..chunks {
            let x = vld1q_f32(input.as_ptr().add(c * 4));
            vsum = vaddq_f32(vsum, x);
        }
        let mut sum = vaddvq_f32(vsum);
        for i in (chunks * 4)..h {
            sum += input[i];
        }
        let mean = sum * inv_hf;
        let vmean = vdupq_n_f32(mean);
        // Pass 2: var = mean((x − mean)²). Two-pass avoids the one-pass E[x²]−mean² cancellation that corrupts
        // rows with a large DC offset.
        let mut vdev = vdupq_n_f32(0.0);
        for c in 0..chunks {
            let d = vsubq_f32(vld1q_f32(input.as_ptr().add(c * 4)), vmean);
            vdev = vfmaq_f32(vdev, d, d);
        }
        let mut dev = vaddvq_f32(vdev);
        for i in (chunks * 4)..h {
            let d = input[i] - mean;
            dev += d * d;
        }
        let var = (dev * inv_hf).max(0.0);
        let inv = 1.0 / (var + eps).sqrt();
        let vinv = vdupq_n_f32(inv);
        for c in 0..chunks {
            let off = c * 4;
            let x = vld1q_f32(input.as_ptr().add(off));
            let norm = vmulq_f32(vsubq_f32(x, vmean), vinv);
            vst1q_f32(
                output.as_mut_ptr().add(off),
                vfmaq_f32(
                    vld1q_f32(beta.as_ptr().add(off)),
                    norm,
                    vld1q_f32(gamma.as_ptr().add(off)),
                ),
            );
        }
        for i in (chunks * 4)..h {
            output[i] = (input[i] - mean) * inv * gamma[i] + beta[i];
        }
    }
}

/// Two-pass LayerNorm over one row via AVX2+FMA.
///
/// # Safety
/// Caller selected this arm via `crate::simd::avx2_fma()`.
#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "avx2", enable = "fma")]
pub(crate) unsafe fn layer_norm_row_avx2(
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
    h: usize,
    eps: f32,
) {
    use std::arch::x86_64::*;
    let inv_hf = 1.0 / h as f32;
    let chunks = h / 8;
    unsafe {
        // Pass 1: mean.
        let mut vsum = _mm256_setzero_ps();
        for c in 0..chunks {
            vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(input.as_ptr().add(c * 8)));
        }
        // Horizontal reduce: 8 lanes → 1.
        let hsum = {
            let lo = _mm256_castps256_ps128(vsum);
            let hi = _mm256_extractf128_ps::<1>(vsum);
            let s4 = _mm_add_ps(lo, hi);
            let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
            _mm_cvtss_f32(s1)
        };
        let mut sum = hsum;
        for i in (chunks * 8)..h {
            sum += input[i];
        }
        let mean = sum * inv_hf;
        let vmean = _mm256_set1_ps(mean);
        // Pass 2: var = mean((x − mean)²). Two-pass avoids one-pass cancellation.
        let mut vdev = _mm256_setzero_ps();
        for c in 0..chunks {
            let d = _mm256_sub_ps(_mm256_loadu_ps(input.as_ptr().add(c * 8)), vmean);
            vdev = _mm256_fmadd_ps(d, d, vdev);
        }
        let hdev = {
            let lo = _mm256_castps256_ps128(vdev);
            let hi = _mm256_extractf128_ps::<1>(vdev);
            let s4 = _mm_add_ps(lo, hi);
            let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
            _mm_cvtss_f32(s1)
        };
        let mut dev = hdev;
        for i in (chunks * 8)..h {
            let d = input[i] - mean;
            dev += d * d;
        }
        let var = (dev * inv_hf).max(0.0);
        let inv = 1.0 / (var + eps).sqrt();
        let vinv = _mm256_set1_ps(inv);
        for c in 0..chunks {
            let off = c * 8;
            let x = _mm256_loadu_ps(input.as_ptr().add(off));
            let norm = _mm256_mul_ps(_mm256_sub_ps(x, vmean), vinv);
            let g = _mm256_loadu_ps(gamma.as_ptr().add(off));
            let b = _mm256_loadu_ps(beta.as_ptr().add(off));
            _mm256_storeu_ps(output.as_mut_ptr().add(off), _mm256_fmadd_ps(norm, g, b));
        }
        for i in (chunks * 8)..h {
            output[i] = (input[i] - mean) * inv * gamma[i] + beta[i];
        }
    }
}

#[cfg(rlx_cpu_x86)]
macro_rules! layer_norm_row_vec_body {
    ($ops:ident, $input :ident, $gamma :ident, $beta :ident, $output :ident, $h :ident, $eps :ident) => {
        let lanes = $ops!(lanes);
        let chunks = $h / lanes;
        let inv_hf = 1.0f32 / $h as f32;
        let ip = $input.as_ptr();
        let gp = $gamma.as_ptr();
        let bp = $beta.as_ptr();
        let op = $output.as_mut_ptr();
        let mut vsum = $ops!(zero);
        let mut c = 0usize;
        while c < chunks {
            let off = c * lanes;
            vsum = $ops!(add vsum, $ops!(load ip.add(off)));
            c += 1;
        }
        let mut sum = $ops!(hsum vsum);
        for i in chunks * lanes..$h {
            sum += *ip.add(i);
        }
        let mean = sum * inv_hf;
        let vmean = $ops!(set1 mean);
        let mut vdev = $ops!(zero);
        c = 0;
        while c < chunks {
            let off = c * lanes;
            let d = $ops!(sub $ops!(load ip.add(off)), vmean);
            vdev = $ops!(add vdev, $ops!(mul d, d));
            c += 1;
        }
        let mut dev = $ops!(hsum vdev);
        for i in chunks * lanes..$h {
            let d = *ip.add(i) - mean;
            dev += d * d;
        }
        let var = (dev * inv_hf).max(0.0);
        let inv = 1.0f32 / (var + $eps).sqrt();
        let vinv = $ops!(set1 inv);
        c = 0;
        while c < chunks {
            let off = c * lanes;
            let x = $ops!(load ip.add(off));
            let norm = $ops!(mul $ops!(sub x, vmean), vinv);
            let g = $ops!(load gp.add(off));
            let b = $ops!(load bp.add(off));
            $ops!(store op.add(off), $ops!(add $ops!(mul norm, g), b));
            c += 1;
        }
        for i in chunks * lanes..$h {
            *op.add(i) = (*ip.add(i) - mean) * inv * *gp.add(i) + *bp.add(i);
        }
    };
}

#[cfg(rlx_cpu_x86)]
crate::simd::x86_vec_levels!(
    avx = layer_norm_row_avx,
    sse41 = layer_norm_row_sse41,
    body = layer_norm_row_vec_body,
    (
        input: &[f32],
        gamma: &[f32],
        beta: &[f32],
        output: &mut [f32],
        h: usize,
        eps: f32
    )
);

/// Portable two-pass LayerNorm over one row: x86-64's runtime fallback.
#[cfg(rlx_cpu_x86)]
fn layer_norm_row_scalar(
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
    h: usize,
    eps: f32,
) {
    let inv_hf = 1.0 / h as f32;
    // Two-pass: var = mean((x − mean)²) — avoids one-pass E[x²]−mean² cancellation.
    let mut sum = 0f32;
    for i in 0..h {
        sum += input[i];
    }
    let mean = sum * inv_hf;
    let mut dev = 0f32;
    for i in 0..h {
        let d = input[i] - mean;
        dev += d * d;
    }
    let var = (dev * inv_hf).max(0.0);
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..h {
        output[i] = (input[i] - mean) * inv * gamma[i] + beta[i];
    }
}

/// x86-64 LayerNorm row. CPUID-dispatched at runtime so the same artifact takes the AVX2 kernel on a
/// capable host and the portable two-pass loop on a pre-AVX one (Atom Bonnell..Tremont) — see
/// [`bias_gelu`].
#[cfg(rlx_cpu_x86)]
pub fn layer_norm_row(
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
    h: usize,
    eps: f32,
) {
    if crate::config::portable() {
        return portable_layer_norm_row(input, gamma, beta, output, h, eps);
    }
    crate::simd::x86_best!(
        avx2: unsafe { layer_norm_row_avx2(input, gamma, beta, output, h, eps) },
        avx: unsafe { layer_norm_row_avx(input, gamma, beta, output, h, eps) },
        sse41: unsafe { layer_norm_row_sse41(input, gamma, beta, output, h, eps) },
        scalar: layer_norm_row_scalar(input, gamma, beta, output, h, eps),
    );
}

/// The AVX2 kernel's arithmetic ([`crate::avx2_mirror`]).
#[cfg(not(any(rlx_cpu_neon, rlx_cpu_x86)))]
pub use self::portable_layer_norm_row as layer_norm_row;

pub fn portable_layer_norm_row(
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
    h: usize,
    eps: f32,
) {
    crate::avx2_mirror::layer_norm_row(input, gamma, beta, output, h, eps);
}

/// LayerNorm over `rows` contiguous rows of width `h`.
pub fn layer_norm_rows(
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
    rows: usize,
    h: usize,
    eps: f32,
) {
    debug_assert!(input.len() >= rows * h && output.len() >= rows * h);
    #[cfg(rlx_cpu_x86)]
    {
        if crate::config::portable() {
            for r in 0..rows {
                portable_layer_norm_row(
                    &input[r * h..(r + 1) * h],
                    gamma,
                    beta,
                    &mut output[r * h..(r + 1) * h],
                    h,
                    eps,
                );
            }
            return;
        }
        crate::simd::x86_best!(
            avx2: for r in 0..rows {
                // SAFETY: the dispatch selected AVX2+FMA under the process cap.
                unsafe {
                    layer_norm_row_avx2(
                        &input[r * h..(r + 1) * h],
                        gamma,
                        beta,
                        &mut output[r * h..(r + 1) * h],
                        h,
                        eps,
                    )
                };
            },
            avx: for r in 0..rows {
                // SAFETY: the dispatch selected AVX under the process cap.
                unsafe {
                    layer_norm_row_avx(
                        &input[r * h..(r + 1) * h],
                        gamma,
                        beta,
                        &mut output[r * h..(r + 1) * h],
                        h,
                        eps,
                    )
                };
            },
            sse41: for r in 0..rows {
                // SAFETY: the dispatch selected SSE4.1 under the process cap.
                unsafe {
                    layer_norm_row_sse41(
                        &input[r * h..(r + 1) * h],
                        gamma,
                        beta,
                        &mut output[r * h..(r + 1) * h],
                        h,
                        eps,
                    )
                };
            },
            scalar: for r in 0..rows {
                layer_norm_row_scalar(
                    &input[r * h..(r + 1) * h],
                    gamma,
                    beta,
                    &mut output[r * h..(r + 1) * h],
                    h,
                    eps,
                );
            },
        );
    }
    // Other targets dispatch at compile time, so there is nothing to hoist.
    #[cfg(not(rlx_cpu_x86))]
    for r in 0..rows {
        layer_norm_row(
            &input[r * h..(r + 1) * h],
            gamma,
            beta,
            &mut output[r * h..(r + 1) * h],
            h,
            eps,
        );
    }
}

#[cfg(rlx_cpu_x86)]
macro_rules! rms_norm_rows_vec_body {
    (
        $ops:ident,
        $input :ident,
        $gamma :ident,
        $beta :ident,
        $output :ident,
        $rows :ident,
        $h :ident,
        $eps :ident
    ) => {
        let lanes = $ops!(lanes);
        let chunks = $h / lanes;
        let inv_h = 1.0f32 / $h as f32;
        let ip = $input.as_ptr();
        let gp = $gamma.as_ptr();
        let bp = $beta.as_ptr();
        let op = $output.as_mut_ptr();
        let mut row = 0usize;
        while row < $rows {
            let base = row * $h;
            let in_row = ip.add(base);
            let out_row = op.add(base);
            let mut vsum = $ops!(zero);
            let mut c = 0usize;
            while c < chunks {
                let off = c * lanes;
                vsum = $ops!(add vsum, $ops!(load in_row.add(off)));
                c += 1;
            }
            let mut sum = $ops!(hsum vsum);
            for i in chunks * lanes..$h {
                sum += *in_row.add(i);
            }
            let mean = sum * inv_h;
            let vmean = $ops!(set1 mean);
            let mut vq = $ops!(zero);
            c = 0;
            while c < chunks {
                let off = c * lanes;
                let d = $ops!(sub $ops!(load in_row.add(off)), vmean);
                vq = $ops!(add vq, $ops!(mul d, d));
                c += 1;
            }
            let mut sumsq = $ops!(hsum vq);
            for i in chunks * lanes..$h {
                let d = *in_row.add(i) - mean;
                sumsq += d * d;
            }
            let inv_rms = (sumsq * inv_h + mean * mean + $eps).sqrt().recip();
            let vinv = $ops!(set1 inv_rms);
            c = 0;
            while c < chunks {
                let off = c * lanes;
                let x = $ops!(load in_row.add(off));
                let g = $ops!(load gp.add(off));
                let b = $ops!(load bp.add(off));
                $ops!(store out_row.add(off), $ops!(add $ops!(mul $ops!(mul x, vinv), g), b));
                c += 1;
            }
            for i in chunks * lanes..$h {
                *out_row.add(i) = *in_row.add(i) * inv_rms * *gp.add(i) + *bp.add(i);
            }
            row += 1;
        }
    };
}

#[cfg(rlx_cpu_x86)]
crate::simd::x86_vec_levels!(
    avx = rms_norm_rows_avx,
    sse41 = rms_norm_rows_sse41,
    body = rms_norm_rows_vec_body,
    (
        input: &[f32],
        gamma: &[f32],
        beta: &[f32],
        output: &mut [f32],
        rows: usize,
        h: usize,
        eps: f32
    )
);

fn rms_norm_rows_scalar(
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
    rows: usize,
    h: usize,
    eps: f32,
) {
    let inv_h = 1.0 / h as f32;
    for row in 0..rows {
        let in_row = &input[row * h..(row + 1) * h];
        let out_row = &mut output[row * h..(row + 1) * h];
        // RMS = sqrt(mean(x^2) + eps); scale = 1/RMS.
        let mut sum = 0f32;
        for &v in in_row {
            sum += v;
        }
        let mean = sum * inv_h;
        let mut sumsq = 0f32;
        for &v in in_row {
            let d = v - mean;
            sumsq += d * d;
        }
        let inv_rms = (sumsq * inv_h + mean * mean + eps).sqrt().recip();
        for i in 0..h {
            out_row[i] = in_row[i] * inv_rms * gamma[i] + beta[i];
        }
    }
}

pub(crate) fn rms_norm_rows(
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
    rows: usize,
    h: usize,
    eps: f32,
) {
    debug_assert!(input.len() >= rows * h && output.len() >= rows * h);
    #[cfg(rlx_cpu_x86)]
    if !crate::config::portable() {
        crate::simd::x86_best!(
            avx: unsafe { rms_norm_rows_avx(input, gamma, beta, output, rows, h, eps) },
            sse41: unsafe { rms_norm_rows_sse41(input, gamma, beta, output, rows, h, eps) },
            scalar: rms_norm_rows_scalar(input, gamma, beta, output, rows, h, eps),
        );
        return;
    }
    rms_norm_rows_scalar(input, gamma, beta, output, rows, h, eps);
}

/// Inference BatchNorm with frozen running statistics (PyTorch `BatchNorm*d` eval).
pub fn batch_norm_inference(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    mean: &[f32],
    var: &[f32],
    out: &mut [f32],
    channels: usize,
    eps: f32,
) {
    let n = x.len() / channels.max(1);
    for i in 0..n {
        for c in 0..channels {
            let idx = i * channels + c;
            let inv = 1.0 / (var[c] + eps).sqrt();
            let xhat = (x[idx] - mean[c]) * inv;
            out[idx] = gamma[c] * xhat + beta[c];
        }
    }
}

/// Fused residual + bias + LayerNorm on [n, h] buffers.
pub fn residual_bias_layer_norm(
    a: &[f32],
    b: &[f32],
    bias: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
    n: usize,
    h: usize,
    eps: f32,
) {
    // Temporary per-row buffer for a+b+bias (stack allocated for small h)
    let mut tmp = vec![0f32; h];
    for row in 0..n {
        let base = row * h;
        for i in 0..h {
            tmp[i] = a[base + i] + b[base + i] + bias[i];
        }
        layer_norm_row(&tmp, gamma, beta, &mut output[base..base + h], h, eps);
    }
}

#[cfg(rlx_cpu_x86)]
macro_rules! residual_bias_rms_norm_vec_body {
    (
        $ops:ident,
        $a :ident,
        $b :ident,
        $bias :ident,
        $gamma :ident,
        $beta :ident,
        $output :ident,
        $n :ident,
        $h :ident,
        $eps :ident
    ) => {
        let lanes = $ops!(lanes);
        let chunks = $h / lanes;
        let inv_h = 1.0f32 / $h as f32;
        let ap = $a.as_ptr();
        let bp = $b.as_ptr();
        let biasp = $bias.as_ptr();
        let gp = $gamma.as_ptr();
        let betap = $beta.as_ptr();
        let op = $output.as_mut_ptr();
        let mut row = 0usize;
        while row < $n {
            let base = row * $h;
            let mut vq = $ops!(zero);
            let mut c = 0usize;
            while c < chunks {
                let off = c * lanes;
                let v = $ops!(add
                    $ops!(add $ops!(load ap.add(base + off)), $ops!(load bp.add(base + off))),
                    $ops!(load biasp.add(off)));
                // Stage the residual sum in the output row itself: no per-call scratch buffer.
                $ops!(store op.add(base + off), v);
                vq = $ops!(add vq, $ops!(mul v, v));
                c += 1;
            }
            let mut sumsq = $ops!(hsum vq);
            for i in chunks * lanes..$h {
                let v = *ap.add(base + i) + *bp.add(base + i) + *biasp.add(i);
                *op.add(base + i) = v;
                sumsq += v * v;
            }
            let inv_rms = (sumsq * inv_h + $eps).sqrt().recip();
            let vinv = $ops!(set1 inv_rms);
            c = 0;
            while c < chunks {
                let off = c * lanes;
                let t = $ops!(load op.add(base + off));
                let g = $ops!(load gp.add(off));
                let bv = $ops!(load betap.add(off));
                let out = $ops!(add $ops!(mul $ops!(mul t, vinv), g), bv);
                $ops!(store op.add(base + off), out);
                c += 1;
            }
            for i in chunks * lanes..$h {
                let t = *op.add(base + i);
                *op.add(base + i) = t * inv_rms * *gp.add(i) + *betap.add(i);
            }
            row += 1;
        }
    };
}

#[cfg(rlx_cpu_x86)]
crate::simd::x86_vec_levels!(
    avx = residual_bias_rms_norm_avx,
    sse41 = residual_bias_rms_norm_sse41,
    body = residual_bias_rms_norm_vec_body,
    (
        a: &[f32],
        b: &[f32],
        bias: &[f32],
        gamma: &[f32],
        beta: &[f32],
        output: &mut [f32],
        n: usize,
        h: usize,
        eps: f32
    )
);

fn residual_bias_rms_norm_scalar(
    a: &[f32],
    b: &[f32],
    bias: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
    n: usize,
    h: usize,
    eps: f32,
) {
    let inv_h = 1.0 / h as f32;
    for row in 0..n {
        let base = row * h;
        let mut sumsq = 0f32;
        for i in 0..h {
            let v = a[base + i] + b[base + i] + bias[i];
            sumsq += v * v;
        }
        let inv_rms = (sumsq * inv_h + eps).sqrt().recip();
        for i in 0..h {
            let v = a[base + i] + b[base + i] + bias[i];
            output[base + i] = v * inv_rms * gamma[i] + beta[i];
        }
    }
}

/// Fused residual + bias + RMSNorm on [n, h] buffers.
pub fn residual_bias_rms_norm(
    a: &[f32],
    b: &[f32],
    bias: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
    n: usize,
    h: usize,
    eps: f32,
) {
    #[cfg(rlx_cpu_x86)]
    if !crate::config::portable() {
        crate::simd::x86_best!(
            avx: unsafe { residual_bias_rms_norm_avx(a, b, bias, gamma, beta, output, n, h, eps) },
            sse41: unsafe {
                residual_bias_rms_norm_sse41(a, b, bias, gamma, beta, output, n, h, eps)
            },
            scalar: residual_bias_rms_norm_scalar(a, b, bias, gamma, beta, output, n, h, eps),
        );
        return;
    }
    residual_bias_rms_norm_scalar(a, b, bias, gamma, beta, output, n, h, eps);
}

/// Parallel residual + bias + LayerNorm.
pub fn par_residual_bias_ln(
    a: &[f32],
    b: &[f32],
    bias: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
    n: usize,
    h: usize,
    eps: f32,
) {
    let cfg = crate::config::RuntimeConfig::global();
    if n * h < cfg.par_threshold || n < cfg.min_rows_per_thread {
        residual_bias_layer_norm(a, b, bias, gamma, beta, output, n, h, eps);
        return;
    }
    let a_ptr = a.as_ptr() as usize;
    let b_ptr = b.as_ptr() as usize;
    let o_ptr = output.as_mut_ptr() as usize;
    let bias_ptr = bias.as_ptr() as usize;
    let gamma_ptr = gamma.as_ptr() as usize;
    let beta_ptr = beta.as_ptr() as usize;
    pool::par_for(n, cfg.min_rows_per_thread, &|off, cnt| unsafe {
        let a_s = std::slice::from_raw_parts((a_ptr as *const f32).add(off * h), cnt * h);
        let b_s = std::slice::from_raw_parts((b_ptr as *const f32).add(off * h), cnt * h);
        let o_s = std::slice::from_raw_parts_mut((o_ptr as *mut f32).add(off * h), cnt * h);
        let bi = std::slice::from_raw_parts(bias_ptr as *const f32, h);
        let g = std::slice::from_raw_parts(gamma_ptr as *const f32, h);
        let be = std::slice::from_raw_parts(beta_ptr as *const f32, h);
        residual_bias_layer_norm(a_s, b_s, bi, g, be, o_s, cnt, h, eps);
    });
}

// ── Softmax (NEON / runtime AVX2 / parallel rows) ───────────────────────

/// Row-parallel wrapper: each row is independent so Rayon can split the outer loop when there is enough
/// work to amortize hand-off.
#[inline]
fn par_softmax_rows<F: Fn(&mut [f32], usize, usize) + Sync>(
    data: &mut [f32],
    rows: usize,
    cols: usize,
    kernel: &F,
) {
    if rows >= 4 && pool::should_parallelize(rows * cols) {
        let base = data.as_mut_ptr() as usize;
        pool::par_for(rows, 1, &|off, cnt| {
            for r in off..off + cnt {
                let row = unsafe {
                    std::slice::from_raw_parts_mut((base as *mut f32).add(r * cols), cols)
                };
                kernel(row, 1, cols);
            }
        });
    } else {
        kernel(data, rows, cols);
    }
}

/// NEON-vectorized softmax: 3-pass (max, exp+sum, normalize).
#[cfg(rlx_cpu_neon)]
fn softmax_rows_neon(data: &mut [f32], rows: usize, cols: usize) {
    use std::arch::aarch64::*;
    let chunks = cols / 4;
    unsafe {
        for row in 0..rows {
            let base = row * cols;
            let ptr = data.as_mut_ptr().add(base);

            // Pass 1: find row max
            let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
            for c in 0..chunks {
                vmax = vmaxq_f32(vmax, vld1q_f32(ptr.add(c * 4)));
            }
            let mut max_val = vmaxvq_f32(vmax);
            for i in (chunks * 4)..cols {
                max_val = max_val.max(*ptr.add(i));
            }

            // Pass 2: exp(x - max) and accumulate sum
            let vmx = vdupq_n_f32(max_val);
            let mut vsum = vdupq_n_f32(0.0);
            for c in 0..chunks {
                let off = c * 4;
                let e = neon_exp4(vsubq_f32(vld1q_f32(ptr.add(off)), vmx));
                vst1q_f32(ptr.add(off), e);
                vsum = vaddq_f32(vsum, e);
            }
            let mut sum = vaddvq_f32(vsum);
            for i in (chunks * 4)..cols {
                let e = (*ptr.add(i) - max_val).exp();
                *ptr.add(i) = e;
                sum += e;
            }

            // Pass 3: normalize
            let vinv = vdupq_n_f32(1.0 / sum);
            for c in 0..chunks {
                let off = c * 4;
                vst1q_f32(ptr.add(off), vmulq_f32(vld1q_f32(ptr.add(off)), vinv));
            }
            let inv = 1.0 / sum;
            for i in (chunks * 4)..cols {
                *ptr.add(i) *= inv;
            }
        }
    }
}

#[cfg(rlx_cpu_neon)]
pub fn neon_softmax(data: &mut [f32], rows: usize, cols: usize) {
    if crate::config::portable() {
        return portable_neon_softmax(data, rows, cols);
    }
    par_softmax_rows(data, rows, cols, &softmax_rows_neon);
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn softmax_rows_avx2(data: &mut [f32], rows: usize, cols: usize) {
    use std::arch::x86_64::*;
    let chunks = cols / 8;
    for r in 0..rows {
        let row = data.as_mut_ptr().add(r * cols);
        // 1) Vector max for stability.
        let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
        for c in 0..chunks {
            vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(row.add(c * 8)));
        }
        let mut max_v = {
            let lo = _mm256_castps256_ps128(vmax);
            let hi = _mm256_extractf128_ps::<1>(vmax);
            let s4 = _mm_max_ps(lo, hi);
            let s2 = _mm_max_ps(s4, _mm_movehl_ps(s4, s4));
            let s1 = _mm_max_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
            _mm_cvtss_f32(s1)
        };
        for i in (chunks * 8)..cols {
            let v = *row.add(i);
            if v > max_v {
                max_v = v;
            }
        }
        // 2) exp(x − max) and sum.
        let vmax = _mm256_set1_ps(max_v);
        let mut vsum = _mm256_setzero_ps();
        for c in 0..chunks {
            let off = c * 8;
            let e = avx2_exp8(_mm256_sub_ps(_mm256_loadu_ps(row.add(off)), vmax));
            _mm256_storeu_ps(row.add(off), e);
            vsum = _mm256_add_ps(vsum, e);
        }
        let mut sum_v = {
            let lo = _mm256_castps256_ps128(vsum);
            let hi = _mm256_extractf128_ps::<1>(vsum);
            let s4 = _mm_add_ps(lo, hi);
            let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
            _mm_cvtss_f32(s1)
        };
        for i in (chunks * 8)..cols {
            let v = (*row.add(i) - max_v).exp();
            *row.add(i) = v;
            sum_v += v;
        }
        // 3) Normalize.
        let vinv = _mm256_set1_ps(1.0 / sum_v);
        for c in 0..chunks {
            let off = c * 8;
            _mm256_storeu_ps(
                row.add(off),
                _mm256_mul_ps(_mm256_loadu_ps(row.add(off)), vinv),
            );
        }
        let inv_sum = 1.0 / sum_v;
        for i in (chunks * 8)..cols {
            *row.add(i) *= inv_sum;
        }
    }
}

/// [`softmax_rows_avx2`] on one masked row, visiting only the 8-wide chunks listed in `live`
/// (ascending) plus the scalar tail.
#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn softmax_row_avx2_chunks(row: &mut [f32], live: &[usize]) {
    use std::arch::x86_64::*;
    let cols = row.len();
    let chunks = cols / 8;
    let row = row.as_mut_ptr();
    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    for &c in live {
        vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(row.add(c * 8)));
    }
    let mut max_v = {
        let lo = _mm256_castps256_ps128(vmax);
        let hi = _mm256_extractf128_ps::<1>(vmax);
        let s4 = _mm_max_ps(lo, hi);
        let s2 = _mm_max_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_max_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
        _mm_cvtss_f32(s1)
    };
    for i in (chunks * 8)..cols {
        let v = *row.add(i);
        if v > max_v {
            max_v = v;
        }
    }
    let vmax = _mm256_set1_ps(max_v);
    let mut vsum = _mm256_setzero_ps();
    for &c in live {
        let off = c * 8;
        let e = avx2_exp8(_mm256_sub_ps(_mm256_loadu_ps(row.add(off)), vmax));
        _mm256_storeu_ps(row.add(off), e);
        vsum = _mm256_add_ps(vsum, e);
    }
    let mut sum_v = {
        let lo = _mm256_castps256_ps128(vsum);
        let hi = _mm256_extractf128_ps::<1>(vsum);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
        _mm_cvtss_f32(s1)
    };
    for i in (chunks * 8)..cols {
        let v = (*row.add(i) - max_v).exp();
        *row.add(i) = v;
        sum_v += v;
    }
    let vinv = _mm256_set1_ps(1.0 / sum_v);
    for &c in live {
        let off = c * 8;
        _mm256_storeu_ps(
            row.add(off),
            _mm256_mul_ps(_mm256_loadu_ps(row.add(off)), vinv),
        );
    }
    let inv_sum = 1.0 / sum_v;
    for i in (chunks * 8)..cols {
        *row.add(i) *= inv_sum;
    }
}

#[cfg(rlx_cpu_x86)]
macro_rules! softmax_rows_vec_body {
    ($ops:ident, $data :ident, $rows :ident, $cols :ident) => {
        let lanes = $ops!(lanes);
        let chunks = $cols / lanes;
        let dp = $data.as_mut_ptr();
        let mut r = 0usize;
        while r < $rows {
            let row = dp.add(r * $cols);
            let mut vmax = $ops!(set1 f32::NEG_INFINITY);
            let mut c = 0usize;
            while c < chunks {
                let off = c * lanes;
                vmax = $ops!(max vmax, $ops!(load row.add(off)));
                c += 1;
            }
            let mut max_v = $ops!(hmax vmax);
            for i in chunks * lanes..$cols {
                let v = *row.add(i);
                if v > max_v {
                    max_v = v;
                }
            }
            if !max_v.is_finite() {
                let slice = std::slice::from_raw_parts_mut(row, $cols);
                crate::naive::softmax(slice, 1, $cols);
                r += 1;
                continue;
            }
            let vmx = $ops!(set1 max_v);
            let mut vsum = $ops!(zero);
            c = 0;
            while c < chunks {
                let off = c * lanes;
                let e = $ops!(exp_poly $ops!(sub $ops!(load row.add(off)), vmx));
                $ops!(store row.add(off), e);
                vsum = $ops!(add vsum, e);
                c += 1;
            }
            let mut sum = $ops!(hsum vsum);
            for i in chunks * lanes..$cols {
                let e = crate::vmath::exp_poly(*row.add(i) - max_v);
                *row.add(i) = e;
                sum += e;
            }
            let inv = if sum > 0.0 { 1.0f32 / sum } else { 0.0f32 };
            let vinv = $ops!(set1 inv);
            c = 0;
            while c < chunks {
                let off = c * lanes;
                $ops!(store row.add(off), $ops!(mul $ops!(load row.add(off)), vinv));
                c += 1;
            }
            for i in chunks * lanes..$cols {
                *row.add(i) *= inv;
            }
            r += 1;
        }
    };
}

#[cfg(rlx_cpu_x86)]
crate::simd::x86_vec_levels!(
    avx = softmax_rows_avx_poly,
    sse41 = softmax_rows_sse41_poly,
    body = softmax_rows_vec_body,
    (data: &mut [f32], rows: usize, cols: usize)
);

#[cfg(rlx_cpu_x86)]
pub fn neon_softmax(data: &mut [f32], rows: usize, cols: usize) {
    if crate::config::portable() {
        return portable_neon_softmax(data, rows, cols);
    }
    crate::simd::x86_best!(
        avx2: par_softmax_rows(data, rows, cols, &|d, r, c| unsafe {
            softmax_rows_avx2(d, r, c);
        }),
        avx: par_softmax_rows(data, rows, cols, &|d, r, c| unsafe {
            softmax_rows_avx_poly(d, r, c);
        }),
        sse41: par_softmax_rows(data, rows, cols, &|d, r, c| unsafe {
            softmax_rows_sse41_poly(d, r, c);
        }),
        scalar: par_softmax_rows(data, rows, cols, &softmax_rows_poly),
    );
}

pub fn softmax_rows_poly(data: &mut [f32], rows: usize, cols: usize) {
    for r in 0..rows {
        softmax_row_poly(&mut data[r * cols..(r + 1) * cols]);
    }
}

/// Horizontal max over four independent accumulators.
#[inline]
fn reduce_max4(row: &[f32]) -> f32 {
    let mut acc = [f32::NEG_INFINITY; 4];
    let (chunks, rem) = row.as_chunks::<4>();
    for ch in chunks {
        for i in 0..4 {
            acc[i] = acc[i].max(ch[i]);
        }
    }
    let mut m = acc[0].max(acc[1]).max(acc[2].max(acc[3]));
    for &v in rem {
        m = m.max(v);
    }
    m
}

/// Horizontal sum over four independent accumulators — see [`reduce_max4`] for why `iter().sum()`
/// cannot vectorize.
#[inline]
fn reduce_sum4(row: &[f32]) -> f32 {
    let mut acc = [0f32; 4];
    let (chunks, rem) = row.as_chunks::<4>();
    for ch in chunks {
        for i in 0..4 {
            acc[i] += ch[i];
        }
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for &v in rem {
        s += v;
    }
    s
}

/// Row softmax over the portable [`crate::vmath::exp_poly`] — the fast arm for hosts without AVX2
/// (every Atom through Tremont, plus wasm/riscv).
// Dead on aarch64 by design (NEON arm always wins); kept compiled so the guard test runs on an Apple
// dev machine.
#[cfg_attr(rlx_cpu_neon, allow(dead_code))]
fn softmax_row_poly(row: &mut [f32]) {
    let max_v = reduce_max4(row);
    if !max_v.is_finite() {
        // All -inf (a fully masked row) or a NaN: defer to the reference, which has the careful handling for
        // these.
        let n = row.len();
        crate::naive::softmax(row, 1, n);
        return;
    }
    for v in row.iter_mut() {
        *v = crate::vmath::exp_poly(*v - max_v);
    }
    let sum = reduce_sum4(row);
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for v in row.iter_mut() {
        *v *= inv;
    }
}

/// The AVX2 kernel's arithmetic ([`crate::avx2_mirror`]).
#[cfg(not(any(rlx_cpu_neon, rlx_cpu_x86)))]
pub use self::portable_neon_softmax as neon_softmax;

pub fn portable_neon_softmax(data: &mut [f32], rows: usize, cols: usize) {
    par_softmax_rows(data, rows, cols, &crate::avx2_mirror::softmax_rows);
}

// ── GELU in-place (no bias) ────────────────────────────────────────────

/// NEON GELU activation in-place (without bias addition).
#[cfg(rlx_cpu_neon)]
pub fn gelu_inplace(data: &mut [f32]) {
    if crate::config::portable() {
        return portable_gelu_inplace(data);
    }
    use std::arch::aarch64::*;
    let len = data.len();
    let chunks = len / 4;
    unsafe {
        let half = vdupq_n_f32(0.5);
        let one = vdupq_n_f32(1.0);
        let inv_sqrt2 = vdupq_n_f32(std::f32::consts::FRAC_1_SQRT_2);
        let p = vdupq_n_f32(0.3275911);
        let a1 = vdupq_n_f32(0.254_829_6);
        let a2 = vdupq_n_f32(-0.284_496_72);
        let a3 = vdupq_n_f32(1.421_413_8);
        let a4 = vdupq_n_f32(-1.453_152_1);
        let a5 = vdupq_n_f32(1.061_405_4);
        let neg_one = vdupq_n_f32(-1.0);
        let zero = vdupq_n_f32(0.0);

        for c in 0..chunks {
            let ptr = data.as_mut_ptr().add(c * 4);
            let x = vld1q_f32(ptr);
            let erf_arg = vmulq_f32(x, inv_sqrt2);
            let xa = vabsq_f32(erf_arg);
            let sign = vbslq_f32(vcgeq_f32(erf_arg, zero), one, neg_one);
            let denom = vfmaq_f32(one, p, xa);
            let t = vdivq_f32(one, denom);
            let mut y = a5;
            y = vfmaq_f32(a4, y, t);
            y = vfmaq_f32(a3, y, t);
            y = vfmaq_f32(a2, y, t);
            y = vfmaq_f32(a1, y, t);
            y = vmulq_f32(y, t);
            let exp_val = neon_exp4(vnegq_f32(vmulq_f32(xa, xa)));
            let erf_val = vmulq_f32(sign, vfmsq_f32(one, y, exp_val));
            vst1q_f32(ptr, vmulq_f32(x, vmulq_f32(half, vaddq_f32(one, erf_val))));
        }
        for i in (chunks * 4)..len {
            data[i] = scalar_gelu(data[i]);
        }
    }
}

/// Erf-GELU via AVX2+FMA. Caller selects it through `crate::simd::avx2_fma()`.
#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "avx2", enable = "fma")]
// a1..a5 are the Abramowitz & Stegun 7.1.26 erf coefficients — published full-precision values whose
// nearest-f32 is exactly what we want.
#[allow(unsafe_op_in_unsafe_fn, clippy::excessive_precision)]
pub(crate) unsafe fn gelu_inplace_avx2(data: &mut [f32]) {
    use std::arch::x86_64::*;
    let chunks = data.len() / 8;
    let half = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);
    let inv_sqrt2 = _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2);
    let p = _mm256_set1_ps(0.3275911);
    let a1 = _mm256_set1_ps(0.254829592);
    let a2 = _mm256_set1_ps(-0.284496736);
    let a3 = _mm256_set1_ps(1.421413741);
    let a4 = _mm256_set1_ps(-1.453152027);
    let a5 = _mm256_set1_ps(1.061405429);
    let neg_one = _mm256_set1_ps(-1.0);
    let zero = _mm256_set1_ps(0.0);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    for c in 0..chunks {
        let off = c * 8;
        let ptr = data.as_mut_ptr().add(off);
        let x = _mm256_loadu_ps(ptr);
        let erf_arg = _mm256_mul_ps(x, inv_sqrt2);
        let xa = _mm256_and_ps(erf_arg, abs_mask);
        let ge0 = _mm256_cmp_ps::<_CMP_GE_OQ>(erf_arg, zero);
        let sign = _mm256_blendv_ps(neg_one, one, ge0);
        let denom = _mm256_fmadd_ps(p, xa, one);
        let t = _mm256_div_ps(one, denom);
        let mut y = a5;
        y = _mm256_fmadd_ps(y, t, a4);
        y = _mm256_fmadd_ps(y, t, a3);
        y = _mm256_fmadd_ps(y, t, a2);
        y = _mm256_fmadd_ps(y, t, a1);
        y = _mm256_mul_ps(y, t);
        let exp_val = avx2_exp8(_mm256_sub_ps(zero, _mm256_mul_ps(xa, xa)));
        let erf_val = _mm256_mul_ps(sign, _mm256_fnmadd_ps(y, exp_val, one));
        _mm256_storeu_ps(
            ptr,
            _mm256_mul_ps(x, _mm256_mul_ps(half, _mm256_add_ps(one, erf_val))),
        );
    }
    for i in (chunks * 8)..data.len() {
        data[i] = scalar_gelu(data[i]);
    }
}

#[cfg(rlx_cpu_x86)]
macro_rules! gelu_inplace_vec_body {
    ($ops:ident, $data :ident) => {
        let lanes = $ops!(lanes);
        let chunks = $data.len() / lanes;
        let ptr = $data.as_mut_ptr();
        let half = $ops!(set1 0.5f32);
        let one = $ops!(set1 1.0f32);
        let inv_sqrt2 = $ops!(set1 std::f32::consts::FRAC_1_SQRT_2);
        let p = $ops!(set1 0.3275911f32);
        let a1 = $ops!(set1 0.2548296f32);
        let a2 = $ops!(set1 -0.28449672f32);
        let a3 = $ops!(set1 1.4214138f32);
        let a4 = $ops!(set1 -1.4531521f32);
        let a5 = $ops!(set1 1.0614054f32);
        let neg_one = $ops!(set1 -1.0f32);
        let zero = $ops!(set1 0.0f32);
        let mut c = 0usize;
        while c < chunks {
            let off = c * lanes;
            let vp = ptr.add(off);
            let x = $ops!(load vp);
            let erf_arg = $ops!(mul x, inv_sqrt2);
            let xa = $ops!(abs erf_arg);
            let ge0 = $ops!(cmp_ge erf_arg, zero);
            let sign = $ops!(blend neg_one, one, ge0);
            let denom = $ops!(add one, $ops!(mul p, xa));
            let t = $ops!(div one, denom);
            let mut y = $ops!(mul t, a5);
            y = $ops!(add y, a4);
            y = $ops!(mul t, y);
            y = $ops!(add y, a3);
            y = $ops!(mul t, y);
            y = $ops!(add y, a2);
            y = $ops!(mul t, y);
            y = $ops!(add y, a1);
            y = $ops!(mul t, y);
            let exp_val = $ops!(exp_poly $ops!(mul $ops!(neg xa), xa));
            let erf = $ops!(mul sign, $ops!(sub one, $ops!(mul y, exp_val)));
            let out = $ops!(mul $ops!(mul x, half), $ops!(add one, erf));
            $ops!(store vp, out);
            c += 1;
        }
        for i in chunks * lanes..$data.len() {
            *ptr.add(i) = scalar_gelu(*ptr.add(i));
        }
    };
}

#[cfg(rlx_cpu_x86)]
crate::simd::x86_vec_levels!(
    avx = gelu_inplace_avx,
    sse41 = gelu_inplace_sse41,
    body = gelu_inplace_vec_body,
    (data: &mut [f32])
);

#[cfg(rlx_cpu_x86)]
fn gelu_inplace_scalar(data: &mut [f32]) {
    for v in data.iter_mut() {
        *v = scalar_gelu(*v);
    }
}

#[cfg(rlx_cpu_x86)]
pub fn gelu_inplace(data: &mut [f32]) {
    if crate::config::portable() {
        return portable_gelu_inplace(data);
    }
    crate::simd::x86_best!(
        avx2: unsafe { gelu_inplace_avx2(data) },
        avx: unsafe { gelu_inplace_avx(data) },
        sse41: unsafe { gelu_inplace_sse41(data) },
        scalar: gelu_inplace_scalar(data),
    );
}

/// The AVX2 kernel's arithmetic ([`crate::avx2_mirror`]).
#[cfg(not(any(rlx_cpu_neon, rlx_cpu_x86)))]
pub use self::portable_gelu_inplace as gelu_inplace;

pub fn portable_gelu_inplace(data: &mut [f32]) {
    crate::avx2_mirror::gelu_inplace(data);
}

/// Parallel GELU in-place (splits work across thread pool).
const ACTIVATION_PAR_MIN: usize = 1 << 20;

/// Tanh-approximation GELU (matches PyTorch/candle `Tensor::gelu`): y = 0.5 x (1 + tanh(√(2/π) · (x +
/// 0.044715 x³))) Scalar-only for now; the erf-based `gelu_inplace` above is SIMD.
#[inline]
pub fn scalar_gelu_approx(x: f32) -> f32 {
    const C: f32 = 0.797_884_6; // √(2/π)
    const A: f32 = 0.044_715;
    let u = C * (x + A * x * x * x);
    // Portable runs take glibc's `tanhf` (mahbot-rlx-libm), not the host libm's: Apple's rounds
    // differently, so the same run would differ by OS.
    let t = if crate::config::portable() {
        mahbot_rlx_libm::tanhf(u)
    } else {
        u.tanh()
    };
    0.5 * x * (1.0 + t)
}

pub fn gelu_approx_inplace(data: &mut [f32]) {
    for v in data.iter_mut() {
        *v = scalar_gelu_approx(*v);
    }
}

pub fn par_gelu_approx_inplace(data: &mut [f32]) {
    let len = data.len();
    if len < ACTIVATION_PAR_MIN {
        gelu_approx_inplace(data);
        return;
    }
    let cfg = crate::config::RuntimeConfig::global();
    let chunk = 512;
    let rows = len / chunk;
    if rows < 2 {
        gelu_approx_inplace(data);
        return;
    }
    let data_ptr = data.as_mut_ptr() as usize;
    pool::par_for(rows, cfg.min_rows_per_thread, &|off, cnt| unsafe {
        let start = off * chunk;
        let end = if off + cnt >= rows {
            len
        } else {
            (off + cnt) * chunk
        };
        let s = std::slice::from_raw_parts_mut((data_ptr as *mut f32).add(start), end - start);
        gelu_approx_inplace(s);
    });
    // No trailing pass for `len % chunk`: the final `par_for` chunk already extends its `end` to `len`
    // (see `off + cnt >= rows` above), so a second pass over `data[rows * chunk..]` would apply the
    // activation TWICE to the last `len % 512` elements.
}

pub fn gelu_approx_out(src: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        *d = scalar_gelu_approx(*s);
    }
}

pub fn par_gelu_approx_out(src: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    let len = src.len();
    if len < ACTIVATION_PAR_MIN {
        gelu_approx_out(src, dst);
        return;
    }
    let cfg = crate::config::RuntimeConfig::global();
    let chunk = 512;
    let rows = len / chunk;
    if rows < 2 {
        gelu_approx_out(src, dst);
        return;
    }
    let src_ptr = src.as_ptr() as usize;
    let dst_ptr = dst.as_mut_ptr() as usize;
    pool::par_for(rows, cfg.min_rows_per_thread, &|off, cnt| unsafe {
        let start = off * chunk;
        let end = if off + cnt >= rows {
            len
        } else {
            (off + cnt) * chunk
        };
        let n = end - start;
        let s = std::slice::from_raw_parts((src_ptr as *const f32).add(start), n);
        let d = std::slice::from_raw_parts_mut((dst_ptr as *mut f32).add(start), n);
        gelu_approx_out(s, d);
    });
    // No trailing pass for `len % chunk`: the final `par_for` chunk already extends its `end` to `len`
    // (see `off + cnt >= rows` above), so a second pass over `data[rows * chunk..]` would apply the
    // activation TWICE to the last `len % 512` elements.
}

pub fn par_gelu_inplace(data: &mut [f32]) {
    let len = data.len();
    if len < ACTIVATION_PAR_MIN {
        gelu_inplace(data);
        return;
    }
    let cfg = crate::config::RuntimeConfig::global();
    let chunk = 512;
    let rows = len / chunk;
    if rows < 2 {
        gelu_inplace(data);
        return;
    }
    let data_ptr = data.as_mut_ptr() as usize;
    pool::par_for(rows, cfg.min_rows_per_thread, &|off, cnt| unsafe {
        let start = off * chunk;
        let end = if off + cnt >= rows {
            len
        } else {
            (off + cnt) * chunk
        };
        let s = std::slice::from_raw_parts_mut((data_ptr as *mut f32).add(start), end - start);
        gelu_inplace(s);
    });
    // No trailing pass for `len % chunk`: the final `par_for` chunk already extends its `end` to `len`
    // (see `off + cnt >= rows` above), so a second pass over `data[rows * chunk..]` would apply the
    // activation TWICE to the last `len % 512` elements.
}

/// Parallel SiLU in-place. Same threshold reasoning as `par_gelu_inplace`.
pub fn par_silu_inplace(data: &mut [f32]) {
    let len = data.len();
    if len < ACTIVATION_PAR_MIN {
        silu_inplace(data);
        return;
    }
    let cfg = crate::config::RuntimeConfig::global();
    let chunk = 512;
    let rows = len / chunk;
    if rows < 2 {
        silu_inplace(data);
        return;
    }
    let data_ptr = data.as_mut_ptr() as usize;
    pool::par_for(rows, cfg.min_rows_per_thread, &|off, cnt| unsafe {
        let start = off * chunk;
        let end = if off + cnt >= rows {
            len
        } else {
            (off + cnt) * chunk
        };
        let s = std::slice::from_raw_parts_mut((data_ptr as *mut f32).add(start), end - start);
        silu_inplace(s);
    });
    // No trailing pass for `len % chunk`: the final `par_for` chunk already extends its `end` to `len`
    // (see `off + cnt >= rows` above), so a second pass over `data[rows * chunk..]` would apply the
    // activation TWICE to the last `len % 512` elements.
}

// ── x86 elementwise activation kernels (AVX1 / SSE4.1, no FMA) ──────────

#[cfg(rlx_cpu_x86)]
#[inline(always)]
fn sigmoid_one(x: f32) -> f32 {
    1.0 / (1.0 + crate::vmath::exp_poly(-x))
}

#[cfg(rlx_cpu_x86)]
fn sigmoid_inplace_scalar(data: &mut [f32]) {
    for v in data.iter_mut() {
        *v = sigmoid_one(*v);
    }
}

#[cfg(rlx_cpu_x86)]
macro_rules! sigmoid_vec_body {
    ($ops:ident, $data :ident) => {
        let lanes = $ops!(lanes);
        let chunks = $data.len() / lanes;
        let ptr = $data.as_mut_ptr();
        let one = $ops!(set1 1.0f32);
        let mut c = 0usize;
        while c < chunks {
            let off = c * lanes;
            let p = ptr.add(off);
            let x = $ops!(load p);
            let denom = $ops!(add one, $ops!(exp_poly $ops!(neg x)));
            $ops!(store p, $ops!(div one, denom));
            c += 1;
        }
        for i in chunks * lanes..$data.len() {
            *ptr.add(i) = sigmoid_one(*ptr.add(i));
        }
    };
}

#[cfg(rlx_cpu_x86)]
crate::simd::x86_vec_levels!(
    avx = sigmoid_inplace_avx,
    sse41 = sigmoid_inplace_sse41,
    body = sigmoid_vec_body,
    (data: &mut [f32])
);

/// Logistic sigmoid in place over `exp_poly`.
#[cfg(rlx_cpu_x86)]
pub(crate) fn sigmoid_inplace(data: &mut [f32]) {
    if !crate::config::portable() {
        crate::simd::x86_best!(
            avx: unsafe { sigmoid_inplace_avx(data) },
            sse41: unsafe { sigmoid_inplace_sse41(data) },
            scalar: sigmoid_inplace_scalar(data),
        );
        return;
    }
    sigmoid_inplace_scalar(data);
}

#[cfg(rlx_cpu_x86)]
fn softplus_inplace_scalar(data: &mut [f32]) {
    for v in data.iter_mut() {
        *v = crate::vmath::softplus_poly(*v);
    }
}

#[cfg(rlx_cpu_x86)]
macro_rules! softplus_vec_body {
    ($ops:ident, $data :ident) => {
        let lanes = $ops!(lanes);
        let chunks = $data.len() / lanes;
        let ptr = $data.as_mut_ptr();
        let zero = $ops!(set1 0.0f32);
        let one = $ops!(set1 1.0f32);
        let mut c = 0usize;
        while c < chunks {
            let off = c * lanes;
            let p = ptr.add(off);
            let x = $ops!(load p);
            let pos = $ops!(max x, zero);
            let u = $ops!(exp_poly $ops!(neg $ops!(abs x)));
            let s = $ops!(add one, u);
            let err = $ops!(sub $ops!(sub s, one), u);
            let ln1p = $ops!(sub $ops!(log_poly_ge1 s), $ops!(div err, s));
            $ops!(store p, $ops!(add pos, ln1p));
            c += 1;
        }
        for i in chunks * lanes..$data.len() {
            *ptr.add(i) = crate::vmath::softplus_poly(*ptr.add(i));
        }
    };
}

#[cfg(rlx_cpu_x86)]
crate::simd::x86_vec_levels!(
    avx = softplus_inplace_avx,
    sse41 = softplus_inplace_sse41,
    body = softplus_vec_body,
    (data: &mut [f32])
);

/// Softplus in place over [`crate::vmath::softplus_poly`].
#[cfg(rlx_cpu_x86)]
pub(crate) fn softplus_inplace(data: &mut [f32]) {
    if !crate::config::portable() {
        crate::simd::x86_best!(
            avx: unsafe { softplus_inplace_avx(data) },
            sse41: unsafe { softplus_inplace_sse41(data) },
            scalar: softplus_inplace_scalar(data),
        );
        return;
    }
    softplus_inplace_scalar(data);
}

#[cfg(rlx_cpu_x86)]
crate::simd::x86_levels!(
    avx = relu_inplace_avx,
    sse41 = relu_inplace_sse41,
    scalar = relu_inplace_scalar,
    (data: &mut [f32]),
    {
        for v in data.iter_mut() {
            *v = v.max(0.0);
        }
    }
);

#[cfg(rlx_cpu_x86)]
pub(crate) fn relu_inplace(data: &mut [f32]) {
    if !crate::config::portable() {
        crate::simd::x86_best!(
            avx: unsafe { relu_inplace_avx(data) },
            sse41: unsafe { relu_inplace_sse41(data) },
            scalar: relu_inplace_scalar(data),
        );
        return;
    }
    relu_inplace_scalar(data);
}

#[cfg(rlx_cpu_x86)]
crate::simd::x86_levels!(
    avx = neg_inplace_avx,
    sse41 = neg_inplace_sse41,
    scalar = neg_inplace_scalar,
    (data: &mut [f32]),
    {
        for v in data.iter_mut() {
            *v = -*v;
        }
    }
);

#[cfg(rlx_cpu_x86)]
pub(crate) fn neg_inplace(data: &mut [f32]) {
    if !crate::config::portable() {
        crate::simd::x86_best!(
            avx: unsafe { neg_inplace_avx(data) },
            sse41: unsafe { neg_inplace_sse41(data) },
            scalar: neg_inplace_scalar(data),
        );
        return;
    }
    neg_inplace_scalar(data);
}

#[cfg(rlx_cpu_x86)]
crate::simd::x86_levels!(
    avx = abs_inplace_avx,
    sse41 = abs_inplace_sse41,
    scalar = abs_inplace_scalar,
    (data: &mut [f32]),
    {
        for v in data.iter_mut() {
            *v = v.abs();
        }
    }
);

#[cfg(rlx_cpu_x86)]
pub(crate) fn abs_inplace(data: &mut [f32]) {
    if !crate::config::portable() {
        crate::simd::x86_best!(
            avx: unsafe { abs_inplace_avx(data) },
            sse41: unsafe { abs_inplace_sse41(data) },
            scalar: abs_inplace_scalar(data),
        );
        return;
    }
    abs_inplace_scalar(data);
}

/// Parallel dispatch for the x86 activation kernels: split into the same 512-element work units
/// `par_silu_inplace` uses so the vector body runs on every pool thread.
#[cfg(rlx_cpu_x86)]
pub(crate) fn par_activation_in_place(data: &mut [f32], kernel: fn(&mut [f32])) {
    let len = data.len();
    if len < ACTIVATION_PAR_MIN {
        kernel(data);
        return;
    }
    let cfg = crate::config::RuntimeConfig::global();
    const CHUNK: usize = 512;
    let rows = len / CHUNK;
    if rows < 2 {
        kernel(data);
        return;
    }
    let data_ptr = data.as_mut_ptr() as usize;
    pool::par_for(rows, cfg.min_rows_per_thread, &|off, cnt| unsafe {
        let start = off * CHUNK;
        let end = if off + cnt >= rows {
            len
        } else {
            (off + cnt) * CHUNK
        };
        let s = std::slice::from_raw_parts_mut((data_ptr as *mut f32).add(start), end - start);
        kernel(s);
    });
}

/// `out[i] += sc * v[i]` with plain multiply-add (no FMA), bit-identical to the scalar loop.
#[cfg(rlx_cpu_x86)]
pub(crate) fn axpy_scaled(v: &[f32], out: &mut [f32], sc: f32) {
    debug_assert_eq!(v.len(), out.len());
    crate::simd::x86_best!(
        avx: unsafe { axpy_scaled_avx(v, out, sc) },
        sse41: unsafe { axpy_scaled_sse41(v, out, sc) },
        scalar: axpy_scaled_scalar(v, out, sc),
    );
}

#[cfg(rlx_cpu_x86)]
crate::simd::x86_levels!(
    avx = axpy_scaled_avx,
    sse41 = axpy_scaled_sse41,
    scalar = axpy_scaled_scalar,
    (v: &[f32], out: &mut [f32], sc: f32),
    {
        for (o, &x) in out.iter_mut().zip(v) {
            *o += sc * x;
        }
    }
);

// ── Small-m NEON matmul ─────────────────────────────────────────────────

/// NEON matmul for tiny m (1-8 rows). Avoids BLAS call overhead.
#[cfg(rlx_cpu_neon)]
pub fn neon_sgemm_small(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    use std::arch::aarch64::*;
    if crate::config::portable() {
        return crate::naive::matmul(a, b, c, m, k, n);
    }
    let n4 = n / 4;
    unsafe {
        for j4 in 0..n4 {
            let j = j4 * 4;
            // m accumulators (one per output row, 4-wide)
            let mut acc = [vdupq_n_f32(0.0); 8];
            for kk in 0..k {
                let bv = vld1q_f32(b.as_ptr().add(kk * n + j));
                for i in 0..m {
                    let av = vdupq_n_f32(*a.as_ptr().add(i * k + kk));
                    acc[i] = vfmaq_f32(acc[i], av, bv);
                }
            }
            for i in 0..m {
                vst1q_f32(c.as_mut_ptr().add(i * n + j), acc[i]);
            }
        }
        // Remainder columns
        for j in (n4 * 4)..n {
            for i in 0..m {
                let mut sum = 0f32;
                for kk in 0..k {
                    sum += a[i * k + kk] * b[kk * n + j];
                }
                c[i * n + j] = sum;
            }
        }
    }
}

#[cfg(not(rlx_cpu_neon))]
pub fn neon_sgemm_small(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    crate::naive::matmul(a, b, c, m, k, n);
}

/// NEON sgemm_bias for tiny m: C = A @ B + bias.
#[cfg(rlx_cpu_neon)]
pub fn neon_sgemm_bias_small(
    a: &[f32],
    b: &[f32],
    bias: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    if crate::config::portable() {
        crate::naive::matmul(a, b, c, m, k, n);
        crate::naive::bias_add(c, bias, m, n);
        return;
    }
    neon_sgemm_small(a, b, c, m, k, n);
    crate::blas::bias_add(c, bias, m, n);
}

#[cfg(not(rlx_cpu_neon))]
pub fn neon_sgemm_bias_small(
    a: &[f32],
    b: &[f32],
    bias: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    crate::naive::matmul(a, b, c, m, k, n);
    crate::naive::bias_add(c, bias, m, n);
}

// ── Scalar fallbacks ────────────────────────────────────────────────────

pub(crate) fn scalar_gelu(x: f32) -> f32 {
    x * 0.5 * (1.0 + scalar_erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

fn scalar_erf(x: f32) -> f32 {
    let sign = if x >= 0.0 { 1.0f32 } else { -1.0 };
    let xa = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * xa);
    let y = t
        * (0.254_829_6
            + t * (-0.284_496_72 + t * (1.421_413_8 + t * (-1.453_152_1 + t * 1.061_405_4))));
    // `exp_poly`, not libm: this is the scalar arm of an approximation whose vector arms already use the
    // same polynomial (`avx2_exp8` / `neon_exp4`), so matching it both removes a libm call per element and
    // makes the arms agree.
    sign * (1.0 - y * crate::vmath::exp_poly(-xa * xa))
}

/// NCHW LayerNorm2d (candle / SAM semantics): normalize across channels at each spatial position.
pub fn layer_norm2d_nchw(
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
    batch: usize,
    channels: usize,
    h: usize,
    w: usize,
    eps: f32,
) {
    let spatial = h * w;
    for b in 0..batch {
        for i in 0..spatial {
            let mut mean = 0.0f32;
            for c in 0..channels {
                mean += input[((b * channels + c) * spatial) + i];
            }
            mean /= channels as f32;
            let mut var = 0.0f32;
            for c in 0..channels {
                let d = input[((b * channels + c) * spatial) + i] - mean;
                var += d * d;
            }
            var /= channels as f32;
            let inv = 1.0 / (var + eps).sqrt();
            for c in 0..channels {
                let v = (input[((b * channels + c) * spatial) + i] - mean) * inv;
                output[((b * channels + c) * spatial) + i] = v * gamma[c] + beta[c];
            }
        }
    }
}

/// NCHW transposed convolution (PyTorch `ConvTranspose2d`, no bias).
pub fn conv_transpose2d_nchw(
    input: &[f32],
    weight: &[f32],
    output: &mut [f32],
    n: usize,
    c_in: usize,
    h: usize,
    w: usize,
    c_out: usize,
    h_out: usize,
    w_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    dh: usize,
    dw: usize,
    groups: usize,
) {
    output.fill(0.0);
    // Guard degenerate grouping: `groups == 0` divides by zero at `c_in / groups`, and `groups > c_in`
    // makes `c_in_per_g == 0` so `ic / c_in_per_g` panics.
    if groups == 0 || c_in < groups {
        return;
    }
    let c_in_per_g = c_in / groups;
    let c_out_per_g = c_out / groups;
    for ni in 0..n {
        for ic in 0..c_in {
            let g = ic / c_in_per_g;
            let _ic_off = ic % c_in_per_g;
            for iy in 0..h {
                for ix in 0..w {
                    let v = input[((ni * c_in + ic) * h + iy) * w + ix];
                    if v == 0.0 {
                        continue;
                    }
                    for ky in 0..kh {
                        let oy = iy * sh + ky * dh;
                        if oy < ph || oy >= h_out + ph {
                            continue;
                        }
                        let oy = oy - ph;
                        if oy >= h_out {
                            continue;
                        }
                        for kx in 0..kw {
                            let ox = ix * sw + kx * dw;
                            if ox < pw || ox >= w_out + pw {
                                continue;
                            }
                            let ox = ox - pw;
                            if ox >= w_out {
                                continue;
                            }
                            for oc_off in 0..c_out_per_g {
                                let oc = g * c_out_per_g + oc_off;
                                let w_idx = ((ic * c_out_per_g + oc_off) * kh + ky) * kw + kx;
                                let wt = weight[w_idx];
                                output[((ni * c_out + oc) * h_out + oy) * w_out + ox] += v * wt;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// NCDHW transposed convolution (the depth-axis analogue of [`conv_transpose2d_nchw`]).
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose3d_ncdhw(
    input: &[f32],
    weight: &[f32],
    output: &mut [f32],
    n: usize,
    c_in: usize,
    d: usize,
    h: usize,
    w: usize,
    c_out: usize,
    d_out: usize,
    h_out: usize,
    w_out: usize,
    kd: usize,
    kh: usize,
    kw: usize,
    sd: usize,
    sh: usize,
    sw: usize,
    pd: usize,
    ph: usize,
    pw: usize,
    dd: usize,
    dh: usize,
    dw: usize,
    groups: usize,
) {
    output.fill(0.0);
    // Guard degenerate grouping: `groups == 0` divides by zero at `c_in / groups`, and `groups > c_in`
    // makes `c_in_per_g == 0` so `ic / c_in_per_g` panics.
    if groups == 0 || c_in < groups {
        return;
    }
    let c_in_per_g = c_in / groups;
    let c_out_per_g = c_out / groups;
    for ni in 0..n {
        for ic in 0..c_in {
            let g = ic / c_in_per_g;
            for id in 0..d {
                for iy in 0..h {
                    for ix in 0..w {
                        let v = input[(((ni * c_in + ic) * d + id) * h + iy) * w + ix];
                        if v == 0.0 {
                            continue;
                        }
                        for kz in 0..kd {
                            let oz = id * sd + kz * dd;
                            if oz < pd || oz >= d_out + pd {
                                continue;
                            }
                            let oz = oz - pd;
                            if oz >= d_out {
                                continue;
                            }
                            for ky in 0..kh {
                                let oy = iy * sh + ky * dh;
                                if oy < ph || oy >= h_out + ph {
                                    continue;
                                }
                                let oy = oy - ph;
                                if oy >= h_out {
                                    continue;
                                }
                                for kx in 0..kw {
                                    let ox = ix * sw + kx * dw;
                                    if ox < pw || ox >= w_out + pw {
                                        continue;
                                    }
                                    let ox = ox - pw;
                                    if ox >= w_out {
                                        continue;
                                    }
                                    for oc_off in 0..c_out_per_g {
                                        let oc = g * c_out_per_g + oc_off;
                                        let w_idx = (((ic * c_out_per_g + oc_off) * kd + kz) * kh
                                            + ky)
                                            * kw
                                            + kx;
                                        let wt = weight[w_idx];
                                        output[(((ni * c_out + oc) * d_out + oz) * h_out + oy)
                                            * w_out
                                            + ox] += v * wt;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// NCHW group normalization: normalizes each `(C/G)×H×W` group.
pub fn group_norm_nchw(
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
    batch: usize,
    channels: usize,
    h: usize,
    w: usize,
    num_groups: usize,
    eps: f32,
) {
    let cpg = channels / num_groups;
    let spatial = h * w;
    let n = (cpg * spatial) as f32;
    for b in 0..batch {
        for g in 0..num_groups {
            let c0 = g * cpg;
            let mut mean = 0.0f32;
            for c in 0..cpg {
                let plane = &input
                    [((b * channels + c0 + c) * spatial)..((b * channels + c0 + c + 1) * spatial)];
                mean += plane.iter().sum::<f32>();
            }
            mean /= n;
            let mut var = 0.0f32;
            for c in 0..cpg {
                let plane = &input
                    [((b * channels + c0 + c) * spatial)..((b * channels + c0 + c + 1) * spatial)];
                for &v in plane {
                    let d = v - mean;
                    var += d * d;
                }
            }
            var /= n;
            let inv = 1.0 / (var + eps).sqrt();
            for c in 0..cpg {
                let gi = c0 + c;
                let gamm = gamma[gi];
                let bet = beta[gi];
                let src =
                    &input[((b * channels + gi) * spatial)..((b * channels + gi + 1) * spatial)];
                let dst = &mut output
                    [((b * channels + gi) * spatial)..((b * channels + gi + 1) * spatial)];
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = (s - mean) * inv * gamm + bet;
                }
            }
        }
    }
}

/// Nearest-neighbor 2× upsample on planar NCHW.
pub fn resize_nearest_2x_nchw(
    input: &[f32],
    output: &mut [f32],
    channels: usize,
    h: usize,
    w: usize,
) {
    let h2 = h * 2;
    let w2 = w * 2;
    for c in 0..channels {
        let plane = &input[c * h * w..(c + 1) * h * w];
        let dst = &mut output[c * h2 * w2..(c + 1) * h2 * w2];
        for y in 0..h {
            for x in 0..w {
                let v = plane[y * w + x];
                for dy in 0..2 {
                    for dx in 0..2 {
                        dst[(y * 2 + dy) * w2 + (x * 2 + dx)] = v;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(rlx_cpu_x86)]
    fn x86_dispatch_arms_agree() {
        if !crate::simd::avx2_fma() {
            eprintln!("skip: no AVX2+FMA under the current vector level");
            return;
        }
        let (m, n) = (3usize, 64usize);
        let data: Vec<f32> = (0..m * n).map(|i| i as f32 * 0.37 - 35.0).collect();
        let bias: Vec<f32> = (0..n).map(|j| j as f32 * 0.11 - 3.5).collect();
        let mut simd = data.clone();
        let mut scalar = data.clone();
        // SAFETY: `avx2_fma()` confirmed AVX2 and FMA above.
        unsafe { bias_gelu_avx2(&mut simd, &bias, m, n) };
        bias_gelu_scalar(&mut scalar, &bias, m, n);
        let worst = simd
            .iter()
            .zip(&scalar)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst < 2e-6, "bias_gelu arms diverge by {worst}");

        let h = 128usize;
        let input: Vec<f32> = (0..h)
            .map(|i| ((i * 37) % 19) as f32 * 0.25 - 2.0)
            .collect();
        let gamma: Vec<f32> = (0..h).map(|i| 1.0 + i as f32 * 0.01).collect();
        let beta: Vec<f32> = (0..h).map(|i| i as f32 * -0.02).collect();
        let mut simd = vec![0f32; h];
        let mut scalar = vec![0f32; h];
        // SAFETY: `avx2_fma()` confirmed AVX2 and FMA above.
        unsafe { layer_norm_row_avx2(&input, &gamma, &beta, &mut simd, h, 1e-5) };
        layer_norm_row_scalar(&input, &gamma, &beta, &mut scalar, h, 1e-5);
        let worst = simd
            .iter()
            .zip(&scalar)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst < 4e-6, "layer_norm_row arms diverge by {worst}");
    }

    #[cfg(rlx_cpu_x86)]
    fn worst_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    }

    #[cfg(rlx_cpu_x86)]
    fn run_x86_levels(mut f: impl FnMut(u8)) {
        let (avx, sse) = (crate::simd::avx(), crate::simd::sse41());
        if !avx && !sse {
            eprintln!("skip: no AVX or SSE4.1 on this CPU");
            return;
        }
        if avx {
            f(0);
        }
        if sse {
            f(1);
        }
    }

    #[test]
    #[cfg(rlx_cpu_x86)]
    fn x86_avx1_and_sse41_kernels_match_the_scalar_arms() {
        let (m, n) = (3usize, 67usize);
        let data: Vec<f32> = (0..m * n)
            .map(|i| ((i * 37) % 71) as f32 * 0.13 - 4.5)
            .collect();
        let bias: Vec<f32> = (0..n).map(|j| j as f32 * 0.07 - 2.0).collect();
        let mut want = data.clone();
        bias_gelu_scalar(&mut want, &bias, m, n);
        run_x86_levels(|level| {
            let mut got = data.clone();
            // SAFETY: the level was checked by `run_x86_levels`.
            unsafe {
                if level == 0 {
                    bias_gelu_avx(&mut got, &bias, m, n);
                } else {
                    bias_gelu_sse41(&mut got, &bias, m, n);
                }
            }
            assert!(
                worst_abs_diff(&got, &want) < 2e-6,
                "bias_gelu level {level}"
            );
        });

        let plain: Vec<f32> = (0..131)
            .map(|i| ((i * 53) % 89) as f32 * 0.11 - 4.9)
            .collect();
        for (name, scalar, avx, sse, tol) in [
            (
                "silu",
                silu_inplace_scalar as fn(&mut [f32]),
                silu_inplace_avx as unsafe fn(&mut [f32]),
                silu_inplace_sse41 as unsafe fn(&mut [f32]),
                2e-6,
            ),
            (
                "gelu",
                gelu_inplace_scalar,
                gelu_inplace_avx,
                gelu_inplace_sse41,
                2e-6,
            ),
            (
                "sigmoid",
                sigmoid_inplace_scalar,
                sigmoid_inplace_avx,
                sigmoid_inplace_sse41,
                2e-6,
            ),
            (
                "softplus",
                softplus_inplace_scalar,
                softplus_inplace_avx,
                softplus_inplace_sse41,
                1e-5,
            ),
        ] {
            let mut want = plain.clone();
            scalar(&mut want);
            run_x86_levels(|level| {
                let mut got = plain.clone();
                // SAFETY: the level was checked by `run_x86_levels`.
                unsafe {
                    match level {
                        0 => avx(&mut got),
                        _ => sse(&mut got),
                    }
                }
                assert!(
                    worst_abs_diff(&got, &want) < tol,
                    "{name} level {level} off by {}",
                    worst_abs_diff(&got, &want)
                );
            });
        }

        let gamma: Vec<f32> = (0..131).map(|i| 1.0 + i as f32 * 0.003).collect();
        let beta: Vec<f32> = (0..131).map(|i| -(i as f32) * 0.001).collect();
        let mut want = vec![0f32; 131];
        layer_norm_row_scalar(&plain, &gamma, &beta, &mut want, 131, 1e-5);
        run_x86_levels(|level| {
            let mut got = vec![0f32; 131];
            // SAFETY: the level was checked by `run_x86_levels`.
            unsafe {
                if level == 0 {
                    layer_norm_row_avx(&plain, &gamma, &beta, &mut got, 131, 1e-5);
                } else {
                    layer_norm_row_sse41(&plain, &gamma, &beta, &mut got, 131, 1e-5);
                }
            }
            assert!(
                worst_abs_diff(&got, &want) < 2e-5,
                "layer_norm level {level}"
            );
        });

        let rows = 3usize;
        let h = 131usize;
        let rms_in: Vec<f32> = (0..rows * h)
            .map(|i| ((i * 41) % 97) as f32 * 0.19 - 6.0)
            .collect();
        let rms_gamma: Vec<f32> = (0..h).map(|i| 0.8 + i as f32 * 0.004).collect();
        let rms_beta: Vec<f32> = (0..h).map(|i| (i as f32) * -0.002 + 0.1).collect();
        let mut want = vec![0f32; rows * h];
        rms_norm_rows_scalar(&rms_in, &rms_gamma, &rms_beta, &mut want, rows, h, 1e-5);
        run_x86_levels(|level| {
            let mut got = vec![0f32; rows * h];
            // SAFETY: the level was checked by `run_x86_levels`.
            unsafe {
                if level == 0 {
                    rms_norm_rows_avx(&rms_in, &rms_gamma, &rms_beta, &mut got, rows, h, 1e-5);
                } else {
                    rms_norm_rows_sse41(&rms_in, &rms_gamma, &rms_beta, &mut got, rows, h, 1e-5);
                }
            }
            assert!(worst_abs_diff(&got, &want) < 2e-5, "rms_norm level {level}");
        });
        let mut got = vec![0f32; rows * h];
        rms_norm_rows(&rms_in, &rms_gamma, &rms_beta, &mut got, rows, h, 1e-5);
        assert!(worst_abs_diff(&got, &want) < 2e-5, "rms_norm dispatch");

        let (nres, hres) = (3usize, 131usize);
        let aa: Vec<f32> = (0..nres * hres)
            .map(|i| ((i * 17) % 53) as f32 * 0.15 - 4.0)
            .collect();
        let bb: Vec<f32> = (0..nres * hres)
            .map(|i| ((i * 23) % 47) as f32 * 0.1 - 2.0)
            .collect();
        let bias_r: Vec<f32> = (0..hres).map(|i| i as f32 * 0.01 - 0.5).collect();
        let mut want = vec![0f32; nres * hres];
        residual_bias_rms_norm_scalar(
            &aa, &bb, &bias_r, &rms_gamma, &rms_beta, &mut want, nres, hres, 1e-5,
        );
        run_x86_levels(|level| {
            let mut got = vec![0f32; nres * hres];
            // SAFETY: the level was checked by `run_x86_levels`.
            unsafe {
                if level == 0 {
                    residual_bias_rms_norm_avx(
                        &aa, &bb, &bias_r, &rms_gamma, &rms_beta, &mut got, nres, hres, 1e-5,
                    );
                } else {
                    residual_bias_rms_norm_sse41(
                        &aa, &bb, &bias_r, &rms_gamma, &rms_beta, &mut got, nres, hres, 1e-5,
                    );
                }
            }
            assert!(
                worst_abs_diff(&got, &want) < 2e-5,
                "residual_bias_rms_norm level {level}"
            );
        });

        for gate_first in [true, false] {
            let (outer, sn) = (2usize, 131usize);
            let inp: Vec<f32> = (0..outer * 2 * sn)
                .map(|i| ((i * 31) % 73) as f32 * 0.17 - 6.0)
                .collect();
            let mut want = vec![0f32; outer * sn];
            swiglu_rows_scalar(&inp, &mut want, outer, sn, gate_first);
            run_x86_levels(|level| {
                let mut got = vec![0f32; outer * sn];
                // SAFETY: the level was checked by `run_x86_levels`.
                unsafe {
                    if level == 0 {
                        swiglu_rows_avx(&inp, &mut got, outer, sn, gate_first);
                    } else {
                        swiglu_rows_sse41(&inp, &mut got, outer, sn, gate_first);
                    }
                }
                assert!(worst_abs_diff(&got, &want) < 1e-6, "swiglu level {level}");
            });
        }

        let (srows, cols) = (3usize, 37usize);
        let sm: Vec<f32> = (0..srows * cols)
            .map(|i| ((i * 29) % 61) as f32 * 0.2 - 5.0)
            .collect();
        let mut want = sm.clone();
        softmax_rows_poly(&mut want, srows, cols);
        run_x86_levels(|level| {
            let mut got = sm.clone();
            // SAFETY: the level was checked by `run_x86_levels`.
            unsafe {
                if level == 0 {
                    softmax_rows_avx_poly(&mut got, srows, cols);
                } else {
                    softmax_rows_sse41_poly(&mut got, srows, cols);
                }
            }
            assert!(worst_abs_diff(&got, &want) < 1e-5, "softmax level {level}");
        });

        let v: Vec<f32> = (0..137)
            .map(|i| ((i * 13) % 29) as f32 * 0.25 - 3.0)
            .collect();
        let out0: Vec<f32> = (0..137).map(|i| i as f32 * 0.05 - 2.0).collect();
        let sc = 0.37f32;
        let mut want = out0.clone();
        axpy_scaled_scalar(&v, &mut want, sc);
        run_x86_levels(|level| {
            let mut got = out0.clone();
            // SAFETY: the level was checked by `run_x86_levels`.
            unsafe {
                if level == 0 {
                    axpy_scaled_avx(&v, &mut got, sc);
                } else {
                    axpy_scaled_sse41(&v, &mut got, sc);
                }
            }
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "axpy level {level}"
            );
        });
    }

    #[test]
    #[cfg(rlx_cpu_x86)]
    fn x86_dispatch_functions_apply_their_kernel_once() {
        if crate::config::portable() {
            return;
        }
        let base: Vec<f32> = (0..131)
            .map(|i| ((i * 43) % 97) as f32 * 0.07 - 3.2)
            .collect();
        for (name, scalar, dispatch) in [
            (
                "silu",
                silu_inplace_scalar as fn(&mut [f32]),
                silu_inplace as fn(&mut [f32]),
            ),
            ("gelu", gelu_inplace_scalar, gelu_inplace),
            ("sigmoid", sigmoid_inplace_scalar, sigmoid_inplace),
            ("softplus", softplus_inplace_scalar, softplus_inplace),
            ("relu", relu_inplace_scalar, relu_inplace),
            ("neg", neg_inplace_scalar, neg_inplace),
            ("abs", abs_inplace_scalar, abs_inplace),
        ] {
            let mut want = base.clone();
            scalar(&mut want);
            let mut got = base.clone();
            dispatch(&mut got);
            assert!(worst_abs_diff(&got, &want) < 1e-5, "{name} dispatch");
        }
        let inp: Vec<f32> = (0..2 * 2 * 131)
            .map(|i| ((i * 31) % 73) as f32 * 0.17 - 6.0)
            .collect();
        let mut want = vec![0f32; 2 * 131];
        swiglu_rows_scalar(&inp, &mut want, 2, 131, true);
        let mut got = vec![0f32; 2 * 131];
        swiglu_rows(&inp, &mut got, 2, 131, true);
        assert!(worst_abs_diff(&got, &want) < 1e-6, "swiglu dispatch");
        let (rows, h) = (2usize, 131usize);
        let aa: Vec<f32> = (0..rows * h)
            .map(|i| ((i * 19) % 59) as f32 * 0.13 - 4.0)
            .collect();
        let bb: Vec<f32> = (0..rows * h)
            .map(|i| ((i * 29) % 53) as f32 * 0.11 - 2.0)
            .collect();
        let bias: Vec<f32> = (0..h).map(|i| i as f32 * 0.01 - 0.5).collect();
        let gamma: Vec<f32> = (0..h).map(|i| 0.8 + i as f32 * 0.004).collect();
        let beta: Vec<f32> = (0..h).map(|i| i as f32 * -0.002 + 0.1).collect();
        let mut want = vec![0f32; rows * h];
        residual_bias_rms_norm_scalar(&aa, &bb, &bias, &gamma, &beta, &mut want, rows, h, 1e-5);
        let mut got = vec![0f32; rows * h];
        residual_bias_rms_norm(&aa, &bb, &bias, &gamma, &beta, &mut got, rows, h, 1e-5);
        assert!(
            worst_abs_diff(&got, &want) < 2e-5,
            "residual_bias_rms_norm dispatch"
        );
    }

    #[test]
    fn softmax_poly_arm_matches_the_reference() {
        let cases: Vec<Vec<f32>> = vec![
            (0..64)
                .map(|i| ((i * 37) % 23) as f32 * 0.3 - 3.0)
                .collect(),
            (0..48).map(|i| i as f32 * 4.0 - 90.0).collect(),
            vec![1.0; 33],
            {
                let mut v = vec![-50.0f32; 17];
                v[9] = 50.0;
                v
            },
            vec![f32::NEG_INFINITY; 8],
        ];
        for (ci, src) in cases.iter().enumerate() {
            let cols = src.len();
            let mut poly = src.clone();
            let mut want = src.clone();
            softmax_rows_poly(&mut poly, 1, cols);
            crate::naive::softmax(&mut want, 1, cols);
            let worst = poly
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(worst < 1e-6, "case {ci}: softmax poly arm off by {worst:e}");
            if src.iter().any(|v| v.is_finite()) {
                let sum: f32 = poly.iter().sum();
                assert!((sum - 1.0).abs() < 1e-5, "case {ci}: rows sum to {sum}");
            }
        }
    }

    #[test]
    fn swiglu_rows_matches_a_libm_reference() {
        for &gate_first in &[true, false] {
            let (outer, n) = (5usize, 37usize);
            let inp: Vec<f32> = (0..outer * 2 * n)
                .map(|i| ((i * 29) % 61) as f32 * 0.4 - 12.0)
                .collect();
            let mut got = vec![0f32; outer * n];
            swiglu_rows(&inp, &mut got, outer, n, gate_first);

            let mut want = vec![0f32; outer * n];
            for o in 0..outer {
                for i in 0..n {
                    let row = &inp[o * 2 * n..(o + 1) * 2 * n];
                    let (up, gate) = if gate_first {
                        (row[n + i], row[i])
                    } else {
                        (row[i], row[n + i])
                    };
                    want[o * n + i] = up * (gate / (1.0 + (-gate).exp()));
                }
            }
            let worst = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                worst < 1e-5,
                "swiglu off by {worst:e} (gate_first={gate_first})"
            );
        }
    }

    #[test]
    fn layer_norm_unit_test() {
        let input = vec![1.0, 2.0, 3.0, 4.0];
        let gamma = vec![1.0; 4];
        let beta = vec![0.0; 4];
        let mut output = vec![0.0; 4];
        layer_norm_row(&input, &gamma, &beta, &mut output, 4, 1e-5);
        assert!((output[0] - -1.342).abs() < 0.01);
        assert!((output[3] - 1.342).abs() < 0.01);
        let sum: f32 = output.iter().sum();
        assert!(sum.abs() < 0.01, "LN sum should be ~0, got {sum}");
    }

    #[test]
    fn par_bias_gelu_matches_sequential() {
        let n = 100;
        let m = 64;
        let mut data_par = vec![0.5f32; n * m];
        let mut data_seq = data_par.clone();
        let bias = vec![0.1f32; m];

        bias_gelu(&mut data_seq, &bias, n, m);
        par_bias_gelu(&mut data_par, &bias, n, m);

        let max_diff: f32 = data_par
            .iter()
            .zip(data_seq.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(max_diff < 1e-6, "par vs seq diff: {max_diff}");
    }
}

#[cfg(test)]
mod par_activation_tail_tests {
    use super::*;

    fn assert_matches_serial(len: usize) {
        let mk = || -> Vec<f32> { (0..len).map(|i| ((i % 97) as f32 / 12.0) - 4.0).collect() };
        for (name, par, serial) in [
            (
                "gelu",
                par_gelu_inplace as fn(&mut [f32]),
                gelu_inplace as fn(&mut [f32]),
            ),
            ("gelu_approx", par_gelu_approx_inplace, gelu_approx_inplace),
            ("silu", par_silu_inplace, silu_inplace),
        ] {
            let (mut a, mut b) = (mk(), mk());
            par(&mut a);
            serial(&mut b);
            for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                assert!(
                    (x - y).abs() <= 1e-6,
                    "{name} len={len} index {i}: parallel {x} != serial {y}"
                );
            }
        }
        let (src, mut d_par, mut d_ser) = (mk(), mk(), mk());
        par_gelu_approx_out(&src, &mut d_par);
        gelu_approx_out(&src, &mut d_ser);
        assert_eq!(d_par, d_ser, "gelu_approx_out len={len}");
    }

    #[test]
    fn a_tail_shorter_than_the_chunk_is_not_activated_twice() {
        assert_matches_serial(1_065_216);
    }

    #[test]
    fn tail_lengths_around_the_parallel_threshold_all_match_serial() {
        for extra in [0usize, 1, 255, 256, 511] {
            assert_matches_serial(ACTIVATION_PAR_MIN + extra);
        }
    }
}
