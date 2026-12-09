// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Mirrors of the x86-64 AVX2+FMA kernels, lane for lane.
//!
//! The targets with no SIMD arm here (riscv, portable) used to run portable
//! loops of the same *functions* in a different *arithmetic*: no fused
//! multiply-adds, one accumulator instead of eight, so a run of a LayerNorm or
//! a GELU differed from the Linux x86-64 run in the last bits.
//! These compute what the AVX2 kernels compute: each `_mm256_fmadd_ps` is a
//! fused multiply-add, each reduction keeps the eight lanes and folds them in
//! the kernel's order, and the scalar tails are the kernels' own tails.
//!
//! Written once over [`Lanes`], `f32` (one lane) here.
//!
//! Compiled everywhere so that x86-64 can test each mirror against its kernel.

#![allow(dead_code)]

use crate::kernels::scalar_gelu;

/// The vector operations the AVX2 kernels use, lane for lane.
pub(crate) trait Lanes: Copy {
    const W: usize;
    fn splat(x: f32) -> Self;
    /// # Safety
    /// `p` points at `W` floats.
    unsafe fn load(p: *const f32) -> Self;
    /// # Safety
    /// `p` points at `W` writable floats.
    unsafe fn store(self, p: *mut f32);
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn div(self, o: Self) -> Self;
    /// `self·b + c`, rounded once (`_mm256_fmadd_ps`).
    fn fmadd(self, b: Self, c: Self) -> Self;
    /// `-(self·b) + c`, rounded once (`_mm256_fnmadd_ps`).
    fn fnmadd(self, b: Self, c: Self) -> Self;
    /// `_mm256_max_ps(self, o)`: `self > o ? self : o` (so `o` on NaN).
    fn max_ps(self, o: Self) -> Self;
    /// `_mm256_min_ps(self, o)`: `self < o ? self : o`.
    fn min_ps(self, o: Self) -> Self;
    /// Round to nearest, ties to even.
    fn round_even(self) -> Self;
    fn abs(self) -> Self;
    /// `self >= 0 ? 1 : -1` (`_CMP_GE_OQ` + blend: NaN gives -1).
    fn sign(self) -> Self;
    /// `2^n · self` by adding the integral `n` to the exponent field.
    fn add_exp(self, n: Self) -> Self;
}

impl Lanes for f32 {
    const W: usize = 1;
    #[inline(always)]
    fn splat(x: f32) -> Self {
        x
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        unsafe { *p }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        unsafe { *p = self }
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        self + o
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        self - o
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        self * o
    }
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        self / o
    }
    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        self.mul_add(b, c)
    }
    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        (-self).fmadd(b, c)
    }
    #[inline(always)]
    fn max_ps(self, o: Self) -> Self {
        if self > o { self } else { o }
    }
    #[inline(always)]
    fn min_ps(self, o: Self) -> Self {
        if self < o { self } else { o }
    }
    #[inline(always)]
    fn round_even(self) -> Self {
        self.round_ties_even()
    }
    #[inline(always)]
    fn abs(self) -> Self {
        f32::abs(self)
    }
    #[inline(always)]
    fn sign(self) -> Self {
        if self >= 0.0 { 1.0 } else { -1.0 }
    }
    #[inline(always)]
    fn add_exp(self, n: Self) -> Self {
        f32::from_bits(self.to_bits().wrapping_add((n as i32 as u32) << 23))
    }
}

/// The widest [`Lanes`] on this target.
type Wide = f32;

/// `$f::<lanes>(args)` with [`Wide`].
macro_rules! wide {
    ($f:ident($($a:expr),* $(,)?)) => {{
        $f::<Wide>($($a),*)
    }};
}

/// The kernels' horizontal sum of eight lanes: `lo + hi`, then
/// `(s0 + s2) + (s1 + s3)`.
#[inline(always)]
fn hsum8(v: &[f32; 8]) -> f32 {
    let s: [f32; 4] = std::array::from_fn(|i| v[i] + v[i + 4]);
    (s[0] + s[2]) + (s[1] + s[3])
}

/// The kernels' horizontal max of eight lanes, folded like [`hsum8`] with
/// `max_ps`.
#[inline(always)]
fn hmax8(v: &[f32; 8]) -> f32 {
    let s: [f32; 4] = std::array::from_fn(|i| v[i].max_ps(v[i + 4]));
    s[0].max_ps(s[2]).max_ps(s[1].max_ps(s[3]))
}

/// [`crate::kernels::avx2_exp8`].
#[inline(always)]
#[allow(clippy::excessive_precision)] // the kernel's literals, verbatim
pub(crate) fn exp_lane<V: Lanes>(x: V) -> V {
    let x = x.max_ps(V::splat(-87.3)).min_ps(V::splat(88.7));
    let n = x.mul(V::splat(std::f32::consts::LOG2_E)).round_even();
    let r = n.fnmadd(
        V::splat(1.428606765330187e-6),
        n.fnmadd(V::splat(0.693145751953125), x),
    );
    let mut p = V::splat(0.001388888888888889);
    p = p.fmadd(r, V::splat(0.008333333333333333));
    p = p.fmadd(r, V::splat(0.041666666666666664));
    p = p.fmadd(r, V::splat(0.16666666666666666));
    p = p.fmadd(r, V::splat(0.5));
    p = p.fmadd(r, V::splat(1.0));
    p = p.fmadd(r, V::splat(1.0));
    p.add_exp(n)
}

/// The erf-GELU of `gelu_inplace_avx2` / `bias_gelu_avx2`.
#[inline(always)]
#[allow(clippy::excessive_precision)] // the kernel's literals, verbatim
fn gelu_lane<V: Lanes>(x: V) -> V {
    let one = V::splat(1.0);
    let erf_arg = x.mul(V::splat(std::f32::consts::FRAC_1_SQRT_2));
    let xa = erf_arg.abs();
    let sign = erf_arg.sign();
    let t = one.div(V::splat(0.3275911).fmadd(xa, one));
    let mut y = V::splat(1.061405429);
    y = y.fmadd(t, V::splat(-1.453152027));
    y = y.fmadd(t, V::splat(1.421413741));
    y = y.fmadd(t, V::splat(-0.284496736));
    y = y.fmadd(t, V::splat(0.254829592));
    y = y.mul(t);
    let e = exp_lane(V::splat(0.0).sub(xa.mul(xa)));
    let erf = sign.mul(y.fnmadd(e, one));
    x.mul(V::splat(0.5).mul(one.add(erf)))
}

#[inline(always)]
fn silu_lane<V: Lanes>(x: V) -> V {
    x.div(V::splat(1.0).add(exp_lane(V::splat(0.0).sub(x))))
}

#[inline(always)]
fn tanh_lane<V: Lanes>(x: V) -> V {
    let one = V::splat(1.0);
    let e = exp_lane(x.mul(V::splat(2.0)));
    e.sub(one).div(e.add(one))
}

/// `f` on the first `len / 8 · 8` elements (the kernel's vector body), `W`
/// at a time, then `tail` on the rest.
#[inline(always)]
fn by_lanes<V: Lanes>(data: &mut [f32], f: impl Fn(V) -> V, tail: impl Fn(f32) -> f32) {
    let body = data.len() / 8 * 8;
    let p = data.as_mut_ptr();
    let mut i = 0;
    // Two independent chains per iteration: the kernels are long dependency
    // chains (Horner steps), and one at a time leaves the units idle.
    while i + 2 * V::W <= body {
        // SAFETY: `i + 2W <= body <= len`.
        unsafe {
            let (x0, x1) = (V::load(p.add(i)), V::load(p.add(i + V::W)));
            let (y0, y1) = (f(x0), f(x1));
            y0.store(p.add(i));
            y1.store(p.add(i + V::W));
        }
        i += 2 * V::W;
    }
    while i < body {
        // SAFETY: `i + W <= body <= len` (`W` divides 8).
        unsafe { f(V::load(p.add(i))).store(p.add(i)) };
        i += V::W;
    }
    for v in &mut data[body..] {
        *v = tail(*v);
    }
}

/// `gelu_inplace_avx2`.
pub(crate) fn gelu_inplace(data: &mut [f32]) {
    wide!(by_lanes(data, gelu_lane, scalar_gelu))
}

/// `bias_gelu_avx2`: the bias added per row, the 8-lane body per row.
pub(crate) fn bias_gelu(data: &mut [f32], bias: &[f32], m: usize, n: usize) {
    let body = n / 8 * 8;
    for row in data[..m * n].chunks_exact_mut(n) {
        for (v, &b) in row[..body].iter_mut().zip(bias) {
            *v += b;
        }
        bias_gelu_body(&mut row[..body]);
        for (v, &b) in row[body..].iter_mut().zip(&bias[body..n]) {
            *v = scalar_gelu(*v + b);
        }
    }
}

fn bias_gelu_body(body: &mut [f32]) {
    wide!(by_lanes(body, gelu_lane, scalar_gelu))
}

/// `silu_inplace_avx2`.
pub(crate) fn silu_inplace(data: &mut [f32]) {
    wide!(by_lanes(data, silu_lane, |x: f32| x / (1.0 + (-x).exp())))
}

/// `vvexpf_avx2`, with the caller's tail function.
pub(crate) fn vvexpf(y: &mut [f32], x: &[f32], tail: impl Fn(f32) -> f32) {
    // `vmath`'s in-place forms pass the same buffer as both: copying it onto
    // itself is a `copy_nonoverlapping` of overlapping ranges.
    if y.as_ptr() != x.as_ptr() {
        y.copy_from_slice(x);
    }
    wide!(by_lanes(y, exp_lane, tail))
}

/// `vvtanhf_avx2`, with the caller's tail function.
pub(crate) fn vvtanhf(y: &mut [f32], x: &[f32], tail: impl Fn(f32) -> f32) {
    // `vmath`'s in-place forms pass the same buffer as both: copying it onto
    // itself is a `copy_nonoverlapping` of overlapping ranges.
    if y.as_ptr() != x.as_ptr() {
        y.copy_from_slice(x);
    }
    wide!(by_lanes(y, tanh_lane, tail))
}

/// Eight lanes as `8 / W` vectors.
struct Acc8<V: Lanes>([V; 8]);

impl<V: Lanes> Acc8<V> {
    fn splat(x: f32) -> Self {
        Acc8([V::splat(x); 8])
    }
    /// Apply `f(acc, x)` to the eight lanes and the eight floats at `p`.
    #[inline(always)]
    unsafe fn step(&mut self, p: *const f32, f: impl Fn(V, V) -> V) {
        let mut l = 0;
        while l < 8 {
            let v = &mut self.0[l / V::W];
            *v = f(*v, unsafe { V::load(p.add(l)) });
            l += V::W;
        }
    }
    fn lanes(&self) -> [f32; 8] {
        let mut out = [0f32; 8];
        let mut l = 0;
        while l < 8 {
            // SAFETY: `l + W <= 8`.
            unsafe { self.0[l / V::W].store(out.as_mut_ptr().add(l)) };
            l += V::W;
        }
        out
    }
}

/// `softmax_rows_avx2`.
pub(crate) fn softmax_rows(data: &mut [f32], rows: usize, cols: usize) {
    wide!(softmax_rows_with(data, rows, cols))
}

fn softmax_rows_with<V: Lanes>(data: &mut [f32], rows: usize, cols: usize) {
    let body = cols / 8 * 8;
    for row in data[..rows * cols].chunks_exact_mut(cols) {
        let p = row.as_mut_ptr();
        let mut vmax = Acc8::<V>::splat(f32::NEG_INFINITY);
        for c in (0..body).step_by(8) {
            unsafe { vmax.step(p.add(c), |a, x| a.max_ps(x)) };
        }
        let mut max_v = hmax8(&vmax.lanes());
        for &v in &row[body..] {
            if v > max_v {
                max_v = v;
            }
        }
        let mx = V::splat(max_v);
        by_lanes::<V>(&mut row[..body], |x| exp_lane(x.sub(mx)), |x| x);
        let mut vsum = Acc8::<V>::splat(0.0);
        for c in (0..body).step_by(8) {
            unsafe { vsum.step(p.add(c), |a, e| a.add(e)) };
        }
        let mut sum_v = hsum8(&vsum.lanes());
        for v in &mut row[body..] {
            let e = (*v - max_v).exp();
            *v = e;
            sum_v += e;
        }
        let inv = 1.0 / sum_v;
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
}

/// `layer_norm_row_avx2`.
pub(crate) fn layer_norm_row(
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
    h: usize,
    eps: f32,
) {
    wide!(layer_norm_row_with(input, gamma, beta, output, h, eps))
}

fn layer_norm_row_with<V: Lanes>(
    input: &[f32],
    gamma: &[f32],
    beta: &[f32],
    output: &mut [f32],
    h: usize,
    eps: f32,
) {
    let inv_hf = 1.0 / h as f32;
    let body = h / 8 * 8;
    let ip = input.as_ptr();
    let mut vsum = Acc8::<V>::splat(0.0);
    for c in (0..body).step_by(8) {
        unsafe { vsum.step(ip.add(c), |a, x| a.add(x)) };
    }
    let mut sum = hsum8(&vsum.lanes());
    for &v in &input[body..h] {
        sum += v;
    }
    let mean = sum * inv_hf;
    let vm = V::splat(mean);
    let mut vdev = Acc8::<V>::splat(0.0);
    for c in (0..body).step_by(8) {
        unsafe {
            vdev.step(ip.add(c), |a, x| {
                let d = x.sub(vm);
                d.fmadd(d, a)
            })
        };
    }
    let mut dev = hsum8(&vdev.lanes());
    for &v in &input[body..h] {
        let d = v - mean;
        dev += d * d;
    }
    let var = (dev * inv_hf).max(0.0);
    let inv = 1.0 / (var + eps).sqrt();
    let vi = V::splat(inv);
    let mut i = 0;
    while i < body {
        // SAFETY: `i + W <= body <= h` for all four slices.
        unsafe {
            let norm = V::load(ip.add(i)).sub(vm).mul(vi);
            norm.fmadd(
                V::load(gamma.as_ptr().add(i)),
                V::load(beta.as_ptr().add(i)),
            )
            .store(output.as_mut_ptr().add(i));
        }
        i += V::W;
    }
    for i in body..h {
        output[i] = (input[i] - mean) * inv * gamma[i] + beta[i];
    }
}

#[cfg(all(test, rlx_cpu_x86))]
mod tests {
    //! Each mirror against its AVX2 kernel, bit for bit, on lengths that leave
    //! every tail size and on inputs spanning the kernels' ranges (including
    //! the exp clamp, signed zeros and subnormals).

    fn avx2() -> bool {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }

    fn inputs(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..n)
            .map(|i| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                match i % 61 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => 1e-40,
                    3 => -200.0,
                    4 => 200.0,
                    _ => (((s >> 40) as f32 / 8_388_608.0) - 1.0) * scale,
                }
            })
            .collect()
    }

    fn same(what: &str, a: &[f32], b: &[f32]) {
        let bad: Vec<usize> = (0..a.len())
            .filter(|&i| a[i].to_bits() != b[i].to_bits())
            .collect();
        assert!(
            bad.is_empty(),
            "{what}: {} of {} differ, first at {} ({} vs {})",
            bad.len(),
            a.len(),
            bad[0],
            a[bad[0]],
            b[bad[0]]
        );
    }

    #[test]
    fn elementwise_mirrors_are_the_avx2_kernels() {
        if !avx2() {
            return;
        }
        for len in (0..40).chain([1000, 4099]) {
            for (seed, scale) in [(1u64, 6.0f32), (2, 40.0), (3, 0.01)] {
                let x = inputs(len, seed + len as u64, scale);

                let (mut a, mut b) = (x.clone(), x.clone());
                unsafe { crate::kernels::gelu_inplace_avx2(&mut a) };
                super::gelu_inplace(&mut b);
                same("gelu", &a, &b);

                let (mut a, mut b) = (x.clone(), x.clone());
                unsafe { crate::kernels::silu_inplace_avx2(&mut a) };
                super::silu_inplace(&mut b);
                same("silu", &a, &b);

                let (mut a, mut b) = (vec![0f32; len], vec![0f32; len]);
                unsafe { crate::vmath::vvexpf_avx2(&mut a, &x) };
                super::vvexpf(&mut b, &x, crate::vmath::acc_expf);
                same("exp", &a, &b);

                let (mut a, mut b) = (vec![0f32; len], vec![0f32; len]);
                unsafe { crate::vmath::vvtanhf_avx2(&mut a, &x) };
                super::vvtanhf(&mut b, &x, crate::vmath::acc_tanhf);
                same("tanh", &a, &b);
            }
        }
    }

    #[test]
    fn row_mirrors_are_the_avx2_kernels() {
        if !avx2() {
            return;
        }
        for n in (1..40).chain([768, 1001]) {
            let m = 3;
            for (seed, scale) in [(5u64, 6.0f32), (6, 300.0)] {
                let x = inputs(m * n, seed + n as u64, scale);
                let bias = inputs(n, seed + 99, 1.0);

                let (mut a, mut b) = (x.clone(), x.clone());
                unsafe { crate::kernels::bias_gelu_avx2(&mut a, &bias, m, n) };
                super::bias_gelu(&mut b, &bias, m, n);
                same("bias_gelu", &a, &b);

                let (mut a, mut b) = (x.clone(), x.clone());
                unsafe { crate::kernels::softmax_rows_avx2(&mut a, m, n) };
                super::softmax_rows(&mut b, m, n);
                same("softmax", &a, &b);

                let (g, be) = (inputs(n, seed + 7, 2.0), inputs(n, seed + 8, 2.0));
                let (mut a, mut b) = (vec![0f32; n], vec![0f32; n]);
                for r in 0..m {
                    let row = &x[r * n..(r + 1) * n];
                    unsafe { crate::kernels::layer_norm_row_avx2(row, &g, &be, &mut a, n, 1e-5) };
                    super::layer_norm_row(row, &g, &be, &mut b, n, 1e-5);
                    same("layer_norm", &a, &b);
                }
            }
        }
    }
}
