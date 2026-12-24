// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! glibc 2.43's `erf`: CORE-MATH's, statement for statement. x86-64 builds it
//! for the baseline ISA, so only the explicit `fma` calls fuse.

#[path = "erf_data.rs"]
mod data;
use data::*;

#[inline]
fn fma(a: f64, b: f64, c: f64) -> f64 {
    a.mul_add(b, c)
}

#[inline]
fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let hi = a + b;
    let e = hi - a;
    (hi, b - e)
}

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let hi = a + b;
    let aa = hi - b;
    let bb = hi - aa;
    let da = a - aa;
    let db = b - bb;
    (hi, da + db)
}

#[inline]
fn a_mul(a: f64, b: f64) -> (f64, f64) {
    let hi = a * b;
    (hi, fma(a, b, -hi))
}

/// `0 ≤ z ≤ 0x1.7afb48dc96626p+2`: `(h, l, err)`.
fn cr_erf_fast(z: f64) -> (f64, f64, f64) {
    if z < 0.0625 {
        let (z2h, z2l) = a_mul(z, z);
        let z4 = z2h * z2h;
        let c9 = fma(C0[7], z2h, C0[6]);
        let mut c5 = fma(C0[5], z2h, C0[4]);
        c5 = fma(c9, z4, c5);
        let (th, tl) = a_mul(z2h, c5);
        let (h, mut l) = fast_two_sum(C0[2], th);
        l += tl + C0[3];
        let h_copy = h;
        let (th, mut tl) = a_mul(z2h, h);
        tl += fma(z2h, l, C0[1]);
        let (h, mut l) = fast_two_sum(C0[0], th);
        l += fma(z2l, h_copy, tl);
        let (h, tl) = a_mul(h, z);
        let l = fma(l, z, tl);
        return (h, l, f64::from_bits(0x3ba7_8000_0000_0000)); // 0x1.78p-69
    }
    let v = (16.0 * z).floor();
    let i = (16.0 * z) as u32;
    let z = (z - 0.03125) - 0.0625 * v;
    let c = &C[(i - 1) as usize];
    let z2 = z * z;
    let z4 = z2 * z2;
    let c9 = fma(c[12], z, c[11]);
    let mut c7 = fma(c[10], z, c[9]);
    let c5 = fma(c[8], z, c[7]);
    let (mut c3h, mut c3l) = fast_two_sum(c[5], z * c[6]);
    c7 = fma(c9, z2, c7);
    let (h3, tl) = fast_two_sum(c3h, c5 * z2);
    c3h = h3;
    c3l += tl;
    let (h3, tl) = fast_two_sum(c3h, c7 * z4);
    c3h = h3;
    c3l += tl;
    let (th, tl) = a_mul(z, c3h);
    let (c2h, mut c2l) = fast_two_sum(c[4], th);
    c2l += fma(z, c3l, tl);
    let (th, tl) = a_mul(z, c2h);
    let (h, mut l) = fast_two_sum(c[2], th);
    l += tl + fma(z, c2l, c[3]);
    let (th, mut tl) = a_mul(z, h);
    tl = fma(z, l, tl);
    let (h, mut l) = fast_two_sum(c[0], th);
    l += tl + c[1];
    (h, l, f64::from_bits(0x3ba1_1000_0000_0000)) // 0x1.11p-69
}

/// `|z| < 1/8`: `erf` checks its tiny-argument exceptions first.
fn cr_erf_accurate_tiny(z: f64) -> (f64, f64) {
    let (mut i, mut j) = (0usize, EXCEPTIONS_TINY.len());
    while i + 1 < j {
        let k = (i + j) / 2;
        if EXCEPTIONS_TINY[k][0] <= z {
            i = k;
        } else {
            j = k;
        }
    }
    if z == EXCEPTIONS_TINY[i][0] {
        return (EXCEPTIONS_TINY[i][1], EXCEPTIONS_TINY[i][2]);
    }
    let z2 = z * z;
    let mut h = P[21 / 2 + 4];
    let mut a = 19;
    while a > 11 {
        h = fma(h, z2, P[a / 2 + 4]);
        a -= 2;
    }
    let mut l = 0.0f64;
    let mut a = 11;
    while a > 7 {
        let (th, mut tl) = a_mul(h, z);
        tl = fma(l, z, tl);
        let (hh, ll) = a_mul(th, z);
        h = hh;
        l = fma(tl, z, ll);
        let (hh, t) = fast_two_sum(P[a / 2 + 4], h);
        h = hh;
        l += t;
        a -= 2;
    }
    let mut a: i32 = 7;
    while a >= 1 {
        let au = a as usize;
        let (th, mut tl) = a_mul(h, z);
        tl = fma(l, z, tl);
        let (hh, ll) = a_mul(th, z);
        h = hh;
        l = fma(tl, z, ll);
        let (hh, t) = fast_two_sum(P[au - 1], h);
        h = hh;
        l += P[au] + t;
        a -= 2;
    }
    let (h, tl) = a_mul(h, z);
    (h, fma(l, z, tl))
}

/// `0 ≤ z ≤ 0x1.7afb48dc96626p+2`; `erf` checks its exceptions first.
fn cr_erf_accurate(z: f64) -> (f64, f64) {
    for e in &EXCEPTIONS_ERF {
        if z == e[0] {
            return (e[1], e[2]);
        }
    }
    if z < 0.125 {
        return cr_erf_accurate_tiny(z);
    }
    let v = (8.0 * z).floor();
    let i = (8.0 * z) as u32;
    let z = (z - 0.0625) - 0.125 * v;
    let p = &C2[(i - 1) as usize];
    let mut h = p[26];
    for j in (11..=17).rev() {
        h = fma(h, z, p[8 + j]);
    }
    let mut l = 0.0f64;
    for j in (8..=10).rev() {
        let (th, mut tl) = a_mul(h, z);
        tl = fma(l, z, tl);
        let (hh, ll) = two_sum(p[8 + j], th);
        h = hh;
        l = ll + tl;
    }
    for j in (0..=7).rev() {
        let (th, mut tl) = a_mul(h, z);
        tl = fma(l, z, tl);
        let (hh, ll) = two_sum(p[2 * j], th);
        h = hh;
        l = ll + (p[2 * j + 1] + tl);
    }
    (h, l)
}

/// `erf`: CORE-MATH's, statement for statement.
pub fn erf(x: f64) -> f64 {
    // 2/sqrt(pi) as a double-double
    const CH: f64 = f64::from_bits(0x3ff20dd750429b6d);
    const CL: f64 = f64::from_bits(0x3c71ae3a914fed80);
    const SIGN: u64 = 1 << 63;
    let z = x.abs();
    let ux = z.to_bits();
    if ux > 0x4017_afb4_8dc9_6626 {
        let os = 1.0f64.copysign(x);
        if ux > 0x7ff0_0000_0000_0000 {
            return x + x;
        }
        if ux == 0x7ff0_0000_0000_0000 {
            return os;
        }
        return os - f64::from_bits(0x3c90_0000_0000_0000) * os; // 0x1p-54
    }
    if z < f64::from_bits(0x3c20_0000_0000_0000) {
        if x == 0.0 {
            return x;
        }
        let y = CH * x;
        let sx = x * f64::from_bits(0x4690_0000_0000_0000); // 2^106
        let (h, l) = a_mul(CH, sx);
        let mut l = fma(CL, sx, l);
        l += h - y * f64::from_bits(0x4690_0000_0000_0000);
        return fma(l, f64::from_bits(0x3950_0000_0000_0000), y); // 2^-106
    }
    let (h, l, err) = cr_erf_fast(z);
    let t = x.to_bits();
    let uf = f64::from_bits(h.to_bits() ^ (t & SIGN));
    let vf = f64::from_bits(l.to_bits() ^ (t & SIGN));
    let left = uf + fma(err, -uf, vf);
    let right = uf + fma(err, uf, vf);
    if left == right {
        return left;
    }
    let (h, l) = cr_erf_accurate(z);
    if x >= 0.0 { h + l } else { (-h) + (-l) }
}
