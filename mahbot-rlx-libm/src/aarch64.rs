// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! glibc 2.43 as built for Linux aarch64, where it differs from the x86-64 build
//! the root functions reproduce: `TOINT_INTRINSICS` (`expf`, `exp10`), FMA
//! (`exp10`, `exp2`, `cbrt`) and `__FP_FAST_FMA`'s kernel (`hypot`).

pub fn expf(x: f32) -> f32 {
    crate::expf_impl::<true>(x)
}

pub fn exp2(x: f64) -> f64 {
    crate::dbl64::exp2_impl::<true>(x)
}

pub fn exp10(x: f64) -> f64 {
    crate::dbl64::exp10_impl::<true>(x)
}

pub fn cbrt(x: f64) -> f64 {
    crate::dbl64::cbrt_impl::<true>(x)
}

pub fn hypot(x: f64, y: f64) -> f64 {
    crate::complex::hypot_impl::<true>(x, y)
}
