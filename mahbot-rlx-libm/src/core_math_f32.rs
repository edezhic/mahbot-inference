// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! glibc's single-precision functions that are CORE-MATH's since 2.41: correctly
//! rounded, so the double port rounded once is glibc's, except on the inputs in
//! each table. Change a double port and its table must be found again.

macro_rules! correctly_rounded {
    ($($(#[$doc:meta])* $name:ident = $f:expr, [$(($x:literal, $y:literal)),* $(,)?];)*) => {$(
        $(#[$doc])*
        pub fn $name(x: f32) -> f32 {
            const HARD: &[(u32, u32)] = &[$(($x, $y)),*];
            let bits = x.to_bits();
            if let Some(&(_, y)) = HARD.iter().find(|&&(h, _)| h == bits) {
                return f32::from_bits(y);
            }
            let f: fn(f64) -> f64 = $f;
            f(x as f64) as f32
        }
    )*};
}

/// `acosh` in double from the `log` / `log1p` ports: `log1p(t + √(t(x+1)))`.
fn acosh_d(x: f64) -> f64 {
    if x.is_nan() || x < 1.0 {
        return (x - x) / (x - x);
    }
    if x < 2.0 {
        let t = x - 1.0;
        crate::log1p(t + (t * (x + 1.0)).sqrt())
    } else {
        crate::log(x + (x * x - 1.0).sqrt())
    }
}

correctly_rounded! {
    acosf = crate::acos, [(0x3288_85a3, 0x3fc9_0fdb), (0x3982_6222, 0x3fc9_07b5)];
    asinf = crate::asin, [];
    atanf = crate::atan, [(0x3d8d_6b23, 0x3d8d_31c3), (0xbd8d_6b23, 0xbd8d_31c3)];
    acoshf = acosh_d, [(0x6558_90d3, 0x4254_d1f9), (0x6eb1_a8ec, 0x4284_5a89)];
    asinhf = crate::asinh, [
        (0x4bdd_65a5, 0x418f_034b),
        (0x6558_90d3, 0x4254_d1f9),
        (0x6eb1_a8ec, 0x4284_5a89),
        (0xcbdd_65a5, 0xc18f_034b),
        (0xe558_90d3, 0xc254_d1f9),
        (0xeeb1_a8ec, 0xc284_5a89),
    ];
    atanhf = crate::atanh, [];
    cbrtf = crate::cbrt, [];
    coshf = crate::cosh, [];
    sinhf = crate::sinh, [(0x3a12_85ff, 0x3a12_85ff), (0xba12_85ff, 0xba12_85ff)];
    tanf = crate::tan, [];
    expm1f = crate::expm1, [];
    log10f = crate::log10, [(0x0efe_ee7a, 0xc1e9_9d23)];
    erff = crate::erf, [];
    erfcf = crate::erfc, [(0xb76c_9f62, 0x3f80_0085)];
    lgammaf = crate::lgamma, [(0x3b7c_53aa, 0x40b1_d661), (0xb0d6_f2ca, 0x41a2_3559)];
    tanhf = crate::tanh, [];
    tgammaf = crate::tgamma, [(0x27de_86a9, 0x5713_4133), (0x27e0_5475, 0x5712_1211)];
}
