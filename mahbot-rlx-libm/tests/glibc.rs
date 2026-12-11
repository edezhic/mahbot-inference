// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Against the platform's glibc itself (x86_64 Linux with FMA). Zero tolerance.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

// glibc itself, by `dlsym`.
#[path = "../src/sys.rs"]
mod sys;

struct R(u64);
impl R {
    fn u(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn bits(&mut self) -> u64 {
        self.u();
        self.0
    }
}

fn check(
    name: &str,
    ours: fn(f64) -> f64,
    glibc: fn(f64) -> f64,
    sample: &mut dyn FnMut(&mut R) -> f64,
    n: usize,
) {
    let mut r = R(0x9e3779b97f4a7c15 ^ name.len() as u64);
    let mut bad = 0usize;
    let mut first = None;
    for _ in 0..n {
        let x = sample(&mut r);
        let (a, b) = (ours(x), glibc(std::hint::black_box(x)));
        if a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan()) {
            bad += 1;
            first.get_or_insert((x, a, b));
        }
    }
    assert_eq!(bad, 0, "{name}: {bad}/{n} differ, first {first:?}");
}

const N: usize = 20_000_000;

/// One `check` per `(label, lo, hi, signed)` row: samples in `[lo, hi)`, both
/// signs when `signed`.
fn ranges(
    name: &str,
    ours: fn(f64) -> f64,
    theirs: fn(f64) -> f64,
    rows: &[(&str, f64, f64, bool)],
    n: usize,
) {
    for &(label, lo, hi, signed) in rows {
        check(
            &format!("{name} {label}"),
            ours,
            theirs,
            &mut |r| {
                let x = lo + (hi - lo) * r.u();
                if signed && r.u() < 0.5 { -x } else { x }
            },
            n,
        );
    }
}

#[test]
fn exp_log_log2_match_glibc() {
    for (name, ours, theirs, lo, hi) in [
        (
            "exp",
            mahbot_rlx_libm::exp as fn(f64) -> f64,
            sys::exp as fn(f64) -> f64,
            -50.0,
            50.0,
        ),
        ("exp wide", mahbot_rlx_libm::exp, sys::exp, -745.0, 710.0),
        ("log", mahbot_rlx_libm::log, sys::log, 1e-6, 1e6),
        ("log near 1", mahbot_rlx_libm::log, sys::log, 0.9, 1.1),
        ("log2", mahbot_rlx_libm::log2, sys::log2, 1e-6, 1e6),
        ("log2 near 1", mahbot_rlx_libm::log2, sys::log2, 0.94, 1.06),
    ] {
        check(name, ours, theirs, &mut |r| lo + (hi - lo) * r.u(), N);
    }
    for (name, ours, theirs, shift) in [
        (
            "exp bits",
            mahbot_rlx_libm::exp as fn(f64) -> f64,
            sys::exp as fn(f64) -> f64,
            0u32,
        ),
        ("log bits", mahbot_rlx_libm::log, sys::log, 1),
        ("log2 bits", mahbot_rlx_libm::log2, sys::log2, 1),
    ] {
        check(
            name,
            ours,
            theirs,
            &mut |r| f64::from_bits(r.bits() >> shift),
            N,
        );
    }
}

fn check2(
    name: &str,
    ours: fn(f64, f64) -> f64,
    theirs: fn(f64, f64) -> f64,
    sample: &mut dyn FnMut(&mut R) -> (f64, f64),
    n: usize,
) {
    let mut r = R(0x51ed270b27e6a4a5 ^ name.len() as u64);
    let (mut bad, mut first) = (0usize, None);
    for _ in 0..n {
        let (x, y) = sample(&mut r);
        let (a, b) = (
            ours(x, y),
            theirs(std::hint::black_box(x), std::hint::black_box(y)),
        );
        if a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan()) {
            bad += 1;
            first.get_or_insert((x, y, a, b));
        }
    }
    assert_eq!(bad, 0, "{name}: {bad}/{n} differ, first {first:?}");
}

#[test]
fn pow_matches_glibc() {
    let (ours, theirs) = (mahbot_rlx_libm::pow as fn(f64, f64) -> f64, sys::pow);
    let rows: [(&str, fn(&mut R) -> (f64, f64)); 5] = [
        ("pow", |r| (0.01 + 10.0 * r.u(), -5.0 + 10.0 * r.u())),
        ("pow wide", |r| (r.u() * 1e3, -300.0 + 600.0 * r.u())),
        ("pow neg int", |r| {
            (-(0.5 + 3.0 * r.u()), (-40.0 + 80.0 * r.u()).round())
        }),
        ("pow bits", |r| {
            (f64::from_bits(r.bits()), f64::from_bits(r.bits()))
        }),
        ("pow near 1", |r| {
            (1.0 + (r.u() - 0.5) * 1e-3, -1e4 + 2e4 * r.u())
        }),
    ];
    for (label, mut sample) in rows {
        check2(&format!("pow {label}"), ours, theirs, &mut sample, N);
    }
}

/// `exp`'s `kd = InvLn2N*x + Shift` (fused or not) only matters when `InvLn2N*x`
/// is within an ulp of a half-integer: aim at every such boundary.
#[test]
fn exp_at_rounding_boundaries() {
    let inv = f64::from_bits(0x3ff71547652b82fe) * 128.0;
    let mut xs = Vec::new();
    for k in -95000i64..95000 {
        let x0 = (k as f64 + 0.5) / inv;
        for o in -32i64..=32 {
            xs.push(f64::from_bits((x0.to_bits() as i64 + o) as u64));
        }
    }
    let mut it = xs.into_iter();
    check(
        "exp boundaries",
        mahbot_rlx_libm::exp,
        sys::exp,
        &mut |_| it.next().unwrap(),
        190000 * 65,
    );
}

#[test]
fn log2_near_one_dense() {
    check(
        "log2 near 1 dense",
        mahbot_rlx_libm::log2,
        sys::log2,
        &mut |r| 0.9575 + 0.085 * r.u(),
        200_000_000,
    );
}

#[test]
fn sin_cos_match_glibc() {
    const ROWS: &[(&str, f64, f64, bool)] = &[
        ("tiny", 1e-9, 0.126, true),
        ("table", 0.126, 0.855469, true),
        ("near pi/2", 0.855469, 2.426265, true),
        ("reduce", 2.426265, 1000.0, true),
        ("reduce wide", 1000.0, 1.0e8, true),
    ];
    for (f, ours, theirs) in [
        (
            "sin",
            mahbot_rlx_libm::sin as fn(f64) -> f64,
            f64::sin as fn(f64) -> f64,
        ),
        ("cos", mahbot_rlx_libm::cos, f64::cos),
    ] {
        ranges(f, ours, theirs, ROWS, N / 4);
    }
    check(
        "sin bits",
        mahbot_rlx_libm::sin,
        sys::sin,
        &mut |r| f64::from_bits(r.bits()),
        N / 2,
    );
    check(
        "cos bits",
        mahbot_rlx_libm::cos,
        sys::cos,
        &mut |r| f64::from_bits(r.bits()),
        N / 2,
    );
}

#[test]
fn erfc_matches_glibc() {
    ranges(
        "erfc",
        mahbot_rlx_libm::erfc,
        sys::erfc,
        &[
            ("negative", -6.0, 0.0, false),
            ("small", 0.0, 0.0625, false),
            ("erf poly", 0.0625, 2.88, false),
            ("asymptotic", 2.88, 27.3, false),
            ("subnormal tail", 26.0, 27.3, false),
        ],
        N / 4,
    );
    check(
        "erfc bits",
        mahbot_rlx_libm::erfc,
        sys::erfc,
        &mut |r| f64::from_bits(r.bits()),
        N / 4,
    );
    check(
        "erfc tiny",
        mahbot_rlx_libm::erfc,
        sys::erfc,
        &mut |r| f64::from_bits(r.bits() >> 2),
        N / 8,
    );
}

#[test]
fn erfc_hard_cases_match_glibc() {
    let xs = mahbot_rlx_libm::erfc_hard_cases();
    let bad: Vec<f64> = xs
        .iter()
        .copied()
        .filter(|&x| mahbot_rlx_libm::erfc(x).to_bits() != sys::erfc(x).to_bits())
        .collect();
    assert!(
        xs.len() > 300 && bad.is_empty(),
        "{} differ: {bad:?}",
        bad.len()
    );
}

#[test]
fn expm1_log1p_match_glibc() {
    ranges(
        "expm1",
        mahbot_rlx_libm::expm1,
        sys::expm1,
        &[
            ("small", -0.35, 0.35, false),
            ("k=±1", -1.1, 1.1, false),
            ("mid", -40.0, 40.0, false),
            ("wide", -50.0, 709.7, false),
        ],
        N / 4,
    );
    check(
        "expm1 bits",
        mahbot_rlx_libm::expm1,
        sys::expm1,
        &mut |r| f64::from_bits(r.bits()),
        N / 4,
    );
    ranges(
        "log1p",
        mahbot_rlx_libm::log1p,
        sys::log1p,
        &[
            ("tiny", -1e-8, 1e-8, false),
            ("near 0", -0.3, 0.42, false),
            ("mid", -0.999, 10.0, false),
            ("wide", 10.0, 1e300, false),
        ],
        N / 4,
    );
    check(
        "log1p bits",
        mahbot_rlx_libm::log1p,
        sys::log1p,
        &mut |r| f64::from_bits(r.bits() >> 1),
        N / 4,
    );
}

#[test]
fn tan_hypot_match_glibc() {
    ranges(
        "tan",
        mahbot_rlx_libm::tan,
        sys::tan,
        &[
            ("tiny", 1e-9, 0.0608, true),
            ("table", 0.0608, 0.787, true),
            ("reduce i", 0.787, 25.0, true),
            ("reduce ii", 25.0, 1.0e8, true),
        ],
        N / 4,
    );
    check(
        "tan bits",
        mahbot_rlx_libm::tan,
        sys::tan,
        &mut |r| f64::from_bits(r.bits()),
        N / 4,
    );
    let (hypot, theirs) = (mahbot_rlx_libm::hypot as fn(f64, f64) -> f64, sys::hypot);
    let rows: [(&str, fn(&mut R) -> (f64, f64)); 2] = [
        ("hypot", |r| {
            (f64::from_bits(r.bits()), f64::from_bits(r.bits()))
        }),
        ("hypot near", |r| {
            let a = 1e3 * (r.u() - 0.5);
            (a, a * (0.5 + r.u()))
        }),
    ];
    for (label, mut sample) in rows {
        check2(&format!("hypot {label}"), hypot, theirs, &mut sample, N / 4);
    }
}

use sys::Cplx;

#[test]
fn cexp_csqrt_match_glibc() {
    let mut r = R(0xc0ffee);
    let (mut bad_e, mut bad_s, mut first) = (0usize, 0usize, None);
    for i in 0..N / 4 {
        let (re, im) = if i % 2 == 0 {
            (40.0 * (r.u() - 0.5), 20.0 * (r.u() - 0.5))
        } else {
            (f64::from_bits(r.bits()), f64::from_bits(r.bits()))
        };
        let z = Cplx { re, im };
        let (ge, gs) = (sys::cfn(c"cexp", z), sys::cfn(c"csqrt", z));
        let (oe, os) = (
            mahbot_rlx_libm::cexp(re, im),
            mahbot_rlx_libm::csqrt(re, im),
        );
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
        if !(same(oe.0, ge.re) && same(oe.1, ge.im)) {
            bad_e += 1;
            first.get_or_insert(("cexp", re, im));
        }
        if !(same(os.0, gs.re) && same(os.1, gs.im)) {
            bad_s += 1;
            first.get_or_insert(("csqrt", re, im));
        }
    }
    assert!(bad_e == 0 && bad_s == 0, "first {first:?}");
}

/// glibc's merged `sincos` equals the separate ports.
#[test]
fn sincos_equals_sin_and_cos() {
    let mut r = R(0x5c05);
    let mut bad = 0usize;
    for i in 0..N / 4 {
        let x = if i % 2 == 0 {
            100.0 * (r.u() - 0.5)
        } else {
            f64::from_bits(r.bits())
        };
        let (s, c) = sys::sincos(x);
        let (a, b) = (mahbot_rlx_libm::sin(x), mahbot_rlx_libm::cos(x));
        let same = |p: f64, q: f64| p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan());
        if !(same(a, s) && same(b, c)) {
            bad += 1;
        }
    }
    assert_eq!(bad, 0);
}
