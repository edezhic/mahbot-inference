// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The float operations `core` lacks, exact or correctly rounded.

pub fn trunc(x: f64) -> f64 {
    let b = x.to_bits();
    let e = ((b >> 52) & 0x7ff) as i32 - 1023;
    if e >= 52 {
        return x; // integral, inf or NaN
    }
    if e < 0 {
        return f64::from_bits(b & (1 << 63)); // ±0
    }
    f64::from_bits(b & !((1u64 << (52 - e)) - 1))
}

/// `⌊√n⌋`, Newton from above.
fn isqrt(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << (128 - n.leading_zeros()).div_ceil(2);
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

pub fn sqrt(x: f64) -> f64 {
    {
        let this = x;
        let b = this.to_bits();
        if this == 0.0 || this.is_nan() || this == f64::INFINITY {
            return this + this; // ±0, NaN (quieted) and +inf are their own roots
        }
        if b >> 63 != 0 {
            return (this - this) / (this - this); // negative: NaN
        }
        // self = m·2^e, m with its leading bit at 52 (subnormals normalized)
        let mut ef = ((b >> 52) & 0x7ff) as i32;
        let mut m = b & ((1 << 52) - 1);
        if ef == 0 {
            let sh = m.leading_zeros() as i32 - 11;
            m <<= sh;
            ef = 1 - sh;
        } else {
            m |= 1 << 52;
        }
        let mut e = ef - 1075;
        if e & 1 != 0 {
            m <<= 1;
            e -= 1;
        }
        // √(m·2^54) has 54–55 bits: one more than kept.
        let n = (m as u128) << 54;
        let r = isqrt(n);
        let exact = r * r == n;
        let shift = (128 - r.leading_zeros()) - 53;
        let mut q = r >> shift;
        let rem = r & ((1 << shift) - 1);
        let half = 1u128 << (shift - 1);
        if rem > half || (rem == half && (!exact || q & 1 == 1)) {
            q += 1;
        }
        let mut e2 = (e - 54) / 2 + shift as i32;
        if q >> 53 != 0 {
            q >>= 1;
            e2 += 1;
        }
        let biased = (e2 + 52 + 1023) as u64;
        f64::from_bits(biased << 52 | (q as u64 & ((1 << 52) - 1)))
    }
}

/// Towards −∞.
pub fn floor(x: f64) -> f64 {
    let t = trunc(x);
    if t != x && x < 0.0 { t - 1.0 } else { t }
}

/// Towards +∞.
pub fn ceil(x: f64) -> f64 {
    let t = trunc(x);
    if t != x && x > 0.0 { t + 1.0 } else { t }
}

/// To nearest, half away from zero.
pub fn round(x: f64) -> f64 {
    let t = trunc(x);
    let d = x - t; // exact
    if d.abs() >= 0.5 {
        t + 1.0f64.copysign(x)
    } else {
        t
    }
}

/// To nearest, half to even (C's `rint` in the default rounding mode).
pub fn rint(x: f64) -> f64 {
    let t = trunc(x);
    let d = (x - t).abs(); // exact
    let odd = t.abs() < 9007199254740992.0 && (t as i64) & 1 != 0;
    let r = if d > 0.5 || (d == 0.5 && odd) {
        t + 1.0f64.copysign(x)
    } else {
        t
    };
    r.copysign(x)
}

/// C's `fdim`: `x − y` when `x > y`, else `+0`.
pub fn fdim(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        x + y
    } else if x > y {
        x - y
    } else {
        0.0
    }
}

pub fn fdimf(x: f32, y: f32) -> f32 {
    if x.is_nan() || y.is_nan() {
        x + y
    } else if x > y {
        x - y
    } else {
        0.0
    }
}

/// Correctly rounded `f32` square root: the `f64` root, rounded once.
pub fn sqrtf(x: f32) -> f32 {
    sqrt(x as f64) as f32
}

pub fn floorf(x: f32) -> f32 {
    floor(x as f64) as f32
}

pub fn ceilf(x: f32) -> f32 {
    ceil(x as f64) as f32
}

pub fn truncf(x: f32) -> f32 {
    trunc(x as f64) as f32
}

pub fn roundf(x: f32) -> f32 {
    round(x as f64) as f32
}

pub fn rintf(x: f32) -> f32 {
    rint(x as f64) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each against `std`'s instruction, bit for bit.
    #[test]
    fn matches_std() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut r = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
        for i in 0..2_000_000u32 {
            let x = if i % 2 == 0 {
                f64::from_bits(r())
            } else {
                (r() >> 11) as f64 / 1024.0 * if i % 4 == 1 { 1.0 } else { -1.0 } + 0.5
            };
            assert!(same(sqrt(x), f64::sqrt(x)), "sqrt {x:e}");
            assert!(same(ceil(x), f64::ceil(x)), "ceil {x:e}");
            assert!(same(trunc(x), f64::trunc(x)), "trunc {x:e}");
            assert!(same(floor(x), f64::floor(x)), "floor {x:e}");
            assert!(same(round(x), f64::round(x)), "round {x:e}");
            assert!(same(rint(x), f64::round_ties_even(x)), "rte {x:e}");
            let a = x as f32;
            let same32 = |p: f32, q: f32| p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan());
            assert!(same32(sqrtf(a), a.sqrt()), "sqrtf {a:e}");
        }
        for x in [
            0.5,
            -0.5,
            1.5,
            -1.5,
            2.5,
            -2.5,
            -0.0,
            0.0,
            4503599627370495.5,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            assert!(same(rint(x), f64::round_ties_even(x)), "rte {x}");
            assert!(same(sqrt(x), f64::sqrt(x)), "sqrt {x}");
            assert!(same(round(x), f64::round(x)), "round {x}");
        }
    }
}
