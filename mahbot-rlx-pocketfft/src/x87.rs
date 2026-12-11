// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! pocketfft's `long double` operations: x87 extended precision on the Linux
//! x86-64 reference, plain `f64` on Apple targets (where `long double` is `double`).

use mahbot_rlx_linux_ref::x87::F80;

/// `0.25L * pi`: pi's 64-bit significand, exponent −1.
fn quarter_pi() -> F80 {
    F80::from_bits80((16383 - 1) as u16, 0xC90F_DAA2_2168_C235)
}

/// Whether this target's reference has an 80-bit `long double`.
#[inline]
pub(crate) fn x87() -> bool {
    !mahbot_rlx_libm::platform::apple_reference()
}

pub(crate) fn quarter_pi_over(n: usize) -> f64 {
    quarter_pi_over_as(n, x87())
}

/// [`quarter_pi_over`] with the `long double` chosen by the caller.
pub(crate) fn quarter_pi_over_as(n: usize, x87: bool) -> f64 {
    if x87 {
        quarter_pi().div(F80::from_u64(n as u64)).to_f64()
    } else {
        0.25 * std::f64::consts::PI / n as f64
    }
}

pub(crate) fn recip(n: usize) -> f64 {
    recip_as(n, x87())
}

/// [`recip`] with the `long double` chosen by the caller.
pub(crate) fn recip_as(n: usize, x87: bool) -> f64 {
    if x87 {
        F80::from_u64(1).div(F80::from_u64(n as u64)).to_f64()
    } else {
        1.0 / n as f64
    }
}

pub(crate) fn recip_sqrt(n: usize) -> f64 {
    recip_sqrt_as(n, x87())
}

pub(crate) fn recip_sqrt_as(n: usize, x87: bool) -> f64 {
    if x87 {
        F80::from_u64(1)
            .div(F80::from_u64(n as u64).sqrt())
            .to_f64()
    } else {
        1.0 / (n as f64).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants() {
        assert_eq!(quarter_pi().to_f64(), std::f64::consts::FRAC_PI_4);
        for n in [1usize, 2, 4, 1 << 20] {
            assert_eq!(recip(n), 1.0 / n as f64);
        }
    }
}
