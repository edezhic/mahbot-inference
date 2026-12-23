// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Canonical scalar f32 ↔ low-precision codec for [`ScaledFormat`].

use crate::quant::ScaledFormat;

#[inline]
pub fn decode(fmt: ScaledFormat, code: u8) -> f32 {
    // FP4 has a tiny fixed table shared with the existing NVFP4 path.
    if matches!(fmt, ScaledFormat::F4E2M1) {
        return crate::nvfp4::fp4_e2m1_to_f32(code);
    }

    let (e_bits, m_bits, bias) = fmt.fields();
    let width = e_bits + m_bits; // bits excluding sign
    let sign_bit = (code >> width) & 1;
    let exp = (u32::from(code) >> m_bits) & ((1u32 << e_bits) - 1);
    let mant = u32::from(code) & ((1u32 << m_bits) - 1);
    let sign = if sign_bit == 1 { -1.0f32 } else { 1.0f32 };
    let max_exp = (1u32 << e_bits) - 1;

    // Special encodings, per family.
    if fmt.is_fnuz() {
        // AMD FNUZ: the would-be −0 slot (sign=1, exp=0, mant=0) is the
        // sole NaN; there is no infinity and no negative zero.
        if sign_bit == 1 && exp == 0 && mant == 0 {
            return f32::NAN;
        }
    } else if fmt.has_inf() {
        // OCP E5M2 (IEEE-like): max exponent → inf (mant 0) or NaN.
        if exp == max_exp {
            return if mant == 0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            };
        }
    } else if matches!(fmt, ScaledFormat::F8E4M3) {
        // OCP E4M3 (finite): only S.1111.111 is NaN; everything else finite.
        if exp == max_exp && mant == (1u32 << m_bits) - 1 {
            return f32::NAN;
        }
    }
    // FP6 e2m3 / e3m2 are all-finite — no special codes.

    let m_div = (1u32 << m_bits) as f32;
    let val = if exp == 0 {
        // Subnormal (and zero): no implicit leading 1.
        (mant as f32 / m_div) * 2f32.powi(1 - bias)
    } else {
        (1.0 + mant as f32 / m_div) * 2f32.powi(exp as i32 - bias)
    };
    sign * val
}

/// Encode an f32 to the nearest representable code (round-half-to-even,
/// saturating overflow/inf to the max finite magnitude, NaN → `0`).
#[inline]
pub fn encode(fmt: ScaledFormat, x: f32) -> u8 {
    if x.is_nan() {
        return 0;
    }
    if x.is_infinite() {
        return encode(fmt, x.signum() * max_finite(fmt));
    }
    let n_codes: u16 = 1 << fmt.bit_width();
    let mut best: u8 = 0;
    let mut best_err = f64::INFINITY;
    let mut best_mant_lsb: u8 = 1; // prefer even mantissa LSB on ties
    let xd = x as f64;
    for c in 0..n_codes {
        let code = c as u8;
        let v = decode(fmt, code);
        if !v.is_finite() {
            continue; // never round *to* inf/NaN; overflow saturates instead
        }
        let err = (v as f64 - xd).abs();
        let mant_lsb = code & 1;
        if err < best_err || (err == best_err && mant_lsb < best_mant_lsb) {
            best_err = err;
            best = code;
            best_mant_lsb = mant_lsb;
        }
    }
    best
}

/// Largest finite magnitude representable in `fmt`.
pub fn max_finite(fmt: ScaledFormat) -> f32 {
    let n_codes: u16 = 1 << fmt.bit_width();
    (0..n_codes)
        .map(|c| decode(fmt, c as u8).abs())
        .filter(|v| v.is_finite())
        .fold(0.0f32, f32::max)
}

#[inline]
pub fn f32_to_e8m0(scale: f32) -> u8 {
    if !scale.is_finite() || scale <= 0.0 {
        return 0; // degenerate block → smallest scale
    }
    // ceil(log2(scale)) as a biased E8M0 exponent.
    let mut exp = scale.log2().ceil() as i32 + 127;
    exp = exp.clamp(0, 254);
    exp as u8
}

/// Decode an OCP E8M0 scale byte to f32 (`2^(byte-127)`).
#[inline]
pub fn e8m0_to_f32(byte: u8) -> f32 {
    if byte == 0xFF {
        return f32::NAN;
    }
    2f32.powi(byte as i32 - 127)
}

pub mod fp8_b128 {
    use super::decode;
    use crate::quant::{QuantScheme, ScaledFormat};

    /// Elements per block.
    pub const QK: usize = 128;
    /// Bytes per block: an f32 scale + [`QK`] codes.
    pub const BLOCK_BYTES: usize = 4 + QK;

    /// The element format of a block-FP8 scheme; `None` for any other.
    pub const fn format(scheme: QuantScheme) -> Option<ScaledFormat> {
        match scheme {
            QuantScheme::Fp8E4m3B128 => Some(ScaledFormat::F8E4M3),
            QuantScheme::Fp8E5m2B128 => Some(ScaledFormat::F8E5M2),
            _ => None,
        }
    }

    /// The block-FP8 scheme for OCP `fmt` (E4M3 / E5M2).
    pub const fn scheme(fmt: ScaledFormat) -> Option<QuantScheme> {
        match fmt {
            ScaledFormat::F8E4M3 => Some(QuantScheme::Fp8E4m3B128),
            ScaledFormat::F8E5M2 => Some(QuantScheme::Fp8E5m2B128),
            _ => None,
        }
    }

    /// Dequantize one block of `fmt` codes into `out` (`decode(code) · scale`).
    pub fn dequant_block(fmt: ScaledFormat, block: &[u8], out: &mut [f32]) {
        let s = f32::from_le_bytes([block[0], block[1], block[2], block[3]]);
        for (o, &c) in out[..QK].iter_mut().zip(&block[4..BLOCK_BYTES]) {
            *o = decode(fmt, c) * s;
        }
    }

    /// Dequantize `n_elems` packed `fmt` elements to f32.
    pub fn dequant(fmt: ScaledFormat, bytes: &[u8], n_elems: usize) -> Result<Vec<f32>, String> {
        if !n_elems.is_multiple_of(QK) || bytes.len() != n_elems / QK * BLOCK_BYTES {
            return Err(format!(
                "fp8_b128: {} bytes for {n_elems} elements (want {})",
                bytes.len(),
                n_elems / QK * BLOCK_BYTES
            ));
        }
        let table: [f32; 256] = core::array::from_fn(|c| decode(fmt, c as u8));
        let mut out = vec![0f32; n_elems];
        for (o, b) in out
            .as_chunks_mut::<QK>()
            .0
            .iter_mut()
            .zip(bytes.as_chunks::<BLOCK_BYTES>().0)
        {
            let s = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            for (v, &c) in o.iter_mut().zip(&b[4..]) {
                *v = table[c as usize] * s;
            }
        }
        Ok(out)
    }

    /// [`dequant`] for a block-FP8 `scheme`; errors on any other scheme.
    pub fn dequant_scheme(
        scheme: QuantScheme,
        bytes: &[u8],
        n_elems: usize,
    ) -> Result<Vec<f32>, String> {
        let fmt = format(scheme).ok_or_else(|| format!("fp8_b128: {scheme} is not block FP8"))?;
        dequant(fmt, bytes, n_elems)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::ScaledFormat::*;

    const ALL: [ScaledFormat; 7] = [
        F8E4M3, F8E5M2, F8E4M3Fnuz, F8E5M2Fnuz, F6E2M3, F6E3M2, F4E2M1,
    ];

    #[test]
    fn round_trip_every_representable_code() {
        for fmt in ALL {
            let n = 1u16 << fmt.bit_width();
            for c in 0..n {
                let v = decode(fmt, c as u8);
                if !v.is_finite() {
                    continue;
                }
                let re = decode(fmt, encode(fmt, v));
                assert_eq!(
                    re, v,
                    "{fmt}: code {c:#04x} decoded {v}, re-encoded to {re}"
                );
            }
        }
    }

    #[test]
    fn e4m3_has_one_nan_no_inf() {
        assert!(decode(F8E4M3, 0x7F).is_nan());
        assert!(decode(F8E4M3, 0xFF).is_nan());
        let finite = (0..256u16)
            .filter(|&c| decode(F8E4M3, c as u8).is_finite())
            .count();
        assert_eq!(finite, 254);
    }

    #[test]
    fn saturates_on_overflow() {
        for fmt in ALL {
            let big = 1.0e9;
            let v = decode(fmt, encode(fmt, big));
            assert!(v.is_finite(), "{fmt} overflow not finite");
            assert_eq!(v, max_finite(fmt), "{fmt} did not saturate to max");
            assert_eq!(
                decode(fmt, encode(fmt, f32::INFINITY)),
                max_finite(fmt),
                "{fmt} +inf did not saturate"
            );
            assert_eq!(
                decode(fmt, encode(fmt, f32::NEG_INFINITY)),
                -max_finite(fmt),
                "{fmt} -inf did not saturate"
            );
        }
    }

    #[test]
    fn custom_round_trip_every_representable_code() {
        for f in [
            ScaledFormat::custom(3, 0), // f4e3m0
            ScaledFormat::custom(2, 2), // f5e2m2
            ScaledFormat::custom(4, 3), // f8e4m3-shaped (finite, no special codes)
            ScaledFormat::custom(3, 4), // f8e3m4
        ] {
            let n = 1u16 << f.bit_width();
            for c in 0..n {
                let v = decode(f, c as u8);
                assert!(v.is_finite(), "{f}: code {c:#04x} unexpectedly non-finite");
                assert_eq!(decode(f, encode(f, v)), v, "{f}: code {c:#04x} ({v})");
            }
        }
    }
}
