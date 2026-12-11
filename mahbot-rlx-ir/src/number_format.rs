// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! How numbers are represented when a graph runs: `f32`, `f64`, double-single, or any binary float format down to 4-bit minifloats.

use core::fmt;
use core::str::FromStr;

use crate::quant::ScaledFormat;

#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloatFormat {
    pub exp_bits: u8,
    pub man_bits: u8,
    pub bias: i32,
    pub max_normal: f32,
}

// `max_normal` is never NaN, so equality is reflexive.
impl Eq for FloatFormat {}

impl core::hash::Hash for FloatFormat {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        (
            self.exp_bits,
            self.man_bits,
            self.bias,
            self.max_normal.to_bits(),
        )
            .hash(state);
    }
}

impl FloatFormat {
    /// IEEE binary16.
    pub const F16: Self = Self::ieee(5, 10, 65504.0);
    /// bfloat16.
    pub const BF16: Self = Self::ieee(8, 7, 3.389_531_4e38);
    /// TensorFloat-32 (e8m10).
    pub const TF32: Self = Self::ieee(8, 10, 3.401_162_1e38);

    /// An IEEE-style format (bias `2^(exp_bits-1) - 1`) with an explicit maximum.
    pub const fn ieee(exp_bits: u8, man_bits: u8, max_normal: f32) -> Self {
        Self {
            exp_bits,
            man_bits,
            bias: (1i32 << (exp_bits - 1)) - 1,
            max_normal,
        }
    }

    /// The element grid of a [`ScaledFormat`] (FP8 / FP6 / FP4 / custom minifloat).
    pub fn from_scaled(fmt: ScaledFormat) -> Self {
        let (e, m, bias) = fmt.fields();
        Self {
            exp_bits: e as u8,
            man_bits: m as u8,
            bias,
            max_normal: fmt.max_finite(),
        }
    }

    /// Total bits: sign + exponent + mantissa.
    pub const fn bits(self) -> u32 {
        1 + self.exp_bits as u32 + self.man_bits as u32
    }

    /// Smallest normal exponent.
    pub const fn emin(self) -> i32 {
        1 - self.bias
    }

    /// Exponent of `max_normal` (`floor(log2(max_normal))`).
    pub fn emax(self) -> i32 {
        f32_exponent(self.max_normal)
    }

    /// Round `x` to this format. See the module docs for the exact semantics.
    pub fn round(self, x: f32) -> f32 {
        let bits = x.to_bits();
        let abs_bits = bits & 0x7fff_ffff;
        let sign = bits & 0x8000_0000;
        // ±0 and NaN pass through; f32 subnormals flush.
        if abs_bits == 0 || abs_bits > 0x7f80_0000 {
            return x;
        }
        if abs_bits < 0x0080_0000 {
            return f32::from_bits(sign);
        }
        let ax = f32::from_bits(abs_bits);
        if ax >= self.max_normal {
            return f32::from_bits(sign | self.max_normal.to_bits());
        }
        // Below the smallest normal the step stays at the subnormal step.
        let ee = f32_exponent(ax).max(self.emin());
        let shift = self.man_bits as i32 - ee;
        // `ax * 2^shift` has at most `man_bits + 1` integer bits, so every step
        // here is exact in f64 and the result is representable in f32.
        let v = (ax as f64) * pow2_f64(shift);
        let q = (v.round_ties_even() * pow2_f64(-shift)) as f32;
        f32::from_bits(sign | flush_subnormal(q.min(self.max_normal)).to_bits())
    }

    /// Round every element of `xs` in place.
    pub fn round_slice(self, xs: &mut [f32]) {
        for x in xs {
            *x = self.round(*x);
        }
    }

    pub fn pow2_scale(self, amax: f32) -> f32 {
        if amax == 0.0 || !amax.is_finite() {
            return 1.0;
        }
        let e = (f32_exponent(amax) - self.emax()).clamp(-126, 127);
        f32::from_bits(((e + 127) as u32) << 23)
    }

    pub fn block_scale(self, block: &[f32]) -> f32 {
        let amax = block.iter().fold(0f32, |a, &x| a.max(x.abs()));
        let s = self.pow2_scale(amax);
        // `amax / s` is exact (power-of-two `s`); the doubled scale must stay
        // a normal f32.
        if !amax.is_finite() || amax / s <= self.max_normal || s >= f32::from_bits(254 << 23) {
            return s;
        }
        let sq_err = |s: f32| {
            let mut e = 0f32;
            for &x in block {
                let d = self.round_scaled(x, s) - x;
                let d2 = d * d;
                e += d2;
            }
            e
        };
        if sq_err(2.0 * s) < sq_err(s) {
            2.0 * s
        } else {
            s
        }
    }

    /// Round with a power-of-two scale: `round(x / s) * s`.
    #[inline]
    pub fn round_scaled(self, x: f32, scale: f32) -> f32 {
        let y = self.round(x / scale) * scale;
        if y.is_nan() {
            y
        } else {
            y.signum() * flush_subnormal(y.abs())
        }
    }

    /// Round `xs` with `scaling`, treating it as rows of length `last_dim`
    /// (blocks never cross a row). This is the reference for every backend.
    pub fn round_slice_scaled(self, xs: &mut [f32], scaling: FormatScaling, last_dim: usize) {
        match scaling {
            FormatScaling::None => self.round_slice(xs),
            FormatScaling::PerTensor => {
                let amax = xs.iter().fold(0f32, |a, &x| a.max(x.abs()));
                let s = self.pow2_scale(amax);
                for x in xs {
                    *x = self.round_scaled(*x, s);
                }
            }
            FormatScaling::Block(n) => {
                let n = n as usize;
                let last_dim = last_dim.max(1);
                for row in xs.chunks_mut(last_dim) {
                    for block in row.chunks_mut(n) {
                        let s = self.block_scale(block);
                        for x in block {
                            *x = self.round_scaled(*x, s);
                        }
                    }
                }
            }
            FormatScaling::FineBlock(n) => {
                let n = n as usize;
                let last_dim = last_dim.max(1);
                for row in xs.chunks_mut(last_dim) {
                    for block in row.chunks_mut(n) {
                        let amax = block.iter().fold(0f32, |a, &x| a.max(x.abs()));
                        let s = self.fine_scale(amax);
                        let r = fine_reciprocal(s);
                        for x in block {
                            *x = self.round_fine(*x, s, r);
                        }
                    }
                }
            }
        }
    }

    pub fn fine_scale(self, amax: f32) -> f32 {
        if amax == 0.0 || !amax.is_finite() {
            return 1.0;
        }
        let k0 = (f32_exponent(amax) - self.emax() - 1).clamp(-126, 125);
        for k in k0..=k0 + 2 {
            let p = f32::from_bits(((k + 127) as u32) << 23);
            for m in 0..8 {
                let s = (1.0 + m as f32 / 8.0) * p;
                if s * self.max_normal >= amax {
                    return s;
                }
            }
        }
        f32::from_bits(0x7f70_0000)
    }

    #[inline]
    pub fn round_fine(self, x: f32, s: f32, r: f32) -> f32 {
        let y = self.round(x * r) * s;
        if y.is_nan() {
            y
        } else {
            y.signum() * flush_subnormal(y.abs())
        }
    }

    pub fn parse(spec: &str) -> Option<Self> {
        let s = spec.trim().to_ascii_lowercase();
        let named = match s.as_str() {
            "f16" | "half" | "fp16" => Some(Self::F16),
            "bf16" => Some(Self::BF16),
            // TensorFloat-32: f32's 8-bit exponent, 10 mantissa bits — what
            // tensor cores round matmul operands to.
            "tf32" => Some(Self::TF32),
            "f8" | "fp8" | "e4m3" | "f8e4m3" => Some(Self::from_scaled(ScaledFormat::F8E4M3)),
            "bf8" | "e5m2" | "f8e5m2" => Some(Self::ieee(5, 2, 57344.0)),
            "f6" | "fp6" | "e2m3" => Some(Self::from_scaled(ScaledFormat::F6E2M3)),
            "e3m2" => Some(Self::from_scaled(ScaledFormat::F6E3M2)),
            "f4" | "fp4" | "e2m1" | "nvf4" => Some(Self::from_scaled(ScaledFormat::F4E2M1)),
            _ => None,
        };
        if named.is_some() {
            return named;
        }
        if let Ok(fmt) = s.parse::<ScaledFormat>() {
            return Some(Self::from_scaled(fmt));
        }
        // Generic IEEE-style `f{total}m{man}e{exp}`.
        let rest = s.strip_prefix('f')?;
        let (total, rest) = rest.split_once('m')?;
        let (man, exp) = rest.split_once('e')?;
        let (total, man, exp): (u32, u32, u32) =
            (total.parse().ok()?, man.parse().ok()?, exp.parse().ok()?);
        if exp == 0 || exp > 8 || man > 23 || 1 + man + exp != total {
            return None;
        }
        let bias = (1i32 << (exp - 1)) - 1;
        let max = (2.0 - pow2_f64(-(man as i32))) * pow2_f64(bias);
        Some(Self::ieee(
            exp as u8,
            man as u8,
            max.min(f32::MAX as f64) as f32,
        ))
    }
}

impl fmt::Display for FloatFormat {
    /// The first spelling that [`FloatFormat::parse`]s back to `self`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (n, e, m) = (self.bits(), self.exp_bits, self.man_bits);
        let candidates = [
            "f16".to_string(),
            "bf16".to_string(),
            "tf32".to_string(),
            format!("f{n}e{e}m{m}"),
            format!("f{n}e{e}m{m}fnuz"),
            format!("f{n}m{m}e{e}"),
        ];
        match candidates.iter().find(|c| Self::parse(c) == Some(*self)) {
            Some(name) => f.write_str(name),
            // Not reachable through `parse`; spell out every field.
            None => write!(
                f,
                "f{n}e{e}m{m}(bias {}, max {})",
                self.bias, self.max_normal
            ),
        }
    }
}

/// How values share a scale before rounding to a [`FloatFormat`].
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FormatScaling {
    /// Round the raw values (the norm for `f16` / `bf16`).
    None,
    /// One power-of-two scale for the whole tensor.
    PerTensor,
    /// One power-of-two scale per run of `n` consecutive elements along the
    /// last axis (OCP MX uses 32). A shorter final block is allowed.
    Block(u32),
    FineBlock(u32),
}

impl FormatScaling {
    pub fn default_for(fmt: FloatFormat) -> Self {
        if fmt.bits() > 8 {
            Self::None
        } else {
            Self::FineBlock(16)
        }
    }
}

/// How numbers are represented when a graph runs.
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum NumberFormat {
    /// IEEE binary32 — the default; nothing is rewritten.
    #[default]
    F32,
    /// Binary64: native where the backend has it, double-single elsewhere.
    F64,
    /// Double-single: each value is an unevaluated sum of two `f32`
    /// (~48 significant bits), on every backend including CPU.
    F64x2,
    /// Values rounded to `format` (weights once, every intermediate after the op
    /// that produces it); arithmetic inside an op accumulates in `f32`.
    Float {
        format: FloatFormat,
        scaling: FormatScaling,
    },
    Mixed {
        weights: Option<(FloatFormat, FormatScaling)>,
        activations: Option<(FloatFormat, FormatScaling)>,
    },
}

impl NumberFormat {
    /// `format` with its default scaling.
    pub fn float(format: FloatFormat) -> Self {
        Self::Float {
            format,
            scaling: FormatScaling::default_for(format),
        }
    }

    /// The format weights are rounded to, if any.
    pub fn weights(&self) -> Option<(FloatFormat, FormatScaling)> {
        match *self {
            Self::Float { format, scaling } => Some((format, scaling)),
            Self::Mixed { weights, .. } => weights,
            _ => None,
        }
    }

    /// The format intermediate values are rounded to, if any.
    pub fn activations(&self) -> Option<(FloatFormat, FormatScaling)> {
        match *self {
            Self::Float { format, scaling } => Some((format, scaling)),
            Self::Mixed { activations, .. } => activations,
            _ => None,
        }
    }
}

/// One side of a [`NumberFormat::Mixed`], or a plain float format.
fn parse_float_spec(s: &str) -> Result<Option<(FloatFormat, FormatScaling)>, String> {
    match s.parse::<NumberFormat>()? {
        NumberFormat::F32 => Ok(None),
        NumberFormat::Float { format, scaling } => Ok(Some((format, scaling))),
        other => Err(format!(
            "{other} cannot be one side of weights/activations; use f32 or a float format"
        )),
    }
}

fn write_float_spec(
    f: &mut fmt::Formatter<'_>,
    spec: Option<(FloatFormat, FormatScaling)>,
) -> fmt::Result {
    match spec {
        None => write!(f, "f32"),
        Some((format, scaling)) => write!(f, "{}", NumberFormat::Float { format, scaling }),
    }
}

impl FromStr for NumberFormat {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim().to_ascii_lowercase();
        if let Some((w, a)) = s.split_once('/') {
            let (weights, activations) = (parse_float_spec(w)?, parse_float_spec(a)?);
            return Ok(match (weights, activations) {
                (None, None) => Self::F32,
                (Some((format, scaling)), Some(a)) if a == (format, scaling) => {
                    Self::Float { format, scaling }
                }
                _ => Self::Mixed {
                    weights,
                    activations,
                },
            });
        }
        match s.as_str() {
            "f32" | "fp32" | "float" => return Ok(Self::F32),
            "f64" | "fp64" | "double" => return Ok(Self::F64),
            "f64x2" | "df64" | "double-single" => return Ok(Self::F64x2),
            _ => {}
        }
        let (name, suffix) = match s.split_once('@') {
            Some((n, sfx)) => (n, Some(sfx)),
            None => (s.as_str(), None),
        };
        let format = FloatFormat::parse(name).ok_or_else(|| {
            format!(
                "unknown number format {s:?}: expected f32, f64, f64x2, f16, bf16, f8, f6, f4, \
                 fNeXmY (e.g. f4e3m0) or fXmYeZ (e.g. f12m7e4), optionally with @none, @tensor, @b<N> or @fb<N>"
            )
        })?;
        let scaling = match suffix {
            None => FormatScaling::default_for(format),
            Some("none") => FormatScaling::None,
            Some("tensor") => FormatScaling::PerTensor,
            Some(b) if b.starts_with("fb") => {
                let n: u32 = b[2..]
                    .parse()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("bad scaling suffix @{b}: expected fb<N>"))?;
                FormatScaling::FineBlock(n)
            }
            Some(b) => {
                let n: u32 = b
                    .strip_prefix('b')
                    .and_then(|n| n.parse().ok())
                    .filter(|&n| n > 0)
                    .ok_or_else(|| {
                        format!("bad scaling suffix @{b}: expected none, tensor or b<N>")
                    })?;
                FormatScaling::Block(n)
            }
        };
        Ok(Self::Float { format, scaling })
    }
}

impl fmt::Display for NumberFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F32 => write!(f, "f32"),
            Self::F64 => write!(f, "f64"),
            Self::F64x2 => write!(f, "f64x2"),
            Self::Mixed {
                weights,
                activations,
            } => {
                write_float_spec(f, *weights)?;
                write!(f, "/")?;
                write_float_spec(f, *activations)
            }
            Self::Float { format, scaling } => {
                write!(f, "{format}")?;
                if *scaling != FormatScaling::default_for(*format) {
                    match scaling {
                        FormatScaling::None => write!(f, "@none")?,
                        FormatScaling::PerTensor => write!(f, "@tensor")?,
                        FormatScaling::Block(n) => write!(f, "@b{n}")?,
                        FormatScaling::FineBlock(n) => write!(f, "@fb{n}")?,
                    }
                }
                Ok(())
            }
        }
    }
}

/// Reciprocals of the eight significands `1 + m/8` a fine scale can have,
/// each rounded once to f32. Kernels carry the same table.
pub const FINE_RECIPROCALS: [f32; 8] = [
    1.0, 0.8888889, 0.8, 0.72727275, 0.6666667, 0.61538464, 0.5714286, 0.53333336,
];

pub fn fine_reciprocal(s: f32) -> f32 {
    let bits = s.to_bits();
    let m = ((bits >> 20) & 7) as usize;
    let e = ((bits >> 23) & 0xff) as i32 - 127;
    let ne = -e;
    if ne < -126 {
        return 0.0;
    }
    let p = f32::from_bits(((ne.min(127) + 127) as u32) << 23);
    FINE_RECIPROCALS[m] * p
}

/// `0` for a non-negative `x` below `f32`'s smallest normal, else `x`.
#[inline]
fn flush_subnormal(x: f32) -> f32 {
    if x.to_bits() < 0x0080_0000 { 0.0 } else { x }
}

/// Unbiased exponent of a non-negative finite `f32` (`-127` for subnormals).
#[inline]
fn f32_exponent(x: f32) -> i32 {
    ((x.to_bits() >> 23) & 0xff) as i32 - 127
}

#[inline]
fn pow2_f64(n: i32) -> f64 {
    f64::from_bits(((n + 1023) as u64) << 52)
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn fine_scales_are_exact_and_never_clip() {
        for (m, &r) in FINE_RECIPROCALS.iter().enumerate() {
            assert_eq!(r, (1.0 / (1.0 + m as f64 / 8.0)) as f32, "table entry {m}");
        }
        let f4 = FloatFormat::parse("f4").unwrap();
        let s = f4.fine_scale(7.9);
        assert_eq!(s, 1.375);
        assert_eq!(f4.round_fine(7.9, s, fine_reciprocal(s)), 6.0 * 1.375);
        for &amax in &[1e-30f32, 0.003, 1.0, 5.99, 6.0, 7.9, 1234.5, 3e37] {
            let s = f4.fine_scale(amax);
            assert!(s * 6.0 >= amax * 0.999_999, "{amax}: scale {s} clips");
            assert_eq!(
                s.to_bits() & 0x000f_ffff,
                0,
                "{amax}: more than 3 mantissa bits"
            );
            assert!((fine_reciprocal(s) as f64 * s as f64 - 1.0).abs() < 1e-7);
        }
        let n: NumberFormat = "f4@fb16".parse().unwrap();
        assert!(matches!(
            n,
            NumberFormat::Float {
                scaling: FormatScaling::FineBlock(16),
                ..
            }
        ));
        assert_eq!(n.to_string().parse::<NumberFormat>(), Ok(n));
    }

    #[test]
    fn f16_rounding_matches_hardware_half() {
        let f16 = FloatFormat::F16;
        let mut checked = 0;
        for bits in (0u32..=0x7f7f_ffff).step_by(997) {
            let x = f32::from_bits(bits);
            let want = f16_round_reference(x);
            assert_eq!(f16.round(x).to_bits(), want.to_bits(), "x = {x:e}");
            checked += 1;
        }
        assert!(checked > 2_000_000);
    }

    fn f16_round_reference(x: f32) -> f32 {
        let ax = x.abs();
        if ax >= 65504.0 {
            return 65504f32.copysign(x);
        }
        let e = (ax.log2().floor() as i32).max(-14);
        let ulp = (2f64).powi(e - 10);
        let q = ((ax as f64) / ulp).round_ties_even() * ulp;
        (q as f32).min(65504.0).copysign(x)
    }

    #[test]
    fn ties_go_to_even_and_subnormals_survive() {
        let f4 = FloatFormat::parse("f4").unwrap(); // e2m1: 0, .5, 1, 1.5, 2, 3, 4, 6
        assert_eq!(f4.round(2.5), 2.0);
        assert_eq!(f4.round(3.5), 4.0);
        assert_eq!(f4.round(0.25), 0.0);
        assert_eq!(f4.round(0.26), 0.5);
        assert_eq!(f4.round(-5.0), -4.0);
        assert_eq!(f4.round(f32::NEG_INFINITY), -6.0);
        assert!(f4.round(f32::NAN).is_nan());
        assert_eq!(f4.round(-0.0).to_bits(), (-0.0f32).to_bits());
        let bf16 = FloatFormat::BF16;
        let tiny = f32::from_bits(1); // smallest f32 subnormal
        assert_eq!(bf16.round(tiny), 0.0, "f32 subnormals flush");
        assert_eq!(bf16.round(-tiny).to_bits(), (-0.0f32).to_bits());
        assert_eq!(FloatFormat::F16.round(6.0e-8), 5.9604645e-8);
    }

    #[test]
    fn matches_scaled_format_quantize() {
        for fmt in ScaledFormat::NAMED
            .into_iter()
            .chain([ScaledFormat::custom(3, 0)])
        {
            let ff = FloatFormat::from_scaled(fmt);
            for i in -4000..4000 {
                let x = i as f32 * 0.0137;
                assert_eq!(ff.round(x), fmt.quantize(x), "{fmt} x={x}");
            }
        }
    }
}
