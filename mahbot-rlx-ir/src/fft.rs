// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared metadata for `Op::Fft` lowering and host-fallback dispatch.

use crate::{DType, Shape};

#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FftNorm {
    #[default]
    Backward,
    Forward,
    Ortho,
}

impl FftNorm {
    /// Post-transform scalar applied to every complex element.
    pub fn output_scale(self, n: usize, inverse: bool) -> f64 {
        let n = n as f64;
        match self {
            FftNorm::Backward => 1.0,
            FftNorm::Forward => {
                if inverse {
                    1.0 / n
                } else {
                    1.0
                }
            }
            FftNorm::Ortho => 1.0 / n.sqrt(),
        }
    }

    /// Stable wire tag for GPU uniform buffers and FFI.
    pub fn tag(self) -> u32 {
        match self {
            FftNorm::Backward => 0,
            FftNorm::Forward => 1,
            FftNorm::Ortho => 2,
        }
    }

    /// Decode a wire tag from [`Self::tag`].
    pub fn from_tag(tag: u32) -> Self {
        match tag {
            0 => FftNorm::Backward,
            1 => FftNorm::Forward,
            2 => FftNorm::Ortho,
            other => panic!("fft: unknown FftNorm tag {other}"),
        }
    }
}

#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FftAlgo {
    #[default]
    Native,
    PocketFft {
        contraction: FftContraction,
        twiddles: FftTwiddles,
    },
}

impl FftAlgo {
    /// pocketfft as SciPy / torch (CPU) build it for this target.
    pub const SCIPY: FftAlgo = FftAlgo::PocketFft {
        contraction: FftContraction::Platform,
        twiddles: FftTwiddles::Platform,
    };
    /// pocketfft built without FMA (an x86-64 SSE2 baseline build).
    pub const POCKETFFT_NO_FMA: FftAlgo = FftAlgo::PocketFft {
        contraction: FftContraction::None,
        twiddles: FftTwiddles::Separate,
    };
    pub const PORTABLE: FftAlgo = FftAlgo::PocketFft {
        contraction: FftContraction::None,
        twiddles: FftTwiddles::Linux,
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FftPolicy {
    #[default]
    Native,
    Portable,
    Scipy,
    Algo(FftAlgo),
}

impl FftPolicy {
    /// The algorithm a `Native` `Op::Fft` runs under this policy.
    pub fn algo(self) -> FftAlgo {
        match self {
            FftPolicy::Native => FftAlgo::Native,
            FftPolicy::Portable => FftAlgo::PORTABLE,
            FftPolicy::Scipy => FftAlgo::SCIPY,
            FftPolicy::Algo(a) => a,
        }
    }

    /// `native`, `portable`, `scipy` or `pocketfft-nofma`.
    pub fn parse(s: &str) -> Option<FftPolicy> {
        match s.trim().to_ascii_lowercase().as_str() {
            "native" | "" => Some(FftPolicy::Native),
            "portable" => Some(FftPolicy::Portable),
            "scipy" => Some(FftPolicy::Scipy),
            "pocketfft-nofma" => Some(FftPolicy::Algo(FftAlgo::POCKETFFT_NO_FMA)),
            _ => None,
        }
    }
}

static FFT_POLICY: std::sync::OnceLock<std::sync::Mutex<FftPolicy>> = std::sync::OnceLock::new();

fn fft_policy_cell() -> &'static std::sync::Mutex<FftPolicy> {
    FFT_POLICY.get_or_init(|| {
        let p = crate::env::var("RLX_FFT")
            .and_then(|v| FftPolicy::parse(&v))
            .unwrap_or_default();
        std::sync::Mutex::new(p)
    })
}

/// The process's [`FftPolicy`] (`RLX_FFT`, else [`FftPolicy::Native`]).
pub fn fft_policy() -> FftPolicy {
    *fft_policy_cell().lock().unwrap()
}

/// Set the process's [`FftPolicy`]; graphs compiled from now on use it.
pub fn set_fft_policy(p: FftPolicy) {
    *fft_policy_cell().lock().unwrap() = p;
}

/// `algo` under the process's policy: a `Native` choice becomes the policy's.
pub fn resolve_fft_algo(algo: FftAlgo) -> FftAlgo {
    if algo == FftAlgo::Native {
        fft_policy().algo()
    } else {
        algo
    }
}

/// Rewrite every `Op::Fft` of `graph` built with [`FftAlgo::Native`] to the
/// process's policy. Returns how many changed (none under `Native`).
pub fn apply_fft_policy(graph: &mut crate::Graph) -> usize {
    let algo = fft_policy().algo();
    if algo == FftAlgo::Native {
        return 0;
    }
    let mut n = 0;
    for node in graph.nodes_mut() {
        if let crate::op::Op::Fft {
            algo: ref mut a, ..
        } = node.op
            && *a == FftAlgo::Native
        {
            *a = algo;
            n += 1;
        }
    }
    n
}

/// Whether pocketfft's `x ± a*b` expressions are fused.
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FftContraction {
    #[default]
    Platform,
    /// Where clang `-ffp-contract=on` fuses (one scalar expression, left product
    /// first) — arm64 builds, and x86-64 builds with FMA.
    Clang,
    /// Never; every product rounded.
    None,
}

/// How pocketfft's twiddle `cos(a)`, `sin(a)` pairs are evaluated.
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FftTwiddles {
    /// What a clang build does on this target (`AppleSinCos` on macOS, else
    /// `Separate`).
    #[default]
    Platform,
    /// One `__sincos_stret` per angle, as clang merges them on Darwin. macOS only;
    /// elsewhere `Separate`, which can differ in the last bit.
    AppleSinCos,
    /// Separate `cos` / `sin` calls to this target's libm.
    Separate,
    /// The Linux x86-64 SciPy build's twiddles on every host (glibc's `cos` /
    /// `sin` through mahbot-rlx-libm's ports, the x87 angle): the same bits everywhere.
    Linux,
}

/// Next power of two ≥ `n` (`n == 0` → `1`).
pub fn next_pow2(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    1_usize << ((n - 1).ilog2() + 1)
}

/// Per-row geometry for a 1D FFT along the **last** axis (after any
/// transpose lowering has moved the target axis to last).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FftMeta {
    /// Number of independent FFT rows (product of all non-FFT axes).
    pub outer: usize,
    /// Complex length along the FFT axis.
    pub n_complex: usize,
    /// Storage extent of the last axis (`2·N` for F32/F64 2N-block,
    /// `N` for native `DType::C64` interleaved layout).
    pub axis_extent: usize,
}

impl FftMeta {
    /// Bytes per FFT row along the last axis.
    pub fn row_bytes(&self, dtype: DType) -> usize {
        match dtype {
            DType::F32 => self.axis_extent * 4,
            DType::F64 => self.axis_extent * 8,
            DType::C64 => self.axis_extent * 8,
            other => panic!("fft: unsupported dtype {other:?}"),
        }
    }
}

/// Infer FFT batch geometry from an `Op::Fft` node shape.
pub fn fft_meta(shape: &Shape) -> FftMeta {
    let rank = shape.rank();
    assert!(rank >= 1, "fft: tensor must have at least 1 axis");
    let axis_extent = shape.dim(rank - 1).unwrap_static();
    let n_complex = match shape.dtype() {
        DType::C64 => axis_extent,
        // I32 is the fixed-point transform's type (`Op::FftQ`); it shares the
        // 2N real-block layout, which is what this function measures.
        DType::F32 | DType::F64 | DType::I32 => {
            assert!(
                axis_extent.is_multiple_of(2),
                "fft: last axis size {axis_extent} must be even (2N real-block layout)"
            );
            axis_extent / 2
        }
        other => panic!("fft: requires F32, F64, C64, or I32, got {other:?}"),
    };
    let total = shape.num_elements().unwrap_or(0);
    assert!(
        axis_extent > 0 && total.is_multiple_of(axis_extent),
        "fft: shape {shape:?} is not divisible by last-axis extent {axis_extent}"
    );
    FftMeta {
        outer: total / axis_extent,
        n_complex,
        axis_extent,
    }
}

/// Prime factors of `n` (`n >= 2`), ascending.
pub fn prime_factors(mut n: usize) -> Vec<usize> {
    if n < 2 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut d = 2usize;
    while d * d <= n {
        while n.is_multiple_of(d) {
            out.push(d);
            n /= d;
        }
        d += 1;
    }
    if n > 1 {
        out.push(n);
    }
    out
}

/// Byte span in the arena covering FFT src/dst row regions (for partial host sync).
pub fn fft_arena_byte_span(
    src_byte_off: usize,
    dst_byte_off: usize,
    row_bytes: usize,
    outer: usize,
) -> (usize, usize) {
    let len = outer * row_bytes;
    let start = src_byte_off.min(dst_byte_off);
    let end = src_byte_off.max(dst_byte_off) + len;
    (start, end - start)
}

/// Sample frequencies for length-`n` FFT (cycles/sample, NumPy `fftfreq` convention).
pub fn fftfreq(n: usize) -> Vec<f64> {
    assert!(n > 0, "fftfreq: n must be positive");
    (0..n)
        .map(|k| {
            let f = if k <= n / 2 {
                k as f64
            } else {
                k as f64 - n as f64
            };
            f / n as f64
        })
        .collect()
}

/// Sample frequencies for length-`n` real FFT (`rfft` has `n/2 + 1` bins).
pub fn rfftfreq(n: usize) -> Vec<f64> {
    assert!(n > 0, "rfftfreq: n must be positive");
    let half = n / 2 + 1;
    (0..half).map(|k| k as f64 / n as f64).collect()
}

#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FftQScale {
    #[default]
    None,
    Saturating,
    EveryOther,
    /// Halve after every butterfly stage, with rounding. Cannot overflow for
    /// any input, and costs `log2(n)` bits of precision.
    PerStage,
}

impl FftQScale {
    /// Bits of precision this policy gives up on a length-`n` transform.
    pub fn bits_lost(self, n: usize) -> u32 {
        let stages = n.trailing_zeros();
        match self {
            Self::None | Self::Saturating => 0,
            Self::EveryOther => stages.div_ceil(2),
            Self::PerStage => stages,
        }
    }

    /// Magnitude growth this policy leaves for the caller to have headroom for.
    /// `None`/`Saturating` absorb none of the `n`-fold worst case.
    pub fn headroom_needed(self, n: usize) -> u32 {
        n.trailing_zeros() - self.bits_lost(n)
    }

    pub fn tag(self) -> u32 {
        match self {
            Self::None => 0,
            Self::PerStage => 1,
            Self::Saturating => 2,
            Self::EveryOther => 3,
        }
    }

    pub fn from_tag(t: u32) -> Self {
        match t {
            1 => Self::PerStage,
            2 => Self::Saturating,
            3 => Self::EveryOther,
            _ => Self::None,
        }
    }
}

/// Fractional bits in a fixed-point twiddle factor.
pub const FFT_Q_TWIDDLE_FRAC: u32 = 30;

/// Twiddles `e^{∓2πik/n}` for `k in 0..n/2`, as Q30 `(re, im)`.
fn twiddles_q30(n: usize, inverse: bool) -> (Vec<i32>, Vec<i32>) {
    let scale = (1i64 << FFT_Q_TWIDDLE_FRAC) as f64;
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut re = Vec::with_capacity(n / 2);
    let mut im = Vec::with_capacity(n / 2);
    for k in 0..n / 2 {
        let a = sign * 2.0 * core::f64::consts::PI * k as f64 / n as f64;
        re.push((a.cos() * scale).round() as i32);
        im.push((a.sin() * scale).round() as i32);
    }
    (re, im)
}

#[inline]
fn rshift_round(v: i64, s: u32) -> i32 {
    if s == 0 {
        return v as i32;
    }
    ((v + (1 << (s - 1))) >> s) as i32
}

pub fn fft1d_q32_block(
    data: &mut [i32],
    outer: usize,
    n: usize,
    inverse: bool,
    norm: FftNorm,
    scale: FftQScale,
) -> Result<(), String> {
    if !n.is_power_of_two() {
        return Err(format!(
            "fixed-point FFT length {n} is not a power of two; only radix-2 is supported"
        ));
    }
    if data.len() != outer * 2 * n {
        return Err(format!(
            "fixed-point FFT expects {} elements ({outer} x 2 x {n}), got {}",
            outer * 2 * n,
            data.len()
        ));
    }
    if n < 2 {
        return Ok(());
    }
    let plan = FftQ32Plan::new(n, inverse, norm, scale)?;
    for row in data.chunks_exact_mut(2 * n) {
        plan.run_row(row);
    }
    Ok(())
}

pub struct FftQ32Plan {
    tw_re: Vec<i32>,
    tw_im: Vec<i32>,
    n: usize,
    bits: u32,
    inverse: bool,
    norm: FftNorm,
    scale: FftQScale,
}

impl FftQ32Plan {
    /// Build the shared state for length-`n` rows. `n` must be a power of two.
    pub fn new(n: usize, inverse: bool, norm: FftNorm, scale: FftQScale) -> Result<Self, String> {
        if !n.is_power_of_two() {
            return Err(format!(
                "fixed-point FFT length {n} is not a power of two; only radix-2 is supported"
            ));
        }
        let (tw_re, tw_im) = twiddles_q30(n, inverse);
        Ok(Self {
            tw_re,
            tw_im,
            n,
            bits: n.trailing_zeros(),
            inverse,
            norm,
            scale,
        })
    }

    /// Elements per row: `2 * n`, laid out `[re | im]`.
    pub fn row_elems(&self) -> usize {
        2 * self.n
    }

    pub fn run_row(&self, row: &mut [i32]) {
        assert_eq!(
            row.len(),
            2 * self.n,
            "FftQ32Plan::run_row expects a {}-element row",
            2 * self.n
        );
        let n = self.n;
        // Bit-reversal permutation.
        for i in 0..n {
            let j = ((i as u32).reverse_bits() >> (32 - self.bits)) as usize;
            if j > i {
                row.swap(i, j);
                row.swap(n + i, n + j);
            }
        }
        let mut len = 2;
        let mut stage = 0u32;
        while len <= n {
            let step = n / len;
            for base in (0..n).step_by(len) {
                for k in 0..len / 2 {
                    let (wr, wi) = (
                        i64::from(self.tw_re[k * step]),
                        i64::from(self.tw_im[k * step]),
                    );
                    let (a, b) = (base + k, base + k + len / 2);
                    let (br, bi) = (i64::from(row[b]), i64::from(row[n + b]));
                    let tr = rshift_round(wr * br - wi * bi, FFT_Q_TWIDDLE_FRAC);
                    let ti = rshift_round(wr * bi + wi * br, FFT_Q_TWIDDLE_FRAC);
                    let (ar, ai) = (row[a], row[n + a]);
                    if self.scale == FftQScale::Saturating {
                        row[b] = ar.saturating_sub(tr);
                        row[n + b] = ai.saturating_sub(ti);
                        row[a] = ar.saturating_add(tr);
                        row[n + a] = ai.saturating_add(ti);
                    } else {
                        row[b] = ar.wrapping_sub(tr);
                        row[n + b] = ai.wrapping_sub(ti);
                        row[a] = ar.wrapping_add(tr);
                        row[n + a] = ai.wrapping_add(ti);
                    }
                }
            }
            let halve = match self.scale {
                FftQScale::PerStage => true,
                FftQScale::EveryOther => stage.is_multiple_of(2),
                FftQScale::None | FftQScale::Saturating => false,
            };
            if halve {
                for v in &mut row[..2 * n] {
                    *v = rshift_round(i64::from(*v), 1);
                }
            }
            stage += 1;
            len <<= 1;
        }

        match self.norm {
            FftNorm::Backward => {}
            FftNorm::Forward => {
                if !self.inverse {
                    // Forward normalisation divides the forward transform.
                    for v in &mut row[..2 * n] {
                        *v = rshift_round(i64::from(*v), self.bits);
                    }
                } else {
                    // and leaves the inverse alone.
                }
            }
            FftNorm::Ortho => {
                let s = ((1i64 << FFT_Q_TWIDDLE_FRAC) as f64 / (n as f64).sqrt()).round() as i64;
                for v in &mut row[..2 * n] {
                    *v = rshift_round(i64::from(*v) * s, FFT_Q_TWIDDLE_FRAC);
                }
            }
        }
    }
}

#[cfg(test)]
mod q_tests {
    use super::*;

    fn dft(re: &[f64], im: &[f64], inverse: bool) -> (Vec<f64>, Vec<f64>) {
        let n = re.len();
        let sign = if inverse { 1.0 } else { -1.0 };
        let mut or = vec![0.0; n];
        let mut oi = vec![0.0; n];
        for k in 0..n {
            for t in 0..n {
                let a = sign * 2.0 * core::f64::consts::PI * (k * t) as f64 / n as f64;
                or[k] += re[t] * a.cos() - im[t] * a.sin();
                oi[k] += re[t] * a.sin() + im[t] * a.cos();
            }
        }
        (or, oi)
    }

    fn block(re: &[i32], im: &[i32]) -> Vec<i32> {
        let mut v = re.to_vec();
        v.extend_from_slice(im);
        v
    }

    #[test]
    fn matches_a_direct_dft() {
        for n in [8usize, 64, 256, 1024] {
            let re: Vec<i32> = (0..n)
                .map(|t| ((t as f64 * 0.37).sin() * 20000.0) as i32)
                .collect();
            let im = vec![0i32; n];
            let mut data = block(&re, &im);
            fft1d_q32_block(&mut data, 1, n, false, FftNorm::Backward, FftQScale::None).unwrap();

            let (wr, wi) = dft(
                &re.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
                &vec![0.0; n],
                false,
            );
            let peak = wr
                .iter()
                .zip(&wi)
                .fold(0.0f64, |m, (a, b)| m.max((a * a + b * b).sqrt()));
            let mut worst = 0.0f64;
            for k in 0..n {
                let dr = f64::from(data[k]) - wr[k];
                let di = f64::from(data[n + k]) - wi[k];
                worst = worst.max((dr * dr + di * di).sqrt() / peak);
            }
            assert!(worst < 3e-5, "n={n}: worst bin {worst:.2e} of peak");
        }
    }

    #[test]
    fn round_trips_to_n_times_the_input() {
        let n = 256usize;
        let re: Vec<i32> = (0..n)
            .map(|t| (((t * 37 % 211) as i32) - 105) * 150)
            .collect();
        let mut data = block(&re, &vec![0; n]);
        fft1d_q32_block(&mut data, 1, n, false, FftNorm::Backward, FftQScale::None).unwrap();
        fft1d_q32_block(&mut data, 1, n, true, FftNorm::Backward, FftQScale::None).unwrap();
        let peak = re.iter().map(|v| v.abs()).max().unwrap() as f64 * n as f64;
        for t in 0..n {
            let want = f64::from(re[t]) * n as f64;
            let rel = (f64::from(data[t]) - want).abs() / peak;
            assert!(rel < 1e-3, "sample {t}: {} vs {want} ({rel:.2e})", data[t]);
        }
    }

    #[test]
    fn rejects_lengths_it_cannot_do_well() {
        let mut d = vec![0i32; 2 * 12];
        let e = fft1d_q32_block(&mut d, 1, 12, false, FftNorm::Backward, FftQScale::None);
        assert!(e.unwrap_err().contains("power of two"));
    }
}
