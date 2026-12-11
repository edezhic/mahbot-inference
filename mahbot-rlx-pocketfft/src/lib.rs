// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! # mahbot-rlx-pocketfft — `scipy.fft` bit-for-bit
//!
//! [`engine`] is pocketfft's C++ header (`9367142`, the submodule SciPy 1.17.1
//! pins) operation for operation as clang `-ffp-contract=on` compiles it; the
//! entry points mirror `scipy.fft` for 1-D input. Complex values are `[re, im]`.

// pocketfft's literals are written to 34 digits; a 16-digit spelling rounds
// some differently.
#[allow(clippy::excessive_precision)]
pub mod engine;
mod x87;

pub use engine::{Contraction, Options, Twiddles};

pub type C64 = [f64; 2];

/// `scipy.fft`'s `norm`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Norm {
    /// `None` / `"backward"`: forward unscaled, inverse `1/n`.
    #[default]
    Backward,
    /// `"ortho"`: both `1/sqrt(n)`.
    Ortho,
    /// `"forward"`: forward `1/n`, inverse unscaled.
    Forward,
}

/// `norm_fct(inorm, N)`, in `ldbl_t`.
fn fct(norm: Norm, inverse: bool, n: usize) -> f64 {
    let inorm = match (norm, inverse) {
        (Norm::Backward, false) | (Norm::Forward, true) => 0,
        (Norm::Ortho, _) => 1,
        (Norm::Backward, true) | (Norm::Forward, false) => 2,
    };
    match inorm {
        0 => 1.0,
        1 => x87::recip_sqrt(n),
        _ => x87::recip(n),
    }
}

/// `norm_fct(inorm, n)`: 0 → `1`, 1 → `1/sqrt(n)`, 2 → `1/n`.
pub fn norm_fct(inorm: u8, n: usize) -> f64 {
    match inorm {
        0 => 1.0,
        1 => x87::recip_sqrt(n),
        _ => x87::recip(n),
    }
}

/// [`norm_fct`] with the `long double` fixed: `x87 = true` is the Linux reference.
pub fn norm_fct_as(inorm: u8, n: usize, x87: bool) -> f64 {
    match inorm {
        0 => 1.0,
        1 => x87::recip_sqrt_as(n, x87),
        _ => x87::recip_as(n, x87),
    }
}

/// `x` zero-padded or truncated to `n`.
fn fix<T: Copy + Default>(x: &[T], n: usize) -> Vec<T> {
    let mut v: Vec<T> = x.iter().take(n).copied().collect();
    v.resize(n, T::default());
    v
}

/// `scipy.fft.rfft(x, n, norm)`.
pub fn rfft(x: &[f64], n: Option<usize>, norm: Norm) -> Vec<C64> {
    rfft_with(x, n, norm, Options::default())
}

pub fn rfft_with(x: &[f64], n: Option<usize>, norm: Norm, opt: Options) -> Vec<C64> {
    let n = n.unwrap_or(x.len());
    assert!(n > 0, "invalid number of data points (0) specified");
    let input = fix(x, n);
    flat(engine::r2c(&input, true, fct(norm, false, n), opt))
}

/// `scipy.fft.irfft(x, n, norm)`.
pub fn irfft(x: &[C64], n: Option<usize>, norm: Norm) -> Vec<f64> {
    irfft_with(x, n, norm, Options::default())
}

pub fn irfft_with(x: &[C64], n: Option<usize>, norm: Norm, opt: Options) -> Vec<f64> {
    let n = n.unwrap_or(2 * x.len().saturating_sub(1));
    assert!(n > 0, "Invalid number of data points (0) specified");
    let input = cx(&fix(x, n / 2 + 1));
    engine::c2r(&input, n, false, fct(norm, true, n), opt)
}

fn c2c(x: &[C64], n: Option<usize>, norm: Norm, inverse: bool, opt: Options) -> Vec<C64> {
    let n = n.unwrap_or(x.len());
    assert!(n > 0, "invalid number of data points (0) specified");
    let input = cx(&fix(x, n));
    flat(engine::c2c(&input, !inverse, fct(norm, inverse, n), opt))
}

fn cx(x: &[C64]) -> Vec<engine::Cx<f64>> {
    x.iter().map(|c| engine::Cx::new(c[0], c[1])).collect()
}

fn flat(x: Vec<engine::Cx<f64>>) -> Vec<C64> {
    x.into_iter().map(|c| [c.r, c.i]).collect()
}

pub fn fft(x: &[C64], n: Option<usize>, norm: Norm) -> Vec<C64> {
    c2c(x, n, norm, false, Options::default())
}

pub fn fft_with(x: &[C64], n: Option<usize>, norm: Norm, opt: Options) -> Vec<C64> {
    c2c(x, n, norm, false, opt)
}

pub fn ifft(x: &[C64], n: Option<usize>, norm: Norm) -> Vec<C64> {
    c2c(x, n, norm, true, Options::default())
}

pub fn ifft_with(x: &[C64], n: Option<usize>, norm: Norm, opt: Options) -> Vec<C64> {
    c2c(x, n, norm, true, opt)
}

/// `scipy.fft.next_fast_len(n, real=True)`.
pub fn next_fast_len_real(n: usize) -> usize {
    engine::good_size_real(n)
}

/// `scipy.fft.next_fast_len(n, real=False)`.
pub fn next_fast_len_cmplx(n: usize) -> usize {
    engine::good_size_cmplx(n)
}
