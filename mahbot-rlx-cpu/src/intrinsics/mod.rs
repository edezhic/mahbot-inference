// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! ISA-split intrinsics layer (plan #85).

#[cfg(target_arch = "aarch64")]
pub mod int8;

#[cfg(target_arch = "aarch64")]
pub mod neon;

/// x86-64 VNNI (`VPDPBUSD`) int8 dot kernels for low-bit quant matmul, and the form probe the
/// single-row eight-bit GEMV picks its dot with.
#[cfg(target_arch = "x86_64")]
pub mod vnni;

/// Horizontal sum of the four `i32` lanes in a `__m128i` — exact, so a kernel that reduces its lanes
/// through it answers what a scalar accumulation does.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[inline]
pub(crate) unsafe fn hsum_i32_128(v: std::arch::x86_64::__m128i) -> i32 {
    use std::arch::x86_64::*;
    let s = _mm_add_epi32(v, _mm_shuffle_epi32::<0b01_00_11_10>(v));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
    _mm_cvtsi128_si32(s)
}

/// Horizontal sum of the eight `i32` lanes in a `__m256i` — exact, so a kernel that reduces its lanes
/// through it answers what a scalar accumulation does.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn hsum_i32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
    _mm_cvtsi128_si32(s)
}
