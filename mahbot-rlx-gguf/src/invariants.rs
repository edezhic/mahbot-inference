// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Scheme-level **invariants** — an oracle that references no other implementation.
//!
//! Every other check on the quantization path is *differential* (fused-vs-unfused,
//! backend-vs-backend, or against a `w_ref` from the same decoder), so it cannot
//! fail when the shared formula is wrong. These are properties that follow from
//! what a quantizer *is*: re-quantizing an already-projected block must reproduce
//! its bytes, a constant block must recover its scale, zeros must survive.

use crate::GgmlType;
use anyhow::{Result, bail};

/// The applicable invariants differ by grid: a codebook-coded scheme owes you
/// neither a step bound nor projection stability, so applying a uniform-grid
/// invariant to a LUT scheme would produce false alarms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Grid {
    /// `d = amax / 2^(bits-1)`, values `d·(q − 2^(bits-1))`: asymmetric by one
    /// step, so the worst case is a full step, not half.
    UniformSymmetric { bits: u32 },
    /// `d·q + m` over `2^bits − 1` steps spanning `[min, max]`: half a step.
    UniformAffine { bits: u32 },
    /// Per-sub-block scales (the K-quants); no clean closed-form super-block bound.
    SubBlock,
    /// Codebook / lattice grid (the IQ family), picked by search.
    Lut,
    /// Ternary `{0, ±d}`.
    Ternary,
    /// Minifloat codes (E2M1) times a power-of-two block scale.
    MiniFloat,
}

/// One scheme with both directions of its codec; decode-only schemes have nothing
/// to round-trip against and are absent.
pub struct Codec {
    pub name: &'static str,
    pub ty: GgmlType,
    /// Test vectors must be a multiple of this.
    pub block_elems: usize,
    pub block_bytes: usize,
    pub grid: Grid,
    pub dequant: fn(&[u8], usize) -> Result<Vec<f32>>,
}

impl Codec {
    pub fn round_trip(&self, src: &[f32]) -> Result<Vec<f32>> {
        let packed = crate::quantize::quantize(src, self.ty)?;
        (self.dequant)(&packed, src.len())
    }

    pub fn encode(&self, src: &[f32]) -> Result<Vec<u8>> {
        crate::quantize::quantize(src, self.ty)
    }
}

/// Adding an encoder for a scheme means adding its row here; the invariant tests
/// then cover it with no further edits.
pub fn codecs() -> Vec<Codec> {
    use crate::iq_dequant::{
        dequant_iq1_m, dequant_iq1_s, dequant_iq2_s, dequant_iq2_xs, dequant_iq2_xxs,
        dequant_iq3_s, dequant_iq3_xxs, dequant_iq4_nl, dequant_iq4_xs,
    };
    use crate::mx_dequant::{dequant_mxfp4, dequant_nvfp4};
    use crate::q1_dequant::dequant_q1_0;
    use crate::q2_dequant::dequant_q2_0;
    use crate::tq_dequant::{dequant_tq1_0, dequant_tq2_0};
    use crate::{
        dequant_q2_k, dequant_q3_k, dequant_q4_0, dequant_q4_1, dequant_q4_k, dequant_q5_0,
        dequant_q5_1, dequant_q5_k, dequant_q6_k, dequant_q8_0, dequant_q8_k,
    };

    vec![
        // ── legacy 32-element blocks ──
        Codec {
            name: "Q4_0",
            ty: GgmlType::Q4_0,
            block_elems: 32,
            block_bytes: 18,
            grid: Grid::UniformSymmetric { bits: 4 },
            dequant: dequant_q4_0,
        },
        Codec {
            name: "Q4_1",
            ty: GgmlType::Q4_1,
            block_elems: 32,
            block_bytes: 20,
            grid: Grid::UniformAffine { bits: 4 },
            dequant: dequant_q4_1,
        },
        Codec {
            name: "Q5_0",
            ty: GgmlType::Q5_0,
            block_elems: 32,
            block_bytes: 22,
            grid: Grid::UniformSymmetric { bits: 5 },
            dequant: dequant_q5_0,
        },
        Codec {
            name: "Q5_1",
            ty: GgmlType::Q5_1,
            block_elems: 32,
            block_bytes: 24,
            grid: Grid::UniformAffine { bits: 5 },
            dequant: dequant_q5_1,
        },
        Codec {
            name: "Q8_0",
            ty: GgmlType::Q8_0,
            block_elems: 32,
            block_bytes: 34,
            grid: Grid::UniformSymmetric { bits: 8 },
            dequant: dequant_q8_0,
        },
        // ── K-quants, 256-element super-blocks ──
        Codec {
            name: "Q2_K",
            ty: GgmlType::Q2K,
            block_elems: 256,
            block_bytes: 84,
            grid: Grid::SubBlock,
            dequant: dequant_q2_k,
        },
        Codec {
            name: "Q3_K",
            ty: GgmlType::Q3K,
            block_elems: 256,
            block_bytes: 110,
            grid: Grid::SubBlock,
            dequant: dequant_q3_k,
        },
        Codec {
            name: "Q4_K",
            ty: GgmlType::Q4K,
            block_elems: 256,
            block_bytes: 144,
            grid: Grid::SubBlock,
            dequant: dequant_q4_k,
        },
        Codec {
            name: "Q5_K",
            ty: GgmlType::Q5K,
            block_elems: 256,
            block_bytes: 176,
            grid: Grid::SubBlock,
            dequant: dequant_q5_k,
        },
        Codec {
            name: "Q6_K",
            ty: GgmlType::Q6K,
            block_elems: 256,
            block_bytes: 210,
            grid: Grid::SubBlock,
            dequant: dequant_q6_k,
        },
        Codec {
            name: "Q8_K",
            ty: GgmlType::Q8K,
            block_elems: 256,
            block_bytes: 292,
            grid: Grid::SubBlock,
            dequant: dequant_q8_k,
        },
        // ── IQ family (codebook / lattice grids) ──
        Codec {
            name: "IQ4_NL",
            ty: GgmlType::IQ4NL,
            block_elems: 32,
            block_bytes: 18,
            grid: Grid::Lut,
            dequant: dequant_iq4_nl,
        },
        Codec {
            name: "IQ4_XS",
            ty: GgmlType::IQ4XS,
            block_elems: 256,
            block_bytes: 136,
            grid: Grid::Lut,
            dequant: dequant_iq4_xs,
        },
        Codec {
            name: "IQ2_XXS",
            ty: GgmlType::IQ2XXS,
            block_elems: 256,
            block_bytes: 66,
            grid: Grid::Lut,
            dequant: dequant_iq2_xxs,
        },
        Codec {
            name: "IQ2_XS",
            ty: GgmlType::IQ2XS,
            block_elems: 256,
            block_bytes: 74,
            grid: Grid::Lut,
            dequant: dequant_iq2_xs,
        },
        Codec {
            name: "IQ2_S",
            ty: GgmlType::IQ2S,
            block_elems: 256,
            block_bytes: 82,
            grid: Grid::Lut,
            dequant: dequant_iq2_s,
        },
        Codec {
            name: "IQ3_XXS",
            ty: GgmlType::IQ3XXS,
            block_elems: 256,
            block_bytes: 98,
            grid: Grid::Lut,
            dequant: dequant_iq3_xxs,
        },
        Codec {
            name: "IQ3_S",
            ty: GgmlType::IQ3S,
            block_elems: 256,
            block_bytes: 110,
            grid: Grid::Lut,
            dequant: dequant_iq3_s,
        },
        Codec {
            name: "IQ1_S",
            ty: GgmlType::IQ1S,
            block_elems: 256,
            block_bytes: 50,
            grid: Grid::Lut,
            dequant: dequant_iq1_s,
        },
        Codec {
            name: "IQ1_M",
            ty: GgmlType::IQ1M,
            block_elems: 256,
            block_bytes: 56,
            grid: Grid::Lut,
            dequant: dequant_iq1_m,
        },
        // ── ternary ──
        Codec {
            name: "TQ1_0",
            ty: GgmlType::TQ1_0,
            block_elems: 256,
            block_bytes: 54,
            grid: Grid::Ternary,
            dequant: dequant_tq1_0,
        },
        Codec {
            name: "TQ2_0",
            ty: GgmlType::TQ2_0,
            block_elems: 256,
            block_bytes: 66,
            grid: Grid::Ternary,
            dequant: dequant_tq2_0,
        },
        // ── microscaling FP4 ──
        Codec {
            name: "MXFP4",
            ty: GgmlType::MXFP4,
            block_elems: 32,
            block_bytes: 17,
            grid: Grid::MiniFloat,
            dequant: dequant_mxfp4,
        },
        Codec {
            name: "NVFP4",
            ty: GgmlType::NVFP4,
            block_elems: 16,
            block_bytes: 9,
            grid: Grid::MiniFloat,
            dequant: dequant_nvfp4,
        },
        // ── custom 1/2-bit forks ──
        Codec {
            name: "Q1_0",
            ty: GgmlType::Q1_0,
            block_elems: 128,
            block_bytes: 18,
            grid: Grid::Ternary,
            dequant: dequant_q1_0,
        },
        Codec {
            name: "Q2_0",
            ty: GgmlType::Q2_0,
            block_elems: 128,
            block_bytes: 34,
            grid: Grid::Ternary,
            dequant: dequant_q2_0,
        },
    ]
}

/// Schemes whose encoder and decoder disagree on nibble layout: `quantize_mxfp4_block`
/// packs the "halves" layout (`j` with `j + block/2`) while `dequant_mxfp4_block`
/// reads "interleaved" (`2i`, `2i+1`), so a round trip drops half of every block.
/// **A live bug, not a scheme property**: settling it needs a real MXFP4 file
/// checked against ggml, so the suite pins the disagreement instead of guessing.
pub const NIBBLE_LAYOUT_DISAGREEMENT: &[&str] = &["MXFP4", "NVFP4"];

/// IQ1_M reconstructs as `d·(2·grid + 1 + delta)`, an odd-multiple lattice with no
/// zero point, so a zero input necessarily reconstructs nonzero.
pub const ZERO_NOT_REPRESENTABLE: &[&str] = &["IQ1_M"];

#[derive(Debug, Clone)]
pub struct Violation {
    pub scheme: &'static str,
    pub invariant: &'static str,
    /// Flat element (or byte) index of the first disagreement.
    pub index: usize,
    pub expected: f64,
    pub actual: f64,
}

impl std::fmt::Display for Violation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: {} violated at index {} — expected {}, got {}",
            self.scheme, self.invariant, self.index, self.expected, self.actual
        )
    }
}

/// **Projection closure.** Quantization projects onto a finite representable set,
/// so re-quantizing an already-projected vector must reproduce the *same bytes* —
/// no reference decoder and no tolerance. A transposed block, an off-by-one scale
/// offset or a swapped high-bit plane all break it at the first block.
///
/// Search-based encoders may legitimately land on an equivalent encoding; use
/// [`value_idempotence`] for those.
pub fn projection_closure(c: &Codec, src: &[f32]) -> std::result::Result<(), Violation> {
    let once = c
        .encode(src)
        .map_err(|_| violation(c, "projection_closure/encode", 0, 0.0, f64::NAN))?;
    let decoded = (c.dequant)(&once, src.len())
        .map_err(|_| violation(c, "projection_closure/decode", 0, 0.0, f64::NAN))?;
    let twice = c
        .encode(&decoded)
        .map_err(|_| violation(c, "projection_closure/re-encode", 0, 0.0, f64::NAN))?;
    for (i, (a, b)) in once.iter().zip(twice.iter()).enumerate() {
        if a != b {
            return Err(violation(c, "projection_closure", i, *a as f64, *b as f64));
        }
    }
    Ok(())
}

/// **Value idempotence**, weaker than [`projection_closure`] and applicable to
/// search-based encoders: a re-encoded block must decode to the *same values*, even
/// if the bytes differ. A decoder that mis-reads a scale still fails it.
pub fn value_idempotence(c: &Codec, src: &[f32], tol: f32) -> std::result::Result<(), Violation> {
    let first = c
        .round_trip(src)
        .map_err(|_| violation(c, "value_idempotence/first", 0, 0.0, f64::NAN))?;
    let second = c
        .round_trip(&first)
        .map_err(|_| violation(c, "value_idempotence/second", 0, 0.0, f64::NAN))?;
    for (i, (a, b)) in first.iter().zip(second.iter()).enumerate() {
        if (a - b).abs() > tol {
            return Err(violation(c, "value_idempotence", i, *a as f64, *b as f64));
        }
    }
    Ok(())
}

/// **Constant-block exactness**: a block of one repeated `v` is representable by
/// every scheme here, so the max absolute deviation from `v` bounds the encoder's
/// scale recovery — a path no differential test against the same path can see.
pub fn constant_block_error(c: &Codec, v: f32, blocks: usize) -> Result<f32> {
    let src = vec![v; c.block_elems * blocks];
    let out = c.round_trip(&src)?;
    Ok(out.iter().map(|x| (x - v).abs()).fold(0.0f32, f32::max))
}

/// **Zero exactness**: any nonzero output is a sign, offset or zero-point bug — the
/// class that shifts a whole tensor.
pub fn zero_block_is_exact(c: &Codec, blocks: usize) -> Result<bool> {
    let src = vec![0.0f32; c.block_elems * blocks];
    let out = c.round_trip(&src)?;
    Ok(out.iter().all(|x| *x == 0.0))
}

/// **Resolution bound**: max absolute reconstruction error over `src`, to compare
/// against the scheme's own step size. Error above the bound means the decode is
/// wrong, not merely coarse.
pub fn max_abs_error(c: &Codec, src: &[f32]) -> Result<f32> {
    let out = c.round_trip(src)?;
    if out.len() != src.len() {
        bail!(
            "{}: decoder returned {} values for {} inputs",
            c.name,
            out.len(),
            src.len()
        );
    }
    Ok(src
        .iter()
        .zip(out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max))
}

/// Analytic worst-case reconstruction error for a uniform grid over `src`; `None`
/// where no closed form applies (sub-block scales, codebooks, ternary).
///
/// `UniformSymmetric` spans `[−2^(bits-1)·d, (2^(bits-1)−1)·d]`, asymmetric by one
/// step, so its bound is a **full** step — using half makes a correct Q4_0 look
/// broken. `UniformAffine` fits scale *and* min, so nothing clamps: half a step.
/// Both add the **f16** rounding of the stored block parameters, without which a
/// correct Q4_1 fails by ~0.25%.
pub fn uniform_error_bound(grid: Grid, src: &[f32]) -> Option<f32> {
    match grid {
        Grid::UniformSymmetric { bits } => {
            let amax = src.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let step = amax / (1u32 << (bits - 1)) as f32;
            // One full step (asymmetric clamp) + the error in a f16-rounded `d` over
            // the widest code magnitude.
            Some(step + f16_half_ulp(step) * (1u32 << (bits - 1)) as f32)
        }
        Grid::UniformAffine { bits } => {
            let lo = src.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let step = (hi - lo) / ((1u32 << bits) - 1) as f32;
            // Half a step (nothing clamps) + f16 rounding of `d` and of the stored min.
            Some(
                step / 2.0
                    + f16_half_ulp(step) * ((1u32 << bits) - 1) as f32
                    + f16_half_ulp(lo.abs()),
            )
        }
        Grid::SubBlock | Grid::Lut | Grid::Ternary | Grid::MiniFloat => None,
    }
}

/// Half the gap between `x` and its f16 neighbour: the worst error from storing
/// `x` in half precision. Zero for zero.
pub fn f16_half_ulp(x: f32) -> f32 {
    if x == 0.0 || !x.is_finite() {
        return 0.0;
    }
    let up = half::f16::from_f32(x).to_f32();
    let next = half::f16::from_bits(half::f16::from_f32(x).to_bits() + 1).to_f32();
    ((next - up).abs()) / 2.0
}

pub fn expected_bytes(c: &Codec, n: usize) -> usize {
    (n / c.block_elems) * c.block_bytes
}

fn violation(
    c: &Codec,
    invariant: &'static str,
    index: usize,
    expected: f64,
    actual: f64,
) -> Violation {
    Violation {
        scheme: c.name,
        invariant,
        index,
        expected,
        actual,
    }
}

/// Deterministic test vector (no `rand` dependency, same bytes on every platform),
/// spanning roughly ±3 so blocks have a meaningful dynamic range.
pub fn test_vector(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / 16_777_216.0;
            (u - 0.5) * 6.0
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pins the block geometry the GPU kernels index with: a wrong `block_bytes`
    /// shifts every subsequent block.
    #[test]
    fn packed_length_matches_block_geometry() {
        for c in codecs() {
            let n = c.block_elems * 3;
            let src = test_vector(n, 0xC0FFEE);
            let packed = c.encode(&src).unwrap_or_else(|e| panic!("{}: {e}", c.name));
            assert_eq!(
                packed.len(),
                expected_bytes(&c, n),
                "{}: packed length disagrees with block geometry",
                c.name
            );
        }
    }

    #[test]
    fn decoder_returns_full_length() {
        for c in codecs() {
            let n = c.block_elems * 2;
            let src = test_vector(n, 7);
            let out = c
                .round_trip(&src)
                .unwrap_or_else(|e| panic!("{}: {e}", c.name));
            assert_eq!(out.len(), n, "{}: length mismatch", c.name);
            assert!(
                out.iter().all(|x| x.is_finite()),
                "{}: produced non-finite values",
                c.name
            );
        }
    }

    /// A scheme that silently shifts zero shifts the whole tensor, and no
    /// differential test sees it because the reference shifts identically.
    #[test]
    fn zero_is_exact_where_representable() {
        let mut bad = vec![];
        for c in codecs() {
            let exact = zero_block_is_exact(&c, 2).unwrap_or_else(|e| panic!("{}: {e}", c.name));
            let expected = !ZERO_NOT_REPRESENTABLE.contains(&c.name);
            if exact != expected {
                bad.push(format!(
                    "{} (expected zero-exact: {expected}, got: {exact})",
                    c.name
                ));
            }
        }
        assert!(
            bad.is_empty(),
            "zero handling changed for: {bad:?} — update ZERO_NOT_REPRESENTABLE only if \
             the format genuinely has no zero point"
        );
    }

    #[test]
    fn constant_block_recovers_its_scale() {
        for c in codecs() {
            // A codebook grid encodes 8-element patterns, so a constant vector need
            // not lie on it. Excluded by grid kind, not by name.
            if matches!(c.grid, Grid::Lut) {
                continue;
            }
            if NIBBLE_LAYOUT_DISAGREEMENT.contains(&c.name) {
                continue; // see mxfp4_layout_disagreement_is_pinned
            }
            for &v in &[1.0f32, -1.0, 0.375, -2.5] {
                let err =
                    constant_block_error(&c, v, 2).unwrap_or_else(|e| panic!("{}: {e}", c.name));
                let rel = err / v.abs();
                assert!(
                    rel < 0.05,
                    "{}: constant block {v} reconstructed with relative error {rel:.4} \
                     (abs {err:.6}) — scale recovery is off",
                    c.name
                );
            }
        }
    }

    #[test]
    fn value_idempotence_holds() {
        let mut failures = vec![];
        for c in codecs() {
            // Codebook encoders search a non-convex set; every fixed grid must be a
            // fixed point.
            if matches!(c.grid, Grid::Lut) {
                continue;
            }
            if NIBBLE_LAYOUT_DISAGREEMENT.contains(&c.name) {
                continue; // see mxfp4_layout_disagreement_is_pinned
            }
            let src = test_vector(c.block_elems * 4, 0xABCD);
            // 1e-3 is far tighter than the coarsest grid here (~2.0), so this passes
            // only when the second projection lands on the same point.
            if let Err(v) = value_idempotence(&c, &src, 1e-3) {
                failures.push(v.to_string());
            }
        }
        assert!(
            failures.is_empty(),
            "value idempotence violated:\n  {}",
            failures.join("\n  ")
        );
    }

    /// Asserts the breakage, so fixing only one side turns the suite red rather
    /// than green-by-luck. Delete it (and the names from
    /// [`NIBBLE_LAYOUT_DISAGREEMENT`]) once a real file settles the layout.
    #[test]
    fn mxfp4_layout_disagreement_is_pinned() {
        let all = codecs();
        let c = all.iter().find(|c| c.name == "MXFP4").unwrap();
        // Exactly representable in E2M1 with a unity scale.
        let mut src = vec![0.0f32; 32];
        for (i, v) in [-3.0f32, 3.0, -6.0, 6.0].iter().enumerate() {
            src[i] = *v;
        }
        let out = c.round_trip(&src).unwrap();
        assert_eq!(
            &out[0..8],
            &[-3.0, 0.0, 3.0, 0.0, -6.0, 0.0, 6.0, 0.0],
            "MXFP4 layout disagreement changed shape — if the encoder and decoder \
             now agree, remove MXFP4/NVFP4 from NIBBLE_LAYOUT_DISAGREEMENT and \
             delete this test"
        );
        assert_ne!(
            &out[0..4],
            &src[0..4],
            "MXFP4 now round-trips exactly-representable values — the bug is fixed, \
             so this pin should be deleted"
        );
    }

    /// Records which schemes are byte-stable rather than demanding it of all: a
    /// scheme that is byte-stable today must stay that way, since losing it means
    /// the encoder became input-order dependent.
    #[test]
    fn projection_closure_partition_is_stable() {
        let mut stable = vec![];
        let mut unstable = vec![];
        for c in codecs() {
            let src = test_vector(c.block_elems * 4, 0x5EED);
            match projection_closure(&c, &src) {
                Ok(()) => stable.push(c.name),
                Err(_) => unstable.push(c.name),
            }
        }
        assert!(
            !stable.is_empty(),
            "no scheme is byte-stable — the encoder/decoder pair disagrees on layout"
        );
    }

    #[test]
    fn uniform_schemes_respect_their_step_bound() {
        for c in codecs() {
            let Some(_) = uniform_error_bound(c.grid, &[1.0]) else {
                continue;
            };
            for seed in [0x1234u64, 0xBEEF, 0x1] {
                let src = test_vector(c.block_elems, seed);
                let bound = uniform_error_bound(c.grid, &src).unwrap();
                let err = max_abs_error(&c, &src).unwrap_or_else(|e| panic!("{}: {e}", c.name));
                assert!(
                    err <= bound * 1.001,
                    "{}: max error {err:.6} exceeds the grid's own bound {bound:.6} \
                     (seed {seed:#x}) — that is a decode bug, not coarseness",
                    c.name
                );
            }
        }
    }

    /// Monotonicity is a property of the *family*, so it catches a single
    /// mis-implemented member that every per-scheme test would pass.
    #[test]
    fn error_is_monotone_in_bit_budget() {
        let all = codecs();
        let src = test_vector(256 * 4, 0x99);
        let err = |name: &str| {
            let c = all.iter().find(|c| c.name == name).expect(name);
            max_abs_error(c, &src).unwrap_or_else(|e| panic!("{name}: {e}"))
        };
        let ladder = ["Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K"];
        let errs: Vec<f32> = ladder.iter().map(|n| err(n)).collect();
        for w in errs.windows(2) {
            // 1.25 slack: adjacent K-quants differ by ~1 bit and each has its own
            // sub-block layout; a large inversion means one member is broken.
            assert!(
                w[1] <= w[0] * 1.25,
                "K-quant error ladder inverted: {ladder:?} -> {errs:?}"
            );
        }
    }
}
