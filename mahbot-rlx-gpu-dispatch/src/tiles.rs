// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Tile shape as a **compile parameter**, with the legality rules in one place.
//!
//! The kernel body indexes its shared-memory staging tiles with expressions only
//! well-formed for certain `(BM, BN, BK, TM, TN, block-dim)` combinations — a bad
//! tile does not fail to compile, it silently reads out of bounds, which is what
//! [`TileParams::validate`] gates on the host before any source is generated.

use std::fmt;

/// A physical tile schedule for the shared `matmul` kernel: `bm`×`bn` block tile
/// of C, `bk` inner-K staging depth, `tm`×`tn` register micro-tile per thread,
/// `bdx`×`bdy` thread-block dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileParams {
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    pub tm: u32,
    pub tn: u32,
    pub bdx: u32,
    pub bdy: u32,
}

/// Why a candidate tile was rejected; each variant names the kernel invariant it
/// violates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TileError {
    /// Carried as a rendered string so this crate stays dependency-free.
    UnsoundSchedule(String),
    Zero(&'static str),
    /// A product of tile fields overflows `u32`.
    Overflow {
        which: &'static str,
    },
    TooManyThreads {
        threads: u32,
        max: u32,
    },
    /// `bm != bdy * tm` (or `bn != bdx * tn`): the epilogue would leave rows or
    /// columns of C unwritten — a wrong result, not a crash.
    TileCoverage {
        which: &'static str,
        block: u32,
        threads: u32,
        micro: u32,
    },
    /// The staging tile does not divide across the thread block, so the loader's
    /// `A_PER_THREAD`/`B_PER_THREAD` truncates and leaves the tile partly uninitialized.
    StagingNotDivisible {
        which: &'static str,
        elems: u32,
        threads: u32,
    },
    /// The float4 loader needs the tile to divide into `4 * THREADS` chunks.
    VectorNotDivisible {
        which: &'static str,
        elems: u32,
        threads: u32,
    },
    /// `bk % 4 != 0` or `bn % 4 != 0`: the float4 loaders' `BK/4` / `BN/4`
    /// chunking and the tile-origin alignment both need it.
    NotFloat4Aligned {
        which: &'static str,
        value: u32,
    },
    SharedMemory {
        bytes: u32,
        max: u32,
    },
    /// `tm * tn` accumulators per thread past the ceiling where the compiler
    /// spills the accumulator to local memory.
    AccumulatorPressure {
        regs: u32,
        max: u32,
    },
    /// The block's estimated register demand overruns the register file, so the
    /// driver would refuse the launch.
    RegisterFile {
        needed: u32,
        max: u32,
    },
}

impl fmt::Display for TileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsoundSchedule(why) => write!(f, "tile's schedule does not verify: {why}"),
            Self::Zero(w) => write!(f, "{w} must be non-zero"),
            Self::Overflow { which } => write!(f, "{which} overflows u32"),
            Self::TooManyThreads { threads, max } => {
                write!(f, "{threads} threads/block exceeds the {max} ceiling")
            }
            Self::TileCoverage {
                which,
                block,
                threads,
                micro,
            } => write!(
                f,
                "B{which} ({block}) != block-dim ({threads}) * T{which} ({micro}); \
                 the register micro-tiles would not cover the block tile of C"
            ),
            Self::StagingNotDivisible {
                which,
                elems,
                threads,
            } => write!(
                f,
                "{which} staging tile of {elems} elements does not divide across \
                 {threads} threads; part of the shared tile would stay uninitialized"
            ),
            Self::VectorNotDivisible {
                which,
                elems,
                threads,
            } => write!(
                f,
                "{which} staging tile of {elems} elements does not divide into \
                 float4 chunks across {threads} threads (need a multiple of {})",
                threads.saturating_mul(4)
            ),
            Self::NotFloat4Aligned { which, value } => write!(
                f,
                "{which} = {value} is not a multiple of 4; the float4 tile loaders \
                 chunk by {which}/4 and rely on it for tile-origin alignment"
            ),
            Self::SharedMemory { bytes, max } => {
                write!(
                    f,
                    "staging tiles need {bytes} B of shared memory (max {max})"
                )
            }
            Self::AccumulatorPressure { regs, max } => write!(
                f,
                "TM*TN = {regs} accumulator registers per thread exceeds {max}; \
                 the accumulator would spill to local memory"
            ),
            Self::RegisterFile { needed, max } => write!(
                f,
                "the block needs an estimated {needed} registers but the per-block \
                 register file holds {max}; the launch would be refused"
            ),
        }
    }
}

impl std::error::Error for TileError {}

pub const MAX_THREADS_PER_BLOCK: u32 = 1024;
/// 48 KiB is the portable *static* shared-memory limit; a graphics API can allow
/// more only via opt-in dynamic smem.
pub const MAX_SHARED_BYTES: u32 = 48 * 1024;
/// 64 = an 8×8 micro-tile, already at the edge of what fits alongside the loader's
/// live values in a 255-register budget at useful occupancy.
pub const MAX_ACCUM_REGS: u32 = 64;

/// Per-block register file, in 32-bit registers. 64 K on every arch the tree targets.
pub const REGISTER_FILE: u32 = 65_536;

/// Registers a thread needs beyond the ones the tile algebra accounts for:
/// staging-loader temporaries, the `float4` shuffles, loop induction, and the
/// global-address arithmetic live across a block barrier.
///
/// Measured, not derived: `128×128×32, TM=TN=4, 32×32` passes every other rule and
/// still dies at launch, and 44 is the smallest round value that rejects it while
/// admitting every tile observed to launch. A cheap pre-filter — the driver has
/// the exact answer.
pub const SCHEDULING_REG_OVERHEAD: u32 = 44;

impl TileParams {
    /// The historical hardcoded schedule, kept exact so the default path
    /// generates byte-identical source.
    pub const DEFAULT_MATMUL: Self = Self {
        bm: 64,
        bn: 64,
        bk: 16,
        tm: 4,
        tn: 4,
        bdx: 16,
        bdy: 16,
    };

    pub const fn threads(&self) -> u32 {
        self.bdx.saturating_mul(self.bdy)
    }

    /// Static shared memory the two staging tiles occupy, in bytes.
    pub const fn shared_bytes(&self) -> u32 {
        self.bm
            .saturating_mul(self.bk)
            .saturating_add(self.bk.saturating_mul(self.bn))
            .saturating_mul(4)
    }

    /// Every invariant the kernel body relies on; an `Err` names the violated one.
    pub fn validate(&self) -> Result<(), TileError> {
        for (name, v) in [
            ("bm", self.bm),
            ("bn", self.bn),
            ("bk", self.bk),
            ("tm", self.tm),
            ("tn", self.tn),
            ("bdx", self.bdx),
            ("bdy", self.bdy),
        ] {
            if v == 0 {
                return Err(TileError::Zero(name));
            }
        }

        let threads = self
            .bdx
            .checked_mul(self.bdy)
            .ok_or(TileError::Overflow { which: "bdx * bdy" })?;
        if threads > MAX_THREADS_PER_BLOCK {
            return Err(TileError::TooManyThreads {
                threads,
                max: MAX_THREADS_PER_BLOCK,
            });
        }

        // The epilogue writes C at `row0 = blockIdx.y*BM + ty*TM`.
        if self.bdy.checked_mul(self.tm) != Some(self.bm) {
            return Err(TileError::TileCoverage {
                which: "M",
                block: self.bm,
                threads: self.bdy,
                micro: self.tm,
            });
        }
        if self.bdx.checked_mul(self.tn) != Some(self.bn) {
            return Err(TileError::TileCoverage {
                which: "N",
                block: self.bn,
                threads: self.bdx,
                micro: self.tn,
            });
        }

        if !self.bk.is_multiple_of(4) {
            return Err(TileError::NotFloat4Aligned {
                which: "bk",
                value: self.bk,
            });
        }
        if !self.bn.is_multiple_of(4) {
            return Err(TileError::NotFloat4Aligned {
                which: "bn",
                value: self.bn,
            });
        }

        let a_elems = self
            .bm
            .checked_mul(self.bk)
            .ok_or(TileError::Overflow { which: "bm * bk" })?;
        let b_elems = self
            .bk
            .checked_mul(self.bn)
            .ok_or(TileError::Overflow { which: "bk * bn" })?;
        if !a_elems.is_multiple_of(threads) {
            return Err(TileError::StagingNotDivisible {
                which: "A",
                elems: a_elems,
                threads,
            });
        }
        if !b_elems.is_multiple_of(threads) {
            return Err(TileError::StagingNotDivisible {
                which: "B",
                elems: b_elems,
                threads,
            });
        }

        // `threads <= MAX_THREADS_PER_BLOCK`, so the chunk size cannot overflow.
        let chunk = threads * 4;
        if !a_elems.is_multiple_of(chunk) {
            return Err(TileError::VectorNotDivisible {
                which: "A",
                elems: a_elems,
                threads,
            });
        }
        if !b_elems.is_multiple_of(chunk) {
            return Err(TileError::VectorNotDivisible {
                which: "B",
                elems: b_elems,
                threads,
            });
        }

        let smem = self.shared_bytes();
        if smem > MAX_SHARED_BYTES {
            return Err(TileError::SharedMemory {
                bytes: smem,
                max: MAX_SHARED_BYTES,
            });
        }

        let regs = self
            .tm
            .checked_mul(self.tn)
            .ok_or(TileError::Overflow { which: "tm * tn" })?;
        if regs > MAX_ACCUM_REGS {
            return Err(TileError::AccumulatorPressure {
                regs,
                max: MAX_ACCUM_REGS,
            });
        }

        let needed = threads.saturating_mul(self.per_thread_regs());
        if needed > REGISTER_FILE {
            return Err(TileError::RegisterFile {
                needed,
                max: REGISTER_FILE,
            });
        }

        Ok(())
    }

    /// Estimated 32-bit registers one thread needs: the `TM×TN` accumulator, the
    /// `TM + TN` operands, and [`SCHEDULING_REG_OVERHEAD`].
    pub const fn per_thread_regs(&self) -> u32 {
        self.tm
            .saturating_mul(self.tn)
            .saturating_add(self.tm)
            .saturating_add(self.tn)
            .saturating_add(SCHEDULING_REG_OVERHEAD)
    }

    /// The `#define` prelude that pins this tile. Empty for the default tile: the
    /// source's own `#ifndef` defaults already are these values, so its text (and
    /// hence its JIT cache slot) is unchanged.
    pub fn defines(&self) -> String {
        if *self == Self::DEFAULT_MATMUL {
            return String::new();
        }
        format!(
            "#define BM {}\n#define BN {}\n#define BK {}\n\
             #define TM {}\n#define TN {}\n\
             #define BLOCK_DIM_X {}\n#define BLOCK_DIM_Y {}\n",
            self.bm, self.bn, self.bk, self.tm, self.tn, self.bdx, self.bdy
        )
    }

    /// Stable label for cache keys, dumps and tuning records.
    pub fn label(&self) -> String {
        format!(
            "{}x{}x{}_t{}x{}_b{}x{}",
            self.bm, self.bn, self.bk, self.tm, self.tn, self.bdx, self.bdy
        )
    }
}

impl Default for TileParams {
    fn default() -> Self {
        Self::DEFAULT_MATMUL
    }
}

/// The tile candidates the tuner may try, cheapest-to-widest — the square
/// `bm == bn`, `tm == tn`, `bdx == bdy` slice, where the float4 staging divides
/// evenly on both operands. Every entry is `validate`-clean (a test asserts it).
pub const MATMUL_TILE_CANDIDATES: &[TileParams] = &[
    // 32×32 block, 64 threads: small-M decode shapes.
    TileParams {
        bm: 32,
        bn: 32,
        bk: 16,
        tm: 4,
        tn: 4,
        bdx: 8,
        bdy: 8,
    },
    // Same output tile, twice the staging depth: fewer K iterations.
    TileParams {
        bm: 32,
        bn: 32,
        bk: 32,
        tm: 2,
        tn: 2,
        bdx: 16,
        bdy: 16,
    },
    TileParams::DEFAULT_MATMUL,
    // The default's output tile at 16 KiB smem.
    TileParams {
        bm: 64,
        bn: 64,
        bk: 32,
        tm: 4,
        tn: 4,
        bdx: 16,
        bdy: 16,
    },
    // Big-GEMM prefill shapes; 8×8 accumulators, 8 KiB smem.
    TileParams {
        bm: 128,
        bn: 128,
        bk: 8,
        tm: 8,
        tn: 8,
        bdx: 16,
        bdy: 16,
    },
    // The widest tile that still launches; its 1024-thread variant is not here.
    TileParams {
        bm: 128,
        bn: 128,
        bk: 16,
        tm: 8,
        tn: 8,
        bdx: 16,
        bdy: 16,
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    fn t(bm: u32, bn: u32, bk: u32, tm: u32, tn: u32, bdx: u32, bdy: u32) -> TileParams {
        TileParams {
            bm,
            bn,
            bk,
            tm,
            tn,
            bdx,
            bdy,
        }
    }

    #[test]
    fn every_candidate_is_legal_and_the_default_emits_no_defines() {
        for tile in MATMUL_TILE_CANDIDATES {
            assert_eq!(tile.validate(), Ok(()), "illegal candidate {tile:?}");
        }
        assert!(TileParams::DEFAULT_MATMUL.defines().is_empty());
    }

    #[test]
    fn validate_rejects_each_kernel_invariant() {
        type Check = fn(&TileError) -> bool;
        let coverage: Check = |e| matches!(e, TileError::TileCoverage { which: "M", .. });
        let staging: Check = |e| matches!(e, TileError::StagingNotDivisible { which: "A", .. });
        let aligned: Check = |e| matches!(e, TileError::NotFloat4Aligned { which: "bk", .. });
        let smem: Check = |e| matches!(e, TileError::SharedMemory { .. });
        let accum: Check = |e| matches!(e, TileError::AccumulatorPressure { regs: 256, .. });
        let threads: Check = |e| matches!(e, TileError::TooManyThreads { threads: 4096, .. });
        let zero: Check = |e| matches!(e, TileError::Zero("bm"));
        let cases: [(TileParams, Check); 7] = [
            (
                TileParams {
                    bm: 0,
                    ..TileParams::DEFAULT_MATMUL
                },
                zero,
            ),
            (
                TileParams {
                    tm: 2,
                    ..TileParams::DEFAULT_MATMUL
                },
                coverage,
            ),
            (t(8, 8, 4, 1, 1, 8, 8), staging),
            (
                TileParams {
                    bk: 15,
                    ..TileParams::DEFAULT_MATMUL
                },
                aligned,
            ),
            (t(256, 256, 64, 8, 8, 32, 32), smem),
            (t(256, 256, 4, 16, 16, 16, 16), accum),
            (t(64, 64, 16, 1, 1, 64, 64), threads),
        ];
        for (tile, rejected_as) in cases {
            let err = tile.validate().expect_err("must be rejected");
            assert!(
                rejected_as(&err),
                "{tile:?} rejected for the wrong reason: {err:?}"
            );
        }
    }

    #[test]
    fn huge_fields_are_rejected_instead_of_overflowing() {
        let huge = t(
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
        );
        assert!(matches!(
            huge.validate(),
            Err(TileError::Overflow { which: "bdx * bdy" })
        ));
        // Passes every earlier rule, then overflows `bm * bk`.
        let staging = t(4_096_000_000, 4, 16, 4_000_000, 4, 1, 1024);
        assert!(matches!(
            staging.validate(),
            Err(TileError::Overflow { which: "bm * bk" })
        ));
        // `threads()`/`shared_bytes()` saturate rather than wrap or panic.
        assert_eq!(huge.threads(), u32::MAX);
        assert_eq!(huge.shared_bytes(), u32::MAX);
        // Display must not overflow on a hand-constructed error either.
        let shown = TileError::VectorNotDivisible {
            which: "A",
            elems: 0,
            threads: u32::MAX,
        }
        .to_string();
        assert!(shown.contains(&u32::MAX.to_string()));
    }

    /// Regression for a real launch failure: this tile satisfies every shape rule —
    /// the algebra is exact, staging is 32 KiB of the 48 KiB budget, accumulators
    /// are 16 of 64 — and the launch was still refused, because 1024 threads × its
    /// real register count overruns the 64 K register file. The register rule must
    /// catch that without rejecting the widest tile observed to launch.
    #[test]
    fn register_rule_rejects_the_1024_thread_tile_and_admits_the_widest_launchable() {
        let observed_failure = t(128, 128, 32, 4, 4, 32, 32);
        assert_eq!(observed_failure.threads(), 1024);
        assert!(observed_failure.shared_bytes() <= MAX_SHARED_BYTES);
        assert!(observed_failure.tm * observed_failure.tn <= MAX_ACCUM_REGS);
        assert_eq!(
            observed_failure.bm,
            observed_failure.bdy * observed_failure.tm
        );
        assert!(matches!(
            observed_failure.validate(),
            Err(TileError::RegisterFile { .. })
        ));
        assert!(!MATMUL_TILE_CANDIDATES.contains(&observed_failure));

        let widest = t(128, 128, 16, 8, 8, 16, 16);
        assert_eq!(widest.validate(), Ok(()));
        assert!(widest.threads() * widest.per_thread_regs() <= REGISTER_FILE);
    }
}
