// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! GPU dispatch table — **shape-keyed** wgpu matmul overrides persisted by
//! [`save_overrides`] / [`load_overrides`]. The key carries a shape bucket because
//! a GEMM at `m=1` (decode) and at `m=4096` (prefill) want different physical
//! schedules.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

// ── Keys ────────────────────────────────────────────────────────────────────

/// A GPU architecture. Free-form rather than an enum: new silicon adds a table
/// row, not a variant every backend matches on.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GpuArch(pub String);

impl GpuArch {
    /// Adapter strings differ per backend as much as per chip, so both go in the key.
    pub fn wgpu(backend: &str, adapter: &str) -> Self {
        // The cache format is tab-separated: only tabs and newlines need removing.
        let clean: String = adapter
            .chars()
            .map(|c| if c == '\t' || c == '\n' { ' ' } else { c })
            .collect();
        Self(format!("wgpu-{backend}-{}", clean.trim()))
    }
    pub fn unknown() -> Self {
        Self("unknown".to_string())
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// A coarse bucket over the problem *shape* — one `floor(log2)` band per axis, not
/// `floor(log2(m·k·n))`: total work is invariant to aspect ratio, so a single
/// product put a decode GEMV, a tall-skinny GEMM, a squarish one and a vector in one
/// bucket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ShapeBucket(pub [u8; BUCKET_AXES]);

/// Axes a bucket discriminates on: `(m, k, n)`.
pub const BUCKET_AXES: usize = 3;

pub const MAX_BUCKET: u8 = 40;

impl ShapeBucket {
    /// `floor(log2(x))` for one axis, clamped to [`MAX_BUCKET`]; `0` and `1` both
    /// land in band 0, so a size-1 axis keeps its own band by construction.
    pub fn band(x: u64) -> u8 {
        if x == 0 {
            return 0;
        }
        (63 - x.leading_zeros() as u8).min(MAX_BUCKET)
    }

    /// Bucket from per-axis sizes, most significant axis first.
    pub fn of_axes(axes: [u64; BUCKET_AXES]) -> Self {
        Self([
            Self::band(axes[0]),
            Self::band(axes[1]),
            Self::band(axes[2]),
        ])
    }

    /// Stable text form for the persisted cache: `band.band.band`.
    pub fn encode(&self) -> String {
        format!("{}.{}.{}", self.0[0], self.0[1], self.0[2])
    }

    /// Returns `None` for a v1 cache's single-number bucket and for a v2 row's op
    /// column, so an older cache degrades to the defaults instead of being misread
    /// as a band triple.
    pub fn decode(s: &str) -> Option<Self> {
        let mut it = s.split('.');
        let a = it.next()?.parse().ok()?;
        let b = it.next()?.parse().ok()?;
        let c = it.next()?.parse().ok()?;
        if it.next().is_some() {
            return None;
        }
        Some(Self([a, b, c]))
    }
}

// ── Values ──────────────────────────────────────────────────────────────────

/// Mirrors `mahbot_rlx_wgpu::backend::MatmulCompute`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WgpuMatmul {
    F32,
    F16,
    Coop16,
    CoopF32,
    CoopF16Vk,
}

impl WgpuMatmul {
    /// Stable text form for the persisted tuning cache.
    pub fn encode(&self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Coop16 => "coop16",
            Self::CoopF32 => "coop_f32",
            Self::CoopF16Vk => "coop_f16_vk",
        }
    }

    /// Unknown text is `None` rather than a panic: a cache from a newer build
    /// must not break an older one.
    pub fn decode(s: &str) -> Option<Self> {
        Some(match s {
            "f32" => Self::F32,
            "f16" => Self::F16,
            "coop16" => Self::Coop16,
            "coop_f32" => Self::CoopF32,
            "coop_f16_vk" => Self::CoopF16Vk,
            _ => return None,
        })
    }
}

// ── Runtime override table ──────────────────────────────────────────────────

/// A measured override plus the evidence behind it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverrideRecord {
    pub choice: WgpuMatmul,
    /// Measured speedup over the default on the tuned shape; `None` for an
    /// override installed without timing evidence (a hand-pinned cache row).
    pub speedup: Option<f32>,
    /// Held-out shapes in the same bucket that confirmed the winner; `0` means it
    /// was never checked outside the shape it was tuned on.
    pub holdouts: u16,
}

impl OverrideRecord {
    pub fn bare(choice: WgpuMatmul) -> Self {
        Self {
            choice,
            speedup: None,
            holdouts: 0,
        }
    }
}

/// Overrides keyed by arch then bucket, so a lookup borrows the arch instead of
/// cloning it.
type Table = Mutex<BTreeMap<GpuArch, BTreeMap<ShapeBucket, OverrideRecord>>>;

fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Record a measured winner for `(arch, bucket)`.
pub fn set_override(arch: &GpuArch, bucket: ShapeBucket, choice: WgpuMatmul) {
    set_override_measured(arch, bucket, OverrideRecord::bare(choice));
}

pub fn set_override_measured(arch: &GpuArch, bucket: ShapeBucket, record: OverrideRecord) {
    table()
        .lock()
        .expect("gpu dispatch table poisoned")
        .entry(arch.clone())
        .or_default()
        .insert(bucket, record);
}

/// The measured override for `(arch, bucket)`, or `None` for the default routing.
pub fn resolve(arch: &GpuArch, bucket: ShapeBucket) -> Option<WgpuMatmul> {
    table()
        .lock()
        .expect("gpu dispatch table poisoned")
        .get(arch)?
        .get(&bucket)
        .map(|r| r.choice)
}

pub fn resolve_matmul(arch: &GpuArch, m: usize, k: usize, n: usize) -> Option<WgpuMatmul> {
    resolve(arch, ShapeBucket::of_axes([m as u64, k as u64, n as u64]))
}

pub fn clear_overrides() {
    table().lock().expect("gpu dispatch table poisoned").clear();
}

pub fn overrides() -> Vec<(GpuArch, ShapeBucket, OverrideRecord)> {
    table()
        .lock()
        .expect("gpu dispatch table poisoned")
        .iter()
        .flat_map(|(arch, buckets)| {
            buckets
                .iter()
                .map(move |(bucket, record)| (arch.clone(), *bucket, *record))
        })
        .collect()
}

// ── Persistence ─────────────────────────────────────────────────────────────

/// Serialize the override table to the on-disk tuning-cache format: one
/// `arch\tbucket\tchoice\tspeedup\tholdouts` record per line. The evidence
/// columns are optional trailing fields, so a hand-written 3-column row still applies.
pub fn save_overrides() -> String {
    // v3: the op column is gone (matmul is the only op) and choices are bare. A
    // v2 row's op column fails `ShapeBucket::decode`, so an old file degrades to
    // the defaults instead of landing on the wrong key.
    let mut s = String::from(
        "# rlx gpu dispatch tuning cache v3\n# arch\tbucket\tchoice\tspeedup\tholdouts\n",
    );
    for (arch, bucket, r) in overrides() {
        s.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\n",
            arch.as_str(),
            bucket.encode(),
            r.choice.encode(),
            r.speedup
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "-".into()),
            r.holdouts,
        ));
    }
    s
}

/// Unparseable and illegal records are skipped, not fatal: a stale cache from an
/// older build must degrade to the defaults rather than take the process down.
pub fn load_overrides(text: &str) -> LoadReport {
    let mut report = LoadReport::default();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut f = line.split('\t');
        let (Some(arch), Some(bucket), Some(choice)) = (f.next(), f.next(), f.next()) else {
            report.skipped += 1;
            continue;
        };
        let (Some(bucket), Some(choice)) =
            (ShapeBucket::decode(bucket), WgpuMatmul::decode(choice))
        else {
            report.skipped += 1;
            continue;
        };
        // Optional evidence columns; absent or unparseable means "no evidence
        // recorded", which is not the same as "zero speedup".
        let speedup = f.next().and_then(|v| v.parse::<f32>().ok());
        let holdouts = f.next().and_then(|v| v.parse::<u16>().ok()).unwrap_or(0);
        set_override_measured(
            &GpuArch(arch.to_string()),
            bucket,
            OverrideRecord {
                choice,
                speedup,
                holdouts,
            },
        );
        report.applied += 1;
    }
    report
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LoadReport {
    pub applied: usize,
    pub skipped: usize,
}

/// Serialize tests that read or mutate the process-global override table.
#[cfg(test)]
pub(crate) fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clean(f: impl FnOnce()) {
        let _g = test_lock();
        clear_overrides();
        f();
        clear_overrides();
    }

    fn arch() -> GpuArch {
        GpuArch::wgpu("Metal", "Apple M4 Pro")
    }

    fn other() -> GpuArch {
        GpuArch::wgpu("Vulkan", "Apple M4 Pro")
    }

    fn bucket(m: usize, k: usize, n: usize) -> ShapeBucket {
        ShapeBucket::of_axes([m as u64, k as u64, n as u64])
    }

    #[test]
    fn bands_are_floor_log2_per_axis_and_separate_aspect_ratios() {
        for (x, band) in [
            (0, 0),
            (1, 0),
            (2, 1),
            (1023, 9),
            (1024, 10),
            (u64::MAX, MAX_BUCKET),
        ] {
            assert_eq!(ShapeBucket::band(x), band, "band({x})");
        }
        assert_eq!(bucket(1, 4096, 4096), ShapeBucket([0, 12, 12]));

        let (decode, prefill) = (bucket(1, 4096, 4096), bucket(4096, 4096, 4096));
        assert_ne!(decode, prefill);
        assert!(prefill > decode);

        // Equal work, opposite aspect ratios: all four shared bucket 24 under the old
        // single-number key, so a tuner's winner spread across all four.
        let shapes = [
            (1usize, 4096usize, 4096usize),
            (4096, 4096, 1),
            (64, 4096, 64),
            (1 << 24, 1, 1),
        ];
        let mut seen: Vec<ShapeBucket> = Vec::new();
        for (m, k, n) in shapes {
            let b = bucket(m, k, n);
            let work = (m as u64).saturating_mul(k as u64).saturating_mul(n as u64);
            assert_eq!(work, 1u64 << 24, "equal work by construction");
            assert!(!seen.contains(&b), "{m}x{k}x{n} still collides");
            seen.push(b);
        }
    }

    #[test]
    fn override_wins_over_default_for_its_key_only() {
        clean(|| {
            let w = bucket(1, 1, 1 << 12);
            assert_eq!(w, ShapeBucket([0, 0, 12]));
            set_override(&arch(), w, WgpuMatmul::F32);
            assert_eq!(
                resolve_matmul(&arch(), 1, 1, 1 << 12),
                Some(WgpuMatmul::F32)
            );
            assert_eq!(resolve_matmul(&arch(), 1, 1, 1 << 13), None);
            assert_eq!(resolve_matmul(&other(), 1, 1, 1 << 12), None);

            let (below, at) = ((1, 1024, 1023), (1, 1024, 1024));
            assert_ne!(bucket(below.0, below.1, below.2), bucket(at.0, at.1, at.2));
            set_override(&arch(), bucket(at.0, at.1, at.2), WgpuMatmul::CoopF32);
            assert_eq!(
                resolve_matmul(&arch(), at.0, at.1, at.2),
                Some(WgpuMatmul::CoopF32)
            );
            assert_eq!(
                resolve_matmul(&arch(), below.0, below.1, below.2),
                None,
                "one element below the band edge keeps it"
            );
        });
    }

    #[test]
    fn save_load_round_trips_the_table_and_its_evidence() {
        // wgpu adapter names are vendor strings; a tab would split a cache record.
        let tabbed = GpuArch::wgpu("Metal", "Apple\tM4 Pro");
        assert!(!tabbed.as_str().contains('\t'));
        clean(|| {
            let w1 = bucket(1, 1, 1 << 12);
            let w2 = bucket(1, 1, 1 << 20);
            let rec = OverrideRecord {
                choice: WgpuMatmul::F32,
                speedup: Some(1.97),
                holdouts: 2,
            };
            set_override_measured(&arch(), w1, rec);
            set_override(&other(), w2, WgpuMatmul::Coop16);
            let text = save_overrides();
            clear_overrides();
            assert_eq!(resolve_matmul(&other(), 1, 1, 1 << 20), None);
            let r = load_overrides(&text);
            assert_eq!((r.applied, r.skipped), (2, 0));
            assert_eq!(resolve(&arch(), w1), Some(WgpuMatmul::F32));
            assert_eq!(resolve(&other(), w2), Some(WgpuMatmul::Coop16));
            let back = overrides()
                .into_iter()
                .find(|(a, b, _)| a == &arch() && *b == w1)
                .unwrap()
                .2;
            assert_eq!(back.holdouts, 2);
            assert!((back.speedup.unwrap() - 1.97).abs() < 1e-3);

            // A 3-column row (hand-written, or from a build predating the evidence
            // columns) still loads; evidence is simply absent.
            clear_overrides();
            let short = "wgpu-Metal-Apple M4 Pro\t0.0.12\tf32\n";
            assert_eq!(load_overrides(short).applied, 1);
            let rec = overrides()[0].2;
            assert_eq!((rec.speedup, rec.holdouts), (None, 0));
            assert_eq!(rec.choice, WgpuMatmul::F32);
        });
    }

    #[test]
    fn stale_and_v2_cache_records_are_skipped_not_fatal() {
        assert_eq!(ShapeBucket::decode("24"), None);
        assert_eq!(
            ShapeBucket::decode("0.12.12"),
            Some(ShapeBucket([0, 12, 12]))
        );
        assert_eq!(ShapeBucket::decode("0.12.12.5"), None);
        clean(|| {
            let v2 = "# rlx gpu dispatch tuning cache v2\n\
                      # arch\top\tbucket\tchoice\tspeedup\tholdouts\n\
                      wgpu-Metal-Apple M4 Pro\tmatmul\t0.0.12\twgpu_matmul:f32\t3.4728\t2\n";
            let r = load_overrides(v2);
            assert_eq!((r.applied, r.skipped), (0, 1), "a v2 record must not apply");
            assert_eq!(resolve_matmul(&arch(), 1, 1, 1 << 12), None);

            let text = "# header\n\
                        wgpu-Metal-Apple M4 Pro\t0.0.13\tf32\n\
                        wgpu-Metal-Apple M4 Pro\t0.0.14\tmatmul_from_the_future\n\
                        wgpu-Metal-Apple M4 Pro\tnot_a_number\tf32\n\
                        truncated\n\
                        wgpu-Metal-Apple M4 Pro\t0.0.15\tmatmul_tiled:64x64x15_t4x4_b16x16\n";
            let r = load_overrides(text);
            assert_eq!((r.applied, r.skipped), (1, 4));
            assert_eq!(
                resolve_matmul(&arch(), 1, 1, 1 << 13),
                Some(WgpuMatmul::F32)
            );
            assert_eq!(resolve_matmul(&arch(), 1, 1, 1 << 14), None);
        });
    }
}
