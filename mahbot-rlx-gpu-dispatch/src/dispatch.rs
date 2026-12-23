// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! GPU dispatch table — **shape-keyed** kernel-variant selection, in three layers
//! of increasing authority: [`default_choice`] (bit-for-bit the historical routing),
//! measured overrides persisted by [`save_overrides`] / [`load_overrides`], and
//! env-forced overrides. The key carries a shape bucket because a GEMM at `m=1`
//! (decode) and at `m=4096` (prefill) want different physical schedules.

use crate::tiles::TileParams;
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GpuOp {
    Matmul,
    Attention,
}

impl GpuOp {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Matmul => "matmul",
            Self::Attention => "attention",
        }
    }
}

/// A coarse bucket over the problem *shape* — one `floor(log2)` band per axis, not
/// `floor(log2(m·k·n))`: total work is invariant to aspect ratio, so a single
/// product put a decode GEMV, a tall-skinny GEMM, a squarish one and a vector in one
/// bucket. [`default_choice`] still takes the exact [`Workload`], so only measured
/// overrides are bucketed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ShapeBucket(pub [u8; BUCKET_AXES]);

/// Axes a bucket discriminates on; attention uses two and leaves the third zero.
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

    /// Returns `None` for the old single-number form, so a v1 cache degrades to
    /// the defaults instead of being misread as a band triple.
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

/// An exact workload — the raw dimensions, not a bucket, so a default can
/// reproduce a non-power-of-two threshold exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Workload {
    Matmul {
        m: usize,
        k: usize,
        n: usize,
    },
    /// SDPA; the size metric is `batch·heads·seq_q`, the query-row count the
    /// historical WMMA threshold measures. `head_dim` and the mask are
    /// eligibility gates in the backend, not tuning inputs, so they stay out.
    Attention {
        batch: usize,
        heads: usize,
        seq_q: usize,
    },
}

impl Workload {
    pub fn op(&self) -> GpuOp {
        match self {
            Self::Matmul { .. } => GpuOp::Matmul,
            Self::Attention { .. } => GpuOp::Attention,
        }
    }

    pub fn work(&self) -> u64 {
        match self {
            Self::Matmul { m, k, n } => (*m as u64)
                .saturating_mul(*k as u64)
                .saturating_mul(*n as u64),
            Self::Attention {
                batch,
                heads,
                seq_q,
            } => (*batch as u64)
                .saturating_mul(*heads as u64)
                .saturating_mul(*seq_q as u64),
        }
    }

    /// The coarse key an override is stored under. Attention discriminates on
    /// `(batch·heads, seq_q)`, so decode and prefill split at the same row count.
    pub fn bucket(&self) -> ShapeBucket {
        match self {
            Self::Matmul { m, k, n } => ShapeBucket::of_axes([*m as u64, *k as u64, *n as u64]),
            Self::Attention {
                batch,
                heads,
                seq_q,
            } => ShapeBucket::of_axes([
                (*batch as u64).saturating_mul(*heads as u64),
                *seq_q as u64,
                0,
            ]),
        }
    }

    pub fn key(&self, arch: &GpuArch) -> DispatchKey {
        DispatchKey {
            arch: arch.clone(),
            op: self.op(),
            bucket: self.bucket(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DispatchKey {
    pub arch: GpuArch,
    pub op: GpuOp,
    pub bucket: ShapeBucket,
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
    Bf16Packed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Choice {
    MatmulTiled(TileParams),
    WgpuMatmul(WgpuMatmul),
    AttentionScalar,
    AttentionRow,
    AttentionWarp,
    AttentionWmma,
}

impl WgpuMatmul {
    fn as_str(&self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Coop16 => "coop16",
            Self::CoopF32 => "coop_f32",
            Self::CoopF16Vk => "coop_f16_vk",
            Self::Bf16Packed => "bf16_packed",
        }
    }
    fn from_str(s: &str) -> Option<Self> {
        Some(match s {
            "f32" => Self::F32,
            "f16" => Self::F16,
            "coop16" => Self::Coop16,
            "coop_f32" => Self::CoopF32,
            "coop_f16_vk" => Self::CoopF16Vk,
            "bf16_packed" => Self::Bf16Packed,
            _ => return None,
        })
    }
}

impl Choice {
    /// The op family this choice belongs to — used to reject an override that
    /// would route an attention shape to a GEMM kernel.
    pub fn op(&self) -> GpuOp {
        match self {
            Self::MatmulTiled(_) | Self::WgpuMatmul(_) => GpuOp::Matmul,
            Self::AttentionScalar
            | Self::AttentionRow
            | Self::AttentionWarp
            | Self::AttentionWmma => GpuOp::Attention,
        }
    }

    /// Stable text form for the persisted tuning cache.
    pub fn encode(&self) -> String {
        match self {
            Self::MatmulTiled(t) => format!("matmul_tiled:{}", t.label()),
            Self::WgpuMatmul(v) => format!("wgpu_matmul:{}", v.as_str()),
            Self::AttentionScalar => "attention_scalar".to_string(),
            Self::AttentionRow => "attention_row".to_string(),
            Self::AttentionWarp => "attention_warp".to_string(),
            Self::AttentionWmma => "attention_wmma".to_string(),
        }
    }

    /// Unknown text is `None` rather than a panic: a cache from a newer build
    /// must not break an older one.
    pub fn decode(s: &str) -> Option<Self> {
        if let Some(label) = s.strip_prefix("matmul_tiled:") {
            let t = decode_tile_label(label)?;
            // A persisted tile from another build could be illegal here.
            t.validate().ok()?;
            return Some(Self::MatmulTiled(t));
        }
        if let Some(v) = s.strip_prefix("wgpu_matmul:") {
            return WgpuMatmul::from_str(v).map(Self::WgpuMatmul);
        }
        match s {
            "attention_scalar" => Some(Self::AttentionScalar),
            "attention_row" => Some(Self::AttentionRow),
            "attention_warp" => Some(Self::AttentionWarp),
            "attention_wmma" => Some(Self::AttentionWmma),
            _ => None,
        }
    }

    pub fn as_wgpu_matmul(&self) -> Option<WgpuMatmul> {
        match self {
            Self::WgpuMatmul(v) => Some(*v),
            _ => None,
        }
    }
}

fn decode_tile_label(s: &str) -> Option<TileParams> {
    let mut parts = s.split('_');
    let dims = parts.next()?;
    let t = parts.next()?.strip_prefix('t')?;
    let b = parts.next()?.strip_prefix('b')?;
    if parts.next().is_some() {
        return None;
    }
    let mut d = dims.split('x');
    let (bm, bn, bk) = (
        d.next()?.parse().ok()?,
        d.next()?.parse().ok()?,
        d.next()?.parse().ok()?,
    );
    if d.next().is_some() {
        return None;
    }
    let mut tt = t.split('x');
    let (tm, tn) = (tt.next()?.parse().ok()?, tt.next()?.parse().ok()?);
    if tt.next().is_some() {
        return None;
    }
    let mut bb = b.split('x');
    let (bdx, bdy) = (bb.next()?.parse().ok()?, bb.next()?.parse().ok()?);
    if bb.next().is_some() {
        return None;
    }
    Some(TileParams {
        bm,
        bn,
        bk,
        tm,
        tn,
        bdx,
        bdy,
    })
}

// ── Compile-time defaults ───────────────────────────────────────────────────

/// The default schedule for a workload, reproducing the hand-written routing
/// **exactly**: the 64×64×16 tile at every GEMM shape, and `attention_warp` below
/// `batch·heads·seq_q = 12288`. `arch` is unused today — every default is
/// arch-independent — but stays so a per-arch default can become a table row.
pub fn default_choice(arch: &GpuArch, workload: &Workload) -> Choice {
    let _ = arch;
    match workload {
        Workload::Matmul { .. } => Choice::MatmulTiled(TileParams::DEFAULT_MATMUL),
        Workload::Attention { .. } => {
            if workload.work() >= ATTENTION_WMMA_MIN_WORK {
                Choice::AttentionWmma
            } else {
                Choice::AttentionWarp
            }
        }
    }
}

/// The historical `batch·heads·seq_q` at which the WMMA entry is taken — exact,
/// not a band edge.
pub const ATTENTION_WMMA_MIN_WORK: u64 = 12_288;

pub const WGPU_MATMUL_VARIANTS: &[WgpuMatmul] = &[
    WgpuMatmul::F32,
    WgpuMatmul::F16,
    WgpuMatmul::Coop16,
    WgpuMatmul::CoopF32,
    WgpuMatmul::CoopF16Vk,
    WgpuMatmul::Bf16Packed,
];

// ── Runtime override table ──────────────────────────────────────────────────

/// A measured override plus the evidence behind it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverrideRecord {
    pub choice: Choice,
    /// Measured speedup over the default on the tuned shape; `None` for an
    /// override installed without timing evidence (a hand-pinned cache row).
    pub speedup: Option<f32>,
    /// Held-out shapes in the same bucket that confirmed the winner; `0` means it
    /// was never checked outside the shape it was tuned on.
    pub holdouts: u16,
}

impl OverrideRecord {
    pub fn bare(choice: Choice) -> Self {
        Self {
            choice,
            speedup: None,
            holdouts: 0,
        }
    }
}

#[derive(Default)]
struct Table {
    overrides: Mutex<BTreeMap<DispatchKey, OverrideRecord>>,
}

fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(Table::default)
}

/// Record a measured winner for `(arch, op, bucket)`; rejected when the choice
/// belongs to another op family or names an illegal tile, so a tuning run that
/// produced garbage cannot install a schedule that reads out of bounds.
pub fn set_override(key: DispatchKey, choice: Choice) -> Result<(), OverrideError> {
    set_override_measured(key, OverrideRecord::bare(choice))
}

pub fn set_override_measured(
    key: DispatchKey,
    record: OverrideRecord,
) -> Result<(), OverrideError> {
    let choice = record.choice;
    if choice.op() != key.op {
        return Err(OverrideError::OpMismatch {
            key_op: key.op,
            choice_op: choice.op(),
        });
    }
    if let Choice::MatmulTiled(t) = choice {
        t.validate()
            .map_err(|e| OverrideError::IllegalTile(e.to_string()))?;
    }
    table()
        .overrides
        .lock()
        .expect("gpu dispatch table poisoned")
        .insert(key, record);
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OverrideError {
    OpMismatch { key_op: GpuOp, choice_op: GpuOp },
    IllegalTile(String),
}

impl std::fmt::Display for OverrideError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OpMismatch { key_op, choice_op } => write!(
                f,
                "override for {} names a {} kernel",
                key_op.as_str(),
                choice_op.as_str()
            ),
            Self::IllegalTile(e) => write!(f, "override names an illegal tile: {e}"),
        }
    }
}

impl std::error::Error for OverrideError {}

pub fn resolve(arch: &GpuArch, workload: &Workload) -> Choice {
    if let Some(c) = table()
        .overrides
        .lock()
        .expect("gpu dispatch table poisoned")
        .get(&workload.key(arch))
    {
        return c.choice;
    }
    default_choice(arch, workload)
}

pub fn resolve_matmul(arch: &GpuArch, m: usize, k: usize, n: usize) -> Choice {
    resolve(arch, &Workload::Matmul { m, k, n })
}

pub fn resolve_attention(arch: &GpuArch, batch: usize, heads: usize, seq_q: usize) -> Choice {
    resolve(
        arch,
        &Workload::Attention {
            batch,
            heads,
            seq_q,
        },
    )
}

pub fn clear_overrides() {
    table()
        .overrides
        .lock()
        .expect("gpu dispatch table poisoned")
        .clear();
}

pub fn overrides() -> Vec<(DispatchKey, OverrideRecord)> {
    table()
        .overrides
        .lock()
        .expect("gpu dispatch table poisoned")
        .iter()
        .map(|(k, v)| (k.clone(), *v))
        .collect()
}

// ── Persistence ─────────────────────────────────────────────────────────────

/// Serialize the override table to the on-disk tuning-cache format: one
/// `arch\top\tbucket\tchoice\tspeedup\tholdouts` record per line. The evidence
/// columns are optional trailing fields, so a hand-written 4-column row still applies.
pub fn save_overrides() -> String {
    // v2: the bucket column is a per-axis band triple. A v1 cache holds single
    // numbers there, which `ShapeBucket::decode` rejects, so an old file degrades
    // to the defaults instead of landing on the new key.
    let mut s = String::from(
        "# rlx gpu dispatch tuning cache v2\n# arch\top\tbucket\tchoice\tspeedup\tholdouts\n",
    );
    for (k, r) in overrides() {
        s.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}\n",
            k.arch.as_str(),
            k.op.as_str(),
            k.bucket.encode(),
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
        let (Some(arch), Some(op), Some(bucket), Some(choice)) =
            (f.next(), f.next(), f.next(), f.next())
        else {
            report.skipped += 1;
            continue;
        };
        let op = match op {
            "matmul" => GpuOp::Matmul,
            "attention" => GpuOp::Attention,
            _ => {
                report.skipped += 1;
                continue;
            }
        };
        let (Some(bucket), Some(choice)) = (ShapeBucket::decode(bucket), Choice::decode(choice))
        else {
            report.skipped += 1;
            continue;
        };
        // Optional evidence columns; absent or unparseable means "no evidence
        // recorded", which is not the same as "zero speedup".
        let speedup = f.next().and_then(|v| v.parse::<f32>().ok());
        let holdouts = f.next().and_then(|v| v.parse::<u16>().ok()).unwrap_or(0);
        let key = DispatchKey {
            arch: GpuArch(arch.to_string()),
            op,
            bucket,
        };
        match set_override_measured(
            key,
            OverrideRecord {
                choice,
                speedup,
                holdouts,
            },
        ) {
            Ok(()) => report.applied += 1,
            Err(_) => report.skipped += 1,
        }
    }
    report
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LoadReport {
    pub applied: usize,
    pub skipped: usize,
}

// ── Route reporting ─────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RouteSource {
    Default,
    /// `speedup` is what it bought on the tuned shape (`None` if the record
    /// carried no timing), `holdouts` how many unseen shapes confirmed it.
    Measured {
        speedup: Option<f32>,
        holdouts: u16,
    },
}

impl RouteSource {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Measured { .. } => "measured",
        }
    }
}

/// One row of a route report.
#[derive(Debug, Clone, PartialEq)]
pub struct Route {
    pub bucket: ShapeBucket,
    pub op: GpuOp,
    pub choice: Choice,
    pub source: RouteSource,
    /// How many of the reported workloads landed on this route.
    pub shapes: usize,
}

/// Resolve every workload and group the results into routes: what is running, on
/// what evidence. A bucket collecting shapes that should not share a schedule shows
/// up as one route with a large `shapes` count.
pub fn explain(arch: &GpuArch, workloads: &[Workload]) -> Vec<Route> {
    let table = table()
        .overrides
        .lock()
        .expect("gpu dispatch table poisoned");
    let mut rows: Vec<Route> = Vec::new();
    for w in workloads {
        let key = w.key(arch);
        let (choice, source) = match table.get(&key) {
            Some(r) => (
                r.choice,
                RouteSource::Measured {
                    speedup: r.speedup,
                    holdouts: r.holdouts,
                },
            ),
            None => (default_choice(arch, w), RouteSource::Default),
        };
        match rows
            .iter_mut()
            .find(|r| r.bucket == key.bucket && r.op == key.op && r.choice == choice)
        {
            Some(existing) => existing.shapes += 1,
            None => rows.push(Route {
                bucket: key.bucket,
                op: key.op,
                choice,
                source,
                shapes: 1,
            }),
        }
    }
    rows.sort_by_key(|r| (r.op, r.bucket));
    rows
}

/// Render [`explain`] as a table. Routes on the *default* are reported too: a
/// report listing only tuned routes would read as "everything is tuned".
pub fn render_routes(arch: &GpuArch, routes: &[Route]) -> String {
    use std::fmt::Write as _;
    let mut s = String::new();
    let _ = writeln!(s, "dispatch routes on {}", arch.as_str());
    if routes.is_empty() {
        s.push_str("  (no workloads reported)\n");
        return s;
    }
    s.push_str(
        "  op         bucket        shapes  route                               \
         source     speedup  holdouts\n",
    );
    let mut measured = 0usize;
    let mut unvalidated = 0usize;
    for r in routes {
        let (sp, hold) = match r.source {
            RouteSource::Measured { speedup, holdouts } => {
                measured += 1;
                if holdouts == 0 {
                    unvalidated += 1;
                }
                (
                    speedup
                        .map(|v| format!("{v:.2}x"))
                        .unwrap_or_else(|| "?".into()),
                    holdouts.to_string(),
                )
            }
            RouteSource::Default => ("-".to_string(), "-".to_string()),
        };
        let _ = writeln!(
            s,
            "  {:<10} {:<12} {:>6}  {:<34} {:<9} {:>8}  {}",
            r.op.as_str(),
            r.bucket.encode(),
            r.shapes,
            r.choice.encode(),
            r.source.label(),
            sp,
            hold
        );
    }
    let _ = writeln!(
        s,
        "  {} route(s): {measured} measured, {} on the compile-time default",
        routes.len(),
        routes.len() - measured
    );
    if unvalidated > 0 {
        let _ = writeln!(
            s,
            "  NOTE: {unvalidated} measured route(s) have no held-out confirmation; \
             they were tuned on one shape and applied to the whole bucket."
        );
    }
    s
}

// ── Retained decisions (audit journal) ──────────────────────────────────────

/// One line of the tuning decision journal — the append-only audit trail, separate
/// from the cache because the cache is read on every process start.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionRecord {
    /// Seconds since the Unix epoch, supplied by the caller — this crate does not
    /// read the clock and stays deterministic under test.
    pub at_unix_s: u64,
    pub arch: GpuArch,
    pub op: GpuOp,
    pub bucket: ShapeBucket,
    pub outcome: DecisionOutcome,
    pub tuned_shape: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum DecisionOutcome {
    Installed {
        choice: Choice,
        speedup: f32,
        holdouts: u16,
    },
    /// A candidate led the search but failed the held-out check: it says the
    /// bucket is heterogeneous, which is a fact about the KEY.
    RejectedByHoldout {
        choice: Choice,
        speedup: f32,
        detail: String,
    },
    DefaultHeld {
        best_speedup: f32,
    },
}

impl DecisionOutcome {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Installed { .. } => "installed",
            Self::RejectedByHoldout { .. } => "rejected-holdout",
            Self::DefaultHeld { .. } => "default-held",
        }
    }
}

impl DecisionRecord {
    /// One tab-separated line; a free-text `detail` has its tabs and newlines
    /// replaced so it cannot shift the columns after it.
    pub fn encode(&self) -> String {
        let (choice, sp, extra) = match &self.outcome {
            DecisionOutcome::Installed {
                choice,
                speedup,
                holdouts,
            } => (
                choice.encode(),
                format!("{speedup:.4}"),
                format!("holdouts={holdouts}"),
            ),
            DecisionOutcome::RejectedByHoldout {
                choice,
                speedup,
                detail,
            } => (
                choice.encode(),
                format!("{speedup:.4}"),
                detail.replace(['\t', '\n'], " "),
            ),
            DecisionOutcome::DefaultHeld { best_speedup } => {
                ("-".to_string(), format!("{best_speedup:.4}"), String::new())
            }
        };
        format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}|{}",
            self.at_unix_s,
            self.arch.as_str(),
            self.op.as_str(),
            self.bucket.encode(),
            self.outcome.label(),
            choice,
            sp,
            self.tuned_shape,
            extra,
        )
    }
}

pub fn decision_journal_header() -> &'static str {
    "# rlx gpu dispatch decision journal v1 (append-only)\n\
     # unix_s\tarch\top\tbucket\toutcome\tchoice\tspeedup\tshape|detail\n"
}

pub fn render_decisions(records: &[DecisionRecord]) -> String {
    let mut s = String::new();
    for r in records {
        s.push_str(&r.encode());
        s.push('\n');
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiles::MATMUL_TILE_CANDIDATES;

    /// `resolve` reads a process-global table.
    static LOCK: Mutex<()> = Mutex::new(());

    fn clean(f: impl FnOnce()) {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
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

    fn gemm(m: usize, k: usize, n: usize) -> Workload {
        Workload::Matmul { m, k, n }
    }

    fn attn(batch: usize, heads: usize, seq_q: usize) -> Workload {
        Workload::Attention {
            batch,
            heads,
            seq_q,
        }
    }

    fn gemm_in_bucket(lg: u8) -> Workload {
        let w = gemm(1, 1, 1usize << lg);
        assert_eq!(w.bucket(), ShapeBucket([0, 0, lg]));
        w
    }

    const DEFAULT: Choice = Choice::MatmulTiled(TileParams::DEFAULT_MATMUL);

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
        assert_eq!(gemm(1, 4096, 4096).bucket(), ShapeBucket([0, 12, 12]));

        let (decode, prefill) = (gemm(1, 4096, 4096), gemm(4096, 4096, 4096));
        assert_ne!(decode.bucket(), prefill.bucket());
        assert!(prefill.bucket() > decode.bucket());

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
            let w = gemm(m, k, n);
            assert_eq!(w.work(), decode.work(), "equal work by construction");
            assert!(!seen.contains(&w.bucket()), "{m}x{k}x{n} still collides");
            seen.push(w.bucket());
        }

        assert_ne!(attn(1, 32, 1).bucket(), attn(1, 32, 4096).bucket());
        assert_ne!(attn(1, 8, 128).bucket(), attn(1, 32, 32).bucket());
    }

    #[test]
    fn defaults_reproduce_the_historical_routing() {
        for w in [gemm(1, 1, 1), gemm(1, 4096, 4096), gemm(8192, 8192, 8192)] {
            assert_eq!(default_choice(&arch(), &w), DEFAULT);
        }
        let at = |w: Workload| default_choice(&arch(), &w);
        assert_eq!(at(attn(1, 12, 1024)), Choice::AttentionWmma);
        assert_eq!(at(attn(1, 12, 1023)), Choice::AttentionWarp); // 12276, below
        assert_eq!(at(attn(1, 16, 1)), Choice::AttentionWarp);
        assert_eq!(ShapeBucket::band(8), ShapeBucket::band(12));
        assert_eq!(attn(1, 8, 1024).bucket(), attn(1, 12, 1024).bucket());
        assert_ne!(at(attn(1, 8, 1024)), at(attn(1, 12, 1024)));
    }

    #[test]
    fn override_wins_over_default_for_its_key_only() {
        clean(|| {
            let tuned = MATMUL_TILE_CANDIDATES[0];
            let w = gemm_in_bucket(12);
            set_override(w.key(&arch()), Choice::MatmulTiled(tuned)).expect("legal");
            assert_eq!(resolve(&arch(), &w), Choice::MatmulTiled(tuned));
            assert_eq!(resolve(&arch(), &gemm_in_bucket(13)), DEFAULT);
            assert_eq!(resolve(&other(), &w), DEFAULT);

            let (below, at) = (gemm(1, 1024, 1023), gemm(1, 1024, 1024));
            assert_ne!(below.bucket(), at.bucket());
            set_override(at.key(&arch()), Choice::MatmulTiled(tuned)).unwrap();
            assert_eq!(resolve(&arch(), &at), Choice::MatmulTiled(tuned));
            let kept = resolve(&arch(), &below);
            assert_eq!(kept, DEFAULT, "one element below the band edge keeps it");
        });
    }

    #[test]
    fn rejects_illegal_tile_and_cross_family_overrides() {
        clean(|| {
            let w = gemm_in_bucket(12);
            let illegal = TileParams {
                bk: 15,
                ..TileParams::DEFAULT_MATMUL
            };
            let err = set_override(w.key(&arch()), Choice::MatmulTiled(illegal)).unwrap_err();
            assert!(matches!(err, OverrideError::IllegalTile(_)));
            let err = set_override(w.key(&arch()), Choice::AttentionWarp).unwrap_err();
            assert!(matches!(err, OverrideError::OpMismatch { .. }));
            assert_eq!(resolve(&arch(), &w), DEFAULT);
        });
    }

    #[test]
    fn save_load_round_trips_the_table_and_its_evidence() {
        // wgpu adapter names are vendor strings; a tab would split a cache record.
        let tabbed = GpuArch::wgpu("Metal", "Apple\tM4 Pro");
        assert!(!tabbed.as_str().contains('\t'));
        clean(|| {
            let w1 = gemm_in_bucket(12);
            let w2 = attn(1, 1, 1 << 20);
            let tuned = Choice::MatmulTiled(MATMUL_TILE_CANDIDATES[3]);
            let rec = OverrideRecord {
                choice: tuned,
                speedup: Some(1.97),
                holdouts: 2,
            };
            set_override_measured(w1.key(&arch()), rec).unwrap();
            set_override(w2.key(&other()), Choice::AttentionRow).unwrap();
            let text = save_overrides();
            clear_overrides();
            assert_eq!(resolve(&other(), &w2), default_choice(&other(), &w2));
            let r = load_overrides(&text);
            assert_eq!((r.applied, r.skipped), (2, 0));
            assert_eq!(resolve(&arch(), &w1), tuned);
            assert_eq!(resolve(&other(), &w2), Choice::AttentionRow);
            let back = overrides()
                .into_iter()
                .find(|(k, _)| k == &w1.key(&arch()))
                .unwrap()
                .1;
            assert_eq!(back.holdouts, 2);
            assert!((back.speedup.unwrap() - 1.97).abs() < 1e-3);

            // A 4-column row (hand-written, or from a build predating the evidence
            // columns) still loads; evidence is simply absent.
            clear_overrides();
            let short =
                "wgpu-Metal-Apple M4 Pro\tmatmul\t0.0.12\tmatmul_tiled:32x32x16_t4x4_b8x8\n";
            assert_eq!(load_overrides(short).applied, 1);
            let rec = overrides()[0].1;
            assert_eq!((rec.speedup, rec.holdouts), (None, 0));
        });
    }

    #[test]
    fn stale_and_v1_cache_records_are_skipped_not_fatal() {
        assert_eq!(ShapeBucket::decode("24"), None);
        assert_eq!(
            ShapeBucket::decode("0.12.12"),
            Some(ShapeBucket([0, 12, 12]))
        );
        assert_eq!(ShapeBucket::decode("0.12.12.5"), None);
        clean(|| {
            let v1 = "# rlx gpu dispatch tuning cache v1\n# arch\top\tbucket\tchoice\n\
                      wgpu-Metal-Apple M4 Pro\tmatmul\t24\tmatmul_tiled:32x32x32_t2x2_b16x16\n";
            let r = load_overrides(v1);
            assert_eq!((r.applied, r.skipped), (0, 1), "a v1 record must not apply");

            let text = "# header\n\
                        wgpu-Metal-Apple M4 Pro\tmatmul\t0.0.12\tmatmul_from_the_future\n\
                        wgpu-Metal-Apple M4 Pro\tmatmul\t0.0.13\tmatmul_tiled:64x64x15_t4x4_b16x16\n\
                        wgpu-Metal-Apple M4 Pro\ttensor_soup\t0.0.14\tattention_row\n\
                        wgpu-Metal-Apple M4 Pro\tmatmul\tnot_a_number\tmatmul_wmma\n\
                        truncated\n\
                        wgpu-Metal-Apple M4 Pro\tattention\t0.15.0\tattention_row\n";
            let r = load_overrides(text);
            assert_eq!((r.applied, r.skipped), (1, 5));
            assert_eq!(resolve(&arch(), &attn(1, 1, 1 << 15)), Choice::AttentionRow);
            assert_eq!(resolve(&arch(), &gemm_in_bucket(13)), DEFAULT);
        });
    }

    #[test]
    fn huge_tile_cache_row_is_rejected() {
        clean(|| {
            let text = "wgpu-Metal-Apple M4 Pro\tmatmul\t0.0.12\t\
                        matmul_tiled:4294967295x4294967295x4294967295_t4294967295x4294967295_b4294967295x4294967295\n";
            let r = load_overrides(text);
            assert_eq!((r.applied, r.skipped), (0, 1));
            assert_eq!(resolve(&arch(), &gemm_in_bucket(12)), DEFAULT);
        });
    }

    #[test]
    fn explain_separates_measured_routes_and_groups_shapes() {
        clean(|| {
            let tuned = MATMUL_TILE_CANDIDATES[0];
            let (w_tuned, w_default) = (gemm_in_bucket(12), gemm_in_bucket(13));
            let measured = |speedup, holdouts| OverrideRecord {
                choice: Choice::MatmulTiled(tuned),
                speedup: Some(speedup),
                holdouts,
            };
            set_override_measured(w_tuned.key(&arch()), measured(1.97, 2)).unwrap();

            let routes = explain(&arch(), &[w_tuned, w_default]);
            assert_eq!(routes.len(), 2, "two buckets, two routes");
            let m = routes
                .iter()
                .find(|r| matches!(r.source, RouteSource::Measured { .. }))
                .expect("the tuned bucket must report as measured");
            assert_eq!(m.choice, Choice::MatmulTiled(tuned));
            let measured_source = RouteSource::Measured {
                speedup: Some(1.97),
                holdouts: 2,
            };
            assert_eq!(m.source, measured_source);
            let d = routes
                .iter()
                .find(|r| r.source == RouteSource::Default)
                .expect("the untuned bucket must report as default, not be omitted");
            assert_eq!(d.choice, DEFAULT);
            let text = render_routes(&arch(), &routes);
            assert!(
                text.contains("measured") && text.contains("default") && text.contains("1.97x")
            );

            let ws = [
                gemm(1, 4096, 4096),
                gemm(1, 5000, 6000),
                gemm(1, 7000, 4096),
            ];
            assert!(ws.iter().all(|w| w.bucket() == ws[0].bucket()));
            let routes = explain(&arch(), &ws);
            assert_eq!((routes.len(), routes[0].shapes), (1, 3));

            // An override tuned on one shape with no held-out confirmation must be
            // flagged: that is the leakage the holdout check exists to prevent.
            clear_overrides();
            let w = gemm_in_bucket(12);
            set_override_measured(w.key(&arch()), measured(1.4, 0)).unwrap();
            let text = render_routes(&arch(), &explain(&arch(), &[w]));
            assert!(text.contains("no held-out confirmation"), "{text}");
        });
    }

    #[test]
    fn every_declared_shape_is_covered_by_exactly_one_route() {
        clean(|| {
            let mut domain: Vec<Workload> = [
                (1usize, 1024usize, 1024usize),
                (1, 4096, 4096),
                (32, 4096, 4096),
                (512, 2048, 2048),
                (2048, 2048, 2048),
                (0, 0, 0),
                (usize::MAX, usize::MAX, usize::MAX),
            ]
            .into_iter()
            .map(|(m, k, n)| gemm(m, k, n))
            .collect();
            domain.extend([
                attn(1, 32, 1),
                attn(1, 32, 4096),
                attn(0, 0, 0),
                attn(1, 1, 1),
            ]);
            for w in &domain {
                assert!(w.bucket().0.iter().all(|band| *band <= MAX_BUCKET));
            }
            let routes = explain(&arch(), &domain);
            let covered: usize = routes.iter().map(|r| r.shapes).sum();
            assert_eq!(covered, domain.len(), "route report lost a shape");
            assert!(routes.iter().all(|r| r.source == RouteSource::Default));
            assert!(!routes.is_empty());
        });
    }
}
