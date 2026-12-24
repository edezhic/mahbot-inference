// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The generation path's stored prefix: the tokens and cache state an earlier call left, so a
//! later prompt that begins with the same tokens resumes from that boundary instead of prefilling
//! them again.
//!
//! The policy is one stored prefix — the most recent successful call's sequence, capped at
//! [`PREFIX_MAX_TOKENS`] tokens from position zero — held outside the compiled graphs, so a
//! changed capacity or step count still reuses it. State is keyed by device, cache width,
//! retention rule and prompt part: a change discards it rather than restoring across a difference.
//! The attention rows kept are the ones the call's retained layout still holds (full rows, the
//! bounded sinks and recent ring, or the windowed ring); the convolution state at any boundary is
//! rebuilt from the per-token mixing rows captured during the call, and the last hidden row of the
//! boundary lets an exactly matched prompt pick its first token without a prompt pass.

use std::ffi::OsString;

use anyhow::{Result, bail};
use mahbot_rlx_ir::DType;

use crate::device::Cache;
use crate::graphs::{self, Lfm3Plan, Lfm3Sides, PlaneForm, Runner};
use crate::loader::Lfm3Config;

/// The A/B arm: unset follows the generator's default (on for the library generator, off for the
/// stand's one-call measurement generator); `off` turns reuse off and `on` turns it on. Naming it
/// at all screens a record.
const PREFIX_REUSE: &str = "MAHBOT_PREFIX_REUSE";

/// How many leading tokens of a call's sequence one stored prefix keeps. The policy keeps one
/// prefix, so the stored state is bounded by this count times the per-token state cost.
pub const PREFIX_MAX_TOKENS: usize = 512;

/// Whether prefix reuse runs for this call.
pub(crate) fn reuse_enabled(allowed: bool) -> Result<bool> {
    reuse_of(std::env::var_os(PREFIX_REUSE), allowed)
}

pub(crate) fn reuse_of(value: Option<OsString>, allowed: bool) -> Result<bool> {
    match value {
        None => Ok(allowed),
        Some(value) => match value.to_string_lossy().trim().to_ascii_lowercase().as_str() {
            "off" => Ok(false),
            "on" => Ok(true),
            other => {
                bail!("{PREFIX_REUSE} `{other}` is not `off` (no stored prefix) or `on` (reuse it)")
            }
        },
    }
}

/// The layout a stored prefix's whole-context rows answer to: a full cache or its sink-plus-recent
/// bound. Capacity may differ between calls; the retention rule may not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RetentionKey {
    Full,
    Bounded(usize),
}

impl RetentionKey {
    pub(crate) fn of(capacity: usize, bound: usize) -> Self {
        if bound >= capacity {
            Self::Full
        } else {
            Self::Bounded(bound)
        }
    }
}

/// What a stored prefix was produced under: restoring across any difference is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefixKey {
    pub(crate) device: mahbot_rlx_runtime::Device,
    pub(crate) cache: Cache,
    pub(crate) retention: RetentionKey,
    pub(crate) part: usize,
}

impl PrefixKey {
    pub(crate) fn of(
        device: mahbot_rlx_runtime::Device,
        cache: Cache,
        capacity: usize,
        bound: usize,
        part: usize,
    ) -> Self {
        Self {
            device,
            cache,
            retention: RetentionKey::of(capacity, bound),
            part,
        }
    }
}

/// One position's key and value rows, in the cache form the stored prefix belongs to: raw packed
/// bytes, or widened f32 rows.
#[derive(Clone)]
pub(crate) enum KvRow {
    Packed { k: Vec<u8>, v: Vec<u8> },
    Float { k: Vec<f32>, v: Vec<f32> },
}

impl KvRow {
    fn bytes(&self) -> u64 {
        match self {
            Self::Packed { k, v } => (k.len() + v.len()) as u64,
            Self::Float { k, v } => ((k.len() + v.len()) * 4) as u64,
        }
    }
}

/// One stored prefix: the sequence tokens, every attention plane's retained rows by position, each
/// convolution block's per-token mixing rows, and the hidden row after each position.
pub(crate) struct StoredPrefix {
    pub(crate) key: PrefixKey,
    pub(crate) tokens: Vec<usize>,
    /// `[plane][position]`; a position the retained layout no longer holds is `None`.
    planes: Vec<Vec<Option<KvRow>>>,
    /// `[block]` flat `tokens.len() * d` mixing rows.
    conv: Vec<Vec<f32>>,
    /// Flat `tokens.len() * d` hidden rows after each token.
    hidden: Vec<f32>,
    bytes: u64,
}

/// One row of a plane in the form `plane` holds it: packed bytes or widened f32.
fn plane_row_bytes(plan: &Lfm3Plan, plane: PlaneForm) -> usize {
    match plane.pack {
        Some(pack) => pack.row_bytes(),
        None => plan.hkv * 4,
    }
}

impl StoredPrefix {
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// An upper bound on the logical cache bytes a prefix holding `limit` tokens under `plane`
    /// costs; [`StoredPrefix::bytes`] reports the rows the retained layout actually holds.
    pub(crate) fn estimate_bytes(
        plan: &Lfm3Plan,
        cfg: &Lfm3Config,
        limit: usize,
        plane: PlaneForm,
    ) -> u64 {
        let row_bytes = plane_row_bytes(plan, plane);
        (limit as u64)
            * (plan.planes as u64 * 2 * row_bytes as u64
                + (plan.blocks as u64 + 1) * cfg.d as u64 * 4
                + std::mem::size_of::<usize>() as u64)
    }

    pub(crate) fn hidden_at(&self, position: usize, d: usize) -> Option<Vec<f32>> {
        let end = position.checked_add(1)?.checked_mul(d)?;
        let start = position.checked_mul(d)?;
        self.hidden.get(start..end).map(<[f32]>::to_vec)
    }
}

/// How many leading tokens two sequences share.
pub(crate) fn common_prefix(a: &[usize], b: &[usize]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// The boundary the stored prefix can resume from for a prompt sharing `lcp` leading tokens, or
/// zero when it cannot: the longest shared token prefix whose full state (every layer's needed
/// attention rows, the convolution mixing rows, and the hidden row when nothing is left to prefill)
/// this prefix still holds under the call's layout. A boundary the ring or bound overwrote is not
/// claimed; a shorter boundary that is still whole is.
pub(crate) fn choose_reuse(
    stored: &StoredPrefix,
    lcp: usize,
    capacity: usize,
    plan: &Lfm3Plan,
) -> usize {
    if lcp == 0 {
        return 0;
    }
    let bound = match stored.key.retention {
        RetentionKey::Full => capacity,
        RetentionKey::Bounded(bound) if bound < capacity => bound,
        RetentionKey::Bounded(_) => return 0,
    };
    if restorable(stored, lcp, capacity, bound, plan) {
        return lcp;
    }
    if let RetentionKey::Bounded(_) = stored.key.retention {
        let sinks = graphs::Retention::of(bound).sinks;
        if sinks > 0 && sinks < lcp && restorable(stored, sinks, capacity, bound, plan) {
            return sinks;
        }
    }
    0
}

/// Whether every piece of state the boundary `k` needs is present in `stored`.
fn restorable(
    stored: &StoredPrefix,
    k: usize,
    capacity: usize,
    bound: usize,
    plan: &Lfm3Plan,
) -> bool {
    for sides in &plan.layers {
        if let Lfm3Sides::Attention { plane, window, .. } = *sides {
            let Some(rows) = stored.planes.get(plane) else {
                return false;
            };
            for p in graphs::retained_positions(k, capacity, bound, window) {
                if rows.get(p).and_then(Option::as_ref).is_none() {
                    return false;
                }
            }
        }
    }
    stored.conv.len() == plan.blocks
}

/// Write `stored`'s state at boundary `k` into every graph's resident planes and convolution state
/// blocks. The callers have zeroed those handles first and `restorable` has proven every needed row
/// present; only the rows the layout needs at `k` are restored, at their slots.
pub(crate) fn restore(
    stored: &StoredPrefix,
    k: usize,
    plan: &Lfm3Plan,
    cfg: &Lfm3Config,
    capacity: usize,
    bound: usize,
    runners: &mut [&mut Runner],
    forms: &[PlaneForm],
) -> Result<()> {
    if runners.len() != forms.len() {
        bail!(
            "the prefix restore got {} graphs and {} plane forms",
            runners.len(),
            forms.len()
        );
    }
    let d = cfg.d;
    let width = cfg.conv_width.saturating_sub(1);
    let state_elems = width * d;
    for block in 0..plan.blocks {
        let rows = stored
            .conv
            .get(block)
            .ok_or_else(|| anyhow::anyhow!("the stored prefix has no convolution block {block}"))?;
        let mut values = vec![0f32; state_elems];
        for row in 0..width {
            let position = k as isize - width as isize + row as isize;
            if position < 0 {
                continue;
            }
            let start = position as usize * d;
            let source = rows.get(start..start + d).ok_or_else(|| {
                anyhow::anyhow!(
                    "the stored prefix's convolution block {block} stops before token {position}"
                )
            })?;
            values[row * d..(row + 1) * d].copy_from_slice(source);
        }
        for runner in runners.iter_mut() {
            runner.write_lfm3_state_values(plan, block, &values)?;
        }
    }
    let Some(first) = forms.first() else {
        return Ok(());
    };
    let packed = first.pack.is_some();
    if forms.iter().any(|form| form.pack.is_some() != packed) {
        bail!("the prefix restore got both packed and float plane forms");
    }
    let row_elems = first.row_elems;
    for sides in &plan.layers {
        let Lfm3Sides::Attention { plane, window, .. } = *sides else {
            continue;
        };
        let rows = stored
            .planes
            .get(plane)
            .ok_or_else(|| anyhow::anyhow!("the stored prefix has no attention plane {plane}"))?;
        let positions = graphs::retained_positions(k, capacity, bound, window);
        let mut at = 0;
        while at < positions.len() {
            let start_slot = graphs::retained_slot(positions[at], capacity, bound, window);
            let mut end = at + 1;
            while end < positions.len()
                && positions[end] == positions[end - 1] + 1
                && graphs::retained_slot(positions[end], capacity, bound, window)
                    == graphs::retained_slot(positions[end - 1], capacity, bound, window) + 1
            {
                end += 1;
            }
            let count = end - at;
            let mut gathered = if packed {
                KvRow::Packed {
                    k: Vec::with_capacity(count * row_elems),
                    v: Vec::with_capacity(count * row_elems),
                }
            } else {
                KvRow::Float {
                    k: Vec::with_capacity(count * row_elems),
                    v: Vec::with_capacity(count * row_elems),
                }
            };
            for &position in &positions[at..end] {
                match (&mut gathered, rows.get(position).and_then(Option::as_ref)) {
                    (KvRow::Packed { k: kb, v: vb }, Some(KvRow::Packed { k, v })) => {
                        kb.extend_from_slice(k);
                        vb.extend_from_slice(v);
                    }
                    (KvRow::Float { k: kb, v: vb }, Some(KvRow::Float { k, v })) => {
                        kb.extend_from_slice(k);
                        vb.extend_from_slice(v);
                    }
                    _ => bail!(
                        "the stored prefix's plane {plane} is not {}",
                        if packed { "packed" } else { "a float row" }
                    ),
                }
            }
            match gathered {
                KvRow::Packed { k, v } => {
                    for runner in runners.iter_mut() {
                        runner.write_lfm3_plane_bytes(plane, start_slot, row_elems, &k, &v)?;
                    }
                }
                KvRow::Float { k, v } => {
                    for (runner, form) in runners.iter_mut().zip(forms) {
                        runner.write_lfm3_plane_pair(*form, plane, start_slot, &k, &v)?;
                    }
                }
            }
            at = end;
        }
    }
    Ok(())
}

/// Host-side bytes a call with reuse on keeps for prefix state: the stored prefix estimate (which
/// also covers the persistent capture arrays and a half cache's f32 hint), the temporary scratch
/// `capture_planes` builds, and the step/head readback (hidden, mixing, raw half rows, logits).
pub(crate) fn capture_host_bytes(
    plan: &Lfm3Plan,
    cfg: &Lfm3Config,
    capacity: usize,
    step_plane: PlaneForm,
    vocab: usize,
) -> u64 {
    let limit = capacity.min(PREFIX_MAX_TOKENS);
    let d = cfg.d;
    let stored = StoredPrefix::estimate_bytes(plan, cfg, limit, step_plane);
    let scratch = (plan.planes * 2 * limit * 2 * plane_row_bytes(plan, step_plane)) as u64;
    let step_readback = ((plan.blocks + 1) * d * 4 + 2 * plan.planes * plan.hkv * 4) as u64;
    let logits = (vocab * 4) as u64;
    stored + scratch + step_readback + logits
}

/// Captured per-token rows for the prefix of one call, filled while the call runs.
pub(crate) struct PrefixCapture {
    d: usize,
    limit: usize,
    conv: Vec<Vec<f32>>,
    hidden: Vec<f32>,
    /// A half cache's chunk graph is wide, so its prompt rows are kept at the f32 values the chunk
    /// computed rather than the half-rounded copies the step planes hold; only that cache needs
    /// the hint, and the other widths leave it empty.
    planes: Vec<Vec<Option<KvRow>>>,
    kv_hint: bool,
}

/// The prompt-chunk output slots a capture reads: hidden is slot 0, attention sides begin at
/// `sides_base`, and block mixing rows at `mix_base + block`.
pub(crate) struct PromptReads {
    pub(crate) sides_base: usize,
    mix_base: usize,
}

/// The output slots a prompt chunk reads: capture slots when capture is active and in range,
/// otherwise only the side outputs every chunk needs.
pub(crate) fn prompt_read_plan(
    capture: Option<&PrefixCapture>,
    pos: usize,
    sides_len: usize,
    blocks: usize,
    read_indices: &mut Vec<usize>,
) -> Option<PromptReads> {
    if let Some(reads) =
        capture.and_then(|capture| capture.prompt_reads(pos, sides_len, blocks, read_indices))
    {
        return Some(reads);
    }
    read_indices.extend(1..=sides_len + 1);
    None
}

/// The decode-step output slots a capture reads and whether raw half key/value rows follow.
pub(crate) struct StepReads {
    pub(crate) reads: Vec<usize>,
    raw: bool,
}

impl PrefixCapture {
    pub(crate) fn new(blocks: usize, planes: usize, d: usize, limit: usize, kv_hint: bool) -> Self {
        Self {
            d,
            limit,
            conv: vec![vec![0.0; limit * d]; blocks],
            hidden: vec![0.0; limit * d],
            planes: if kv_hint {
                vec![vec![None; limit]; planes]
            } else {
                Vec::new()
            },
            kv_hint,
        }
    }

    /// The output slots a prompt chunk reads for capture, and the side base its attention rows
    /// start at; `None` when the chunk starts past the capture limit.
    pub(crate) fn prompt_reads(
        &self,
        pos: usize,
        sides_len: usize,
        blocks: usize,
        read_indices: &mut Vec<usize>,
    ) -> Option<PromptReads> {
        if pos >= self.limit {
            return None;
        }
        read_indices.push(0);
        let sides_base = read_indices.len();
        read_indices.extend(1..=sides_len + 1);
        let mix_base = read_indices.len();
        read_indices.extend((0..blocks).map(|block| sides_len + 2 + block));
        Some(PromptReads {
            sides_base,
            mix_base,
        })
    }

    /// Record a prompt chunk's hidden and mixing rows from the outputs it answered.
    pub(crate) fn record_prompt_outputs(
        &mut self,
        reads: &PromptReads,
        pos: usize,
        rows: usize,
        blocks: usize,
        outs: &[Option<(Vec<u8>, DType)>],
    ) -> Result<()> {
        let (hidden_bytes, hidden_dtype) = outs
            .first()
            .and_then(Option::as_ref)
            .ok_or_else(|| anyhow::anyhow!("the prompt chunk answered no hidden rows"))?;
        let hidden = decode_f32(hidden_bytes, *hidden_dtype)?;
        self.record_hidden(pos, rows, &hidden)?;
        for block in 0..blocks {
            let (mix_bytes, mix_dtype) = outs
                .get(reads.mix_base + block)
                .and_then(Option::as_ref)
                .ok_or_else(|| {
                    anyhow::anyhow!("the prompt chunk answered no mixing rows for block {block}")
                })?;
            let mix = decode_f32(mix_bytes, *mix_dtype)?;
            self.record_mix(block, pos, rows, &mix)?;
        }
        Ok(())
    }

    /// The decode-step outputs to read for capture: hidden, logits, then the plan's mixing rows
    /// and (for a half cache) raw key/value rows. `None` past the capture limit.
    pub(crate) fn step_reads(
        &self,
        written: usize,
        mixes: std::ops::Range<usize>,
        raws: std::ops::Range<usize>,
        form: PlaneForm,
    ) -> Option<StepReads> {
        if written >= self.limit {
            return None;
        }
        let raw = form.dtype == DType::F16;
        let mut reads = vec![0, 1];
        reads.extend(mixes);
        if raw {
            reads.extend(raws);
        }
        Some(StepReads { reads, raw })
    }

    /// Take one decode step's outputs, record its hidden, mixing and (when raw) key/value rows,
    /// and return its logits.
    pub(crate) fn finish_step(
        &mut self,
        written: usize,
        reads: Option<StepReads>,
        blocks: usize,
        planes: usize,
        out: Vec<Vec<f32>>,
    ) -> Result<Vec<f32>> {
        let Some(reads) = reads else {
            return out
                .into_iter()
                .next()
                .ok_or_else(|| anyhow::anyhow!("the decode step answered no logits"));
        };
        let want = 2 + blocks + if reads.raw { 2 * planes } else { 0 };
        if out.len() != want {
            bail!(
                "the captured step answered {} outputs, not {want}",
                out.len()
            );
        }
        let mut out = out.into_iter();
        let hidden = out.next().expect("validated output count");
        let logits = out.next().expect("validated output count");
        let rest: Vec<Vec<f32>> = out.collect();
        self.record_hidden(written, 1, &hidden)?;
        for (block, values) in rest.iter().take(blocks).enumerate() {
            self.record_mix(block, written, 1, values)?;
        }
        if reads.raw {
            for plane in 0..planes {
                let at = blocks + 2 * plane;
                self.record_kv(plane, written, 1, &rest[at], &rest[at + 1])?;
            }
        }
        Ok(logits)
    }

    /// Carry an earlier stored prefix's mixing and hidden rows for positions below `k` into this
    /// call's record, so the new prefix keeps the rows this call reused.
    pub(crate) fn seed_from(&mut self, old: &StoredPrefix, k: usize) -> Result<()> {
        let take = k.min(self.limit);
        if take == 0 {
            return Ok(());
        }
        let span = take * self.d;
        if old.conv.len() != self.conv.len() {
            bail!(
                "the stored prefix has {} convolution blocks, not {}",
                old.conv.len(),
                self.conv.len()
            );
        }
        if old.hidden.len() < span || old.conv.iter().any(|block| block.len() < span) {
            bail!("the stored prefix has no rows below boundary {take} to carry");
        }
        self.hidden[..span].copy_from_slice(&old.hidden[..span]);
        for (block, old_block) in self.conv.iter_mut().zip(&old.conv) {
            block[..span].copy_from_slice(&old_block[..span]);
        }
        if self.kv_hint {
            if old.planes.len() != self.planes.len() {
                bail!(
                    "the stored prefix has {} attention planes, not {}",
                    old.planes.len(),
                    self.planes.len()
                );
            }
            for (dst, src) in self.planes.iter_mut().zip(&old.planes) {
                if src.len() < take {
                    bail!(
                        "the stored prefix holds {} rows below boundary {take}",
                        src.len()
                    );
                }
                for (dst, src) in dst.iter_mut().zip(src).take(take) {
                    *dst = src.clone();
                }
            }
        }
        Ok(())
    }

    /// Record one pass's attention rows at their f32 values for a half cache: a prompt chunk's
    /// rows, or a decode step's raw pre-narrowing rows.
    pub(crate) fn record_kv(
        &mut self,
        plane: usize,
        position: usize,
        rows: usize,
        keys: &[f32],
        values: &[f32],
    ) -> Result<()> {
        if !self.kv_hint || rows == 0 || position >= self.limit {
            return Ok(());
        }
        let width = keys
            .len()
            .checked_div(rows)
            .filter(|width| *width > 0 && keys.len() == rows * *width)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "the captured {rows} attention rows hold {} key values",
                    keys.len()
                )
            })?;
        if values.len() != rows * width {
            bail!(
                "the captured {rows} attention rows hold {} key and {} value values",
                keys.len(),
                values.len()
            );
        }
        let Some(target) = self.planes.get_mut(plane) else {
            bail!("the capture has no attention plane {plane}");
        };
        let take = rows.min(self.limit - position);
        for row in 0..take {
            let start = row * width;
            target[position + row] = Some(KvRow::Float {
                k: keys[start..start + width].to_vec(),
                v: values[start..start + width].to_vec(),
            });
        }
        Ok(())
    }

    /// Record `rows` hidden rows starting at `position`.
    fn record_hidden(&mut self, position: usize, rows: usize, values: &[f32]) -> Result<()> {
        record_into(&mut self.hidden, position, rows, values, self.d, self.limit)
    }

    /// Record `rows` mixing rows for one convolution block starting at `position`.
    fn record_mix(
        &mut self,
        block: usize,
        position: usize,
        rows: usize,
        values: &[f32],
    ) -> Result<()> {
        let Some(target) = self.conv.get_mut(block) else {
            bail!("the capture has no convolution block {block}");
        };
        record_into(target, position, rows, values, self.d, self.limit)
    }

    pub(crate) fn into_stored(
        mut self,
        key: PrefixKey,
        tokens: Vec<usize>,
        mut planes: Vec<Vec<Option<KvRow>>>,
    ) -> StoredPrefix {
        let len = tokens.len().min(self.limit);
        let span = len * self.d;
        for block in &mut self.conv {
            block.truncate(span);
        }
        self.hidden.truncate(span);
        if self.kv_hint {
            for (hint, target) in self.planes.iter_mut().zip(planes.iter_mut()) {
                for (slot, target) in hint.iter_mut().zip(target.iter_mut()).take(len) {
                    if target.is_some() {
                        if let Some(row) = slot.take() {
                            *target = Some(row);
                        }
                    }
                }
            }
        }
        let mut bytes = (len * std::mem::size_of::<usize>()) as u64;
        for rows in &planes {
            let kept = rows.len().min(len);
            for row in rows[..kept].iter().flatten() {
                bytes += row.bytes();
            }
        }
        bytes += (self.conv.iter().map(Vec::len).sum::<usize>() * 4) as u64;
        bytes += (self.hidden.len() * 4) as u64;
        StoredPrefix {
            key,
            tokens: tokens[..len].to_vec(),
            planes,
            conv: self.conv,
            hidden: self.hidden,
            bytes,
        }
    }
}

fn record_into(
    target: &mut [f32],
    position: usize,
    rows: usize,
    values: &[f32],
    d: usize,
    limit: usize,
) -> Result<()> {
    if values.len() != rows * d {
        bail!(
            "a captured run of {rows} rows has {} values, not {}",
            values.len(),
            rows * d
        );
    }
    if position >= limit || rows == 0 {
        return Ok(());
    }
    let take = rows.min(limit - position);
    let start = position * d;
    target[start..start + take * d].copy_from_slice(&values[..take * d]);
    Ok(())
}

/// Read the retained attention rows of the step graph's resident planes at the end of a call:
/// only the positions the final layout still holds, below `tokens_len`, are kept. All planes and
/// contiguous slot runs are read in one batch.
pub(crate) fn capture_planes(
    step: &Runner,
    plan: &Lfm3Plan,
    capacity: usize,
    bound: usize,
    form: PlaneForm,
    written: usize,
    tokens_len: usize,
) -> Result<Vec<Vec<Option<KvRow>>>> {
    struct Run {
        plane: usize,
        entries: Vec<(usize, usize)>,
        request: usize,
    }
    let row_elems = form.row_elems;
    let stride = row_elems * form.dtype.size_bytes();
    let mut runs: Vec<Run> = Vec::new();
    let mut requests: Vec<(String, usize, usize)> = Vec::new();
    for sides in &plan.layers {
        let Lfm3Sides::Attention { plane, window, .. } = *sides else {
            continue;
        };
        let needed: Vec<(usize, usize)> =
            graphs::resident_slot_positions(written, capacity, bound, window)
                .into_iter()
                .enumerate()
                .filter_map(|(slot, pos)| {
                    let pos = pos?;
                    (pos < tokens_len).then_some((slot, pos))
                })
                .collect();
        let mut at = 0;
        while at < needed.len() {
            let start_slot = needed[at].0;
            let mut end = at + 1;
            while end < needed.len() && needed[end].0 == needed[end - 1].0 + 1 {
                end += 1;
            }
            let entries: Vec<(usize, usize)> = needed[at..end]
                .iter()
                .enumerate()
                .map(|(row, &(_, position))| (position, row))
                .collect();
            let request = requests.len();
            for kind in ["k", "v"] {
                requests.push((
                    graphs::plane_name(kind, plane),
                    start_slot * row_elems,
                    (end - at) * row_elems,
                ));
            }
            runs.push(Run {
                plane,
                entries,
                request,
            });
            at = end;
        }
    }
    let refs: Vec<(&str, usize, usize)> = requests
        .iter()
        .map(|(name, start, elems)| (name.as_str(), *start, *elems))
        .collect();
    let answers = step.read_resident_spans(&refs);
    if answers.len() != requests.len() {
        bail!(
            "the resident planes answered {} spans for {} requests",
            answers.len(),
            requests.len()
        );
    }
    let packed = form.pack.is_some();
    let mut planes: Vec<Vec<Option<KvRow>>> = vec![vec![None; tokens_len]; plan.planes];
    for run in &runs {
        let k_answer = answers[run.request].as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "the resident {} plane refused its retained rows",
                requests[run.request].0
            )
        })?;
        let v_answer = answers[run.request + 1].as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "the resident {} plane refused its retained rows",
                requests[run.request + 1].0
            )
        })?;
        let want = run.entries.len() * stride;
        for (name, bytes) in [
            (&requests[run.request].0, k_answer),
            (&requests[run.request + 1].0, v_answer),
        ] {
            if bytes.len() != want {
                bail!(
                    "the resident {name} plane answered {} bytes for {} rows of {stride} bytes",
                    bytes.len(),
                    run.entries.len()
                );
            }
        }
        for &(position, row) in &run.entries {
            let start = row * stride;
            let k = &k_answer[start..start + stride];
            let v = &v_answer[start..start + stride];
            planes[run.plane][position] = Some(if packed {
                KvRow::Packed {
                    k: k.to_vec(),
                    v: v.to_vec(),
                }
            } else {
                KvRow::Float {
                    k: decode_f32(k, form.dtype)?,
                    v: decode_f32(v, form.dtype)?,
                }
            });
        }
    }
    Ok(planes)
}

/// One captured tensor's bytes widened to f32 values.
pub(crate) fn decode_f32(bytes: &[u8], dtype: DType) -> Result<Vec<f32>> {
    let width = match dtype {
        DType::F32 => 4,
        DType::F16 => 2,
        other => bail!("a captured output answered {other:?}, not f32 or f16 values"),
    };
    if !bytes.len().is_multiple_of(width) {
        bail!(
            "a captured {dtype:?} output of {} bytes is not whole values",
            bytes.len()
        );
    }
    Ok(mahbot_rlx_runtime::backend::widen_bytes_to_f32(
        bytes, dtype,
    ))
}

#[cfg(test)]
mod tests {
    use super::reuse_of;

    #[test]
    fn the_reuse_lever_follows_the_generator_unless_named() {
        assert!(reuse_of(None, true).expect("the library default"));
        assert!(!reuse_of(None, false).expect("the measurement default"));
        assert!(!reuse_of(Some("off".into()), true).expect("off"));
        assert!(reuse_of(Some("on".into()), false).expect("on"));
        assert!(reuse_of(Some("maybe".into()), true).is_err());
    }
}
