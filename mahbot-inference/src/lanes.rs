// RLX — versatile ML compiler & runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! A batch of recognition pieces decoded in one pass over the model's weights, and what it is admitted
//! on.
//!
//! A recording is read piece by piece, and a piece's decode streams the whole model once per token.
//! Several pieces decoded one after another stream it once each; decoded as a batch they stream it
//! once for all of them, which is the whole of the saving. Both devices form the batch — the graphics
//! device by giving each lane its own plane in one attention pass, the processor by widening the
//! packed multiply to a batch of rows ([`mahbot_rlx_cpu::gguf_matmul`]) — and the two are admitted
//! differently because their costs are different things:
//!
//! - The graphics device prices a batch at [`PRICE_CEILING`] added MiB per millisecond of row removed,
//!   which is [`price`]'s figure and the one the phase line prints.
//! - The processor holds a resident plane twice — the backend's host mirror and the arena — so it
//!   admits a batch on a rung filling [`MIN_LANES`], on the multi-row multiply covering every packed
//!   linear the decoder walks, and on a machine with room for the graph. What it pays is stated
//!   rather than compared: [`processor_budget_mib`] — 437 MiB at six lanes on the pair's own shapes,
//!   paid once per process and held for the pair's lifetime — and the phase line prints it.
//!   `listen::processor_admission` is that decision, and it is settled before the front end runs.
//!
//! Measured on an M3 Pro (11 cores, 5-worker pool) reading the pinned 318 s recording through the
//! processor, alternating rounds, the tree before and after the multi-row multiply — phase lines from
//! `MAHBOT_PHASE_SPLIT=1`, three rounds an arm, one-minute load 6.2-11.2 across the takes:
//!
//! | arm | decode | row (median, spread) |
//! |---|---|---|
//! | one row at a time | 22.2-26.1 s | 52.5-54.2 s, 50.4-57.8 |
//! | a batch of six | 11.2-13.3 s | 39.6-42.9 s, 39.5-44.2 |
//!
//! The decode is the figure that resolves and the row follows it. The prompt phase is within the
//! spread on every take. A lane that frees takes its next piece from a queue refilled a width at a
//! time, and the pieces of a rung share one prompt pass, which pays for itself even with the padding
//! that keeps one graph shape per rung. Both arms read the same 90 regions with the same boundaries
//! and the same digest, 70 of them carrying text.

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, bail};

use crate::loader::Config;

// Six: the width a batch is formed at. On the graphics device it is the count the pass ratio was
// measured at; on the processor it is the count the multi-row multiply's gate was taken at. Eight lanes
// price inside the graphics device's ceiling, so a different count is a re-measurement rather than a
// knob.
pub const LANES: usize = 6;

// Four: the fewest lanes a pass is taken with. On the graphics device it is the fewest whose
// `PASS_RATIO / n` gate is below one; on the processor, where the multiply's cost rises with the row
// count rather than being set by a tile, it is the fewest at which a pass's per-row cost has covered
// the unpack the batch pays once. Two lanes sit close enough to the one-row cost that the margin is
// inside a take's spread, so they are left out.
pub const MIN_LANES: usize = 4;

// 0.05 added MiB per millisecond of row removed: above it a row forms no batch, and the figure
// it would have paid is the refusal. The graphics device's price: the processor states a budget
// rather than pricing a row, see [`processor_budget_mib`].
pub const PRICE_CEILING: f64 = 0.05;

const ARENA_MIB: f64 = 14.0;

// **Frozen at the pre-change take**, not re-derived: batching is priced to save 3.4 of a six-lane
// pass's decode, i.e. a lane pass costs 43 % of the same tokens read one at a time (21.5 ms per
// audio-second against 49.6). Re-deriving it after the append collapse would newly admit recordings
// of a couple of minutes, which would then allocate the whole lane budget. It is the graphics
// device's figure: the processor does not price a batch by the millisecond at all.
const PASS_RATIO: f64 = 3.4;

const DECODE_MS_PER_AUDIO_S: f64 = 49.6;

const LANE_MS_PER_AUDIO_S: f64 = DECODE_MS_PER_AUDIO_S * (1.0 - PASS_RATIO / LANES as f64);

#[derive(Clone, Copy)]
pub struct Price {
    pub added_mib: f64,
    pub saved_ms: f64,
}

impl Price {
    #[must_use]
    pub fn per_ms(self) -> f64 {
        if self.saved_ms <= 0.0 {
            f64::INFINITY
        } else {
            self.added_mib / self.saved_ms
        }
    }

    #[must_use]
    pub fn pays(self) -> bool {
        self.per_ms() <= PRICE_CEILING
    }

    #[must_use]
    pub fn refuse(self, pieces: usize) -> String {
        format!(
            "{pieces} pieces: {:.1} MiB for {:.0} ms = {:.2} MiB/ms, above the {PRICE_CEILING:.2} \
             MiB/ms ceiling",
            self.added_mib,
            self.saved_ms,
            self.per_ms(),
        )
    }
}

#[must_use]
pub(crate) fn planes_mib(cfg: &Config, capacity: usize, lanes: usize) -> f64 {
    let bytes = lanes * 2 * cfg.layers * (capacity + 1) * cfg.kv_heads * cfg.head_dim * 4;
    bytes as f64 / (1024.0 * 1024.0)
}

#[must_use]
pub fn price(cfg: &Config, capacity: usize, speech_seconds: f64) -> Price {
    Price {
        added_mib: planes_mib(cfg, capacity, LANES) + ARENA_MIB,
        saved_ms: speech_seconds * LANE_MS_PER_AUDIO_S,
    }
}

/// What a batch's resident planes cost the processor, in MiB: a fixed figure, paid once per process and
/// held for the pair's lifetime, whatever the recording's piece count or frame sizes.
///
/// A resident plane is held twice there — the backend keeps a host mirror of every handle it writes and
/// the arena keeps the buffer the graph reads — so the planes cost [`planes_mib`] twice, plus the
/// scratch. Measured on an M3 Pro against the pair's own shapes: 437 MiB at six lanes and
/// `RUNG_CAPACITY`, against the 225 MiB the graphics device pays for the same planes, whose handle has
/// no host mirror.
///
/// The long row's resting footprint rises by more than this — 684 MiB to 1.35 GiB measured, peak 1.54
/// to 2.19 GiB — because each rung's prompt graph is a further arena that this platform never returns to
/// the OS. That part is one arena per rung that batches rather than a budget, and a longer recording has
/// more rungs; over the pinned recording it is the rest of the ~700 MiB rise.
#[must_use]
pub fn processor_budget_mib(cfg: &Config, capacity: usize) -> f64 {
    2.0 * planes_mib(cfg, capacity, LANES) + ARENA_MIB
}

#[doc(hidden)]
pub fn batches() -> u64 {
    BATCHES.load(Ordering::Relaxed)
}

pub(crate) fn note_batch() {
    BATCHES.fetch_add(1, Ordering::Relaxed);
}

static BATCHES: AtomicU64 = AtomicU64::new(0);

/// **Passes run, and the tokens they advanced**, so a take can state the occupancy a pass actually
/// reached instead of assuming it: a pass that advanced four lanes is dearer per token than the
/// six-lane one `PASS_RATIO` was taken at. `passes()` counts lane steps, the ragged row feed
/// included; `tokens()` the live lanes each advanced, one per lane per step.
#[doc(hidden)]
pub fn passes() -> u64 {
    PASSES.load(Ordering::Relaxed)
}

#[doc(hidden)]
pub fn tokens() -> u64 {
    TOKENS.load(Ordering::Relaxed)
}

pub(crate) fn note_pass(advanced: usize) {
    PASSES.fetch_add(1, Ordering::Relaxed);
    TOKENS.fetch_add(advanced as u64, Ordering::Relaxed);
}

static PASSES: AtomicU64 = AtomicU64::new(0);
static TOKENS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn resolved() -> Result<(bool, bool)> {
    resolved_of(std::env::var_os("MAHBOT_LANES"))
}

fn resolved_of(value: Option<std::ffi::OsString>) -> Result<(bool, bool)> {
    let Some(value) = value else {
        return Ok((true, false));
    };
    match value.to_str().map(str::trim) {
        Some("1") => Ok((true, true)),
        Some("0") => Ok((false, true)),
        _ => bail!(
            "MAHBOT_LANES `{}` is not `0` (the arm without lanes) or `1` (the shipped route)",
            value.to_string_lossy()
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Config {
        Config {
            layers: 28,
            d: 2048,
            ffn: 6144,
            heads: 16,
            kv_heads: 8,
            head_dim: 128,
            eps: 1e-6,
            rope_base: 1_000_000.0,
            vocab: 151_936,
            head: crate::loader::Head::Tied {
                table: "token_embd.weight".into(),
                vocab: 151_936,
            },
        }
    }

    const SPEECH_SECONDS: f64 = 301.0;

    const TYPICAL_SECONDS: f64 = 27.3;

    #[test]
    fn the_long_row_pays_at_the_stated_price() {
        let long = price(&cfg(), crate::listen::RUNG_CAPACITY, SPEECH_SECONDS);
        assert!(long.pays(), "the long row pays {}", long.per_ms());
        assert!(
            (long.per_ms() - 0.035).abs() < 0.001,
            "the long row prices at {} MiB/ms, not the stated 0.035",
            long.per_ms()
        );
    }

    #[test]
    fn the_typical_row_does_not_pay() {
        let typical = price(&cfg(), crate::listen::RUNG_CAPACITY, TYPICAL_SECONDS);
        assert!(!typical.pays(), "the 30 s row pays {}", typical.per_ms());
        assert!(
            (typical.per_ms() - 0.38).abs() < 0.01,
            "the 30 s row prices at {} MiB/ms, not the stated 0.38",
            typical.per_ms()
        );
        assert!(typical.refuse(6).contains("ceiling"));
    }
}
