// RLX — versatile ML compiler & runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, bail};

use crate::loader::Config;

// Six: the count the pass ratio was measured at; eight lanes price inside the ceiling, so a
// different count is a re-measurement rather than a knob.
pub const LANES: usize = 6;

// Four: the fewest lanes whose `PASS_RATIO / n` gate is below one, so fewer never forms a batch.
pub const MIN_LANES: usize = 4;

// 0.05 added MiB per millisecond of row removed: above it a row forms no batch, and the figure
// it would have paid is the refusal.
pub const PRICE_CEILING: f64 = 0.05;

const ARENA_MIB: f64 = 14.0;

// **Frozen at the pre-change take**, not re-derived: batching is priced to save 3.4 of a six-lane
// pass's decode, i.e. a lane pass costs 43 % of the same tokens read one at a time (21.5 ms per
// audio-second against 49.6). Re-deriving it after the append collapse would newly admit recordings
// of a couple of minutes, which would then allocate the whole lane budget.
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
