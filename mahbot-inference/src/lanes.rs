// RLX — versatile ML compiler & runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The decode's **lanes**: several recognition pieces decoded in one pass.
//!
//! A recognition call cuts a long recording into pieces and decodes them one after
//! another, and a decode step is one row against the body's whole weight set — so the
//! machine streams ~1.1 GB per token. The pieces are independent readings, so several of
//! them can step together: one weight read serves every lane, while each lane keeps its
//! own key/value plane and its own key-padding row, so no lane's answer depends on
//! another's history ([`crate::graphs::body_lanes_chain_planes`]).
//!
//! **"Lane" is this module's word.** "Group" in this crate is the encoder-tail group
//! (`listen::rung_group_size`) — a different arrangement over the same pieces, with its own
//! knob, and the lane count is deliberately not that knob.
//!
//! # The price
//!
//! A lane batch costs [`LANES`] key/value planes and the lane graph's own arena, and it pays
//! for them with the row time it removes — added footprint MiB per millisecond of row. The
//! price ceiling is [`PRICE_CEILING`]; a row whose own arithmetic lands above it forms no
//! batch, and the figure it would have paid is the reason. A row that forms no batch builds
//! no graph and holds nothing.
//!
//! **Held, not rebuilt per call.** The graph is the pair's body's, not one call's, so it
//! outlives the call that built it and is given back by `crate::release_process_memory`.
//! Freeing does not return the pages on this platform (the note on that function says so), so
//! a per-call rebuild would measure the same footprint and pay the compile twice.
//!
//! Six lanes add `planes_mib`'s 211.3 MiB at the shipped capacity plus 14 MiB of the graph's
//! own arena: 225.3 MiB, which the pinned recording's ~301 s of covered speech prices at
//! 0.035 MiB/ms, and the whole footprint it costs is what the take above prices.

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, bail};

use crate::loader::Config;

/// How many pieces one lane pass decodes: six — the count whose price the module doc states and
/// the gate prices. Eight lanes would be 281.8 MiB of planes at the shipped capacity, and the
/// step from six to eight prices inside the ceiling; it is not taken because the pass ratio was
/// measured at six, so a different lane count is a re-measurement, not a knob.
pub const LANES: usize = 6;

/// The fewest live lanes a pass is still cheaper than running those pieces one at a time.
///
/// The gate prices every pass at 3.4 one-row passes whatever it is handed — the packed
/// multiply's row-grouped tile computes eight rows whether it is given one or six — so `n`
/// lanes pay `PASS_RATIO / n` per token. That ratio is below one only from four lanes up:
/// three lanes pay 1.13 per token and two 1.70, both worse than one at a time. A batch
/// therefore never runs at fewer than this many live lanes, which is also why a row of one to
/// three pieces never forms one.
pub const MIN_LANES: usize = 4;

/// The price a lane batch may pay: added footprint MiB per millisecond of row removed. Above the
/// ceiling a row forms no batch, and the figure it would have paid is the reason; a batch
/// cheaper than the band's 0.03 floor is a better one, not a refusal.
pub const PRICE_CEILING: f64 = 0.05;

/// The lane graph's own arena past the planes, MiB: the activations, the attention scratch and
/// the head's `[lanes, vocab]` logits. Measured as the residual of two takes: the arms' peak
/// graphics rose 224.5 MiB where the planes at the shipped capacity are 211.3 — 13 — and this
/// books that, rounded up, because the peak is the column that carries the batch. The resting
/// column rises only 100 MiB, under the planes themselves, so it is not the column this price is
/// on.
const ARENA_MIB: f64 = 14.0;

/// A lane pass against a one-row pass, measured on this machine's graphics path at the shipped
/// capacity: the shipped route reads 8.99 s of decode over 1 381 tokens against the one-row
/// arm's 15.77 s — 0.570 of a one-row pass per token, or 3.42 passes a pass — where a pass
/// proportional to the lanes would be 6. The rest is the six attention chains and the feeds,
/// and the constant is rounded down from 3.42, which understates the price by about a percent.
const PASS_RATIO: f64 = 3.4;

/// Decode milliseconds one second of recognised audio costs at one row, on this machine's
/// graphics path: the pinned recording's 15.77 s of one-row decode over its 318 s of audio,
/// from the take against the lane arm. The pieces cover about
/// 301 s of that, so the rate over the speech a batch actually serves is a little higher
/// (52.4); dividing by the whole recording understates the seconds a batch removes and
/// therefore overstates its price, which is the way the gate should err.
const DECODE_MS_PER_AUDIO_S: f64 = 49.6;

/// Decode milliseconds a lane batch removes from one second of recognised audio: what one row
/// costs, less the batch's own share of it — `1 - PASS_RATIO / LANES` of the row, 21.5 ms a
/// second at six lanes.
const LANE_MS_PER_AUDIO_S: f64 = DECODE_MS_PER_AUDIO_S * (1.0 - PASS_RATIO / LANES as f64);

/// What one row's lane batch costs and is predicted to remove.
#[derive(Clone, Copy)]
pub struct Price {
    /// Footprint the batch adds, MiB: its planes and the lane graph's arena.
    pub added_mib: f64,
    /// Row time the batch is predicted to remove, ms.
    pub saved_ms: f64,
}

impl Price {
    /// MiB of added footprint per millisecond of row removed.
    #[must_use]
    pub fn per_ms(self) -> f64 {
        if self.saved_ms <= 0.0 {
            f64::INFINITY
        } else {
            self.added_mib / self.saved_ms
        }
    }

    /// Whether the batch pays the price. The band's floor is not a refusal — a cheaper
    /// batch is a better one — so this is the ceiling alone.
    #[must_use]
    pub fn pays(self) -> bool {
        self.per_ms() <= PRICE_CEILING
    }

    /// The refusal, with the figure it would have paid.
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

/// The key/value planes `lanes` independent caches add at `capacity`, MiB: two planes (K and
/// V) of `[lanes, capacity + 1, kv_heads · head_dim]` per layer, f32.
#[must_use]
pub(crate) fn planes_mib(cfg: &Config, capacity: usize, lanes: usize) -> f64 {
    let bytes = lanes * 2 * cfg.layers * (capacity + 1) * cfg.kv_heads * cfg.head_dim * 4;
    bytes as f64 / (1024.0 * 1024.0)
}

/// One row's price, from the speech seconds its pieces cover.
#[must_use]
pub fn price(cfg: &Config, capacity: usize, speech_seconds: f64) -> Price {
    Price {
        added_mib: planes_mib(cfg, capacity, LANES) + ARENA_MIB,
        saved_ms: speech_seconds * LANE_MS_PER_AUDIO_S,
    }
}

/// How many lane batches this process has run.
///
/// A check that claims to exercise the route asserts on this: the plan decides a batch from the
/// speech its pieces cover, so a recording whose speech fell under the price's break-even would
/// read through the one-row route on both arms and compare equal for the wrong reason.
#[doc(hidden)]
pub fn batches() -> u64 {
    BATCHES.load(Ordering::Relaxed)
}

/// [`batches`]' count: one per batch that ran to its readings.
pub(crate) fn note_batch() {
    BATCHES.fetch_add(1, Ordering::Relaxed);
}

static BATCHES: AtomicU64 = AtomicU64::new(0);

/// Whether this process decodes in lanes, and whether the run named the A/B arm.
///
/// `MAHBOT_LANES=0` turns the lanes off — the arm a paired take measures the shipped route
/// against — and any other value is refused by name rather than defaulted. A run that sets
/// it at all is a route switch, so it is screened and writes no record.
///
/// # Errors
/// The variable is set and is not `0` or `1`.
pub(crate) fn resolved() -> Result<(bool, bool)> {
    resolved_of(std::env::var_os("MAHBOT_LANES"))
}

/// [`resolved`] over an explicit value, so the parse is testable without touching the
/// process's environment.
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
        // The pinned recognition body's geometry, which is what the price is stated on.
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

    /// The pinned recording's speech, in seconds: its 318 s less the background the plan reads
    /// no piece from. The gate's own figure on it is the one the product's census prints.
    const SPEECH_SECONDS: f64 = 301.0;

    /// The pinned 30 s recording's speech, and the price its own census prints.
    const TYPICAL_SECONDS: f64 = 27.3;

    #[test]
    fn a_lane_plane_is_the_stated_size() {
        let capacity = crate::listen::RUNG_CAPACITY;
        let one = planes_mib(&cfg(), capacity, 1);
        assert!((one - 35.2).abs() < 0.1, "one lane prices at {one} MiB");
        let six = planes_mib(&cfg(), capacity, LANES);
        assert!((six - 211.3).abs() < 0.5, "six lanes price at {six} MiB");
        let price = price(&cfg(), capacity, SPEECH_SECONDS);
        assert!(
            (price.added_mib - 225.3).abs() < 0.6,
            "six lanes with their arena price at {} MiB",
            price.added_mib
        );
    }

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

    /// `MIN_LANES` is derived from `PASS_RATIO`: a pass costs that many one-row passes, so the
    /// smallest lane count whose share is no worse than reading one at a time is the fewest that
    /// may run. Retuning either without the other fails here.
    #[test]
    fn four_lanes_are_the_fewest_that_beat_one_at_a_time() {
        assert!(PASS_RATIO / MIN_LANES as f64 <= 1.0);
        assert!(PASS_RATIO / (MIN_LANES - 1) as f64 > 1.0);
    }

    #[test]
    fn the_switch_is_named_or_refused() {
        assert_eq!(resolved_of(None).unwrap(), (true, false));
        assert_eq!(
            resolved_of(Some(std::ffi::OsString::from("0"))).unwrap(),
            (false, true)
        );
        assert_eq!(
            resolved_of(Some(std::ffi::OsString::from("1"))).unwrap(),
            (true, true)
        );
        assert!(resolved_of(Some(std::ffi::OsString::from("6"))).is_err());
    }
}
