// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! **Per-hardware tuning that ships with the crate.**
//!
//! `tuning/shipped.tsv` carries measured winners in the ordinary tuning-cache
//! format, arch-tagged, so they apply on every machine of the same arch and are
//! inert elsewhere. Backends load it *before* their user cache, so a local re-tune
//! of the same key overrides the shipped row.
//!
//! Rows are admitted only with evidence — a measured speedup and at least one
//! confirming held-out shape — and the test below enforces it.

use crate::dispatch::{LoadReport, load_overrides};

pub const SHIPPED_TSV: &str = include_str!("../tuning/shipped.tsv");

/// Install the shipped rows into the process table. Call before loading the user
/// cache so local measurements win.
pub fn load() -> LoadReport {
    load_overrides(SHIPPED_TSV)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows() -> impl Iterator<Item = Vec<&'static str>> {
        SHIPPED_TSV
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(|l| l.split('\t').collect())
    }

    #[test]
    fn every_shipped_row_carries_evidence() {
        for f in rows() {
            assert_eq!(f.len(), 5, "row needs speedup + holdouts: {f:?}");
            let sp: f32 = f[3].parse().expect("speedup must be measured, not '-'");
            let holdouts: u16 = f[4].parse().expect("holdout count");
            assert!(sp > 1.0, "a shipped row must be a win: {f:?}");
            assert!(
                holdouts >= 1,
                "a shipped row must be holdout-validated: {f:?}"
            );
        }
    }
}
