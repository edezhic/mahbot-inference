// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! **Reproducible runs**: one switch that pins every host choice the runtime would otherwise take.

use core::sync::atomic::{AtomicU8, Ordering};

/// 0: follow `RLX_REPRODUCIBLE`; 1: off; 2: on.
static OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Whether reproducible runs are on: [`set_reproducible`], else
/// `RLX_REPRODUCIBLE`.
#[inline]
pub fn reproducible() -> bool {
    match OVERRIDE.load(Ordering::Relaxed) {
        0 => crate::env::flag("RLX_REPRODUCIBLE"),
        1 => false,
        _ => true,
    }
}

pub fn set_reproducible(on: bool) {
    OVERRIDE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}
