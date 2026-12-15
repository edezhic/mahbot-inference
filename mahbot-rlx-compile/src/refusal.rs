// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A typed refusal for a graph the device cannot hold at its current shape.
//!
//! Backends raise it as the panic payload of their compile-time capacity checks, so a compile
//! boundary can report it as a structured refusal rather than parse the message text.

use std::fmt;

/// A graph whose arena or an individual tensor exceeds the device's buffer admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapacityRefusal {
    pub reason: String,
}

impl CapacityRefusal {
    #[must_use]
    pub fn new(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
        }
    }
}

impl fmt::Display for CapacityRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.reason)
    }
}

impl std::error::Error for CapacityRefusal {}
