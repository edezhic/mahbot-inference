// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! RLX driver layer — devices and arenas.
//!
//! The `mahbot-rlx-ir → mahbot-rlx-driver → backends → mahbot-rlx-runtime`
//! chain stays strictly one-way.

pub mod arena;
pub mod device;

pub use device::{Device, DeviceFromStrError};
