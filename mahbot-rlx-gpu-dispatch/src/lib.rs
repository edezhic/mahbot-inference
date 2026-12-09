// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shape-keyed GPU kernel-variant dispatch.
//!
//! This crate holds *decisions* (which physical schedule runs for which shape on
//! which device) and the parameter space they range over. It deliberately holds
//! no kernel sources, so a backend reads a dispatch table without linking a
//! single shader.

pub mod dispatch;
pub mod indexing;
pub mod shipped;
pub mod tiles;
