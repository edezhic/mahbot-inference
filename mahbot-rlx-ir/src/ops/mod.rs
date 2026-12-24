// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Per-op graph builders (plan #53).

pub mod attention;
pub mod blocks;
pub mod conv2d;
pub mod elementwise;
pub mod io;
pub mod linalg;
pub mod normalization;
pub mod reduction;
pub mod shape_ops;
