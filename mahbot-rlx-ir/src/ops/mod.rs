// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Per-op graph builders (plan #53).

pub mod attention;
pub mod audio_ops;
pub mod axial_rope2d;
pub mod blocks;
pub mod conv2d;
pub mod conv3d;
pub mod elementwise;
pub mod fft_ops;
pub mod io;
pub mod linalg;
pub mod normalization;
pub mod pool2d;
pub mod reduction;
pub mod shape_ops;
pub mod special;
