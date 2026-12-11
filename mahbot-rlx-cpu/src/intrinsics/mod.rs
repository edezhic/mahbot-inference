// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! ISA-split intrinsics layer (plan #85).

#[cfg(target_arch = "aarch64")]
pub mod int8;
#[cfg(target_arch = "aarch64")]
pub mod neon;

/// x86-64 VNNI (`VPDPBUSD`) int8 dot kernels for low-bit quant matmul.
#[cfg(target_arch = "x86_64")]
pub mod vnni;
