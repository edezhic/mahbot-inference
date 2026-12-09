// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! # mahbot-rlx-linux-ref — the Linux x86-64 reference arithmetic, bit for bit
//!
//! [`x87`] — 64-bit-significand `long double` arithmetic (`nrm2.S`, pocketfft's
//! `ldbl_t`), checked against the hardware in `tests/x87_hw.rs`.

pub mod x87;
