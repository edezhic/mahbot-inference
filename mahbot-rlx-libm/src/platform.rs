// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Which platform's reference the ports reproduce where the two disagree.
//!
//! SciPy, NumPy and torch round differently on macOS and on Linux x86-64: the
//! Apple builds contract `a*b + c` into FMAs, merge a `sin` and a `cos` into
//! `__sincos_stret`, call Apple's libm and have no 80-bit `long double`. The
//! ports here reproduce the reference of the platform they run on.

/// Whether the ports reproduce the Apple builds of their references: on
/// Apple targets.
#[inline]
pub fn apple_reference() -> bool {
    cfg!(target_vendor = "apple")
}

/// [`apple_reference`] on macOS (the arms keyed on `target_os = "macos"`).
#[inline]
pub fn macos_reference() -> bool {
    cfg!(target_os = "macos")
}
