// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Which platform's reference the ports reproduce where the two disagree: the
//! Apple builds fuse, merge `sin`/`cos`, call Apple's libm and have no 80-bit
//! `long double`.

/// Whether the ports reproduce the Apple builds of their references.
#[inline]
pub fn apple_reference() -> bool {
    cfg!(target_vendor = "apple")
}

/// [`apple_reference`] on macOS.
#[inline]
pub fn macos_reference() -> bool {
    cfg!(target_os = "macos")
}
