// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! **Correctly-rounded WGSL `/`, `sqrt` and `1/sqrt`**, which WGSL does not promise
//! (`/` may be 2.5 ULP off, `sqrt` is "inherited from `inverseSqrt`", and how far
//! depends on the driver). Each helper starts from the hardware result and
//! corrects it with exact `fma` remainders, so it is right on either kind of driver.
//!
//! The helpers live in one string because the binary, activation and batch-norm
//! shaders share a single copy: prepend [`wgsl_numeric_helpers`] exactly once.

/// The functions [`wgsl_numeric_helpers`] defines.
pub const WGSL_HELPER_NAMES: &[&str] = &[
    "rlx_div_rn",
    "rlx_sqrt_rn",
    "rlx_rsqrt_rn",
    "rlx_exp",
    "rlx_log",
    "rlx_tanh",
    "rlx_sin",
    "rlx_cos",
];

pub fn wgsl_numeric_helpers() -> &'static str {
    WGSL_NUMERIC_HELPERS
}

/// The same functions as the plain WGSL builtins: up to 2.5 ULP off (and
/// math-mode dependent) on some drivers, but shorter. Opt-in only
/// (mahbot-rlx-wgpu's `set_fast_math`); exact is the default everywhere.
pub fn wgsl_fast_numeric_helpers() -> &'static str {
    WGSL_FAST_NUMERIC_HELPERS
}

const WGSL_FAST_NUMERIC_HELPERS: &str = include_str!("wgsl/fast_numeric_helpers.wgsl");

const WGSL_NUMERIC_HELPERS: &str = include_str!("wgsl/numeric_helpers.wgsl");
