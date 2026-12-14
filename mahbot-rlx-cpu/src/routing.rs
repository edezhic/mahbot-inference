// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The routing facts the harnesses need — what a packed arm actually computes, so their oracle is the
//! crate's own resolution, and which multi-row route ran — derived from the crate so there is no second
//! list to drift.
use mahbot_rlx_ir::quant::QuantScheme;

/// Whether a single-row eight-bit integer route is compiled in — arm64 and x86 both carry one, and on a
/// host with no vector integer form the x86 route is the scalar mirror, which answers exactly. The
/// product's note about the route reads this.
pub const Q8_0_SINGLE_ROW_COMPILED: bool = crate::gguf_q8_0::COMPILED;

/// Whether an eight-bit single-row call of this shape is taken whatever the dequant cache holds — the
/// fact an oracle's activation rests on.
pub fn q8_0_arm_ignores_cache(k: usize, n: usize, w_len: usize, scheme: QuantScheme) -> bool {
    crate::gguf_matmul::q8_0_arm_ignores_cache(k, n, w_len, scheme)
}

/// Whether the single-row arm rounds the activation at all.
pub fn quantizes_activation(scheme: QuantScheme) -> bool {
    crate::gguf_activation::fused_m1_quantizes_activation(scheme)
}

/// Whether the arm a call of this shape reaches rounds its activation to Q8_K — the only rounding this
/// crate has an oracle for, so a harness's oracle is the arm the call reaches rather than the one the
/// scheme names.
pub fn rounds_to_q8k_at(k: usize, n: usize, w_len: usize, scheme: QuantScheme) -> bool {
    crate::gguf_activation::rounds_to_q8k_at(k, n, w_len, scheme)
}

/// Why the multi-row packed route does not take a shape on this host, or `None` when it does — what the
/// processor's admission asks of every packed matrix it would batch, so a batch cannot be formed on a
/// shape the route would leave to the slower one.
pub fn multi_row_refusal(
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
) -> Option<&'static str> {
    crate::gguf_mr::refusal(m, k, n, scheme)
}

/// The multi-row packed multiplies this process has taken and the rows they carried —
/// `(calls, rows)` — so a take can state the occupancy a batch reached instead of assuming it.
pub fn multi_row_batches() -> (u64, u64) {
    crate::gguf_mr::batches()
}

/// Why the multi-row tiled route does not take a shape on this host, or `None` when it does: a harness
/// that means to exercise that route reads this first, so it says which route it measured instead of
/// assuming one.
pub fn tiled_refusal(m: usize, k: usize, n: usize, scheme: QuantScheme) -> Option<&'static str> {
    crate::gguf_tiled::refusal(m, k, n, scheme)
}

/// The single-row multiplies this process has walked across the pool and one row after another —
/// `(pooled, sequential)` — so a harness can prove which execution a call took at the width it ran at.
pub fn single_row_routes() -> (u64, u64) {
    crate::gguf_matmul::single_row_routes()
}

/// The same for the multi-row tiled route: the multiplies walked across the pool and one after another,
/// `(pooled, sequential)`, one count per call.
pub fn tiled_routes() -> (u64, u64) {
    crate::gguf_tiled::tiled_routes()
}

/// Whether this host has the tiled route at all, whatever the shape: a harness comparing widths on a
/// portable or no-vendor-BLAS build reads this to say that the multi-row route is not part of the
/// comparison there.
pub fn tiled_available() -> bool {
    crate::gguf_tiled::available()
}
