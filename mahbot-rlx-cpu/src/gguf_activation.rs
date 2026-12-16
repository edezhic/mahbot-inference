// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! What a single-row packed arm multiplies its activation with, per scheme and per build — the one
//! place that fact is written down.

use mahbot_rlx_gguf::QK_K;
use mahbot_rlx_ir::quant::QuantScheme;

/// What a single-row packed arm multiplies its activation with on this build.
pub(crate) enum Activation {
    /// The f32 row as given.
    F32,
    /// One Q8_K block per 256 elements — llama.cpp's K-quant form.
    Q8K,
}

/// The activation `scheme`'s single-row arm uses, read from the same cfgs, probes and switches that
/// gate the kernels themselves — each scheme asking its own route, so a target that carries one width's
/// arm and not the other's cannot claim both.
pub(crate) fn activation(scheme: QuantScheme) -> Activation {
    match scheme {
        QuantScheme::GgufQ4K if crate::gguf_matmul::q4k_exact_gemv() => Activation::F32,
        QuantScheme::GgufQ4K => Activation::Q8K,
        QuantScheme::GgufQ6K if crate::gguf_q6k::available() => {
            if crate::gguf_q6k::exact_asked() {
                Activation::F32
            } else {
                Activation::Q8K
            }
        }
        QuantScheme::GgufQ8_0 if crate::gguf_q8_0::COMPILED => {
            if crate::gguf_q8_0::exact_asked() {
                Activation::F32
            } else {
                Activation::Q8K
            }
        }
        _ => Activation::F32,
    }
}

/// Whether the single-row arm rounds the activation at all for `scheme` on this build — the
/// scheme-level question the cache-state predicate asks, before any call's gates.
pub(crate) fn fused_m1_quantizes_activation(scheme: QuantScheme) -> bool {
    !matches!(activation(scheme), Activation::F32)
}

/// Whether a single-row call of `scheme` at this shape multiplies a Q8_K activation on this host:
/// [`activation`] narrowed to the arm the call reaches, so a harness's oracle is the route that ran
/// rather than the one the scheme names.
pub(crate) fn rounds_to_q8k_at(k: usize, n: usize, w_len: usize, scheme: QuantScheme) -> bool {
    // Every arm that rounds to Q8_K quantises the activation a whole super-block at a time, so a `k` that
    // is not a multiple of QK_K falls to an f32 route.
    if !matches!(activation(scheme), Activation::Q8K) || !k.is_multiple_of(QK_K) {
        return false;
    }
    match scheme {
        // Q4_K's single-row arm quantises at every width and on every build: the sub-floor and the no-nesting
        // arms take `q4k_gemv_rowmajor` too.
        QuantScheme::GgufQ4K => true,
        QuantScheme::GgufQ8_0 => crate::gguf_q8_0::takes(k, n, w_len),
        // The six-bit route's shape gate is the packed arm's own, and it is the only one left: the width does
        // not reach it.
        _ => crate::gguf_matmul::m1_packed_takes(crate::gguf_matmul::packed_blocks(
            k, n, w_len, scheme,
        )),
    }
}
