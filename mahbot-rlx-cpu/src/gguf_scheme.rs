// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Map [`mahbot_rlx_gguf::GgmlType`] to RLX [`QuantScheme`] for graph builders.

use mahbot_rlx_gguf::GgmlType;
use mahbot_rlx_ir::quant::QuantScheme;

/// Returns the RLX [`QuantScheme`] for a GGUF tensor dtype when the type is a supported packed-quant
/// layout for `Op::DequantMatMul`.
pub fn quant_scheme_for_ggml(dtype: GgmlType) -> Option<QuantScheme> {
    mahbot_rlx_gguf::quant_scheme(dtype)
}
