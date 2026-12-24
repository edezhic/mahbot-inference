// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Weight loading trait — implemented by model-builder `WeightLoader` adapters.

use anyhow::Result;

use crate::GgufPackedLinear;

/// Abstract weight source for stage emission; keeps the flow crate independent of file formats.
pub trait WeightSource {
    fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)>;

    /// Optional packed (quantized) weight for the linear projection `key`; a fused `DequantMatMul` is emitted over the U8 blob instead of an F32 weight.
    ///
    /// Trap: a GGUF source consumes on take, so repeated calls for one `key` must return the same weight.
    fn take_packed(&mut self, key: &str) -> Result<Option<GgufPackedLinear>> {
        let _ = key;
        Ok(None)
    }
}

impl<T: WeightSource + ?Sized> WeightSource for &mut T {
    fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        (*self).take(key, transpose)
    }
    // Forward every provided method, not just `take`: a default left in place here silently answers for the wrapped source — `None` from `take_packed` turns a packed model into an F32 one with no error.
    fn take_packed(&mut self, key: &str) -> Result<Option<GgufPackedLinear>> {
        (**self).take_packed(key)
    }
}

impl<T: WeightSource + ?Sized> WeightSource for Box<T> {
    fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        (**self).take(key, transpose)
    }
    fn take_packed(&mut self, key: &str) -> Result<Option<GgufPackedLinear>> {
        (**self).take_packed(key)
    }
}
