// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Weight loading trait — implemented by model-builder `WeightLoader` adapters.

use anyhow::Result;

use crate::GgufPackedLinear;

/// Abstract weight source for block emission; keeps the flow crate independent of file formats.
pub trait WeightSource {
    fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)>;

    /// Optional probe for arch-specific key layout detection.
    fn has(&self, key: &str) -> bool {
        let _ = key;
        false
    }

    /// Optional packed (quantized) weight for the linear projection `key`; a fused `DequantMatMul` is emitted over the U8 blob instead of an F32 weight.
    ///
    /// Trap: a GGUF source consumes on take, so repeated calls for one `key` must return the same weight.
    fn take_packed(&mut self, key: &str) -> Result<Option<GgufPackedLinear>> {
        let _ = key;
        Ok(None)
    }

    /// Whether [`Self::take_packed`] would hand out a packed weight, without taking it — lets a block with its own dense layout pick a packed branch.
    fn has_packed(&self, key: &str) -> bool {
        let _ = key;
        false
    }

    /// The float dtype `key` is stored in; `take` always widens to f32, so this is how [`crate::WeightStorage::Auto`] learns it can keep a half tensor.
    fn stored_dtype(&self, key: &str) -> Option<mahbot_rlx_ir::DType> {
        let _ = key;
        None
    }

    /// The rank-2 tensor `key` as its raw half-precision bytes, transposed when asked: the values [`Self::take`] returns without the f32 round trip.
    ///
    /// Trap: opt-in only — whoever reads `typed_params` must then upload each entry by its dtype, not as a quant blob.
    fn take_half(&mut self, key: &str, transpose: bool) -> Result<Option<(Vec<u8>, Vec<usize>)>> {
        let _ = (key, transpose);
        Ok(None)
    }
}

impl<T: WeightSource + ?Sized> WeightSource for &mut T {
    fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        (*self).take(key, transpose)
    }
    // Forward every provided method, not just `take`: a default left in place here silently answers for the wrapped source — `None` from `take_packed` turns a packed model into an F32 one with no error.
    fn has(&self, key: &str) -> bool {
        (**self).has(key)
    }
    fn take_packed(&mut self, key: &str) -> Result<Option<GgufPackedLinear>> {
        (**self).take_packed(key)
    }
    fn has_packed(&self, key: &str) -> bool {
        (**self).has_packed(key)
    }
    fn stored_dtype(&self, key: &str) -> Option<mahbot_rlx_ir::DType> {
        (**self).stored_dtype(key)
    }
    fn take_half(&mut self, key: &str, transpose: bool) -> Result<Option<(Vec<u8>, Vec<usize>)>> {
        (**self).take_half(key, transpose)
    }
}

impl<T: WeightSource + ?Sized> WeightSource for Box<T> {
    fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        (**self).take(key, transpose)
    }
    fn has(&self, key: &str) -> bool {
        (**self).has(key)
    }
    fn take_packed(&mut self, key: &str) -> Result<Option<GgufPackedLinear>> {
        (**self).take_packed(key)
    }
    fn has_packed(&self, key: &str) -> bool {
        (**self).has_packed(key)
    }
    fn stored_dtype(&self, key: &str) -> Option<mahbot_rlx_ir::DType> {
        (**self).stored_dtype(key)
    }
    fn take_half(&mut self, key: &str, transpose: bool) -> Result<Option<(Vec<u8>, Vec<usize>)>> {
        (**self).take_half(key, transpose)
    }
}

/// `[rows, cols]` row-major → `[cols, rows]`, for weights stored `[out, in]` and consumed `[in, out]`.
pub fn transpose_2d(data: &[f32], shape: &[usize], key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let &[rows, cols] = shape else {
        return Err(anyhow::anyhow!("transpose requires rank-2 weight: {key}"));
    };
    let mut out = vec![0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    Ok((out, vec![cols, rows]))
}

/// In-memory weight map for tests and tooling.
#[derive(Debug, Default, Clone)]
pub struct MapWeights {
    pub tensors: std::collections::HashMap<String, (Vec<f32>, Vec<usize>)>,
}

impl MapWeights {
    pub fn insert(&mut self, key: impl Into<String>, data: Vec<f32>, shape: Vec<usize>) {
        self.tensors.insert(key.into(), (data, shape));
    }
}

impl WeightSource for MapWeights {
    fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        let (data, shape) = self
            .tensors
            .remove(key)
            .ok_or_else(|| anyhow::anyhow!("missing weight: {key}"))?;
        if !transpose {
            return Ok((data, shape));
        }
        transpose_2d(&data, &shape, key)
    }

    fn has(&self, key: &str) -> bool {
        self.tensors.contains_key(key)
    }
}
