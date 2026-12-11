// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Persistent buffer handles — state that survives across forward passes.
//!
//! The arena is rebuilt every compile, so it cannot carry state; a handle lives
//! in a separate region the backend routes reads and writes to.

use mahbot_rlx_ir::{DType, Shape};

/// External, persistent buffer reference: created once, bound at compile.
#[derive(Debug, Clone)]
pub struct BufferHandle {
    pub name: String,
    pub shape: Shape,
}

impl BufferHandle {
    pub fn new(name: impl Into<String>, dims: &[usize], dtype: DType) -> Self {
        Self {
            name: name.into(),
            shape: Shape::new(dims, dtype),
        }
    }

    /// Total byte size of this handle.
    pub fn byte_size(&self) -> usize {
        self.shape.size_bytes().unwrap_or(0)
    }

    /// Number of elements (for slicing as &[f32] etc.).
    pub fn num_elements(&self) -> usize {
        self.shape.num_elements().unwrap_or(0)
    }
}
