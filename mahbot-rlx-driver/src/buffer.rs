// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Explicit host ↔ device buffer abstraction: every transfer is a method call,
//! never an implicit conversion.
//!
//! `to_host` / `to_device` only retag today.

use crate::Device;
use mahbot_rlx_ir::bytes::AlignedBytes;
use mahbot_rlx_ir::{DType, Shape};

/// A buffer that knows where its bytes live.
///
/// Storage must be [`AlignedBytes`]: [`Buffer::as_f32`] reinterprets the bytes
/// as `&[f32]`, which is UB over a `Vec<u8>` (alignment 1).
#[derive(Debug, Clone)]
pub struct Buffer {
    bytes: AlignedBytes,
    shape: Shape,
    device: Device,
}

impl Buffer {
    /// Create a buffer holding `data`, tagged as residing on `device`.
    pub fn new_host(shape: Shape, data: Vec<u8>) -> Self {
        Self {
            bytes: AlignedBytes::from_slice(&data),
            shape,
            device: Device::Cpu,
        }
    }

    /// Create a zero-initialized host buffer of `shape`.
    pub fn zeros(shape: Shape) -> Self {
        let n = shape.size_bytes().unwrap_or(0);
        Self {
            bytes: AlignedBytes::zeroed(n),
            shape,
            device: Device::Cpu,
        }
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    pub fn device(&self) -> Device {
        self.device
    }
    pub fn dtype(&self) -> DType {
        self.shape.dtype()
    }
    pub fn num_elements(&self) -> usize {
        self.shape.num_elements().unwrap_or(0)
    }
    pub fn byte_size(&self) -> usize {
        self.bytes.len()
    }

    /// Panics if dtype isn't F32.
    pub fn as_f32(&self) -> &[f32] {
        assert_eq!(self.dtype(), DType::F32, "as_f32 on non-F32 buffer");
        let n = self.num_elements();
        // `AlignedBytes` pins the base at 64 bytes, which covers `align_of::<f32>()`.
        &self.bytes.as_slice_of::<f32>()[..n]
    }

    pub fn as_f32_mut(&mut self) -> &mut [f32] {
        assert_eq!(self.dtype(), DType::F32, "as_f32_mut on non-F32 buffer");
        let n = self.num_elements();
        &mut self.bytes.slice_of_mut::<f32>(0, self.bytes.len())[..n]
    }

    /// Explicit transfer call, retagging the buffer.
    pub fn to_device(self, device: Device) -> Self {
        Self { device, ..self }
    }

    /// Explicit transfer, retagging the buffer.
    pub fn to_host(self) -> Self {
        self.to_device(Device::Cpu)
    }

    /// Raw host bytes. Panics if the buffer is on a non-host device.
    pub fn host_bytes(&self) -> &[u8] {
        assert_eq!(
            self.device,
            Device::Cpu,
            "host_bytes on non-host buffer; call .to_host() first"
        );
        &self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtype_mismatch_panics() {
        let b = Buffer::zeros(Shape::new(&[4], DType::I32));
        let result = std::panic::catch_unwind(|| b.as_f32());
        assert!(result.is_err());
    }
}
