// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reference CPU kernels for generic `Op::Custom("onnx.*")` ops.

use std::sync::Arc;

use crate::op_registry::{CpuKernel, CpuTensorMut, CpuTensorRef, register_cpu_kernel};
use mahbot_rlx_ir::DType;

const MOD: &str = "onnx.Mod";
const IS_NAN: &str = "onnx.IsNaN";

struct ModKernel;
struct IsNaNKernel;

impl CpuKernel for ModKernel {
    fn name(&self) -> &str {
        MOD
    }

    fn execute(
        &self,
        inputs: &[CpuTensorRef<'_>],
        output: CpuTensorMut<'_>,
        attrs: &[u8],
    ) -> Result<(), String> {
        let a_in = inputs.first().ok_or("onnx.Mod: missing a")?;
        let b_in = inputs.get(1).ok_or("onnx.Mod: missing b")?;
        let fmod = attrs.first().copied().unwrap_or(0) != 0;
        // Integer Mod (MOSS codec's RVQ index arithmetic feeds i64 codes) — the f32 path would lose precision
        // above 2^24 and here the kernel is handed i64 tensors outright.
        if a_in.dtype() == DType::I64 {
            let a = a_in.expect_i64("a")?;
            let b = b_in.expect_i64("b")?;
            let n = a.len().min(b.len());
            let rem = |i: usize| -> i64 { if b[i] == 0 { 0 } else { a[i] % b[i] } };
            // The output slot's dtype is whatever the arena allocated for this node (the ONNX importer sometimes
            // types Mod's output as F32 even for integer operands; GPU backends preserve that slot).
            let od = output.dtype();
            match output {
                CpuTensorMut::I64 { data, .. } => {
                    let n = n.min(data.len());
                    for i in 0..n {
                        data[i] = rem(i);
                    }
                }
                CpuTensorMut::I32 { data, .. } => {
                    let n = n.min(data.len());
                    for i in 0..n {
                        data[i] = rem(i) as i32;
                    }
                }
                CpuTensorMut::F32 { data, .. } => {
                    let n = n.min(data.len());
                    for i in 0..n {
                        data[i] = rem(i) as f32;
                    }
                }
                _ => {
                    return Err(format!(
                        "onnx.Mod: unsupported output dtype {od:?} for i64 inputs"
                    ));
                }
            }
            return Ok(());
        }
        let a = a_in.expect_f32("a")?;
        let b = b_in.expect_f32("b")?;
        let out = output.expect_f32_mut("out")?;
        let n = a.len().min(b.len()).min(out.len());
        for i in 0..n {
            out[i] = if fmod {
                a[i] % b[i]
            } else {
                let q = (a[i] / b[i]).trunc();
                a[i] - q * b[i]
            };
        }
        Ok(())
    }
}

impl CpuKernel for IsNaNKernel {
    fn name(&self) -> &str {
        IS_NAN
    }

    fn execute(
        &self,
        inputs: &[CpuTensorRef<'_>],
        output: CpuTensorMut<'_>,
        _attrs: &[u8],
    ) -> Result<(), String> {
        let x = inputs
            .first()
            .ok_or("onnx.IsNaN: missing input")?
            .expect_f32("x")?;
        let out = output.expect_bool_mut("out")?;
        let n = x.len().min(out.len());
        for i in 0..n {
            out[i] = u8::from(x[i].is_nan());
        }
        Ok(())
    }
}

/// Register generic ONNX reference kernels (Mod, IsNaN, …).
pub fn register_onnx_reference_kernels() {
    register_cpu_kernel(Arc::new(ModKernel));
    register_cpu_kernel(Arc::new(IsNaNKernel));
    crate::onnx_indexing::register_onnx_indexing_kernels();
}
