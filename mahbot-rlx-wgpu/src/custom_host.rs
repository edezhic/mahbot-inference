// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Generic host-delegate for `Op::Custom("onnx.*")` on wgpu arenas: stage slots →
//! re-encode to the operand's declared dtype → run the registered `mahbot-rlx-cpu`
//! kernel → cast the result back to f32 slots. Each operand is one f32 lane per element,
//! except U8/I8, which the lowering guarantees are byte-packed (one byte per element).

use crate::buffer::Arena;
use crate::host_stage::{DeviceArena, WgpuArena};
use mahbot_rlx_ir::{DType, Shape};

/// Whether a generic host-delegate exists for `name`.
pub fn has_host_kernel(name: &str) -> bool {
    mahbot_rlx_cpu::onnx_ref::register_onnx_reference_kernels();
    mahbot_rlx_cpu::op_registry::lookup_cpu_kernel(name).is_some()
}

/// Bytes per element the bridge expects in the f32-uniform arena: one packed byte for U8/I8,
/// one f32 lane for every other real dtype. Complex dtypes have no such slot and are refused.
pub fn host_slot_bytes(dtype: DType) -> usize {
    match dtype {
        DType::U8 | DType::I8 => 1,
        DType::F32
        | DType::F16
        | DType::BF16
        | DType::I64
        | DType::I32
        | DType::I16
        | DType::U32
        | DType::Bool => 4,
        DType::F64 | DType::C64 | DType::C128 => unsupported(dtype),
    }
}

fn unsupported(dtype: DType) -> ! {
    panic!("mahbot-rlx-wgpu custom-op: unsupported dtype {dtype:?} for the f32-slot bridge")
}

pub fn f32_slots_to_dtype(f: &[f32], dtype: DType) -> Vec<u8> {
    match dtype {
        DType::F32 => f.iter().flat_map(|x| x.to_le_bytes()).collect(),
        DType::F16 => f
            .iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect(),
        DType::BF16 => f
            .iter()
            .flat_map(|&x| half::bf16::from_f32(x).to_le_bytes())
            .collect(),
        DType::I64 => f.iter().flat_map(|&x| (x as i64).to_le_bytes()).collect(),
        DType::I32 => f.iter().flat_map(|&x| (x as i32).to_le_bytes()).collect(),
        DType::I16 => f.iter().flat_map(|&x| (x as i16).to_le_bytes()).collect(),
        DType::I8 => f.iter().map(|&x| x as i8 as u8).collect(),
        DType::U32 => f.iter().flat_map(|&x| (x as u32).to_le_bytes()).collect(),
        DType::U8 => f.iter().map(|&x| x as u8).collect(),
        DType::Bool => f.iter().map(|&x| u8::from(x != 0.0)).collect(),
        DType::F64 | DType::C64 | DType::C128 => unsupported(dtype),
    }
}

pub fn dtype_bytes_to_f32(b: &[u8], dtype: DType) -> Vec<f32> {
    match dtype {
        DType::F32 => b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        DType::F16 => b
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_le_bytes(*c).to_f32())
            .collect(),
        DType::BF16 => b
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_le_bytes(*c).to_f32())
            .collect(),
        DType::I64 => b
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c) as f32)
            .collect(),
        DType::I32 => b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c) as f32)
            .collect(),
        DType::I16 => b
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c) as f32)
            .collect(),
        DType::I8 => b.iter().map(|&x| x as i8 as f32).collect(),
        DType::U32 => b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c) as f32)
            .collect(),
        DType::U8 | DType::Bool => b.iter().map(|&x| x as f32).collect(),
        DType::F64 | DType::C64 | DType::C128 => unsupported(dtype),
    }
}

/// Offsets are **byte** offsets into an f32-uniform arena whose slot layout the lowering
/// guarantees matches [`host_slot_bytes`]: one f32 lane per element, or one packed byte per
/// element for U8/I8.
pub fn run_custom_host_bytes<A: DeviceArena>(
    a: &mut A,
    name: &str,
    in_specs: &[(usize, Shape)],
    out_byte_off: usize,
    out_shape: &Shape,
    attrs: &[u8],
) {
    let _ = has_host_kernel(name);
    a.sync();

    let mut in_bufs: Vec<Vec<u8>> = Vec::with_capacity(in_specs.len());
    for &(byte_off, ref sh) in in_specs {
        let n = sh.num_elements().unwrap_or(0);
        if host_slot_bytes(sh.dtype()) == 1 {
            // U8/I8 are byte-packed, 4 elements per f32 slot: read the raw dtype
            // bytes, never one f32 slot per element.
            in_bufs.push(crate::host_stage::dtoh_packed_bytes(a, byte_off, n));
        } else {
            let mut raw = vec![0u8; n * 4];
            if n > 0 {
                a.dtoh(byte_off, &mut raw);
            }
            let f: &[f32] = bytemuck::cast_slice(&raw);
            in_bufs.push(f32_slots_to_dtype(f, sh.dtype()));
        }
    }
    let in_pairs: Vec<(&[u8], &Shape)> = in_bufs
        .iter()
        .zip(in_specs.iter())
        .map(|(buf, (_, sh))| (buf.as_slice(), sh))
        .collect();

    let out_n = out_shape.num_elements().unwrap_or(0);
    let mut out = vec![0u8; out_n * out_shape.dtype().size_bytes()];
    mahbot_rlx_cpu::op_registry::run_custom_op_host(name, &in_pairs, (&mut out, out_shape), attrs)
        .unwrap_or_else(|e| panic!("mahbot-rlx-wgpu custom-op '{name}': {e}"));

    if mahbot_rlx_ir::env::flag("RLX_DBG_CUSTOM") {
        eprintln!(
            "[wgpu-custom-host] {name} out_off={out_byte_off} out_dtype={:?} out_n={out_n} in={:?}",
            out_shape.dtype(),
            in_specs
                .iter()
                .map(|(o, s)| (*o, s.dtype(), s.num_elements()))
                .collect::<Vec<_>>(),
        );
    }
    if out_n == 0 {
        return;
    }
    if host_slot_bytes(out_shape.dtype()) == 1 {
        // Byte-packed output: raw dtype bytes, padded to the allocated f32-slot
        // boundary.
        let mut packed = out;
        packed.resize(out_n.next_multiple_of(4), 0);
        a.htod(out_byte_off, &packed);
    } else {
        let out_f32 = dtype_bytes_to_f32(&out, out_shape.dtype());
        if !out_f32.is_empty() {
            a.htod(out_byte_off, bytemuck::cast_slice(&out_f32));
        }
    }
}

pub fn run_custom_host(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    name: &str,
    in_specs: &[(usize, Shape)],
    out_byte_off: usize,
    out_shape: &Shape,
    attrs: &[u8],
) {
    let mut a = WgpuArena::new(arena, device, queue);
    run_custom_host_bytes(&mut a, name, in_specs, out_byte_off, out_shape, attrs);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_dtypes_round_trip_through_slots() {
        let vals = [0.0f32, 1.0, -2.5, 0.5, 3.0];
        for dtype in [DType::F16, DType::BF16] {
            let bytes = f32_slots_to_dtype(&vals, dtype);
            assert_eq!(
                bytes.len(),
                vals.len() * 2,
                "{dtype:?} encodes two bytes an element"
            );
            assert_eq!(
                dtype_bytes_to_f32(&bytes, dtype),
                vals.to_vec(),
                "{dtype:?}"
            );
        }
        assert_eq!(dtype_bytes_to_f32(&[0x00, 0x3C], DType::F16), vec![1.0]);
    }

    #[test]
    #[should_panic(expected = "unsupported dtype")]
    fn complex_dtype_is_refused() {
        let _ = f32_slots_to_dtype(&[1.0], DType::C64);
    }
}
