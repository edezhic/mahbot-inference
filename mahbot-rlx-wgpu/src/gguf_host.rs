// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host-side GGUF `Op::DequantMatMul` for wgpu arenas (CPU dequant fallback).
//!
//! GGUF packed U8 weights live inline in the arena, and when the GPU `dequant_gguf`
//! path is unavailable this does D2H → `mahbot_rlx_cpu::gguf_matmul` → H2D. Scheme
//! ids match the GPU kernels.

use crate::buffer::Arena;
use crate::host_stage::{DeviceArena, WgpuArena, dtoh_packed_bytes};
use mahbot_rlx_ir::quant::QuantScheme;

pub fn gguf_scheme_id(scheme: QuantScheme) -> u32 {
    scheme
        .gpu_dequant_scheme_id()
        .unwrap_or_else(|| panic!("mahbot-rlx-wgpu gguf: unsupported scheme {scheme:?}"))
}

pub fn scheme_from_id(scheme_id: u32) -> QuantScheme {
    QuantScheme::from_gpu_dequant_scheme_id(scheme_id)
        .unwrap_or_else(|| panic!("mahbot-rlx-wgpu gguf: bad scheme_id {scheme_id}"))
}

/// Write packed bytes; aligned uploads skip the RMW round-trip.
#[cfg(test)]
fn upload_param_bytes<A: DeviceArena>(a: &mut A, byte_off: usize, data: &[u8]) {
    if data.is_empty() {
        return;
    }
    if byte_off.is_multiple_of(4) && data.len().is_multiple_of(4) {
        a.htod(byte_off, data);
        return;
    }
    let start_f32 = byte_off / 4;
    let end_f32 = (byte_off + data.len()).div_ceil(4);
    let mut words = vec![0u8; (end_f32 - start_f32) * 4];
    a.dtoh(start_f32 * 4, &mut words);
    words[byte_off % 4..byte_off % 4 + data.len()].copy_from_slice(data);
    a.htod(start_f32 * 4, &words);
}

pub fn run_dequant_matmul_gguf(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    m: usize,
    k: usize,
    n: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    out_byte_off: usize,
) {
    let mut a = WgpuArena::new(arena, device, queue);
    run_dequant_matmul_gguf_staged(
        &mut a,
        m,
        k,
        n,
        scheme_id,
        x_byte_off,
        w_byte_off,
        out_byte_off,
    );
}

/// Syncs around D2H/H2D.
fn run_dequant_matmul_gguf_staged<A: DeviceArena>(
    a: &mut A,
    m: usize,
    k: usize,
    n: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    out_byte_off: usize,
) {
    let scheme = scheme_from_id(scheme_id);
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let block_elems = scheme.gguf_block_size() as usize;
    let total_bytes = (k * n) / block_elems * block_bytes;

    a.sync();

    let mut x_bytes = vec![0u8; m * k * 4];
    a.dtoh(x_byte_off, &mut x_bytes);
    let x_host: &[f32] = bytemuck::cast_slice(&x_bytes);

    let w_host = dtoh_packed_bytes(a, w_byte_off, total_bytes);

    let mut out_host = vec![0f32; m * n];
    mahbot_rlx_cpu::gguf_matmul::gguf_matmul_bt(x_host, &w_host, &mut out_host, m, k, n, scheme);

    a.htod(out_byte_off, bytemuck::cast_slice(&out_host));
}

#[cfg(test)]
mod tests {
    use super::*;

    struct VecArena {
        data: Vec<u8>,
    }
    impl DeviceArena for VecArena {
        fn arena_bytes(&self) -> usize {
            self.data.len()
        }
        fn sync(&mut self) {}
        fn dtoh(&mut self, byte_off: usize, dst: &mut [u8]) {
            dst.copy_from_slice(&self.data[byte_off..byte_off + dst.len()]);
        }
        fn htod(&mut self, byte_off: usize, src: &[u8]) {
            self.data[byte_off..byte_off + src.len()].copy_from_slice(src);
        }
    }

    #[test]
    fn gguf_packed_upload_rmw_and_aligned() {
        let mut arena = VecArena {
            data: vec![0u8; 16],
        };
        upload_param_bytes(&mut arena, 0, &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(&arena.data[..8], &[1, 2, 3, 4, 5, 6, 7, 8]);
        // Unaligned RMW splice of 3 bytes at offset 1.
        upload_param_bytes(&mut arena, 1, &[0xAA, 0xBB, 0xCC]);
        assert_eq!(arena.data[0], 1);
        assert_eq!(&arena.data[1..4], &[0xAA, 0xBB, 0xCC]);
        assert_eq!(&arena.data[4..8], &[5, 6, 7, 8]);
    }
}
