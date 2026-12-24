// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host-side GGUF / MLX `Op::DequantMatMul` for wgpu arenas (CPU dequant fallback).
//!
//! GGUF packed U8 weights live inline in the arena, and when the GPU `dequant_gguf`
//! path is unavailable this does D2H → `mahbot_rlx_cpu::gguf_matmul` → H2D. Scheme
//! ids match the GPU kernels. MLX affine / mxfp weights run D2H →
//! [`mahbot_rlx_mlx_io`] dequant-matmul → H2D, used when GPU kernels are disabled
//! (`RLX_MLX_DEQUANT_GPU_DISABLE`) or as a reference fallback.

use crate::buffer::Arena;
use crate::host_stage::{DeviceArena, WgpuArena, dtoh_packed_bytes};
use mahbot_rlx_ir::quant::QuantScheme;
use mahbot_rlx_mlx_io::{
    dequant_matvec_affine, dequant_mxfp4_f32, dequant_mxfp8_f32, pack_factor,
    validate_dequant_matmul_dims,
};
use std::sync::atomic::{AtomicU64, Ordering};

// Host-delegate phase profiling (RLX_HD_PROFILE=1): ns per phase, accumulated
// across every DequantMatMul/grouped call and dumped each call.
static HD_SYNC_NS: AtomicU64 = AtomicU64::new(0);
static HD_DTOH_NS: AtomicU64 = AtomicU64::new(0);
static HD_COMPUTE_NS: AtomicU64 = AtomicU64::new(0);
static HD_HTOD_NS: AtomicU64 = AtomicU64::new(0);
static HD_CALLS: AtomicU64 = AtomicU64::new(0);

fn hd_prof() -> bool {
    mahbot_rlx_ir::env::flag("RLX_HD_PROFILE")
}

fn hd_dump() {
    let ms = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64 / 1e6;
    eprintln!(
        "[HD-PROFILE] calls={} sync={:.0}ms dtoh={:.0}ms compute={:.0}ms htod={:.0}ms",
        HD_CALLS.load(Ordering::Relaxed),
        ms(&HD_SYNC_NS),
        ms(&HD_DTOH_NS),
        ms(&HD_COMPUTE_NS),
        ms(&HD_HTOD_NS),
    );
}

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

/// When set, MLX `DequantMatMul` runs on the host instead of on GPU kernels.
pub fn mlx_dequant_gpu_disabled() -> bool {
    mahbot_rlx_ir::env::flag("RLX_MLX_DEQUANT_GPU_DISABLE")
}

fn bpp_for_bits(bits: u8) -> usize {
    match bits {
        3 | 6 => 3,
        5 => 5,
        _ => 1,
    }
}

fn mlx_weight_bytes(scheme: QuantScheme, k: usize, n: usize) -> Result<usize, String> {
    validate_dequant_matmul_dims(scheme, k, n, None).map_err(|e| e.to_string())?;
    match scheme {
        QuantScheme::MlxAffine { bits, group_size } => {
            let gs = group_size as usize;
            let n_groups = k / gs;
            let pf = pack_factor(bits as u32).map_err(|e| e.to_string())? as usize;
            let packs = gs / pf;
            Ok(n * n_groups * packs * bpp_for_bits(bits))
        }
        QuantScheme::MlxMxfp4 { .. } => Ok(n * k / 2),
        QuantScheme::MlxMxfp8 { .. } => Ok(n * k),
        other => Err(format!("mahbot-rlx-wgpu mlx: unexpected scheme {other:?}")),
    }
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

pub fn run_dequant_matmul_mlx(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    m: usize,
    k: usize,
    n: usize,
    scheme: mahbot_rlx_ir::quant::QuantScheme,
    x_byte_off: usize,
    w_byte_off: usize,
    scale_byte_off: usize,
    zp_byte_off: usize,
    out_byte_off: usize,
) {
    let mut a = WgpuArena::new(arena, device, queue);
    run_dequant_matmul_mlx_staged(
        &mut a,
        m,
        k,
        n,
        scheme,
        x_byte_off,
        w_byte_off,
        scale_byte_off,
        zp_byte_off,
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

/// Syncs around D2H/H2D.
fn run_dequant_matmul_mlx_staged<A: DeviceArena>(
    a: &mut A,
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
    x_byte_off: usize,
    w_byte_off: usize,
    scale_byte_off: usize,
    zp_byte_off: usize,
    out_byte_off: usize,
) {
    let prof = hd_prof();
    let tt = std::time::Instant::now();
    a.sync();
    if prof {
        HD_SYNC_NS.fetch_add(tt.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    let tt = std::time::Instant::now();
    let mut x_bytes = vec![0u8; m * k * 4];
    a.dtoh(x_byte_off, &mut x_bytes);
    let x_host: &[f32] = bytemuck::cast_slice(&x_bytes);

    let w_len = match mlx_weight_bytes(scheme, k, n) {
        Ok(n) => n,
        Err(e) => panic!("mahbot-rlx-wgpu mlx: {e}"),
    };
    let w_host = dtoh_packed_bytes(a, w_byte_off, w_len);
    if prof {
        HD_DTOH_NS.fetch_add(tt.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    if let Err(e) = validate_dequant_matmul_dims(scheme, k, n, Some(w_host.len())) {
        panic!("mahbot-rlx-wgpu mlx: {e}");
    }

    let out = match scheme {
        QuantScheme::MlxAffine { bits, group_size } => {
            let gs = group_size as usize;
            let n_groups = k / gs;
            let tt = std::time::Instant::now();
            let mut scale_bytes = vec![0u8; n * n_groups * 4];
            a.dtoh(scale_byte_off, &mut scale_bytes);
            let scales: &[f32] = bytemuck::cast_slice(&scale_bytes);
            let mut bias_bytes = vec![0u8; n * n_groups * 4];
            a.dtoh(zp_byte_off, &mut bias_bytes);
            let biases: &[f32] = bytemuck::cast_slice(&bias_bytes);
            if prof {
                HD_DTOH_NS.fetch_add(tt.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            // Fused per-row matvec, parallel over n and no n×k f32 materialization:
            // m is the token count, so loop rows and let each matvec use the cores.
            let tt = std::time::Instant::now();
            let mut v = vec![0f32; m * n];
            for (i, out_row) in v.chunks_mut(n).enumerate() {
                let xi = &x_host[i * k..(i + 1) * k];
                match dequant_matvec_affine(
                    xi,
                    &w_host,
                    scales,
                    biases,
                    bits as u32,
                    group_size,
                    k,
                    n,
                ) {
                    Ok(o) => out_row.copy_from_slice(&o),
                    Err(e) => panic!("mahbot-rlx-wgpu mlx affine matvec: {e}"),
                }
            }
            if prof {
                HD_COMPUTE_NS.fetch_add(tt.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            v
        }
        QuantScheme::MlxMxfp4 { group_size } => {
            let gs = group_size as usize;
            let n_groups = k / gs;
            let scales_u8 = dtoh_packed_bytes(a, scale_byte_off, n * n_groups);
            let w_f = match dequant_mxfp4_f32(&w_host, &scales_u8, group_size, n, n_groups) {
                Ok(v) => v,
                Err(e) => panic!("mahbot-rlx-wgpu mlx mxfp4: {e}"),
            };
            matmul_nk(x_host, &w_f, m, k, n)
        }
        QuantScheme::MlxMxfp8 { group_size } => {
            let gs = group_size as usize;
            let n_groups = k / gs;
            let scales_u8 = dtoh_packed_bytes(a, scale_byte_off, n * n_groups);
            let w_f = match dequant_mxfp8_f32(&w_host, &scales_u8, group_size, n, n_groups) {
                Ok(v) => v,
                Err(e) => panic!("mahbot-rlx-wgpu mlx mxfp8: {e}"),
            };
            matmul_nk(x_host, &w_f, m, k, n)
        }
        other => panic!("mahbot-rlx-wgpu mlx: unexpected scheme {other:?}"),
    };

    let tt = std::time::Instant::now();
    a.htod(out_byte_off, bytemuck::cast_slice(&out));
    if prof {
        HD_HTOD_NS.fetch_add(tt.elapsed().as_nanos() as u64, Ordering::Relaxed);
        HD_CALLS.fetch_add(1, Ordering::Relaxed);
        hd_dump();
    }
}

fn matmul_nk(x: &[f32], w_nk: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0f32;
            for p in 0..k {
                acc += x[i * k + p] * w_nk[j * k + p];
            }
            out[i * n + j] = acc;
        }
    }
    out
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
