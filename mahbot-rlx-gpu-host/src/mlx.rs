// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host-side MLX affine / mxfp `Op::DequantMatMul`: D2H → [`mahbot_rlx_mlx_io`]
//! dequant-matmul → H2D, used when GPU kernels are disabled
//! (`RLX_MLX_DEQUANT_GPU_DISABLE`) or as a reference fallback.

use crate::{DeviceArena, dtoh_packed_bytes};
use mahbot_rlx_ir::quant::QuantScheme;
use mahbot_rlx_mlx_io::{
    dequant_matvec_affine, dequant_mxfp4_f32, dequant_mxfp8_f32, pack_factor,
    validate_dequant_matmul_dims,
};

// Host-delegate phase profiling (RLX_HD_PROFILE=1): ns per phase, accumulated
// across every DequantMatMul/grouped call and dumped each call.
use std::sync::atomic::{AtomicU64, Ordering};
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
        other => Err(format!(
            "mahbot-rlx-gpu-host mlx: unexpected scheme {other:?}"
        )),
    }
}

/// Syncs around D2H/H2D.
pub fn run_dequant_matmul_mlx<A: DeviceArena>(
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
        Err(e) => panic!("mahbot-rlx-gpu-host mlx: {e}"),
    };
    let w_host = dtoh_packed_bytes(a, w_byte_off, w_len);
    if prof {
        HD_DTOH_NS.fetch_add(tt.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    if let Err(e) = validate_dequant_matmul_dims(scheme, k, n, Some(w_host.len())) {
        panic!("mahbot-rlx-gpu-host mlx: {e}");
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
                    Err(e) => panic!("mahbot-rlx-gpu-host mlx affine matvec: {e}"),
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
                Err(e) => panic!("mahbot-rlx-gpu-host mlx mxfp4: {e}"),
            };
            matmul_nk(x_host, &w_f, m, k, n)
        }
        QuantScheme::MlxMxfp8 { group_size } => {
            let gs = group_size as usize;
            let n_groups = k / gs;
            let scales_u8 = dtoh_packed_bytes(a, scale_byte_off, n * n_groups);
            let w_f = match dequant_mxfp8_f32(&w_host, &scales_u8, group_size, n, n_groups) {
                Ok(v) => v,
                Err(e) => panic!("mahbot-rlx-gpu-host mlx mxfp8: {e}"),
            };
            matmul_nk(x_host, &w_f, m, k, n)
        }
        other => panic!("mahbot-rlx-gpu-host mlx: unexpected scheme {other:?}"),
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
