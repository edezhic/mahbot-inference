// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host-side `Op::Scan` / nested-body ops for wgpu arenas.

use crate::buffer::Arena;
use crate::host_stage::WgpuArena;
use mahbot_rlx_cpu::thunk::{HostOpDesc, ScanHostDesc};
use mahbot_rlx_gpu_host::{DeviceArena, HostTensorCache};
use std::sync::Arc;

pub fn run_scan(arena: &Arena, device: &wgpu::Device, queue: &wgpu::Queue, desc: &ScanHostDesc) {
    let mut a = WgpuArena {
        arena,
        device,
        queue,
        size_bytes: 0,
    };
    mahbot_rlx_gpu_host::run_scan_span(&mut a, desc.clone());
}

pub fn run_host_op(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    desc: &HostOpDesc,
    param_operands: &[bool],
) {
    run_host_op_with_cache(arena, device, queue, desc, param_operands, None);
}

/// The bound every operand read of the generic host route is checked against, at the one runner the
/// route stages through. Only the operands `param_operands` flags are judged — the record is keyed
/// by byte offset alone, so an operand that is not a *parameter's* storage is left alone whatever
/// the record holds at its offset (`lower::host_op_step` records the flags when the step is
/// emitted).
fn assert_host_reads_fit(
    arena: &Arena,
    op: mahbot_rlx_ir::OpKind,
    inputs: &[(usize, mahbot_rlx_ir::Shape)],
    param_operands: &[bool],
) {
    let operands = inputs
        .iter()
        .map(|(off, shape)| (*off, shape.dtype(), shape.num_elements().unwrap_or(0)));
    if let Some((off, dtype, reason)) =
        crate::buffer::first_unstageable_operand(&arena.param_slots, param_operands, operands)
    {
        crate::buffer::refuse_unstageable_operand(
            op,
            &format!("at {off:#x}, {}", crate::buffer::operand_location(off)),
            Some(dtype),
            reason,
        );
    }
}

/// The same question asked by a structural host step (Expand / Narrow / Transpose / Concat), which
/// reads one f32 lane per element but knows only its operands' byte offsets and element counts —
/// not their declared encodings ([`assert_host_reads_fit`]'s `Shape`s come from a `HostOpDesc`
/// these steps do not carry). The encoding half — a raw `U8`/`I8`/`BF16` parameter, or one declared
/// wider than a lane — these steps cannot ask, because a descriptor here carries no operand
/// encoding; where such an operand reaches a route that does carry its shape,
/// `lower::assert_host_route_stageable` and [`assert_host_reads_fit`] refuse it, and none has been
/// established at a structural step.
fn assert_read_fits(
    arena: &Arena,
    op: mahbot_rlx_ir::OpKind,
    off: usize,
    elems: usize,
    param_operand: bool,
) {
    if param_operand {
        judge_structural_read(op, off, elems, arena.param_storage_at(off));
    }
}

/// The structural host steps' slot-half bound. `an_unattributable_encoding_is_refused`.
fn judge_structural_read(
    op: mahbot_rlx_ir::OpKind,
    off: usize,
    elems: usize,
    storage: Option<crate::buffer::ParamStorage>,
) {
    let Some(storage) = storage else { return };
    if elems.saturating_mul(4) > storage.bytes {
        crate::buffer::refuse_unstageable_operand(
            op,
            &format!("at {off:#x}, {}", crate::buffer::operand_location(off)),
            storage.dtype,
            crate::buffer::Unstageable::SlotTooNarrow,
        );
    }
}

pub fn run_host_op_with_cache(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    desc: &HostOpDesc,
    param_operands: &[bool],
    cache: Option<&mut HostTensorCache>,
) {
    assert_host_reads_fit(arena, desc.op.kind(), &desc.inputs, param_operands);
    let mut a = WgpuArena {
        arena,
        device,
        queue,
        size_bytes: 0,
    };
    // Packed staging: sharded Kitten arenas would otherwise D2H multi-GiB contiguous spans between
    // far-apart operands on every HostOp.
    mahbot_rlx_gpu_host::run_host_op_packed_cached(&mut a, desc, cache);
}

pub fn run_indexing(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    thunk: &mahbot_rlx_cpu::thunk::IndexingThunk,
) {
    let max_buf = device.limits().max_buffer_size as usize;
    let mut a = WgpuArena {
        arena,
        device,
        queue,
        size_bytes: 0,
    };
    mahbot_rlx_gpu_host::run_indexing(&mut a, 0, thunk, max_buf);
}

fn load_f32(
    a: &mut WgpuArena<'_>,
    byte_off: usize,
    n: usize,
    mut cache: Option<&mut HostTensorCache>,
) -> Arc<[f32]> {
    if n == 0 {
        return Arc::from([]);
    }
    if let Some(c) = cache.as_ref() {
        if let Some(hit) = c.get_arc_covering(byte_off, n) {
            return hit;
        }
    }
    if let Some(c) = cache.as_mut() {
        c.flush_range(a, byte_off, n * 4);
    }
    let mut v = vec![0f32; n];
    a.dtoh(byte_off, bytemuck::cast_slice_mut(v.as_mut_slice()));
    Arc::from(v)
}

fn store_f32_out(
    arena: &Arena,
    _device: &wgpu::Device,
    queue: &wgpu::Queue,
    byte_off: usize,
    data: Vec<f32>,
    cache: Option<&mut HostTensorCache>,
) {
    if data.is_empty() {
        return;
    }
    // Defer H2D when a mirror is active — Expand→HostOp/BufferCopy(host) stay on the CPU.
    // Device-reading steps (GPU BufferCopy, Gather, MatMul, …) flush first via `run.rs`.
    let defer = cache.is_some() && !mahbot_rlx_ir::env::flag("RLX_WGPU_HOST_EAGER_H2D");
    if !defer {
        write_bytes_range_chunked(
            arena,
            queue,
            byte_off,
            bytemuck::cast_slice(data.as_slice()),
        );
    }
    if let Some(c) = cache {
        c.insert(byte_off, data, defer);
    }
}

pub fn run_concat_host(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    dst_byte_off: usize,
    outer: u32,
    inner: u32,
    total_axis: u32,
    inputs: &[(usize, u32, u32)],
    param_operands: &[bool],
) {
    run_concat_host_cached(
        arena,
        device,
        queue,
        dst_byte_off,
        outer,
        inner,
        total_axis,
        inputs,
        param_operands,
        None,
    );
}

pub fn run_concat_host_cached(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    dst_byte_off: usize,
    outer: u32,
    inner: u32,
    total_axis: u32,
    inputs: &[(usize, u32, u32)],
    param_operands: &[bool],
    cache: Option<&mut HostTensorCache>,
) {
    let starts: Vec<u32> = {
        let mut s = 0u32;
        inputs
            .iter()
            .map(|&(_, axis_len, _)| {
                let start = s;
                s += axis_len;
                start
            })
            .collect()
    };
    run_concat_host_pieces_cached(
        arena,
        device,
        queue,
        dst_byte_off,
        outer,
        inner,
        total_axis,
        inputs,
        &starts,
        param_operands,
        /*clear=*/ true,
        cache,
    );
}

pub fn run_concat_host_pieces(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    dst_byte_off: usize,
    outer: u32,
    inner: u32,
    total_axis: u32,
    inputs: &[(usize, u32, u32)],
    starts: &[u32],
    param_operands: &[bool],
    clear: bool,
) {
    run_concat_host_pieces_cached(
        arena,
        device,
        queue,
        dst_byte_off,
        outer,
        inner,
        total_axis,
        inputs,
        starts,
        param_operands,
        clear,
        None,
    );
}

pub fn run_concat_host_pieces_cached(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    dst_byte_off: usize,
    outer: u32,
    inner: u32,
    total_axis: u32,
    inputs: &[(usize, u32, u32)],
    starts: &[u32],
    param_operands: &[bool],
    clear: bool,
    mut cache: Option<&mut HostTensorCache>,
) {
    let outer = outer as usize;
    let inner = inner as usize;
    let total_axis = total_axis as usize;
    let row_stride = total_axis.saturating_mul(inner);
    let out_elems = outer.saturating_mul(row_stride);
    // Partial GPU+host concat must see device columns — no deferred mirror.
    let use_cache = clear;
    let mut a = WgpuArena {
        arena,
        device,
        queue,
        size_bytes: 0,
    };
    let mut out = if use_cache {
        vec![0f32; out_elems]
    } else {
        Vec::new()
    };
    for (i, &(src_off, axis_len, numel)) in inputs.iter().enumerate() {
        assert_read_fits(
            arena,
            mahbot_rlx_ir::OpKind::Concat,
            src_off,
            numel as usize,
            param_operands[i],
        );
        let copy_per_row = (axis_len as usize).saturating_mul(inner);
        let dst_col_off = (starts[i] as usize).saturating_mul(inner);
        let src = if use_cache {
            load_f32(&mut a, src_off, numel as usize, cache.as_deref_mut())
        } else {
            let bytes =
                arena.read_bytes_range(device, queue, src_off, (numel as usize).saturating_mul(4));
            Arc::from(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect::<Vec<_>>(),
            )
        };
        for o in 0..outer {
            let src_begin = o.saturating_mul(copy_per_row);
            let src_end = src_begin.saturating_add(copy_per_row).min(src.len());
            if src_begin >= src_end {
                continue;
            }
            if use_cache {
                let dst_begin = o.saturating_mul(row_stride).saturating_add(dst_col_off);
                out[dst_begin..dst_begin + (src_end - src_begin)]
                    .copy_from_slice(&src[src_begin..src_end]);
            } else {
                let dst = dst_byte_off.saturating_add(
                    o.saturating_mul(row_stride)
                        .saturating_add(dst_col_off)
                        .saturating_mul(4),
                );
                let bytes: Vec<u8> = src[src_begin..src_end]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                write_bytes_range_chunked(arena, queue, dst, &bytes);
            }
        }
    }
    if use_cache {
        store_f32_out(arena, device, queue, dst_byte_off, out, cache.take());
    }
}

fn write_bytes_range_chunked(arena: &Arena, queue: &wgpu::Queue, byte_off: usize, data: &[u8]) {
    const CHUNK: usize = 64 * 1024 * 1024;
    let mut off = 0;
    while off < data.len() {
        let n = (data.len() - off).min(CHUNK);
        let n = if off + n < data.len() { n & !3 } else { n };
        if n == 0 {
            break;
        }
        arena.write_bytes_range(queue, byte_off + off, &data[off..off + n]);
        off += n;
    }
}

pub fn run_expand_host(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    in_byte_off: usize,
    out_byte_off: usize,
    in_dims: &[u32],
    out_dims: &[u32],
    param_operand: bool,
) {
    run_expand_host_cached(
        arena,
        device,
        queue,
        in_byte_off,
        out_byte_off,
        in_dims,
        out_dims,
        param_operand,
        None,
    );
}

pub fn run_expand_host_cached(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    in_byte_off: usize,
    out_byte_off: usize,
    in_dims: &[u32],
    out_dims: &[u32],
    param_operand: bool,
    mut cache: Option<&mut HostTensorCache>,
) {
    let rank = out_dims.len();
    assert_eq!(in_dims.len(), rank);
    // `.max(1)` is for RANK 0 — a scalar has no dims but one element. It must not be applied to a
    // rank>0 shape carrying a zero extent, which has no elements at all: the old unconditional
    // `.max(1)` turned `[0, 4]` into one element and the indexing loop below then evaluated `rem % 0`.
    let elems = |dims: &[u32]| -> usize {
        if dims.is_empty() {
            1
        } else {
            dims.iter().map(|&d| d as usize).product::<usize>()
        }
    };
    let in_elems = elems(in_dims);
    let out_elems = elems(out_dims);
    if out_elems == 0 {
        return;
    }
    assert_read_fits(
        arena,
        mahbot_rlx_ir::OpKind::Expand,
        in_byte_off,
        in_elems,
        param_operand,
    );
    let mut a = WgpuArena {
        arena,
        device,
        queue,
        size_bytes: 0,
    };
    let src = load_f32(&mut a, in_byte_off, in_elems, cache.as_deref_mut());
    let mut in_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        in_strides[i] = in_strides[i + 1] * in_dims[i + 1] as usize;
    }
    for i in 0..rank {
        if in_dims[i] == 1 && out_dims[i] != 1 {
            in_strides[i] = 0;
        }
    }
    let mut out = vec![0f32; out_elems];
    for i in 0..out_elems {
        let mut rem = i;
        let mut src_idx = 0usize;
        for ax in (0..rank).rev() {
            let dim = out_dims[ax] as usize;
            let c = rem % dim;
            rem /= dim;
            src_idx += c * in_strides[ax];
        }
        out[i] = src[src_idx.min(src.len().saturating_sub(1))];
    }
    store_f32_out(arena, device, queue, out_byte_off, out, cache.take());
}

pub fn run_transpose_host(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    in_byte_off: usize,
    out_byte_off: usize,
    in_dims: &[u32],
    out_dims: &[u32],
    in_strides: &[usize],
    param_operand: bool,
) {
    run_transpose_host_cached(
        arena,
        device,
        queue,
        in_byte_off,
        out_byte_off,
        in_dims,
        out_dims,
        in_strides,
        param_operand,
        None,
    );
}

pub fn run_transpose_host_cached(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    in_byte_off: usize,
    out_byte_off: usize,
    in_dims: &[u32],
    out_dims: &[u32],
    in_strides: &[usize],
    param_operand: bool,
    mut cache: Option<&mut HostTensorCache>,
) {
    let rank = out_dims.len();
    assert_eq!(in_dims.len(), rank);
    assert_eq!(in_strides.len(), rank);
    let in_elems = in_dims
        .iter()
        .fold(1usize, |n, &d| n.saturating_mul(d as usize));
    let out_elems = out_dims
        .iter()
        .fold(1usize, |n, &d| n.saturating_mul(d as usize));
    assert_read_fits(
        arena,
        mahbot_rlx_ir::OpKind::Transpose,
        in_byte_off,
        in_elems,
        param_operand,
    );
    let mut a = WgpuArena {
        arena,
        device,
        queue,
        size_bytes: 0,
    };
    let src = load_f32(&mut a, in_byte_off, in_elems, cache.as_deref_mut());
    let mut out = vec![0f32; out_elems];
    for (out_idx, dst) in out.iter_mut().enumerate() {
        let mut rem = out_idx;
        let mut src_idx = 0usize;
        for axis in (0..rank).rev() {
            let dim = out_dims[axis] as usize;
            let coord = rem % dim;
            rem /= dim;
            src_idx = src_idx.saturating_add(coord.saturating_mul(in_strides[axis]));
        }
        *dst = src[src_idx];
    }
    store_f32_out(arena, device, queue, out_byte_off, out, cache.take());
}

#[allow(clippy::too_many_arguments)]
pub fn run_narrow_host(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    in_byte_off: usize,
    out_byte_off: usize,
    outer: u32,
    inner: u32,
    axis_in_size: u32,
    start: u32,
    axis_out_size: u32,
    param_operand: bool,
) {
    run_narrow_host_cached(
        arena,
        device,
        queue,
        in_byte_off,
        out_byte_off,
        outer,
        inner,
        axis_in_size,
        start,
        axis_out_size,
        param_operand,
        None,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn run_narrow_host_cached(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    in_byte_off: usize,
    out_byte_off: usize,
    outer: u32,
    inner: u32,
    axis_in_size: u32,
    start: u32,
    axis_out_size: u32,
    param_operand: bool,
    mut cache: Option<&mut HostTensorCache>,
) {
    let outer = outer as usize;
    let inner = inner as usize;
    let axis_in_size = axis_in_size as usize;
    let start = start as usize;
    let axis_out_size = axis_out_size as usize;
    assert!(start.saturating_add(axis_out_size) <= axis_in_size);
    let in_row = axis_in_size.saturating_mul(inner);
    let out_row = axis_out_size.saturating_mul(inner);
    assert_read_fits(
        arena,
        mahbot_rlx_ir::OpKind::Narrow,
        in_byte_off,
        outer.saturating_mul(in_row),
        param_operand,
    );
    let mut a = WgpuArena {
        arena,
        device,
        queue,
        size_bytes: 0,
    };
    let src = load_f32(
        &mut a,
        in_byte_off,
        outer.saturating_mul(in_row),
        cache.as_deref_mut(),
    );
    let mut out = vec![0f32; outer.saturating_mul(out_row)];
    for row in 0..outer {
        let src_start = row
            .saturating_mul(in_row)
            .saturating_add(start.saturating_mul(inner));
        let dst_start = row.saturating_mul(out_row);
        out[dst_start..dst_start + out_row].copy_from_slice(&src[src_start..src_start + out_row]);
    }
    store_f32_out(arena, device, queue, out_byte_off, out, cache.take());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unattributable_encoding_is_refused() {
        let caught = std::panic::catch_unwind(|| {
            judge_structural_read(
                mahbot_rlx_ir::OpKind::Narrow,
                0x100,
                4,
                Some(crate::buffer::ParamStorage {
                    bytes: 0,
                    dtype: None,
                }),
            )
        });
        let payload =
            caught.expect_err("a read past a bound the record cannot attribute must be refused");
        let msg = payload
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_default();
        assert!(
            msg.contains("Two parameters' storages share this offset"),
            "got {msg}"
        );
        assert!(msg.contains("not attributable"), "got {msg}");
    }
}
