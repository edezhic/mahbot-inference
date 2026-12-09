// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host-side `Op::Scan` / nested-body ops for wgpu arenas.
//!
//! Scan / HostOp / indexing go through [`mahbot_rlx_gpu_host`] (span-rebased). Concat
//! and Expand stay here — they need per-piece reads on sharded arenas.
//!
//! Structural host steps (Expand / Narrow / Transpose / Concat) optionally
//! share a [`HostTensorCache`] with HostOp/Conv so Kitten discrete Vulkan can
//! stay on the host across ~900 PCIe round-trips per infer.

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

/// The bound every operand read of the generic host route is checked against, at the
/// one runner the route stages through.
///
/// Every host step carries its operands as `(offset, shape)`, and the read
/// `mahbot_rlx_gpu_host` makes of each is [`crate::buffer::unstageable_reason`]'s question,
/// asked with the bytes the arena's record holds for that operand's storage: the plan's
/// slot where a *parameter's* storage is in the activation arena, the weight buffer's own
/// sizing where it is parked. Only the operands `param_operands` flags are judged — the
/// record is keyed by byte offset alone, so an operand that is not a *parameter's*
/// storage is left alone whatever the record holds at its offset (`lower::host_op_step`
/// records the flags when the step is emitted). An activation's slot holds one f32 lane
/// per element by construction, so its read always fits and skipping it hides no overrun.
///
/// This is one of the two places "the read never runs past the operand" is held, and the
/// one for the sites that reach the route without a plan-time check
/// (`lower::assert_host_route_stageable` runs only for the ops the ceiling rule hands
/// over): an op with no GPU kernel, a non-contiguous reduce, a non-last-axis softmax. The
/// other is [`assert_read_fits`], which covers the structural hosts.
///
/// [`run_scan`] and [`run_indexing`] are covered by neither, by design rather than by
/// oversight: `mahbot_rlx_gpu_host` stages each as one span over every operand, and
/// `run_indexing` may mirror the whole arena. No case has been established in which a
/// parameter narrower than four bytes per element reaches either.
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

/// The same question asked by a structural host step (Expand / Narrow / Transpose /
/// Concat), which reads one f32 lane per element but knows only its operands' byte
/// offsets and element counts — not their declared encodings ([`assert_host_reads_fit`]'s
/// `Shape`s come from a `HostOpDesc` these steps do not carry).
///
/// So this is the slot half of [`crate::buffer::unstageable_reason`] alone: `4 * elems`
/// bytes against what the arena's record holds at `off`, which is exactly the read these
/// steps make and exactly the flat plan's native slot for a two-byte parameter. The
/// encoding half — a raw `U8`/`I8`/`BF16` parameter, or one declared wider than a lane —
/// these steps cannot ask, because a descriptor here carries no operand encoding; where
/// such an operand reaches a route that does carry its shape,
/// `lower::assert_host_route_stageable` and [`assert_host_reads_fit`] refuse it, and none
/// has been established at a structural step.
///
/// What they *cannot ask* is not what they may *name*: the refusal reads the operand's
/// declared encoding out of the same record the bound came from
/// ([`crate::buffer::ParamStorage::dtype`]) rather than from a stand-in, and stays silent
/// about the encoding where the record cannot attribute one to that offset.
///
/// `param_operand` is whether the graph called this operand a parameter's storage (the
/// flag the step carried); only then is the record asked, for the reason
/// [`assert_host_reads_fit`] gives.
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

/// The structural host steps' slot-half bound. Pure, so the arm that reports an
/// *unattributable* encoding — the record's `dtype` is `None` where two parameters'
/// storages reach one offset — is reachable by a check that needs no device:
/// `an_unattributable_encoding_is_refused`.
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
    // Packed staging: sharded Kitten arenas would otherwise D2H multi-GiB
    // contiguous spans between far-apart operands on every HostOp.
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
    // Defer H2D when a mirror is active — Expand→HostOp/BufferCopy(host) stay
    // on the CPU. Device-reading steps (GPU BufferCopy, Gather, MatMul, …)
    // flush first via `run.rs`. Opt out with `RLX_WGPU_HOST_EAGER_H2D=1`.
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

/// Host Concat for tensors that cannot share one wgpu storage bind window
/// (e.g. a 0.5 GiB Concat input at arena offset 0 and an output near 8 GiB on
/// a sharded F5 DiT arena). Reads each input separately so the span need not
/// be contiguous.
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

/// Write selected Concat pieces into `dst` at the given axis starts. When
/// `clear` is false, leaves other columns untouched (GPU already filled them).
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

/// `queue.write_buffer` can fail or truncate on very large payloads (Metal
/// staging). Write in ≤64 MiB chunks.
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

/// Host Expand (broadcast) — used when the GPU path cannot cover the full
/// output on a sharded arena.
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
    // `.max(1)` is for RANK 0 — a scalar has no dims but one element. It must
    // not be applied to a rank>0 shape carrying a zero extent, which has no
    // elements at all: the old unconditional `.max(1)` turned `[0, 4]` into one
    // element and the indexing loop below then evaluated `rem % 0`. That is
    // unreachable on Metal (Expand is native there) but live on Vulkan/DX12,
    // which host-stage it — caught by running this suite on Linux/lavapipe.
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
        // Nothing to write. Returning early leaves every other tensor in the
        // arena untouched, which is what an empty output means.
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

/// Host transpose for a virtual arena. Read and write only the operand spans,
/// avoiding a multi-gigabyte contiguous staging allocation between shards.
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

/// Host Narrow for virtual arenas. It stages the source tensor independently
/// and writes each selected row directly to the destination slot.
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

    /// The refusal for an operand whose encoding the record cannot attribute — two
    /// parameters' storages reach the offset — is emitted by one branch, reached only from
    /// the structural host steps' net. Executed here without a device.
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
