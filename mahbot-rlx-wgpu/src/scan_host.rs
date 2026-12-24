// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host-side structural and generic host-op steps for wgpu arenas.

use crate::buffer::Arena;
use crate::host_stage::{DeviceArena, WgpuArena};
use mahbot_rlx_cpu::thunk::HostOpDesc;
use std::sync::Arc;

/// Host-side tensor mirror for consecutive HostOp / ConvHost chains, so
/// activations a prior host step produced are not re-DTOHed. Clear it whenever a
/// GPU compute pass may overwrite the arena.
#[derive(Default)]
pub struct HostTensorCache {
    /// Read mirror, keyed by byte offset. An entry can be longer than the
    /// tensor last written at its offset (see [`Self::insert`]).
    map: std::collections::HashMap<usize, std::sync::Arc<[f32]>>,
    /// Deferred device writes, in **host write order**: exactly the bytes each host
    /// step produced at its offset, nothing more. Mirror entries routinely overlap
    /// in the arena (a view aliasing its parent, a slot the planner reused), so
    /// overlapping writes must land in host order and must not carry a dead
    /// tenant's tail over a live tensor.
    pending: Vec<(usize, std::sync::Arc<[f32]>)>,
}

impl HostTensorCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.pending.clear();
    }

    pub fn has_deferred_writes(&self) -> bool {
        !self.pending.is_empty()
    }

    pub fn get(&self, byte_off: usize) -> Option<&[f32]> {
        self.map.get(&byte_off).map(|v| &v[..])
    }

    pub fn get_arc(&self, byte_off: usize) -> Option<std::sync::Arc<[f32]>> {
        self.map.get(&byte_off).cloned()
    }

    /// Cache hit when the mirror covers at least `n` f32s (HostOp may pad to
    /// `size_bytes` while Expand/Narrow ask for `num_elements`).
    pub fn get_arc_covering(&self, byte_off: usize, n: usize) -> Option<std::sync::Arc<[f32]>> {
        let hit = self.map.get(&byte_off)?;
        if hit.len() >= n {
            Some(hit.clone())
        } else {
            None
        }
    }

    pub fn is_dirty(&self, byte_off: usize) -> bool {
        self.pending.iter().any(|(o, _)| *o == byte_off)
    }

    fn drop_pending_at(&mut self, byte_off: usize) -> bool {
        let before = self.pending.len();
        self.pending.retain(|(o, _)| *o != byte_off);
        self.pending.len() != before
    }

    pub fn invalidate(&mut self, byte_off: usize) {
        self.map.remove(&byte_off);
        self.drop_pending_at(byte_off);
    }

    pub fn insert(&mut self, byte_off: usize, data: Vec<f32>, defer_htod: bool) {
        let data: std::sync::Arc<[f32]> = std::sync::Arc::from(data);
        if defer_htod {
            // An earlier pending write this one fully covers is redundant: this
            // one is newer than all of it.
            self.pending
                .retain(|(o, v)| *o != byte_off || v.len() > data.len());
            self.pending.push((byte_off, data.clone()));
        } else {
            // The caller just wrote `data` eagerly; an older deferred write must
            // not land on top of it later.
            self.drop_pending_at(byte_off);
        }
        // Preserve a longer entry's tail in the *mirror*: views alias their parent's
        // offset, and replacing outright would lose the parent's mirror beyond the
        // view. Only `data` is owed to the device (see `pending`).
        let merged: std::sync::Arc<[f32]> = match self.map.get(&byte_off) {
            Some(prev) if prev.len() > data.len() => {
                let mut v = prev.to_vec();
                v[..data.len()].copy_from_slice(&data);
                std::sync::Arc::from(v)
            }
            _ => data,
        };
        self.map.insert(byte_off, merged);
    }

    /// Flush every deferred write overlapping `[byte_off, byte_off + len)`, in host
    /// order — call before reading that range on a mirror miss. Matching only the
    /// exact key misses a write deferred *inside* the range (a KV row appended at
    /// `cache + pos·row`, then the cache read whole at `cache`).
    pub fn flush_range<A: DeviceArena>(&mut self, a: &mut A, byte_off: usize, len: usize) {
        let hi = byte_off + len;
        self.flush_if(a, |k, v| k < hi && byte_off < k + v.len() * 4);
    }

    /// Write all deferred host outputs to the device (call before a GPU pass),
    /// oldest write first.
    pub fn flush_to_device<A: DeviceArena>(&mut self, a: &mut A) {
        self.flush_if(a, |_, _| true);
    }

    /// Flush the deferred writes at one offset, before a cache-miss D2H that would
    /// otherwise read zeros.
    pub fn flush_offset<A: DeviceArena>(&mut self, a: &mut A, byte_off: usize) {
        self.flush_if(a, |k, _| k == byte_off);
    }

    /// H2D every pending write `hit` selects, oldest first, dropping it from the
    /// pending list; unselected writes stay in host order.
    fn flush_if<A: DeviceArena>(&mut self, a: &mut A, hit: impl Fn(usize, &[f32]) -> bool) {
        self.pending.retain(|(off, v)| {
            if hit(*off, v) {
                if !v.is_empty() {
                    a.htod(*off, bytemuck::cast_slice(&v[..]));
                }
                false
            } else {
                true
            }
        });
    }
}

/// Per-tensor HostOp staging for sharded / multi-GiB arenas: it never mirrors
/// the contiguous gap between operands, which is required when inputs sit on
/// different bind stripes.
pub fn run_host_op_packed_cached<A: DeviceArena>(
    a: &mut A,
    desc: &HostOpDesc,
    mut cache: Option<&mut HostTensorCache>,
) {
    use mahbot_rlx_cpu::thunk::eval_single_op_f32;
    a.sync();
    if mahbot_rlx_ir::env::flag("RLX_WGPU_DBG_HOST_OP") {
        eprintln!(
            "[host_op] {:?} out={:?} out_off={:#x} ins={:?}",
            desc.op.kind(),
            desc.out_shape.dims(),
            desc.out_byte_off,
            desc.inputs
                .iter()
                .map(|(o, s)| (*o, s.dims(), s.num_elements()))
                .collect::<Vec<_>>(),
        );
    }
    // Prefer host-mirror hits (no DTOH); keep Arc clones so refs stay valid.
    let staged: Vec<(mahbot_rlx_ir::Shape, std::sync::Arc<[f32]>)> = desc
        .inputs
        .iter()
        .map(|(off, sh)| {
            let n_elems = sh.num_elements().unwrap_or(0);
            let n = sh.size_bytes().unwrap_or(0).div_ceil(4).max(n_elems);
            if let Some(c) = cache.as_ref() {
                if let Some(hit) = c.get_arc_covering(*off, n_elems) {
                    // Trim to this input's own extent: a mirror entry can be LONGER
                    // than the tensor now in its slot, and handing the whole entry
                    // over turns a scalar in a dead [4,4] slot into 16 values.
                    if hit.len() > n {
                        return (sh.clone(), std::sync::Arc::<[f32]>::from(&hit[..n]));
                    }
                    return (sh.clone(), hit);
                }
            }
            // Deferred producer at this offset but length mismatch — push to device
            // before D2H so we don't read zeros.
            if let Some(c) = cache.as_mut() {
                c.flush_range(a, *off, n * 4);
            }
            let mut v = vec![0f32; n];
            if n > 0 {
                a.dtoh(*off, bytemuck::cast_slice_mut(v.as_mut_slice()));
            }
            (sh.clone(), std::sync::Arc::<[f32]>::from(v))
        })
        .collect();
    let refs: Vec<(mahbot_rlx_ir::Shape, &[f32])> =
        staged.iter().map(|(sh, v)| (sh.clone(), &v[..])).collect();
    let y = eval_single_op_f32(&desc.op, &desc.out_shape, &refs);
    if !y.is_empty() {
        // Defer H2D when a host mirror is active: a long host-only chain batches one
        // flush. Opt out with `RLX_WGPU_HOST_EAGER_H2D=1`.
        let defer = cache.is_some() && !mahbot_rlx_ir::env::flag("RLX_WGPU_HOST_EAGER_H2D");
        if !defer {
            a.htod(desc.out_byte_off, bytemuck::cast_slice(y.as_slice()));
        }
        if let Some(c) = cache.as_mut() {
            c.insert(desc.out_byte_off, y, defer);
        }
    }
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
    let mut a = WgpuArena::new(arena, device, queue);
    // Packed staging: sharded Kitten arenas would otherwise D2H multi-GiB contiguous spans between
    // far-apart operands on every HostOp.
    run_host_op_packed_cached(&mut a, desc, cache);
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
    let mut a = WgpuArena::new(arena, device, queue);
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
    let mut a = WgpuArena::new(arena, device, queue);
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
    let mut a = WgpuArena::new(arena, device, queue);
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
    let mut a = WgpuArena::new(arena, device, queue);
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

#[cfg(test)]
mod host_cache_tests {
    use super::HostTensorCache;

    struct VecArena {
        bytes: Vec<u8>,
        writes: Vec<(usize, usize)>,
    }

    impl VecArena {
        fn new(n: usize) -> Self {
            Self {
                bytes: vec![0u8; n],
                writes: Vec::new(),
            }
        }

        fn f32_at(&self, byte_off: usize) -> f32 {
            f32::from_le_bytes(self.bytes[byte_off..byte_off + 4].try_into().unwrap())
        }
    }

    impl crate::host_stage::DeviceArena for VecArena {
        fn arena_bytes(&self) -> usize {
            self.bytes.len()
        }
        fn sync(&mut self) {}
        fn dtoh(&mut self, byte_off: usize, dst: &mut [u8]) {
            dst.copy_from_slice(&self.bytes[byte_off..byte_off + dst.len()]);
        }
        fn htod(&mut self, byte_off: usize, src: &[u8]) {
            self.writes.push((byte_off, src.len()));
            self.bytes[byte_off..byte_off + src.len()].copy_from_slice(src);
        }
    }

    #[test]
    fn writes_at_one_offset_preserve_a_longer_tail_but_replace_wholesale() {
        let mut c = HostTensorCache::new();
        c.insert(4896, (0..8).map(|i| i as f32).collect(), true);
        c.insert(4896, vec![100.0, 101.0, 102.0, 103.0], true);
        let got = c.get_arc(4896).expect("entry still present");
        let want = [100.0, 101.0, 102.0, 103.0, 4.0, 5.0, 6.0, 7.0];
        assert_eq!(
            &got[..],
            want,
            "shorter write truncated the parent's mirror"
        );
        assert!(c.get_arc_covering(4896, 8).is_some());

        let mut c = HostTensorCache::new();
        c.insert(64, vec![1.0, 2.0], true);
        c.insert(64, vec![9.0, 8.0, 7.0], true);
        assert_eq!(&c.get_arc(64).unwrap()[..], &[9.0, 8.0, 7.0]);
    }

    #[test]
    fn deferred_writes_flush_in_host_write_order() {
        let mut c = HostTensorCache::new();
        // A dead [5,5] factor: 25 f32 at 240, index 4 a zero.
        let mut l = vec![0f32; 25];
        l[0] = 2.35;
        c.insert(240, l, true);
        c.insert(512, vec![0.4, 0.25, 0.16, -0.02, -0.31], true);
        c.insert(256, vec![8.534641], true);

        let mut a = VecArena::new(1024);
        c.flush_to_device(&mut a);
        let want = vec![(240, 100), (512, 20), (256, 4)];
        assert_eq!(a.writes, want, "deferred writes must flush oldest-first");
        assert_eq!(
            a.f32_at(256),
            8.534641,
            "a stale slot clobbered the live scalar"
        );
        assert!(!c.has_deferred_writes(), "flush must drain the dirty list");

        let mut c = HostTensorCache::new();
        c.insert(0, vec![1.0; 8], true); // spans bytes 0..32
        c.insert(16, vec![7.0], true); // interior of the above
        c.insert(0, vec![2.0; 8], true); // re-write of the parent, newest
        let mut a = VecArena::new(64);
        c.flush_to_device(&mut a);
        assert_eq!(a.writes, vec![(16, 4), (0, 32)]);
        assert_eq!(a.f32_at(16), 2.0, "newest write to the span must win");
    }

    /// A short write into a dead longer tenant's slot owes the device only its own
    /// bytes, not the old tenant's tail over a live tensor placed there since.
    #[test]
    fn a_short_write_does_not_flush_the_previous_tenants_tail() {
        for flush_old_first in [true, false] {
            let mut c = HostTensorCache::new();
            let mut a = VecArena::new(128);
            c.insert(0, vec![9.0; 16], true); // dead [16] tenant, bytes 0..64
            if flush_old_first {
                c.flush_to_device(&mut a);
            }
            c.insert(48, vec![5.0; 4], true); // live [4] tensor inside it, 48..64
            c.insert(0, vec![1.0; 4], true); // short write at the old slot, 0..16
            c.flush_to_device(&mut a);
            assert_eq!(a.f32_at(48), 5.0, "stale tail clobbered a live tensor");
            assert_eq!(a.f32_at(0), 1.0);
            assert_eq!(c.get(0).map(|v| v.len()), Some(16));
        }
    }

    #[test]
    fn flush_offset_drains_one_entry_and_a_range_read_reaches_an_interior_write() {
        let mut c = HostTensorCache::new();
        c.insert(0, vec![1.0], true);
        c.insert(64, vec![2.0], true);
        c.insert(128, vec![3.0], true);

        let mut a = VecArena::new(256);
        c.flush_offset(&mut a, 64);
        assert_eq!(a.writes, vec![(64, 4)]);
        assert!(!c.is_dirty(64));
        c.flush_to_device(&mut a);
        assert_eq!(a.writes, vec![(64, 4), (0, 4), (128, 4)]);

        // A KV append defers one row at `cache + pos·row`; the cache is then read
        // whole at `cache`, where `flush_offset` finds nothing keyed.
        let mut c = HostTensorCache::new();
        c.insert(16, vec![7.0, 8.0], true);
        c.insert(48, vec![1.0], true); // outside the range, stays deferred
        let mut a = VecArena::new(64);
        c.flush_offset(&mut a, 0);
        assert!(a.writes.is_empty(), "exact-key flush cannot see the row");
        c.flush_range(&mut a, 0, 32);
        assert_eq!(a.writes, [(16, 8)], "the interior row, and only it");
        assert_eq!((a.f32_at(16), a.f32_at(20)), (7.0, 8.0));
        assert!(!c.is_dirty(16) && c.is_dirty(48));

        let mut c = HostTensorCache::new();
        c.insert(32, vec![1.0], true);
        assert!(c.is_dirty(32));
        c.insert(32, vec![5.0], false);
        assert!(!c.is_dirty(32) && !c.has_deferred_writes());
        let mut a = VecArena::new(64);
        c.flush_to_device(&mut a);
        assert!(a.writes.is_empty(), "eager write must not re-flush");
    }
}
