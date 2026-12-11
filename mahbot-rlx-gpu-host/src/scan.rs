// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Scan / HostOp / indexing host-fallbacks over [`DeviceArena`]: only the touched
//! region crosses the bus.

use crate::DeviceArena;
use mahbot_rlx_cpu::thunk::{
    HostOpDesc, HostOpSpan, INDEXING_CONTIGUOUS_SPAN_CAP, IndexingHostSpan, IndexingThunk,
    ScanHostDesc, ScanHostSpan, execute_indexing_thunk_on_bytes, indexing_thunk_dst_region,
    indexing_thunk_regions, remap_indexing_thunk_offsets,
};

/// Span-rebased Scan.
pub fn run_scan_span<A: DeviceArena>(a: &mut A, desc: ScanHostDesc) {
    let span = ScanHostSpan::from_desc(desc);
    a.sync();
    let mut host = vec![0u8; span.len()];
    a.dtoh(span.lo, &mut host);
    unsafe {
        mahbot_rlx_cpu::rlx_execute_scan_on_bytes!(host.as_mut_ptr(), &span.desc);
    }
    a.htod(span.lo, &host);
}

pub fn run_host_op_span<A: DeviceArena>(a: &mut A, desc: HostOpDesc) {
    let span = HostOpSpan::from_desc(desc);
    a.sync();
    let mut host = vec![0u8; span.len()];
    a.dtoh(span.lo, &mut host);
    unsafe {
        mahbot_rlx_cpu::rlx_execute_host_op_on_bytes!(host.as_mut_ptr(), &span.desc);
    }
    a.htod(span.lo, &host);
}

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
        let overlaps = |k: usize, v: &[f32]| k < hi && byte_off < k + v.len() * 4;
        let mut kept = Vec::with_capacity(self.pending.len());
        for (k, v) in std::mem::take(&mut self.pending) {
            if overlaps(k, &v) {
                if !v.is_empty() {
                    a.htod(k, bytemuck::cast_slice(&v));
                }
            } else {
                kept.push((k, v));
            }
        }
        self.pending = kept;
    }

    /// Write all deferred host outputs to the device (call before a GPU pass),
    /// oldest write first.
    pub fn flush_to_device<A: DeviceArena>(&mut self, a: &mut A) {
        for (off, v) in std::mem::take(&mut self.pending) {
            if !v.is_empty() {
                a.htod(off, bytemuck::cast_slice(&v));
            }
        }
    }

    /// Flush the deferred writes at one offset, before a cache-miss D2H that would
    /// otherwise read zeros.
    pub fn flush_offset<A: DeviceArena>(&mut self, a: &mut A, byte_off: usize) {
        let mut kept = Vec::with_capacity(self.pending.len());
        for (k, v) in std::mem::take(&mut self.pending) {
            if k == byte_off {
                if !v.is_empty() {
                    a.htod(k, bytemuck::cast_slice(&v));
                }
            } else {
                kept.push((k, v));
            }
        }
        self.pending = kept;
    }
}

/// Per-tensor HostOp staging for sharded / multi-GiB arenas: unlike
/// [`run_host_op_span`] it never mirrors the contiguous gap between operands,
/// which is required when inputs sit on different bind stripes.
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

fn packed_region_off(regions: &[(usize, usize)], packed_at: &[usize], old: usize) -> usize {
    for (i, &(off, _)) in regions.iter().enumerate() {
        if off == old {
            return packed_at[i];
        }
    }
    panic!("mahbot-rlx-gpu-host indexing pack: missing region for off={old}");
}

fn dtoh_bytes<A: DeviceArena>(a: &mut A, off: usize, nbytes: usize) -> Vec<u8> {
    assert!(
        off.is_multiple_of(4) && nbytes.is_multiple_of(4),
        "indexing dtoh off={off} nbytes={nbytes} must be f32-aligned"
    );
    let mut host = vec![0u8; nbytes];
    a.dtoh(off, &mut host);
    host
}

fn htod_bytes<A: DeviceArena>(a: &mut A, off: usize, host: &[u8]) {
    assert!(
        off.is_multiple_of(4) && host.len().is_multiple_of(4),
        "mahbot-rlx-gpu-host indexing: htod off={off} len={} must be f32-aligned",
        host.len()
    );
    a.htod(off, host);
}

/// Indexing host-fallback: contiguous span when small, else packed regions. The
/// contiguous path writes **destination only** back so aliased live slots are not
/// stomped. `RLX_INDEXING_FULL_ARENA=1` mirrors the whole arena for A/B bisects.
pub fn run_indexing<A: DeviceArena>(
    a: &mut A,
    arena_size_bytes: usize,
    thunk: &IndexingThunk,
    contiguous_span_cap: usize,
) {
    if mahbot_rlx_ir::env::flag("RLX_INDEXING_FULL_ARENA") {
        let nbytes = if arena_size_bytes > 0 {
            arena_size_bytes
        } else {
            a.arena_bytes()
        };
        mahbot_rlx_cpu::rlx_indexing_stage_d2h! {
            arena_size_bytes = nbytes,
            thunk = thunk.inner(),
            sync = { a.sync(); },
            dtoh = |host| {
                a.dtoh(0, bytemuck::cast_slice_mut(host.as_mut_slice()));
            },
            htod = |host| {
                a.htod(0, bytemuck::cast_slice(host.as_slice()));
            },
        }
        return;
    }

    let inner = thunk.inner().clone();
    let regions = indexing_thunk_regions(&inner);
    let mut lo = regions[0].0;
    let mut hi = regions[0].0 + regions[0].1;
    for &(off, n) in &regions[1..] {
        lo = lo.min(off);
        hi = hi.max(off + n);
    }
    let span_len = hi.saturating_sub(lo);
    let cap = contiguous_span_cap.min(INDEXING_CONTIGUOUS_SPAN_CAP);

    a.sync();

    let region_bytes: usize = regions.iter().map(|&(_, n)| n).sum();
    // Prefer packed per-region transfers when the bounding span is mostly holes.
    let span_dense = region_bytes > 0 && span_len <= region_bytes.saturating_mul(2);

    if span_len > 0
        && span_len <= cap
        && span_dense
        && lo.is_multiple_of(4)
        && span_len.is_multiple_of(4)
    {
        let span = IndexingHostSpan::from_thunk(inner);
        let mut host = dtoh_bytes(a, span.lo, span.len());
        unsafe {
            execute_indexing_thunk_on_bytes(host.as_mut_ptr(), &span.thunk);
        }
        let (dst_old, dst_nbytes) = indexing_thunk_dst_region(thunk.inner());
        let dst_rel = dst_old - span.lo;
        htod_bytes(a, dst_old, &host[dst_rel..dst_rel + dst_nbytes]);
        return;
    }

    let mut host: Vec<u8> = Vec::new();
    let mut packed_at: Vec<usize> = Vec::with_capacity(regions.len());
    for &(off, n) in &regions {
        let bytes = dtoh_bytes(a, off, n);
        let at = host.len();
        packed_at.push(at);
        host.extend_from_slice(&bytes);
        while !host.len().is_multiple_of(8) {
            host.push(0);
        }
    }
    let packed = remap_indexing_thunk_offsets(inner.clone(), |old| {
        packed_region_off(&regions, &packed_at, old)
    });
    unsafe {
        execute_indexing_thunk_on_bytes(host.as_mut_ptr(), &packed);
    }
    let (dst_old, dst_nbytes) = indexing_thunk_dst_region(&inner);
    let dst_packed = packed_region_off(&regions, &packed_at, dst_old);
    htod_bytes(a, dst_old, &host[dst_packed..dst_packed + dst_nbytes]);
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

    impl crate::DeviceArena for VecArena {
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
