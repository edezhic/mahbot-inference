// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Arena allocator — ONE allocation, zero per-call overhead.
//!
//! The buffer is over-aligned so every slot start is aligned for `f32`/`f64` slices; a poisoned arena reads
//! NaN until written, so an unwritten slot cannot pass for a zero.

use mahbot_rlx_compile::memory::MemoryPlan;
use mahbot_rlx_ir::NodeId;
use mahbot_rlx_ir::bytes::AlignedBytes;

/// Pre-allocated memory arena for graph execution.
#[derive(Clone)]
pub struct Arena {
    buf: Store,
    plan: MemoryPlan,
}

/// The arena's bytes: a heap buffer, or a page-aligned mapping whose large weight slots may be shared
/// with other executables ([`crate::shared_params`]).
enum Store {
    Heap(AlignedBytes),
    Mapped(crate::shared_params::MappedArena),
}

impl Store {
    fn slice_of<T: mahbot_rlx_ir::bytes::LeBytes>(&self, offset: usize, len_bytes: usize) -> &[T] {
        match self {
            Store::Heap(b) => b.slice_of(offset, len_bytes),
            Store::Mapped(m) => {
                let bytes = &m.as_slice()[offset..offset + len_bytes];
                assert_eq!(
                    offset % std::mem::align_of::<T>(),
                    0,
                    "offset {offset} misaligned"
                );
                // SAFETY: the mapping is page-aligned, `offset` is aligned for `T` (asserted), the range is in bounds,
                // `T: LeBytes`.
                unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), len_bytes / T::SIZE) }
            }
        }
    }

    fn slice_of_mut<T: mahbot_rlx_ir::bytes::LeBytes>(
        &mut self,
        offset: usize,
        len_bytes: usize,
    ) -> &mut [T] {
        match self {
            Store::Heap(b) => b.slice_of_mut(offset, len_bytes),
            Store::Mapped(m) => {
                assert_eq!(
                    offset % std::mem::align_of::<T>(),
                    0,
                    "offset {offset} misaligned"
                );
                let bytes = &mut m.as_mut_slice()[offset..offset + len_bytes];
                // SAFETY: as `slice_of`, and `&mut self` makes it exclusive.
                unsafe {
                    std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast(), len_bytes / T::SIZE)
                }
            }
        }
    }
}

impl std::ops::Deref for Store {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Store::Heap(b) => b,
            Store::Mapped(m) => m.as_slice(),
        }
    }
}

impl std::ops::DerefMut for Store {
    fn deref_mut(&mut self) -> &mut [u8] {
        match self {
            Store::Heap(b) => b,
            Store::Mapped(m) => m.as_mut_slice(),
        }
    }
}

/// A clone is a private copy: shared weight pages are copied, not shared.
impl Clone for Store {
    fn clone(&self) -> Self {
        Store::Heap(AlignedBytes::from_slice(self))
    }
}

impl Arena {
    /// Allocate arena from a memory plan.
    pub fn from_plan(plan: MemoryPlan) -> Self {
        if mahbot_rlx_ir::env::var_os("RLX_ARENA_CHECK").is_some() {
            let mut worst = 0usize;
            for (id, s) in &plan.assignments {
                let end = s.offset + s.size;
                if end > plan.arena_size {
                    eprintln!(
                        "[arena] node {id} slot [{}..{}] EXCEEDS arena_size {} by {}",
                        s.offset,
                        end,
                        plan.arena_size,
                        end - plan.arena_size
                    );
                }
                worst = worst.max(end);
            }
            eprintln!(
                "[arena] {} slots, arena_size={}, max slot-end={worst} ({} slack)",
                plan.assignments.len(),
                plan.arena_size,
                plan.arena_size as isize - worst as isize
            );
        }
        Self::from_plan_filled(plan, mahbot_rlx_ir::env::flag("RLX_POISON_ARENA"))
    }

    /// [`Self::from_plan`] with the fill spelled out.
    pub fn from_plan_filled(plan: MemoryPlan, poison: bool) -> Self {
        // A mapping rather than a heap buffer.
        if let Some(mut mapped) = crate::shared_params::MappedArena::new(plan.arena_size) {
            if poison {
                mapped.as_mut_slice().fill(0xFF);
            }
            return Self {
                buf: Store::Mapped(mapped),
                plan,
            };
        }
        let mut buf = AlignedBytes::zeroed(plan.arena_size);
        if poison {
            buf.as_mut_slice().fill(0xFF);
        }
        Self {
            buf: Store::Heap(buf),
            plan,
        }
    }

    /// [`Self::from_plan`] whose `shared` slots — `(name, bytes, offset)`, each offset page-aligned — are
    /// backed by the `scope`'s shared copy of that weight ([`crate::shared_params`]).
    pub fn from_plan_shared(
        plan: MemoryPlan,
        scope: &str,
        shared: &[(String, usize, usize)],
    ) -> Option<(Self, Vec<Option<bool>>)> {
        let mut m = crate::shared_params::MappedArena::new(plan.arena_size)?;
        if mahbot_rlx_ir::env::flag("RLX_POISON_ARENA") {
            m.as_mut_slice().fill(0xFF);
        }
        let mut present = Vec::with_capacity(shared.len());
        for (name, nbytes, offset) in shared {
            // `None` is a slot that could not be mapped and stays private (and is uploaded): it is not a shared
            // slot, so nothing may be recorded about its residency.
            present.push(m.map_shared(scope, name, *nbytes, *offset));
        }
        Some((
            Self {
                buf: Store::Mapped(m),
                plan,
            },
            present,
        ))
    }

    /// Total arena size in bytes.
    pub fn size(&self) -> usize {
        self.plan.arena_size
    }

    /// Record that a shared weight mapped into this arena at `shared` holds its bytes now.
    pub fn mark_shared_written(&mut self, shared: usize) -> bool {
        match &mut self.buf {
            Store::Mapped(m) => m.mark_written(shared),
            Store::Heap(_) => false,
        }
    }

    /// Get a mutable f32 slice for a node's buffer.
    pub fn slice_mut(&mut self, id: NodeId) -> &mut [f32] {
        let slot = self
            .plan
            .assignments
            .get(&id)
            .unwrap_or_else(|| panic!("no buffer for {id}"));
        // 64-aligned base + a planner-aligned offset ⇒ f32-aligned address.
        self.buf.slice_of_mut::<f32>(slot.offset, slot.size)
    }

    /// Get a read-only f32 slice for a node's buffer.
    pub fn slice(&self, id: NodeId) -> &[f32] {
        let slot = self
            .plan
            .assignments
            .get(&id)
            .unwrap_or_else(|| panic!("no buffer for {id}"));
        self.buf.slice_of::<f32>(slot.offset, slot.size)
    }

    /// Get a mutable f64 slice for a node's buffer.
    pub fn slice_mut_f64(&mut self, id: NodeId) -> &mut [f64] {
        let slot = self
            .plan
            .assignments
            .get(&id)
            .unwrap_or_else(|| panic!("no buffer for {id}"));
        debug_assert!(
            slot.size.is_multiple_of(8),
            "slice_mut_f64: slot {} has size {} not divisible by 8",
            id,
            slot.size
        );
        self.buf.slice_of_mut::<f64>(slot.offset, slot.size)
    }

    /// Get a read-only f64 slice for a node's buffer.
    pub fn slice_f64(&self, id: NodeId) -> &[f64] {
        let slot = self
            .plan
            .assignments
            .get(&id)
            .unwrap_or_else(|| panic!("no buffer for {id}"));
        debug_assert!(
            slot.size.is_multiple_of(8),
            "slice_f64: slot {} has size {} not divisible by 8",
            id,
            slot.size
        );
        self.buf.slice_of::<f64>(slot.offset, slot.size)
    }

    /// Check if a node has a buffer assignment.
    pub fn has_buffer(&self, id: NodeId) -> bool {
        self.plan.assignments.contains_key(&id)
    }

    /// Get a raw pointer + length for a node's buffer.
    pub fn raw_ptr(&self, id: NodeId) -> (*mut f32, usize) {
        let slot = self
            .plan
            .assignments
            .get(&id)
            .unwrap_or_else(|| panic!("no buffer for {id}"));
        assert_eq!(
            slot.offset % std::mem::align_of::<f32>(),
            0,
            "raw_ptr: slot offset {} is not 4-aligned",
            slot.offset
        );
        // SAFETY: the arena base is 64-byte aligned and `offset` is 4-aligned (asserted), so the result is a
        // valid, f32-aligned pointer into the allocation.
        let ptr = unsafe { self.buf.as_ptr().add(slot.offset) as *mut f32 };
        (ptr, slot.size / 4)
    }

    /// The execution schedule from the memory plan.
    pub fn schedule(&self) -> &[NodeId] {
        &self.plan.schedule
    }

    /// Byte offset of a node's buffer within the arena.
    pub fn byte_offset(&self, id: NodeId) -> usize {
        self.plan
            .assignments
            .get(&id)
            .map(|s| s.offset)
            .unwrap_or(usize::MAX)
    }

    /// Byte size of a node's arena slot (0 if unassigned / aliased view).
    pub fn byte_size(&self, id: NodeId) -> usize {
        self.plan.assignments.get(&id).map(|s| s.size).unwrap_or(0)
    }

    /// Raw mutable access to the arena buffer (for thunk executor).
    pub fn raw_buf_mut(&mut self) -> &mut [u8] {
        &mut self.buf
    }

    /// Read-only access to the arena buffer (for typed reads).
    pub fn raw_buf(&self) -> &[u8] {
        &self.buf
    }

    /// Raw pointer to arena start (for zero-copy output reads).
    pub fn raw_buf_mut_ptr(&self) -> *const u8 {
        self.buf.as_ptr()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_compile::memory::BufferSlot;
    use std::collections::HashMap;

    fn plan(arena_size: usize, slots: &[(u32, usize, usize)]) -> MemoryPlan {
        MemoryPlan {
            arena_size,
            assignments: slots
                .iter()
                .map(|&(id, offset, size)| (NodeId(id), BufferSlot { offset, size }))
                .collect::<HashMap<_, _>>(),
            schedule: slots.iter().map(|&(id, ..)| NodeId(id)).collect(),
            in_place: Default::default(),
        }
    }

    #[test]
    fn slices_are_the_plan_s_slots() {
        let mut arena = Arena::from_plan(plan(1024, &[(0, 0, 256), (1, 256, 512)]));
        let s0 = arena.slice_mut(NodeId(0));
        assert_eq!(s0.len(), 64, "256 bytes of f32");
        s0[0] = 42.0;
        assert_eq!(arena.slice_mut(NodeId(1)).len(), 128, "512 bytes of f32");
        assert_eq!(arena.slice(NodeId(0))[0], 42.0);
    }

    #[test]
    fn the_arena_base_is_over_aligned_for_typed_slices() {
        let arena = Arena::from_plan(plan(1024, &[(0, 0, 64), (1, 64, 64)]));
        assert_eq!(arena.raw_buf().as_ptr() as usize % 64, 0);
        for id in [NodeId(0), NodeId(1)] {
            assert_eq!(arena.slice(id).as_ptr() as usize % align_of::<f32>(), 0);
            assert_eq!(arena.slice_f64(id).as_ptr() as usize % align_of::<f64>(), 0);
        }
    }

    #[test]
    fn a_poisoned_arena_reads_nan_until_written() {
        let p = plan(128, &[(0, 0, 64)]);
        let mut arena = Arena::from_plan_filled(p.clone(), true);
        assert!(arena.slice(NodeId(0)).iter().all(|v| v.is_nan()));
        arena.slice_mut(NodeId(0))[3] = 1.5;
        assert_eq!(arena.slice(NodeId(0))[3], 1.5);
        let clean = Arena::from_plan_filled(p, false);
        assert!(clean.slice(NodeId(0)).iter().all(|&v| v == 0.0));
    }
}
