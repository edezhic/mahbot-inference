// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! When the ND-indexing host fallback is not needed: whether a WGSL kernel can run an
//! `IndexingThunk` on-device instead, and the scalars and `meta` words the launch needs.
//! Returning `None` is always safe — the caller keeps the host route.

use mahbot_rlx_cpu::thunk::{IndexingThunk, Thunk};
use mahbot_rlx_gpu_dispatch::indexing::{self as plan, KernelKind, Prologue};

/// Everything a backend needs to launch one on-device indexing op.
///
/// Offsets are **f32 element** indices (`byte_offset / 4`), matching the
/// `*_off: u32` convention the arena kernels use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexingLaunch {
    /// Which kernel, and its kernel-specific scalars.
    pub kind: KernelKind,
    /// Threads for the main kernel.
    pub n: u32,
    /// `data` operand.
    pub data_off: u32,
    /// `indices` operand (f32-encoded integers).
    pub idx_off: u32,
    /// `updates` operand; 0 for the gathers, which have none.
    pub upd_off: u32,
    /// Destination slot.
    pub dst_off: u32,
    /// Destination extent, for the kernels' bounds guard.
    pub dst_len: u32,
    /// `copy_sanitize_f32` prologue; `None` for the gathers.
    pub prologue: Option<Prologue>,
    /// u32 buffer of shapes/strides, uploaded once at schedule-build time.
    pub meta: Vec<u32>,
}

/// Byte offset → f32 element index, rejecting anything not 4-aligned.
///
/// A misaligned operand means the slot is not an f32 tensor in the arena, which
/// is exactly the situation these kernels must not guess at.
fn elem_off(byte_off: usize) -> Option<u32> {
    if !byte_off.is_multiple_of(4) {
        return None;
    }
    u32::try_from(byte_off / 4).ok()
}

/// The reduction, if the GPU kernels implement it.
fn reduction_of(r: mahbot_rlx_ir::ScatterNdReduction) -> Option<plan::Reduction> {
    use mahbot_rlx_ir::ScatterNdReduction as R;
    match r {
        R::None => Some(plan::Reduction::Overwrite),
        R::Add => Some(plan::Reduction::Add),
        R::Mul | R::Max | R::Min => None,
    }
}

/// Plan an on-device launch for `thunk`, or `None` to keep the host route.
///
/// Declines, in order of how often they fire:
///
/// * **Genuine packed I64 indices** (`indices_i64 != 0`). On these arenas an I64
///   index tensor is normally stored as f32-*valued* slots and the thunk is
///   marked with `force_indices_f32`; when it is not, the buffer really is 8
///   bytes per element and the f32 readers here would consume float bits.
/// * **Non-f32 gathered elements** (GatherElements' `data_elem_bytes != 4`),
///   e.g. gathering i64 token ids, which must move at their true width.
/// * **`Mul` / `Max` / `Min` scatters**, which would need a float CAS loop.
/// * **Shapes the planner declines** — see [`mahbot_rlx_gpu_dispatch::indexing`].
#[must_use]
pub fn plan_indexing(thunk: &IndexingThunk) -> Option<IndexingLaunch> {
    match thunk.inner() {
        Thunk::GatherNd {
            data,
            indices,
            dst,
            data_shape,
            indices_shape,
            data_len: _,
            indices_len: _,
            out_len,
            indices_i64,
            batch_dims,
        } => {
            if *indices_i64 != 0 {
                return None;
            }
            let p = plan::plan_gather_nd(data_shape, indices_shape, *batch_dims, *out_len)?;
            Some(IndexingLaunch {
                kind: p.kind(),
                n: p.n,
                data_off: elem_off(*data)?,
                idx_off: elem_off(*indices)?,
                upd_off: 0,
                dst_off: elem_off(*dst)?,
                dst_len: *out_len,
                prologue: None,
                meta: p.meta,
            })
        }

        Thunk::GatherElements {
            data,
            indices,
            dst,
            data_shape,
            indices_shape,
            data_len,
            indices_len: _,
            out_len,
            indices_i64,
            data_elem_bytes,
            axis,
        } => {
            // GatherElements preserves dtype: a non-f32 element width means the
            // gathered payload is not what this f32 kernel would move.
            if *indices_i64 != 0 || *data_elem_bytes != 4 {
                return None;
            }
            let p = plan::plan_gather_elements(data_shape, indices_shape, *axis, *out_len)?;
            Some(IndexingLaunch {
                kind: p.kind(*data_len),
                n: p.n,
                data_off: elem_off(*data)?,
                idx_off: elem_off(*indices)?,
                upd_off: 0,
                dst_off: elem_off(*dst)?,
                dst_len: *out_len,
                prologue: None,
                meta: p.meta,
            })
        }

        Thunk::ScatterElements {
            data,
            indices,
            updates,
            dst,
            data_shape,
            indices_shape,
            data_len,
            updates_len,
            indices_len,
            indices_i64,
            axis,
            reduction,
        } => {
            if *indices_i64 != 0 {
                return None;
            }
            let red = reduction_of(*reduction)?;
            let p = plan::plan_scatter_elements(
                data_shape,
                indices_shape,
                *axis,
                *indices_len,
                *updates_len,
            )?;
            Some(IndexingLaunch {
                kind: p.kind(red),
                n: p.n,
                data_off: elem_off(*data)?,
                idx_off: elem_off(*indices)?,
                upd_off: elem_off(*updates)?,
                dst_off: elem_off(*dst)?,
                dst_len: *data_len,
                prologue: Some(Prologue::scatter_elements(*data_len, data == dst)),
                meta: p.meta,
            })
        }

        Thunk::ScatterNd {
            data,
            indices,
            updates,
            dst,
            data_shape,
            indices_shape,
            data_len,
            updates_len,
            indices_len: _,
            indices_i64,
            reduction,
        } => {
            if *indices_i64 != 0 {
                return None;
            }
            let red = reduction_of(*reduction)?;
            let p = plan::plan_scatter_nd(data_shape, indices_shape, *data_len, *updates_len)?;
            Some(IndexingLaunch {
                kind: p.kind(red),
                n: p.n,
                data_off: elem_off(*data)?,
                idx_off: elem_off(*indices)?,
                upd_off: elem_off(*updates)?,
                dst_off: elem_off(*dst)?,
                dst_len: *data_len,
                prologue: Some(Prologue::scatter_nd(*data_len, data == dst)),
                meta: p.meta,
            })
        }

        // `IndexingThunk` is constructed only from the four kinds above, but the
        // inner `Thunk` enum is much wider. Anything else stays on the host.
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::ScatterNdReduction;

    fn gather_nd_thunk(data: usize, indices_i64: u8) -> IndexingThunk {
        let (data_shape, indices_shape) = (vec![2, 2, 2], vec![2, 1]);
        let (data_len, indices_len, out_len) = (8, 2, 8);
        let t = Thunk::GatherNd {
            data,
            indices: 64,
            dst: 128,
            data_shape,
            indices_shape,
            data_len,
            indices_len,
            out_len,
            indices_i64,
            batch_dims: 0,
        };
        IndexingThunk(t)
    }

    fn scatter_nd_thunk(reduction: ScatterNdReduction, dst: usize) -> IndexingThunk {
        IndexingThunk(Thunk::ScatterNd {
            data: 0,
            indices: 64,
            updates: 128,
            dst,
            data_shape: vec![4, 3],
            indices_shape: vec![2, 1],
            data_len: 12,
            updates_len: 6,
            indices_len: 2,
            indices_i64: 0,
            reduction,
        })
    }

    #[test]
    fn plans_a_gather_nd_and_declines_operands_it_cannot_read() {
        let l = plan_indexing(&gather_nd_thunk(0, 0)).expect("planned");
        assert_eq!((l.n, l.data_off, l.idx_off, l.dst_off), (8, 0, 16, 32));
        assert!(l.prologue.is_none());
        assert!(matches!(l.kind, KernelKind::GatherNd { k: 1, .. }));

        assert!(plan_indexing(&gather_nd_thunk(0, 1)).is_none());
        assert!(plan_indexing(&gather_nd_thunk(2, 0)).is_none());
        let t = IndexingThunk(Thunk::GatherElements {
            data: 0,
            indices: 64,
            dst: 128,
            data_shape: vec![3, 3],
            indices_shape: vec![3, 3],
            data_len: 9,
            indices_len: 9,
            out_len: 9,
            indices_i64: 0,
            data_elem_bytes: 8,
            axis: 1,
        });
        assert!(plan_indexing(&t).is_none());
    }

    #[test]
    fn scatter_prologues_copy_only_when_needed_and_sanitise_only_for_elements() {
        let l = plan_indexing(&scatter_nd_thunk(ScatterNdReduction::None, 256)).expect("planned");
        assert_eq!(l.n, 6);
        assert_eq!(l.dst_len, 12);
        let want = Prologue {
            src_len: 12,
            do_copy: 1,
            do_sanitize: 0,
        };
        assert_eq!(l.prologue, Some(want));
        let l = plan_indexing(&scatter_nd_thunk(ScatterNdReduction::None, 0)).expect("planned");
        assert_eq!(l.prologue.map(|p| p.do_copy), Some(0));

        let t = IndexingThunk(Thunk::ScatterElements {
            data: 0,
            indices: 64,
            updates: 128,
            dst: 256,
            data_shape: vec![3, 3],
            indices_shape: vec![3, 3],
            data_len: 9,
            updates_len: 9,
            indices_len: 9,
            indices_i64: 0,
            axis: 1,
            reduction: ScatterNdReduction::None,
        });
        let l = plan_indexing(&t).expect("planned");
        assert_eq!(l.prologue.map(|p| p.do_sanitize), Some(1));
    }

    #[test]
    fn declines_cas_reductions() {
        for r in [
            ScatterNdReduction::Mul,
            ScatterNdReduction::Max,
            ScatterNdReduction::Min,
        ] {
            let planned = plan_indexing(&scatter_nd_thunk(r, 256));
            assert!(planned.is_none(), "{r:?} must stay on the host");
        }
        assert!(plan_indexing(&scatter_nd_thunk(ScatterNdReduction::Add, 256)).is_some());
    }
}
