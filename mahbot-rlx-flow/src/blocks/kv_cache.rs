// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The decode KV-cache append, shared by every family's decode layer.

use mahbot_rlx_ir::HirGraphExt;
use mahbot_rlx_ir::hir::{HirMut, HirNodeId};

/// Opt out of in-place KV append everywhere (`=1`).
pub const NO_INPLACE_KV: &str = "RLX_NO_INPLACE_KV";

thread_local! {
    static ANY_BATCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Build with `f` a decode step that `mahbot_rlx_ir::stateful::stateful_decode` will rewrite: its K / V appends are `Op::KvAppend` (and its caches carry the spare row) at any batch.
pub fn with_kv_append_any_batch<R>(f: impl FnOnce() -> R) -> R {
    let before = ANY_BATCH.with(|c| c.replace(true));
    let out = f();
    ANY_BATCH.with(|c| c.set(before));
    out
}

fn any_batch() -> bool {
    ANY_BATCH.with(std::cell::Cell::get)
}

/// Whether `Op::KvAppend`'s `[..pos + 1]` output can alias a cache of `dims` when appending along `axis`.
pub fn kv_append_can_alias(dims: &[usize], axis: usize) -> bool {
    dims.iter().take(axis).all(|d| *d == 1)
}

/// Spare rows a decode flow should add to its K/V cache, given the dims that PRECEDE the sequence axis (`&[batch]` for the usual `[batch, seq, kv_dim]`).
pub fn kv_spare_rows(dims_before_seq: &[usize]) -> usize {
    let n = dims_before_seq.len();
    ((kv_append_can_alias(dims_before_seq, n) || any_batch())
        && !mahbot_rlx_ir::env::flag(NO_INPLACE_KV)) as usize
}

/// Append `row` to the `past` K/V cache along `axis`, in place where the cache contract allows it and by `concat` otherwise.
pub fn append_kv_row(
    gb: &mut HirMut<'_>,
    past: HirNodeId,
    row: HirNodeId,
    axis: usize,
    past_len: Option<usize>,
) -> HirNodeId {
    if let Some(pos) = past_len {
        // Read the layout out before mutating: `shape` borrows the module.
        let (cap, outer) = {
            let dims = gb.shape(past);
            let cap = dims.dim(axis).unwrap_static();
            let outer: Vec<usize> = (0..axis).map(|i| dims.dim(i).unwrap_static()).collect();
            (cap, outer)
        };
        // How many rows this call appends.
        let one_row = {
            let step = gb.shape(row).dim(axis);
            step.is_static() && step.unwrap_static() == 1
        };
        if pos < cap
            && one_row
            && (kv_append_can_alias(&outer, axis) || any_batch())
            && !mahbot_rlx_ir::env::flag(NO_INPLACE_KV)
        {
            return gb.kv_append(past, row, axis, pos);
        }
    }
    gb.concat_(vec![past, row], axis)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_contiguous_prefix_can_alias() {
        // `[1, seq, kv_dim]` at axis 1 — nothing precedes the axis.
        assert!(kv_append_can_alias(&[1], 1));
        // `[batch > 1, seq, kv_dim]` at axis 1 — sequences interleave.
        assert!(!kv_append_can_alias(&[2], 1));
        // `[1, heads, seq, dim]` at axis 2 — heads interleave.
        assert!(!kv_append_can_alias(&[1, 8], 2));
        assert!(kv_append_can_alias(&[4, 8], 0));
        assert_eq!(kv_spare_rows(&[1]), 1);
        assert_eq!(kv_spare_rows(&[3]), 0);
        assert_eq!(kv_spare_rows(&[1, 8]), 0);
        assert_eq!(with_kv_append_any_batch(|| kv_spare_rows(&[3])), 1);
        assert_eq!(kv_spare_rows(&[3]), 0, "and only inside");
    }
}
