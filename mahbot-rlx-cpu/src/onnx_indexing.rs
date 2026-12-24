// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared CPU helpers for the native GatherND / ScatterND / ScatterElements / GatherElements
//! indexing thunks.

use mahbot_rlx_ir::ScatterNdReduction;

/// Row-major strides for `shape` (element strides, not bytes).
fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// Source element offsets, in output order, for an ONNX GatherND.
pub fn gather_nd_src_offsets(
    data_shape: &[usize],
    indices: &[i64],
    indices_shape: &[usize],
    batch_dims: usize,
) -> (Vec<usize>, usize) {
    let k = indices_shape.last().copied().unwrap_or(0);
    let b = batch_dims.min(data_shape.len()).min(indices_shape.len());
    let data_strides = row_major_strides(data_shape);
    let slice_size: usize = data_shape
        .get(b + k..)
        .map(|s| s.iter().product())
        .unwrap_or(1);
    let batch_count: usize = data_shape[..b].iter().product();
    let tuples_per_batch: usize = indices_shape
        .get(b..indices_shape.len().saturating_sub(1))
        .map(|s| s.iter().product())
        .unwrap_or(1);
    // Element stride between consecutive batch entries in `data`.
    let batch_stride: usize = data_shape.get(b..).map(|s| s.iter().product()).unwrap_or(1);

    let mut offsets = Vec::with_capacity(batch_count * tuples_per_batch);
    for bi in 0..batch_count.max(1) {
        let batch_base = bi * batch_stride;
        for ti in 0..tuples_per_batch.max(1) {
            let tuple = (bi * tuples_per_batch + ti) * k;
            let mut off = batch_base;
            for m in 0..k {
                let mut idx = indices.get(tuple + m).copied().unwrap_or(0);
                let dim = data_shape.get(b + m).copied().unwrap_or(1) as i64;
                if idx < 0 {
                    idx += dim;
                }
                let idx = idx.clamp(0, dim.saturating_sub(1).max(0)) as usize;
                off += idx * data_strides[b + m];
            }
            offsets.push(off);
        }
    }
    (offsets, slice_size)
}

/// Destination element offsets, in updates order, for an ONNX ScatterND.
pub fn scatter_nd_dst_offsets(
    data_shape: &[usize],
    indices: &[i64],
    indices_shape: &[usize],
) -> (Vec<usize>, usize) {
    let k = indices_shape.last().copied().unwrap_or(0);
    let data_strides = row_major_strides(data_shape);
    let slice_size: usize = data_shape.get(k..).map(|s| s.iter().product()).unwrap_or(1);
    let num_updates: usize = indices_shape
        .get(..indices_shape.len().saturating_sub(1))
        .map(|s| s.iter().product())
        .unwrap_or(1);
    let mut offsets = Vec::with_capacity(num_updates);
    for u in 0..num_updates.max(1) {
        let mut off = 0usize;
        for m in 0..k {
            let mut idx = indices.get(u * k + m).copied().unwrap_or(0);
            let dim = data_shape.get(m).copied().unwrap_or(1) as i64;
            if idx < 0 {
                idx += dim;
            }
            let idx = idx.clamp(0, dim.saturating_sub(1).max(0)) as usize;
            off += idx * data_strides[m];
        }
        offsets.push(off);
    }
    (offsets, slice_size)
}

fn apply_f32(dst: &mut f32, src: f32, reduction: ScatterNdReduction) {
    match reduction {
        ScatterNdReduction::None => *dst = src,
        ScatterNdReduction::Add => *dst += src,
        ScatterNdReduction::Mul => *dst *= src,
        ScatterNdReduction::Max => *dst = dst.max(src),
        ScatterNdReduction::Min => *dst = dst.min(src),
    }
}

/// ScatterND into `out` (starts as a copy of `data` when not aliased).
pub fn scatter_nd_into_f32(
    data: &[f32],
    updates: &[f32],
    out: &mut [f32],
    dst_offsets: &[usize],
    slice: usize,
    reduction: ScatterNdReduction,
) {
    if !std::ptr::eq(data.as_ptr(), out.as_ptr()) {
        let n = data.len().min(out.len());
        out[..n].copy_from_slice(&data[..n]);
    }
    for (u, &off) in dst_offsets.iter().enumerate() {
        let u0 = u * slice;
        for j in 0..slice {
            if let (Some(&s), Some(d)) = (updates.get(u0 + j), out.get_mut(off + j)) {
                apply_f32(d, s, reduction);
            }
        }
    }
}

fn normalize_axis(axis: i32, rank: usize) -> usize {
    let a = if axis < 0 { axis + rank as i32 } else { axis };
    (a.max(0) as usize).min(rank.saturating_sub(1))
}

/// ONNX ScatterElements into `out` (starts as a copy of `data` when not aliased).
pub fn scatter_elements_f32(
    data: &[f32],
    updates: &[f32],
    indices: &[i64],
    out: &mut [f32],
    data_shape: &[usize],
    idx_shape: &[usize],
    axis: i32,
    reduction: ScatterNdReduction,
) {
    if !std::ptr::eq(data.as_ptr(), out.as_ptr()) {
        let n = data.len().min(out.len());
        out[..n].copy_from_slice(&data[..n]);
    }
    for x in out.iter_mut() {
        if !x.is_finite() {
            *x = 0.0;
        }
    }
    if out.is_empty() || data_shape.is_empty() {
        return;
    }
    let rank = data_shape.len();
    let axis = normalize_axis(axis, rank);
    if rank == 1 {
        let n = indices.len().min(updates.len());
        for i in 0..n {
            let j = indices[i].max(0) as usize;
            if j < out.len() {
                apply_f32(&mut out[j], updates[i], reduction);
            }
        }
        return;
    }
    let outer: usize = data_shape[..axis].iter().product::<usize>().max(1);
    let inner: usize = data_shape[axis + 1..].iter().product::<usize>().max(1);
    let axis_dim = data_shape[axis].max(1);
    let n = indices.len().min(updates.len());

    // Exact path: with the indices' own shape we can decompose a flat index properly — coordinate `axis`
    // comes from `indices`, every other coordinate is carried across unchanged.
    if idx_shape.len() == rank && idx_shape.iter().product::<usize>() == n {
        let mut idx_strides = vec![1usize; rank];
        let mut data_strides = vec![1usize; rank];
        for d in (0..rank.saturating_sub(1)).rev() {
            idx_strides[d] = idx_strides[d + 1] * idx_shape[d + 1];
            data_strides[d] = data_strides[d + 1] * data_shape[d + 1];
        }
        for flat_i in 0..n {
            let row = indices[flat_i].max(0) as usize;
            let mut rem = flat_i;
            let mut dst = 0usize;
            for d in 0..rank {
                let c = rem / idx_strides[d];
                rem %= idx_strides[d];
                let c = if d == axis { row } else { c };
                dst += c.min(data_shape[d].saturating_sub(1)) * data_strides[d];
            }
            if dst < out.len() {
                apply_f32(&mut out[dst], updates[flat_i], reduction);
            }
        }
        return;
    }

    // Dense case: indices/updates match data layout except along `axis`.
    let dense = n == outer * axis_dim * inner || n == outer * inner;
    for flat_i in 0..n {
        let row = indices[flat_i].max(0) as usize;
        let dst = if outer == 1 && inner == 1 {
            row.min(out.len().saturating_sub(1))
        } else if dense && n == outer * inner {
            // indices shape equals data with axis squeezed to size of updates along axis...
            let o = flat_i / inner;
            let i = flat_i % inner;
            o.min(outer.saturating_sub(1)) * axis_dim * inner
                + row.min(axis_dim.saturating_sub(1)) * inner
                + i
        } else {
            let o = flat_i / (axis_dim * inner);
            let rem = flat_i % (axis_dim * inner);
            let i = rem % inner;
            o.min(outer.saturating_sub(1)) * axis_dim * inner
                + row.min(axis_dim.saturating_sub(1)) * inner
                + i
        };
        if dst < out.len() {
            apply_f32(&mut out[dst], updates[flat_i], reduction);
        }
    }
}

/// ONNX GatherElements / take_along_axis into `out` (shape = indices shape).
pub fn gather_elements_bytes(
    data: &[u8],
    indices: &[i64],
    out: &mut [u8],
    data_shape: &[usize],
    indices_shape: &[usize],
    axis: i32,
    elem_bytes: usize,
) {
    if data_shape.is_empty() || indices_shape.is_empty() || elem_bytes == 0 {
        return;
    }
    let rank = data_shape.len();
    let axis = normalize_axis(axis, rank);
    let mut dstride = vec![1usize; rank];
    for k in (0..rank.saturating_sub(1)).rev() {
        dstride[k] = dstride[k + 1] * data_shape[k + 1].max(1);
    }
    let mut ostride = vec![1usize; rank];
    for k in (0..rank.saturating_sub(1)).rev() {
        ostride[k] = ostride[k + 1] * indices_shape[k + 1].max(1);
    }
    let total: usize = indices_shape
        .iter()
        .product::<usize>()
        .max(1)
        .min(out.len() / elem_bytes);
    let axis_dim = data_shape[axis].max(1) as i64;
    for lin in 0..total {
        let mut off = 0usize;
        for k in 0..rank {
            let coord = (lin / ostride[k]) % indices_shape[k].max(1);
            if k == axis {
                let mut idx = indices.get(lin).copied().unwrap_or(0);
                if idx < 0 {
                    idx += axis_dim;
                }
                let idx = idx.clamp(0, axis_dim.saturating_sub(1).max(0)) as usize;
                off += idx * dstride[k];
            } else {
                off += coord.min(data_shape[k].saturating_sub(1)) * dstride[k];
            }
        }
        let (ds, de) = (off * elem_bytes, off * elem_bytes + elem_bytes);
        let (os, oe) = (lin * elem_bytes, lin * elem_bytes + elem_bytes);
        if de <= data.len() && oe <= out.len() {
            out[os..oe].copy_from_slice(&data[ds..de]);
        }
    }
}

pub fn gather_elements_f32(
    data: &[f32],
    indices: &[i64],
    out: &mut [f32],
    data_shape: &[usize],
    indices_shape: &[usize],
    axis: i32,
) {
    if data_shape.is_empty() || indices_shape.is_empty() {
        return;
    }
    let rank = data_shape.len();
    let axis = normalize_axis(axis, rank);
    let mut dstride = vec![1usize; rank];
    for k in (0..rank.saturating_sub(1)).rev() {
        dstride[k] = dstride[k + 1] * data_shape[k + 1].max(1);
    }
    let mut ostride = vec![1usize; rank];
    for k in (0..rank.saturating_sub(1)).rev() {
        ostride[k] = ostride[k + 1] * indices_shape[k + 1].max(1);
    }
    let total: usize = indices_shape
        .iter()
        .product::<usize>()
        .max(1)
        .min(out.len());
    let axis_dim = data_shape[axis].max(1) as i64;
    for lin in 0..total {
        let mut off = 0usize;
        for k in 0..rank {
            let coord = (lin / ostride[k]) % indices_shape[k].max(1);
            if k == axis {
                let mut idx = indices.get(lin).copied().unwrap_or(0);
                if idx < 0 {
                    idx += axis_dim;
                }
                let idx = idx.clamp(0, axis_dim.saturating_sub(1).max(0)) as usize;
                off += idx * dstride[k];
            } else {
                off += coord.min(data_shape[k].saturating_sub(1)) * dstride[k];
            }
        }
        if let (Some(&s), Some(d)) = (data.get(off), out.get_mut(lin)) {
            *d = s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gather_nd_offsets_and_slice() {
        let (offsets, slice) = gather_nd_src_offsets(&[2, 2], &[0, 0, 1, 1], &[2, 2], 0);
        assert_eq!((offsets.as_slice(), slice), (&[0, 3][..], 1));

        let (offsets, slice) = gather_nd_src_offsets(&[2, 2], &[1, 0], &[2, 1], 0);
        assert_eq!((offsets.as_slice(), slice), (&[2, 0][..], 2));
    }

    #[test]
    fn gather_nd_batch_dims_and_clamping() {
        // batch_dims = 1: each batch entry indexes into its own `batch_stride`-sized slice.
        let (offsets, slice) = gather_nd_src_offsets(&[2, 3, 2], &[1, 0], &[2, 1, 1], 1);
        assert_eq!((offsets.as_slice(), slice), (&[2, 6][..], 2));

        // Negative indices wrap; out-of-range indices clamp to the last entry.
        let (offsets, slice) = gather_nd_src_offsets(&[2, 2], &[-1, 9], &[1, 2], 0);
        assert_eq!((offsets.as_slice(), slice), (&[3][..], 1));
    }

    #[test]
    fn scatter_elements_axis1() {
        let data = [1.0f32; 8];
        let idx = [0i64, 2, 0, 2, 1, 3, 1, 3];
        let updates = [10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
        let mut out = [0.0f32; 8];
        scatter_elements_f32(
            &data,
            &updates,
            &idx,
            &mut out,
            &[2, 4],
            &[2, 4],
            1,
            ScatterNdReduction::None,
        );
        assert_eq!(out[0], 30.0);
        assert_eq!(out[2], 40.0);
        assert_eq!(out[5], 70.0);
        assert_eq!(out[7], 80.0);
    }

    #[test]
    fn gather_elements_axis1() {
        let data: Vec<f32> = (0..8).map(|i| (i as f32) + 1.0).collect();
        let idx = [0i64, 2, 1, 3, 1, 0, 3, 2];
        let mut out = [0.0f32; 8];
        gather_elements_f32(&data, &idx, &mut out, &[2, 4], &[2, 4], 1);
        assert_eq!(out, [1.0, 3.0, 2.0, 4.0, 6.0, 5.0, 8.0, 7.0]);
    }

    #[test]
    fn gather_elements_bytes_axis1() {
        let data = [10u8, 11, 12, 13, 20, 21, 22, 23];
        let idx = [0i64, 1, 1, 0];
        let mut out = [0u8; 8];
        gather_elements_bytes(&data, &idx, &mut out, &[2, 2], &[2, 2], 1, 2);
        assert_eq!(out, [10, 11, 12, 13, 22, 23, 20, 21]);
    }

    #[test]
    fn scatter_nd_basic() {
        let data = [1.0f32; 16];
        let updates = [0.0f32, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0];
        let (offsets, slice) = scatter_nd_dst_offsets(&[4, 4], &[0, 2], &[2, 1]);
        assert_eq!((offsets.as_slice(), slice), (&[0, 8][..], 4));
        let mut out = [0.0f32; 16];
        scatter_nd_into_f32(
            &data,
            &updates,
            &mut out,
            &offsets,
            slice,
            ScatterNdReduction::None,
        );
        assert_eq!(&out[0..4], &[0.0, 0.0, 0.0, 0.0]); // row 0
        assert_eq!(&out[4..8], &[1.0, 1.0, 1.0, 1.0]); // row 1 untouched
        assert_eq!(&out[8..12], &[2.0, 2.0, 2.0, 2.0]); // row 2
    }

    #[test]
    fn scatter_nd_add_duplicate_indices() {
        let data = [1.0f32, 1.0];
        let updates = [3.0f32, 4.0];
        let (offsets, slice) = scatter_nd_dst_offsets(&[2], &[0, 0], &[2, 1]);
        assert_eq!((offsets.as_slice(), slice), (&[0, 0][..], 1));
        let mut out = [0.0f32; 2];
        scatter_nd_into_f32(
            &data,
            &updates,
            &mut out,
            &offsets,
            slice,
            ScatterNdReduction::Add,
        );
        assert_eq!(out, [8.0, 1.0]);
    }

    #[test]
    fn scatter_nd_mul_max_min() {
        let data = [2.0f32, 5.0];
        let updates = [3.0f32];
        let (offsets, slice) = scatter_nd_dst_offsets(&[2], &[0], &[1, 1]);
        let mut out = [0.0f32; 2];
        scatter_nd_into_f32(
            &data,
            &updates,
            &mut out,
            &offsets,
            slice,
            ScatterNdReduction::Mul,
        );
        assert_eq!(out, [6.0, 5.0]);

        out = [0.0; 2];
        scatter_nd_into_f32(
            &data,
            &updates,
            &mut out,
            &offsets,
            slice,
            ScatterNdReduction::Max,
        );
        assert_eq!(out, [3.0, 5.0]);

        out = [0.0; 2];
        scatter_nd_into_f32(
            &data,
            &updates,
            &mut out,
            &offsets,
            slice,
            ScatterNdReduction::Min,
        );
        assert_eq!(out, [2.0, 5.0]);
    }

    #[test]
    fn scatter_nd_negative_index_clamps() {
        let (offsets, slice) = scatter_nd_dst_offsets(&[4, 4], &[-1, 9], &[1, 2]);
        assert_eq!((offsets.as_slice(), slice), (&[15][..], 1));
    }
}
