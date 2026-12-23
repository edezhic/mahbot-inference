// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Launch plans for the ONNX ND indexing ops on an f32-uniform arena: which shape
//! configurations the GPU kernel implements, how many threads, and what goes in
//! the `meta` u32 buffer. The addressing reproduces
//! `mahbot_rlx_cpu::onnx_indexing` exactly, and a `None` is always a
//! correctness-preserving fallback to the host, never a wrong answer.
//!
//! One divergence is inherent: with `reduction=none` ONNX leaves a scatter
//! undefined when two index tuples name the same destination, which the CPU
//! resolves sequentially (last write wins) and the GPU concurrently.

/// Scatter accumulation mode the GPU kernels implement. `Mul`/`Max`/`Min` are
/// absent — a float CAS loop is slower than the host round-trip it replaces — so
/// [`Reduction::from_code`] maps them to `None` and the caller stays on the host.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Reduction {
    Overwrite,
    Add,
}

impl Reduction {
    /// The IR's reduction discriminant → a mode the GPU kernels implement, or `None`
    /// to stay on the host.
    #[must_use]
    pub fn from_code(code: i32) -> Option<Self> {
        match code {
            0 => Some(Self::Overwrite),
            1 => Some(Self::Add),
            _ => None,
        }
    }

    #[must_use]
    pub fn code(self) -> u32 {
        match self {
            Self::Overwrite => 0,
            Self::Add => 1,
        }
    }
}

/// Which `indexing_nd` kernel a step launches, with the scalars it takes beyond the
/// offsets and `meta` they all share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelKind {
    GatherNd {
        k: u32,
        slice: u32,
        tuples_per_batch: u32,
        batch_stride: u32,
    },
    GatherElements {
        rank: u32,
        axis: u32,
        axis_dim: i32,
        /// Bound for the `data.get(off)` guard the CPU kernel has.
        data_len: u32,
    },
    ScatterElements {
        rank: u32,
        axis: u32,
        reduction: Reduction,
    },
    ScatterNd {
        k: u32,
        slice: u32,
        reduction: Reduction,
    },
}

/// `copy_sanitize_f32` arguments — the prologue that seeds a scatter's `dst` from
/// `data`. ScatterElements zeroes non-finite slots afterwards and ScatterND does
/// not, so the asymmetry is carried explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prologue {
    pub src_len: u32,
    pub do_copy: u32,
    pub do_sanitize: u32,
}

impl Prologue {
    #[must_use]
    pub fn scatter_elements(src_len: u32, aliased: bool) -> Self {
        Self {
            src_len,
            do_copy: u32::from(!aliased),
            do_sanitize: 1,
        }
    }

    #[must_use]
    pub fn scatter_nd(src_len: u32, aliased: bool) -> Self {
        Self {
            src_len,
            do_copy: u32::from(!aliased),
            do_sanitize: 0,
        }
    }
}

impl GatherNdPlan {
    #[must_use]
    pub fn kind(&self) -> KernelKind {
        KernelKind::GatherNd {
            k: self.k,
            slice: self.slice,
            tuples_per_batch: self.tuples_per_batch,
            batch_stride: self.batch_stride,
        }
    }
}

impl GatherElementsPlan {
    #[must_use]
    pub fn kind(&self, data_len: u32) -> KernelKind {
        KernelKind::GatherElements {
            rank: self.rank,
            axis: self.axis,
            axis_dim: self.axis_dim,
            data_len,
        }
    }
}

impl ScatterElementsPlan {
    #[must_use]
    pub fn kind(&self, reduction: Reduction) -> KernelKind {
        KernelKind::ScatterElements {
            rank: self.rank,
            axis: self.axis,
            reduction,
        }
    }
}

impl ScatterNdPlan {
    #[must_use]
    pub fn kind(&self, reduction: Reduction) -> KernelKind {
        KernelKind::ScatterNd {
            k: self.k,
            slice: self.slice,
            reduction,
        }
    }
}

fn row_major_strides(shape: &[u32]) -> Vec<u32> {
    let mut strides = vec![1u32; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1].saturating_mul(shape[i + 1].max(1));
    }
    strides
}

/// Product of `shape`, or `None` when it overflows `u64`. An empty shape is 1.
fn product(shape: &[u32]) -> Option<u64> {
    shape
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(u64::from(d)))
}

fn normalize_axis(axis: i32, rank: usize) -> usize {
    let a = if axis < 0 { axis + rank as i32 } else { axis };
    (a.max(0) as usize).min(rank.saturating_sub(1))
}

/// A 1-D launch over `n` threads with a `meta` u32 buffer, uploaded once when the
/// schedule is built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GatherNdPlan {
    pub n: u32,
    pub k: u32,
    pub slice: u32,
    pub tuples_per_batch: u32,
    pub batch_stride: u32,
    /// `[data_strides[b..b+k], data_dims[b..b+k]]`, already shifted by
    /// `batch_dims` so the kernel never needs `b`.
    pub meta: Vec<u32>,
}

#[must_use]
pub fn plan_gather_nd(
    data_shape: &[u32],
    indices_shape: &[u32],
    batch_dims: i32,
    out_len: u32,
) -> Option<GatherNdPlan> {
    if data_shape.is_empty() || indices_shape.is_empty() {
        return None;
    }
    let k = *indices_shape.last()? as usize;
    let b = (batch_dims.max(0) as usize)
        .min(data_shape.len())
        .min(indices_shape.len());
    // The batch prefix consumes the whole indices rank: the kernel would read past
    // the indices tensor for its `k` coordinates.
    if k == 0 || b >= indices_shape.len() || k > data_shape.len() - b {
        return None;
    }

    let data_strides = row_major_strides(data_shape);
    let slice = product(&data_shape[b + k..])?.max(1);
    let batch_count = product(&data_shape[..b])?.max(1);
    let tuples_per_batch = product(&indices_shape[b..indices_shape.len() - 1])?.max(1);
    let batch_stride = product(&data_shape[b..])?.max(1);

    let n = batch_count
        .checked_mul(tuples_per_batch)?
        .checked_mul(slice)?;
    // A disagreement here means the shapes and the output slot describe different
    // tensors; the host path is shape-tolerant, so defer.
    if n != u64::from(out_len) {
        return None;
    }

    let mut meta = Vec::with_capacity(2 * k);
    meta.extend_from_slice(&data_strides[b..b + k]);
    meta.extend(data_shape[b..b + k].iter().copied());

    Some(GatherNdPlan {
        n: u32::try_from(n).ok()?,
        k: u32::try_from(k).ok()?,
        slice: u32::try_from(slice).ok()?,
        tuples_per_batch: u32::try_from(tuples_per_batch).ok()?,
        batch_stride: u32::try_from(batch_stride).ok()?,
        meta,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GatherElementsPlan {
    pub n: u32,
    pub rank: u32,
    pub axis: u32,
    pub axis_dim: i32,
    pub meta: Vec<u32>,
}

/// Plan an ONNX GatherElements. Returns `None` unless `indices` has the same rank
/// as `data`: the CPU kernel indexes `indices_shape[k]` for every `k < rank`.
#[must_use]
pub fn plan_gather_elements(
    data_shape: &[u32],
    indices_shape: &[u32],
    axis: i32,
    out_len: u32,
) -> Option<GatherElementsPlan> {
    if data_shape.is_empty() || indices_shape.is_empty() {
        return None;
    }
    let rank = data_shape.len();
    if indices_shape.len() != rank {
        return None;
    }
    let axis = normalize_axis(axis, rank);

    let mut dstride = vec![1u32; rank];
    let mut ostride = vec![1u32; rank];
    for k in (0..rank.saturating_sub(1)).rev() {
        dstride[k] = dstride[k + 1].saturating_mul(data_shape[k + 1].max(1));
        ostride[k] = ostride[k + 1].saturating_mul(indices_shape[k + 1].max(1));
    }

    let n = product(indices_shape)?.max(1).min(u64::from(out_len));
    if n == 0 {
        return None;
    }

    let mut meta = Vec::with_capacity(4 * rank);
    meta.extend_from_slice(indices_shape);
    meta.extend_from_slice(&dstride);
    meta.extend_from_slice(&ostride);
    meta.extend_from_slice(data_shape);

    Some(GatherElementsPlan {
        n: u32::try_from(n).ok()?,
        rank: u32::try_from(rank).ok()?,
        axis: u32::try_from(axis).ok()?,
        axis_dim: i32::try_from(data_shape[axis].max(1)).ok()?,
        meta,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScatterElementsPlan {
    pub n: u32,
    pub rank: u32,
    pub axis: u32,
    pub meta: Vec<u32>,
}

/// Plan an ONNX ScatterElements. Mirrors the *exact* branch of
/// `scatter_elements_f32`, taken when `indices` has the same rank as `data` and
/// `prod(indices_shape) == n`. Rank 1 and the "dense" branch infer a layout
/// rather than being told one, so they stay on the host.
#[must_use]
pub fn plan_scatter_elements(
    data_shape: &[u32],
    indices_shape: &[u32],
    axis: i32,
    indices_len: u32,
    updates_len: u32,
) -> Option<ScatterElementsPlan> {
    if data_shape.is_empty() {
        return None;
    }
    let rank = data_shape.len();
    // rank 1 has its own CPU branch: flat index, no stride decomposition.
    if rank < 2 || indices_shape.len() != rank {
        return None;
    }
    let n = u64::from(indices_len.min(updates_len));
    if n == 0 || product(indices_shape)? != n {
        return None;
    }
    let axis = normalize_axis(axis, rank);

    // Plain products, no `.max(1)`, matching the exact branch. A zero extent would
    // divide by zero in the kernel, but it also makes `n == 0` above.
    let mut istride = vec![1u32; rank];
    let mut dstride = vec![1u32; rank];
    for d in (0..rank.saturating_sub(1)).rev() {
        istride[d] = istride[d + 1].saturating_mul(indices_shape[d + 1]);
        dstride[d] = dstride[d + 1].saturating_mul(data_shape[d + 1]);
    }

    let mut meta = Vec::with_capacity(3 * rank);
    meta.extend_from_slice(&istride);
    meta.extend_from_slice(&dstride);
    meta.extend_from_slice(data_shape);

    Some(ScatterElementsPlan {
        n: u32::try_from(n).ok()?,
        rank: u32::try_from(rank).ok()?,
        axis: u32::try_from(axis).ok()?,
        meta,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScatterNdPlan {
    pub n: u32,
    pub k: u32,
    pub slice: u32,
    pub meta: Vec<u32>,
}

/// Plan an ONNX ScatterND. Unlike a scalar-argument kernel, which caps `k` at 4,
/// this plan has no rank cap: the strides ride in `meta`.
#[must_use]
pub fn plan_scatter_nd(
    data_shape: &[u32],
    indices_shape: &[u32],
    data_len: u32,
    updates_len: u32,
) -> Option<ScatterNdPlan> {
    if data_shape.is_empty() || indices_shape.is_empty() {
        return None;
    }
    let k = *indices_shape.last()? as usize;
    if k == 0 || k > data_shape.len() {
        return None;
    }
    if product(data_shape)? != u64::from(data_len) {
        return None;
    }

    let data_strides = row_major_strides(data_shape);
    let slice = product(&data_shape[k..])?.max(1);
    let num_updates = product(&indices_shape[..indices_shape.len() - 1])?.max(1);
    let n = num_updates.checked_mul(slice)?;
    // The CPU kernel silently skips updates past the end of the buffer; decline
    // the shape rather than reproduce that on-device.
    if n > u64::from(updates_len) {
        return None;
    }

    let mut meta = Vec::with_capacity(2 * k);
    meta.extend_from_slice(&data_strides[..k]);
    meta.extend_from_slice(&data_shape[..k]);

    Some(ScatterNdPlan {
        n: u32::try_from(n).ok()?,
        k: u32::try_from(k).ok()?,
        slice: u32::try_from(slice).ok()?,
        meta,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gather_nd_slice_shape_and_batch_dims() {
        let p = plan_gather_nd(&[2, 2, 2], &[2, 1], 0, 8).expect("plan");
        assert_eq!((p.k, p.slice, p.tuples_per_batch, p.n), (1, 4, 2, 8));
        assert_eq!(p.meta, vec![4, 2]);

        let p = plan_gather_nd(&[2, 3, 4], &[2, 1, 1], 1, 8).expect("plan");
        assert_eq!((p.k, p.slice, p.batch_stride), (1, 4, 12));
        assert_eq!(p.meta, vec![4, 3]);
    }

    #[test]
    fn gather_elements_meta_layout_and_axis_normalisation() {
        let p = plan_gather_elements(&[3, 3], &[2, 3], 0, 6).expect("plan");
        assert_eq!((p.rank, p.axis, p.axis_dim, p.n), (2, 0, 3, 6));
        assert_eq!(p.meta, vec![2, 3, 3, 1, 3, 1, 3, 3]);

        let p = plan_gather_elements(&[2, 5], &[2, 3], -1, 6).expect("plan");
        assert_eq!((p.axis, p.axis_dim), (1, 5));
    }

    #[test]
    fn shapes_outside_the_kernel_contract_are_declined() {
        assert!(plan_gather_nd(&[2, 2, 2], &[2, 1], 0, 7).is_none());
        assert!(plan_gather_nd(&[4], &[1, 2], 0, 1).is_none());
        // The batch prefix reaches the indices rank: there are no tuple dims left.
        assert!(plan_gather_nd(&[2, 3, 4], &[2, 1], 2, 4).is_none());
        assert!(plan_gather_elements(&[3, 3], &[3], 0, 3).is_none());
        assert!(plan_scatter_nd(&[2, 2, 2], &[2, 1], 8, 4).is_none());
        assert!(plan_scatter_nd(&[2, 2, 2], &[2, 1], 7, 8).is_none());
    }

    #[test]
    fn overflowing_dimension_products_are_declined() {
        // Three `u32::MAX` dims overflow `product`'s u64 accumulator.
        let huge = [u32::MAX, u32::MAX, u32::MAX];
        assert!(plan_gather_nd(&huge, &[1, 1], 0, 1).is_none());
        assert!(plan_gather_elements(&huge, &huge, 0, 1).is_none());
        assert!(plan_scatter_elements(&huge, &huge, 0, 1, 1).is_none());
        assert!(plan_scatter_nd(&huge, &[1, 1], 1, 1).is_none());
    }

    #[test]
    fn scatter_elements_takes_only_the_exact_branch() {
        let p = plan_scatter_elements(&[3, 3], &[2, 3], 1, 6, 6).expect("plan");
        assert_eq!((p.n, p.axis), (6, 1));
        assert_eq!(p.meta, vec![3, 1, 3, 1, 3, 3]);

        assert!(plan_scatter_elements(&[3, 3], &[2, 3], 1, 4, 4).is_none());
        assert!(plan_scatter_elements(&[4], &[2], 0, 2, 2).is_none());
    }

    #[test]
    fn scatter_nd_has_no_rank_cap() {
        let p = plan_scatter_nd(&[2, 2, 2, 2, 2], &[1, 5], 32, 1).expect("plan");
        assert_eq!((p.k, p.slice, p.n), (5, 1, 1));
        assert_eq!(p.meta, vec![16, 8, 4, 2, 1, 2, 2, 2, 2, 2]);
    }
}
