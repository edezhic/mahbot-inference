// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reduction builders: reduce, softmax, cumsum, sample.

use crate::op::ReduceOp;
use crate::{Graph, NodeId, Op, Shape};

impl Graph {
    pub fn reduce(
        &mut self,
        input: NodeId,
        op: ReduceOp,
        axes: Vec<usize>,
        keep_dim: bool,
        shape: Shape,
    ) -> NodeId {
        let mut sorted = axes.clone();
        sorted.sort_unstable();
        sorted.dedup();
        let adjacent = sorted.windows(2).all(|w| w[1] == w[0] + 1);
        if adjacent || sorted.len() < 2 {
            return self.push(Op::Reduce { op, axes, keep_dim }, vec![input], shape, None);
        }
        let mut cur = input;
        let mut dims: Vec<usize> = self
            .shape(input)
            .dims()
            .iter()
            .map(|d| d.unwrap_static())
            .collect();
        for &axis in sorted.iter().rev() {
            if keep_dim {
                dims[axis] = 1;
            } else {
                dims.remove(axis);
            }
            let step = Shape::new(&dims, shape.dtype());
            cur = self.push(
                Op::Reduce {
                    op,
                    axes: vec![axis],
                    keep_dim,
                },
                vec![cur],
                step,
                None,
            );
        }
        debug_assert_eq!(
            dims,
            shape
                .dims()
                .iter()
                .map(|d| d.unwrap_static())
                .collect::<Vec<_>>(),
            "reduce: split over non-adjacent axes {sorted:?} did not land on the \
             declared output shape"
        );
        cur
    }

    /// Softmax.
    pub fn softmax(&mut self, input: NodeId, axis: i32, shape: Shape) -> NodeId {
        self.push(Op::Softmax { axis }, vec![input], shape, None)
    }

    /// Histogram of `input` into `bins` equal-width buckets over `[min, max]`.
    pub fn histogram(&mut self, input: NodeId, bins: usize, min: f32, max: f32) -> NodeId {
        let out = Shape::new(&[bins], crate::DType::F32);
        self.push(Op::Histogram { bins, min, max }, vec![input], out, None)
    }

    /// Cumulative sum along an axis (output shape == input shape).
    pub fn cumsum(&mut self, input: NodeId, axis: i32, exclusive: bool, shape: Shape) -> NodeId {
        self.push(Op::Cumsum { axis, exclusive }, vec![input], shape, None)
    }

    /// Cumulative product along an axis (output shape == input shape).
    pub fn cumprod(&mut self, input: NodeId, axis: i32, exclusive: bool, shape: Shape) -> NodeId {
        self.push(Op::CumProd { axis, exclusive }, vec![input], shape, None)
    }

    /// Cumulative maximum along an axis (output shape == input shape).
    pub fn cummax(&mut self, input: NodeId, axis: i32, exclusive: bool, shape: Shape) -> NodeId {
        self.push(Op::CumMax { axis, exclusive }, vec![input], shape, None)
    }

    /// Index of the max along `axis` (f32-encoded indices).
    pub fn argmax(&mut self, input: NodeId, axis: usize, keep_dim: bool, shape: Shape) -> NodeId {
        self.push(Op::ArgMax { axis, keep_dim }, vec![input], shape, None)
    }

    /// Index of the min along `axis` (f32-encoded indices).
    pub fn argmin(&mut self, input: NodeId, axis: usize, keep_dim: bool, shape: Shape) -> NodeId {
        self.push(Op::ArgMin { axis, keep_dim }, vec![input], shape, None)
    }

    /// Fused sample: logits → token id (one f32-encoded id per row). A greedy draw
    /// ([`sample_is_greedy`](crate::sample_is_greedy)) picks the first argmax on every backend.
    pub fn sample(
        &mut self,
        logits: NodeId,
        top_k: usize,
        top_p: f32,
        temperature: f32,
        seed: u64,
        output_shape: Shape,
    ) -> NodeId {
        self.push(
            Op::Sample {
                top_k,
                top_p,
                temperature,
                seed,
            },
            vec![logits],
            output_shape,
            None,
        )
    }
}
