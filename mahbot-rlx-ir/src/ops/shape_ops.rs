// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shape-manipulation builders: reshape, gather, concat, reverse.

use crate::{Graph, NodeId, Op, Shape};

impl Graph {
    /// Reshape.
    pub fn reshape(&mut self, input: NodeId, new_shape: Vec<i64>, out_shape: Shape) -> NodeId {
        self.push(Op::Reshape { new_shape }, vec![input], out_shape, None)
    }

    /// Gather (embedding lookup).
    pub fn gather(&mut self, table: NodeId, indices: NodeId, axis: usize, shape: Shape) -> NodeId {
        self.push(Op::Gather { axis }, vec![table, indices], shape, None)
    }

    /// Concatenate tensors along an axis.
    pub fn concat(&mut self, inputs: Vec<NodeId>, axis: usize, shape: Shape) -> NodeId {
        self.push(Op::Concat { axis }, inputs, shape, None)
    }

    /// Reverse (flip) element order along each axis in `axes`. Output shape is
    /// the same as the input; only the listed axes flip (batch-general).
    pub fn reverse(&mut self, input: NodeId, axes: Vec<usize>) -> NodeId {
        let shape = self.node(input).shape.clone();
        self.push(Op::Reverse { axes }, vec![input], shape, None)
    }
}
