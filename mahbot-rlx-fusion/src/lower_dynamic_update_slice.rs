// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lower `Op::DynamicUpdateSlice` to a `ScatterNd`, for backends with no
//! native kernel.

use mahbot_rlx_ir::op::ScatterNdReduction;
use mahbot_rlx_ir::{DType, Dim, Graph, Node, NodeId, Op, OpKind, Shape};

use crate::rewriter::{MatchRewrite, RewriteCtx};

fn static_dims(s: &Shape) -> Option<Vec<usize>> {
    s.dims()
        .iter()
        .map(|d| match d {
            Dim::Static(n) => Some(*n),
            Dim::Dynamic(_) => None,
        })
        .collect()
}

fn update_geometry(
    g: &Graph,
    operand: NodeId,
    update: NodeId,
    axis: usize,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let op_dims = static_dims(g.shape(operand))?;
    let up_dims = static_dims(g.shape(update))?;
    if axis >= op_dims.len() || axis >= up_dims.len() || op_dims[..axis] != up_dims[..axis] {
        return None;
    }
    Some((op_dims, up_dims))
}

fn lowerable(g: &Graph, node: &Node) -> bool {
    let Op::DynamicUpdateSlice { axis } = &node.op else {
        return false;
    };
    node.inputs.len() >= 3 && update_geometry(g, node.inputs[0], node.inputs[1], *axis).is_some()
}

pub fn lower_dynamic_update_slice(
    g: &mut Graph,
    operand: NodeId,
    update: NodeId,
    start: NodeId,
    axis: usize,
) -> Option<NodeId> {
    let (op_dims, up_dims) = update_geometry(g, operand, update, axis)?;
    let lead = &op_dims[..axis];
    let outer: usize = lead.iter().product();
    let rows = up_dims[axis];
    let extent = op_dims[axis];
    let f32s = |d: &[usize]| Shape::new(d, DType::F32);
    let start = match g.node(start).shape.dtype() {
        DType::F32 => start,
        _ => g.add_node(Op::Cast { to: DType::F32 }, vec![start], f32s(&[1])),
    };
    let start = g.add_node(
        Op::Reshape {
            new_shape: vec![1, 1],
        },
        vec![start],
        f32s(&[1, 1]),
    );
    let start = g.add_node(
        Op::Clamp {
            min: 0.0,
            max: extent.saturating_sub(rows) as f32,
        },
        vec![start],
        f32s(&[1, 1]),
    );
    let n = outer * rows;
    let offsets: Vec<u8> = (0..n)
        .flat_map(|i| ((i % rows) as f32).to_le_bytes())
        .collect();
    let offsets = g.add_node(Op::Constant { data: offsets }, vec![], f32s(&[n, 1]));
    let at = g.add_node(
        Op::Binary(mahbot_rlx_ir::op::BinaryOp::Add),
        vec![offsets, start],
        f32s(&[n, 1]),
    );
    let index = if axis == 0 {
        at
    } else {
        let mut lead_index = Vec::with_capacity(n * axis * 4);
        for o in 0..outer {
            let mut digits = vec![0usize; axis];
            let mut rest = o;
            for a in (0..axis).rev() {
                digits[a] = rest % lead[a];
                rest /= lead[a];
            }
            for _ in 0..rows {
                for &d in &digits {
                    lead_index.extend_from_slice(&(d as f32).to_le_bytes());
                }
            }
        }
        let lead_index = g.add_node(Op::Constant { data: lead_index }, vec![], f32s(&[n, axis]));
        g.add_node(
            Op::Concat { axis: 1 },
            vec![lead_index, at],
            f32s(&[n, axis + 1]),
        )
    };
    let mut row_dims = vec![n];
    row_dims.extend_from_slice(&up_dims[axis + 1..]);
    let dtype = g.node(update).shape.dtype();
    let rows_of = g.add_node(
        Op::Reshape {
            new_shape: row_dims.iter().map(|&d| d as i64).collect(),
        },
        vec![update],
        Shape::new(&row_dims, dtype),
    );
    let shape = g.node(operand).shape.clone();
    Some(g.add_node(
        Op::ScatterNd {
            reduction: ScatterNdReduction::None,
        },
        vec![operand, index, rows_of],
        shape,
    ))
}

pub struct LowerDynamicUpdateSlice;

impl MatchRewrite for LowerDynamicUpdateSlice {
    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::DynamicUpdateSlice]
    }

    fn name(&self) -> &str {
        "lower_dynamic_update_slice"
    }

    fn matches(&self, graph: &Graph, node: &Node) -> bool {
        lowerable(graph, node)
    }

    fn rewrite(&self, node: &Node, ctx: &mut RewriteCtx) -> Option<NodeId> {
        let Op::DynamicUpdateSlice { axis } = &node.op else {
            return None;
        };
        let (operand, update, start) = (ctx.input(0), ctx.input(1), ctx.input(2));
        lower_dynamic_update_slice(ctx.out, operand, update, start, *axis)
    }
}
