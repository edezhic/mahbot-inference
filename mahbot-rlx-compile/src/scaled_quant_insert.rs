// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Insert a dynamically-quantized scaled matmul in place of a plain one: both
//! operands are quantized and the accumulation stays in f32. Opt-in — it changes
//! numerics, so nothing turns it on by default.

use mahbot_rlx_ir::*;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy)]
pub struct ScaledQuantConfig {
    pub lhs_format: ScaledFormat,
    pub rhs_format: ScaledFormat,
    pub scale_layout: ScaleLayout,
}

impl ScaledQuantConfig {
    pub fn fp8_e4m3() -> Self {
        Self {
            lhs_format: ScaledFormat::F8E4M3,
            rhs_format: ScaledFormat::F8E4M3,
            scale_layout: ScaleLayout::PerTensor,
        }
    }
    pub fn mxfp8_e4m3() -> Self {
        Self {
            lhs_format: ScaledFormat::F8E4M3,
            rhs_format: ScaledFormat::F8E4M3,
            scale_layout: ScaleLayout::mx(),
        }
    }
}

pub fn insert_scaled_matmul(graph: Graph, cfg: ScaledQuantConfig) -> Graph {
    let mut out = Graph::new(&graph.name);
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    let mut qcache: HashMap<(NodeId, ScaledFormat), (NodeId, NodeId)> = HashMap::new();
    let mut tcache: HashMap<NodeId, NodeId> = HashMap::new();

    for node in graph.nodes() {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();

        let new_id = match &node.op {
            Op::MatMul if node.shape.rank() == 2 => {
                let lhs = new_inputs[0];
                let rhs = new_inputs[1];
                let lhs_shape = out.node(lhs).shape.clone();
                let rhs_shape = out.node(rhs).shape.clone();
                let m = lhs_shape.dim(0).unwrap_static();
                let k = lhs_shape.dim(1).unwrap_static();
                let n = rhs_shape.dim(1).unwrap_static();

                let rhs_t = *tcache.entry(rhs).or_insert_with(|| {
                    out.add_node(
                        Op::Transpose { perm: vec![1, 0] },
                        vec![rhs],
                        Shape::new(&[n, k], rhs_shape.dtype()),
                    )
                });

                let (lq, ls) = quantize_operand(
                    &mut out,
                    &mut qcache,
                    lhs,
                    m,
                    k,
                    cfg.lhs_format,
                    cfg.scale_layout,
                );
                let (rq, rs) = quantize_operand(
                    &mut out,
                    &mut qcache,
                    rhs_t,
                    n,
                    k,
                    cfg.rhs_format,
                    cfg.scale_layout,
                );

                out.add_node(
                    Op::ScaledMatMul {
                        lhs_format: cfg.lhs_format,
                        rhs_format: cfg.rhs_format,
                        scale_layout: cfg.scale_layout,
                    },
                    vec![lq, rq, ls, rs],
                    Shape::new(&[m, n], DType::F32),
                )
            }
            _ => out.add_node(node.op.clone(), new_inputs, node.shape.clone()),
        };
        id_map.insert(node.id, new_id);
    }

    let new_outputs: Vec<NodeId> = graph.outputs.iter().map(|&id| id_map[&id]).collect();
    out.set_outputs(new_outputs);
    out
}

fn quantize_operand(
    out: &mut Graph,
    qcache: &mut HashMap<(NodeId, ScaledFormat), (NodeId, NodeId)>,
    operand: NodeId,
    rows: usize,
    cols: usize,
    fmt: ScaledFormat,
    layout: ScaleLayout,
) -> (NodeId, NodeId) {
    if let Some(&hit) = qcache.get(&(operand, fmt)) {
        return hit;
    }
    let scale_shape = match layout {
        ScaleLayout::PerTensor => Shape::new(&[1], layout.scale_dtype()),
        _ => Shape::new(
            &[rows, cols.div_ceil(layout.block() as usize)],
            layout.scale_dtype(),
        ),
    };
    let scale = out.add_node(
        Op::ScaledQuantScale {
            format: fmt,
            scale_layout: layout,
        },
        vec![operand],
        scale_shape,
    );
    let codes = out.add_node(
        Op::ScaledQuantize {
            format: fmt,
            scale_layout: layout,
        },
        vec![operand, scale],
        Shape::new(&[rows, cols], DType::U8),
    );
    qcache.insert((operand, fmt), (codes, scale));
    (codes, scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn count_kind(g: &Graph, k: OpKind) -> usize {
        g.nodes().iter().filter(|n| n.op.kind() == k).count()
    }

    #[test]
    fn rewrites_matmul_to_scaled() {
        let mut g = Graph::new("mm");
        let x = g.input("x", Shape::new(&[2, 4], DType::F32));
        let w = g.param("w", Shape::new(&[4, 3], DType::F32));
        let mm = g.matmul(x, w, Shape::new(&[2, 3], DType::F32));
        g.set_outputs(vec![mm]);
        let out = insert_scaled_matmul(g, ScaledQuantConfig::fp8_e4m3());
        assert_eq!(count_kind(&out, OpKind::MatMul), 0, "plain matmul remains");
        assert_eq!(count_kind(&out, OpKind::ScaledMatMul), 1);
        assert_eq!(count_kind(&out, OpKind::Transpose), 1, "rhs K-last");
        let out_node = out.node(out.outputs[0]);
        assert!(matches!(out_node.op, Op::ScaledMatMul { .. }));
        assert_eq!(out_node.shape.dtype(), DType::F32);

        let mut g = Graph::new("batched");
        let a = g.input("a", Shape::new(&[8, 2, 4], DType::F32));
        let b = g.param("b", Shape::new(&[8, 4, 3], DType::F32));
        let mm = g.matmul(a, b, Shape::new(&[8, 2, 3], DType::F32));
        g.set_outputs(vec![mm]);
        let out = insert_scaled_matmul(g, ScaledQuantConfig::fp8_e4m3());
        assert_eq!(count_kind(&out, OpKind::MatMul), 1, "batched untouched");
        assert_eq!(count_kind(&out, OpKind::ScaledMatMul), 0);
    }
}
