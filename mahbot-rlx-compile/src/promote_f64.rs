// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Rewrite a graph to compute in F64 behind an F32 interface: float ops and
//! their operands widen, a `Cast` back to F32 is added at each output, and
//! integer or index operands keep their dtype.

use std::collections::HashMap;

use mahbot_rlx_ir::{DType, Graph, NodeId, Op};

#[derive(Debug, Clone)]
pub struct PromotedF64 {
    pub graph: Graph,
    /// Params that were F32 and are now F64; callers still upload f32.
    pub widened_params: Vec<String>,
}

/// Rewrite `g`'s f32 computation in F64, keeping its f32 inputs and outputs.
pub fn promote_to_f64(g: &Graph) -> PromotedF64 {
    let mut out = Graph::new(&g.name);
    let mut map: HashMap<NodeId, NodeId> = HashMap::new();
    let mut as_fed: HashMap<NodeId, NodeId> = HashMap::new();
    let mut widened_params = Vec::new();
    for n in g.nodes() {
        let mut ids: Vec<NodeId> = n.inputs.iter().map(|i| map[i]).collect();
        for &k in index_operands(&n.op) {
            let old = n.inputs[k];
            if g.node(old).shape.dtype() == DType::F32 {
                ids[k] = match as_fed.get(&old) {
                    Some(&x) => x,
                    None => out.add_node(
                        Op::Cast { to: DType::F32 },
                        vec![ids[k]],
                        g.node(old).shape.clone(),
                    ),
                };
            }
        }
        let f32_value = n.shape.dtype() == DType::F32;
        let wide = n.shape.clone().with_dtype(DType::F64);
        let id = match &n.op {
            Op::Input { .. } if f32_value => {
                let x = out.add_node(n.op.clone(), vec![], n.shape.clone());
                as_fed.insert(n.id, x);
                out.add_node(Op::Cast { to: DType::F64 }, vec![x], wide)
            }
            Op::Param { name } if f32_value => {
                widened_params.push(name.clone());
                out.add_node(n.op.clone(), vec![], wide)
            }
            Op::Constant { data } if f32_value => {
                let bytes = data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|c| (f32::from_le_bytes(*c) as f64).to_le_bytes())
                    .collect();
                out.add_node(Op::Constant { data: bytes }, vec![], wide)
            }
            Op::Cast { to: DType::F32 } if out.node(ids[0]).shape.dtype() == DType::F64 => ids[0],
            Op::Cast { to: DType::F32 } => out.add_node(Op::Cast { to: DType::F64 }, ids, wide),
            _ if f32_value => out.add_node(n.op.clone(), ids, wide),
            _ => out.add_node(n.op.clone(), ids, n.shape.clone()),
        };
        map.insert(n.id, id);
    }
    let outs: Vec<NodeId> = g
        .outputs
        .iter()
        .map(|o| {
            let id = map[o];
            let s = &g.node(*o).shape;
            if s.dtype() == DType::F32 && out.node(id).shape.dtype() == DType::F64 {
                out.add_node(Op::Cast { to: DType::F32 }, vec![id], s.clone())
            } else {
                id
            }
        })
        .collect();
    out.set_outputs(outs);
    PromotedF64 {
        graph: out,
        widened_params,
    }
}

fn index_operands(op: &Op) -> &'static [usize] {
    match op {
        Op::Gather { .. } | Op::GatherElements { .. } | Op::GatherNd { .. } => &[1],
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::Shape;

    #[test]
    fn index_and_integer_values_are_untouched() {
        let f = DType::F32;
        let mut g = Graph::new("t");
        let ids = g.input("ids", Shape::new(&[4], f));
        let table = g.param("emb", Shape::new(&[10, 3], f));
        let e = g.add_node(
            Op::Gather { axis: 0 },
            vec![table, ids],
            Shape::new(&[4, 3], f),
        );
        g.set_outputs(vec![e]);
        let p = promote_to_f64(&g);
        let gather = p
            .graph
            .nodes()
            .iter()
            .find(|n| matches!(n.op, Op::Gather { .. }));
        let idx = p.graph.node(gather.unwrap().inputs[1]);
        assert!(matches!(idx.op, Op::Input { .. }));
        assert_eq!(idx.shape.dtype(), DType::F32);

        let mut g = Graph::new("t");
        let ids = g.input("ids", Shape::new(&[4], DType::I32));
        let c = g.add_node(
            Op::Cast { to: DType::F32 },
            vec![ids],
            Shape::new(&[4], DType::F32),
        );
        g.set_outputs(vec![c]);
        let p = promote_to_f64(&g);
        let ids = p
            .graph
            .nodes()
            .iter()
            .find(|n| matches!(n.op, Op::Input { .. }));
        assert_eq!(ids.unwrap().shape.dtype(), DType::I32);
        let o = p.graph.node(p.graph.outputs[0]);
        assert_eq!(o.shape.dtype(), DType::F32);
        assert_eq!(p.graph.node(o.inputs[0]).shape.dtype(), DType::F64);
    }
}
