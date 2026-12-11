// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lower `Op::KvAppend` to primitives, so a model can use it **portably**.

use std::collections::HashMap;

use mahbot_rlx_ir::{Graph, GraphExt, NodeId, Op, OpKind};

use crate::Pass;

pub fn lower_kv_append(
    g: &mut Graph,
    cache: NodeId,
    row: NodeId,
    axis: usize,
    pos: usize,
) -> NodeId {
    if pos == 0 {
        return row;
    }
    let past = g.narrow_(cache, axis, 0, pos);
    g.concat_(vec![past, row], axis)
}

pub fn kv_append_alias_is_contiguous(graph: &Graph, node: &mahbot_rlx_ir::Node) -> bool {
    let Op::KvAppend { axis, pos } = &node.op else {
        return true;
    };
    let cache = &graph.node(node.inputs[0]).shape;
    if let mahbot_rlx_ir::Dim::Static(extent) = cache.dim(*axis)
        && extent == pos + 1
    {
        return true;
    }
    cache.dims()[..*axis].iter().all(|d| d.unwrap_static() == 1)
}

/// Pass form: replace `Op::KvAppend` with its primitive expansion.
///
/// Fires for backends that do not claim `OpKind::KvAppend`, AND — on every
/// backend, native or not — for the shapes whose output cannot alias the cache
/// (see [`kv_append_alias_is_contiguous`]). A native row write is only
/// equivalent to the concat it replaces while that aliasing holds.
pub struct LowerKvAppend {
    pub all: bool,
}

impl LowerKvAppend {
    pub const ALL: Self = Self { all: true };
    pub const NON_ALIASABLE: Self = Self { all: false };
}

impl Pass for LowerKvAppend {
    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::KvAppend]
    }

    fn name(&self) -> &str {
        "lower_kv_append"
    }

    fn run(&self, graph: Graph) -> Graph {
        if !graph
            .nodes()
            .iter()
            .any(|n| matches!(n.op, Op::KvAppend { .. }))
        {
            return graph;
        }

        let mut new_graph = Graph::new(&graph.name);
        let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();

        for node in graph.nodes() {
            let rewrite = matches!(node.op, Op::KvAppend { .. })
                && (self.all || !kv_append_alias_is_contiguous(&graph, node));
            let new_id = if let (true, &Op::KvAppend { axis, pos }) = (rewrite, &node.op) {
                let cache = id_map[&node.inputs[0]];
                let row = id_map[&node.inputs[1]];
                lower_kv_append(&mut new_graph, cache, row, axis, pos)
            } else {
                let inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
                new_graph.add_node(node.op.clone(), inputs, node.shape.clone())
            };
            id_map.insert(node.id, new_id);
        }

        let outputs: Vec<NodeId> = graph.outputs.iter().map(|o| id_map[o]).collect();
        new_graph.set_outputs(outputs);
        new_graph
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::{DType, Shape};

    const F: DType = DType::F32;

    fn kv_graph(s: usize, pos: usize) -> Graph {
        let mut g = Graph::new("kv");
        let cache = g.input("cache", Shape::new(&[1, 2, s, 4], F));
        let row = g.input("row", Shape::new(&[1, 2, 1, 4], F));
        let out = g.add_node(
            Op::KvAppend { axis: 2, pos },
            vec![cache, row],
            Shape::new(&[1, 2, pos + 1, 4], F),
        );
        g.set_outputs(vec![out]);
        g
    }

    /// The output shape must be the `[..pos+1]` prefix, or the graph is wrong
    /// in a way that only shows up as a shape error much later.
    #[test]
    fn the_lowered_shape_is_the_prefix() {
        for pos in [0usize, 1, 3, 7] {
            let g = LowerKvAppend::ALL.run(kv_graph(8, pos));
            let out = g.outputs[0];
            let dims: Vec<usize> = g
                .shape(out)
                .dims()
                .iter()
                .map(|d| d.unwrap_static())
                .collect();
            assert_eq!(
                dims,
                vec![1, 2, pos + 1, 4],
                "pos={pos}: wrong prefix shape"
            );
        }
        let g = LowerKvAppend::ALL.run(kv_graph(8, 0));
        assert!(!g.nodes().iter().any(|n| matches!(n.op, Op::Concat { .. })));
    }
}
