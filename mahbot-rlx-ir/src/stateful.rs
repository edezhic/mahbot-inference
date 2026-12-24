// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Graph rebuilding: a node-by-node pass that carries variables and derived symbols over.

use std::collections::HashMap;

use crate::{Graph, Node, NodeId};

pub fn rebuild(
    graph: &Graph,
    mut f: impl FnMut(&mut Graph, &Node, &[NodeId]) -> Result<Option<NodeId>, String>,
) -> Result<Graph, String> {
    let mut out = Graph::new(&graph.name);
    let mut map: HashMap<NodeId, NodeId> = HashMap::new();
    for node in graph.nodes() {
        let inputs: Vec<NodeId> = node
            .inputs
            .iter()
            .map(|i| {
                map.get(i)
                    .copied()
                    .ok_or_else(|| format!("{} reads {i}, which comes after it", node.id))
            })
            .collect::<Result<_, _>>()?;
        let new = match f(&mut out, node, &inputs)? {
            Some(id) => id,
            None => out.add_node_like(node, inputs),
        };
        map.insert(node.id, new);
    }
    let outputs = graph.outputs.iter().map(|o| map[o]).collect();
    out.set_outputs(outputs);
    out.set_vars(graph.vars().iter().map(|(i, o)| (map[i], *o)).collect());
    out.set_sym_defs(graph.sym_defs().to_vec());
    Ok(out)
}
