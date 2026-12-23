// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Graph rebuilding: a node-by-node pass that carries symbolic attributes, variables and derived symbols over.

use std::collections::HashMap;

use crate::dynamic::SymAttr;
use crate::{Graph, Node, NodeId};

pub fn rebuild(
    graph: &Graph,
    mut f: impl FnMut(&mut Graph, &mut Vec<SymAttr>, &Node, &[NodeId]) -> Result<Option<NodeId>, String>,
) -> Result<Graph, String> {
    let mut out = Graph::new(&graph.name);
    let mut attrs = Vec::new();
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
        let new = match f(&mut out, &mut attrs, node, &inputs)? {
            Some(id) => id,
            None => {
                let id = out.add_node_like(node, inputs);
                for a in graph.sym_attrs().iter().filter(|a| a.node == node.id) {
                    attrs.push(SymAttr {
                        node: id,
                        ..a.clone()
                    });
                }
                id
            }
        };
        map.insert(node.id, new);
    }
    let outputs = graph.outputs.iter().map(|o| map[o]).collect();
    out.set_outputs(outputs);
    out.set_sym_attrs(attrs);
    out.set_vars(graph.vars().iter().map(|(i, o)| (map[i], *o)).collect());
    out.set_sym_defs(graph.sym_defs().to_vec());
    Ok(out)
}
