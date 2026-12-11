// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Inline a subgraph into `target`, with `Op::Input`s replaced by caller-supplied
//! `NodeId`s; returns the ids of the inlined outputs.

use std::collections::HashMap;

use mahbot_rlx_ir::*;

pub fn inline_into(
    target: &mut Graph,
    source: &Graph,
    input_bindings: &HashMap<String, NodeId>,
    param_bindings: Option<&HashMap<String, NodeId>>,
) -> Result<Vec<NodeId>, String> {
    let mut splice = Splice::new();
    let mut seen = std::collections::HashSet::new();
    for node in source.nodes() {
        let (kind, name, map, map_name) = match (&node.op, param_bindings) {
            (Op::Input { name }, _) => ("Input", name, input_bindings, "input_bindings"),
            (Op::Param { name }, Some(pm)) => ("Param", name, pm, "param_bindings"),
            _ => continue,
        };
        if !seen.insert(name) {
            continue;
        }
        let bound = map
            .get(name)
            .ok_or_else(|| format!("inline_into: source Op::{kind} '{name}' not in {map_name}"))?;
        splice = splice.bind(name.clone(), *bound);
    }
    target
        .splice(source, &splice)
        .map(|s| s.outputs)
        .map_err(|e| format!("inline_into: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::op::BinaryOp;

    #[test]
    fn inline_replaces_inputs_with_target_nodes() {
        let s = Shape::new(&[1], DType::F32);
        let mut src = Graph::new("src");
        let x = src.input("x", s.clone());
        let two = src.add_node(
            Op::Constant {
                data: 2.0_f32.to_le_bytes().to_vec(),
            },
            vec![],
            s.clone(),
        );
        let y = src.binary(BinaryOp::Mul, x, two, s.clone());
        src.set_outputs(vec![y]);

        let mut tgt = Graph::new("tgt");
        let five = tgt.add_node(
            Op::Constant {
                data: 5.0_f32.to_le_bytes().to_vec(),
            },
            vec![],
            s.clone(),
        );
        let mut bindings: HashMap<String, NodeId> = HashMap::new();
        bindings.insert("x".to_string(), five);
        let outs = inline_into(&mut tgt, &src, &bindings, None).expect("inline");
        assert_eq!(outs.len(), 1);
        // The Mul's first input is the target's `five`, not the source's `x`.
        let out_node = tgt.node(outs[0]);
        assert!(matches!(out_node.op, Op::Binary(BinaryOp::Mul)));
        assert_eq!(out_node.inputs[0], five);
    }

    #[test]
    fn inline_errors_on_missing_input_binding() {
        let s = Shape::new(&[1], DType::F32);
        let mut src = Graph::new("src");
        let x = src.input("x", s.clone());
        src.set_outputs(vec![x]);

        let mut tgt = Graph::new("tgt");
        let bindings: HashMap<String, NodeId> = HashMap::new();
        let result = inline_into(&mut tgt, &src, &bindings, None);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("'x'"));
    }
}
