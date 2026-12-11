// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sparse conditional constant propagation.
//!
//! Folds a `Where` with a constant predicate, which neither the constant folder
//! (every operand constant) nor algebraic simplify (`Binary` only) can see.
//! `Alias` is dtype-agnostic, so `where(false, x, y)` becomes `y` for any dtype.
//! The graph is an acyclic DAG in topological order, so one forward sweep is the
//! fixpoint — a worklist would add nothing. A decided `If` inlines only its
//! reachable branch; the other body is never materialised.

use std::collections::HashMap;

use mahbot_rlx_fusion::pass::{IRStatus, Pass, PassResult};
use mahbot_rlx_ir::{DType, Graph, NodeId, Op, OpKind};

use crate::const_fold::{evaluate, is_pure, static_dims};

pub struct SCCPPass;

#[derive(Debug, Clone)]
enum Lat {
    Bottom,
    Const(Vec<f32>),
    Alias(NodeId),
}

/// `None` for an unhandled dtype, which is "unknown", never "false".
fn decode_predicate(data: &[u8], dtype: DType, want: usize) -> Option<Vec<bool>> {
    let bits: Vec<bool> = match dtype {
        DType::Bool => data.iter().map(|&b| b != 0).collect(),
        DType::F32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) != 0.0)
            .collect(),
        _ => return None,
    };
    (bits.len() == want).then_some(bits)
}

fn decode_f32(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn encode_f32(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// The byte fallback is still needed: the lattice carries F32 values, not `Bool`.
fn predicate_bits(
    graph: &Graph,
    lattice: &HashMap<NodeId, Lat>,
    pred: NodeId,
    want: usize,
) -> Option<Vec<bool>> {
    let id = resolve(lattice, pred);
    if let Some(values) = value_of(lattice, id)
        && values.len() == want
    {
        return Some(values.iter().map(|&v| v != 0.0).collect());
    }
    let node = graph.node(id);
    let Op::Constant { data } = &node.op else {
        return None;
    };
    decode_predicate(data, node.shape.dtype(), want)
}

fn resolve(lattice: &HashMap<NodeId, Lat>, mut id: NodeId) -> NodeId {
    // guards a future rule that forgets that invariant.
    for _ in 0..64 {
        match lattice.get(&id) {
            Some(Lat::Alias(target)) if *target != id => id = *target,
            _ => break,
        }
    }
    id
}

fn value_of(lattice: &HashMap<NodeId, Lat>, id: NodeId) -> Option<&Vec<f32>> {
    match lattice.get(&resolve(lattice, id)) {
        Some(Lat::Const(v)) => Some(v),
        _ => None,
    }
}

impl SCCPPass {
    fn analyze(graph: &Graph) -> (HashMap<NodeId, Lat>, HashMap<NodeId, bool>) {
        let mut lattice: HashMap<NodeId, Lat> = HashMap::with_capacity(graph.len());
        let mut taken: HashMap<NodeId, bool> = HashMap::new();

        for node in graph.nodes() {
            let lat = match &node.op {
                Op::Constant { data } if node.shape.dtype() == DType::F32 => {
                    Lat::Const(decode_f32(data))
                }

                Op::Where if node.inputs.len() == 3 => Self::transfer_where(graph, &lattice, node),

                Op::If { .. } if !node.inputs.is_empty() => {
                    if let Some(b) = Self::resolve_predicate(graph, &lattice, node.inputs[0]) {
                        taken.insert(node.id, b);
                    }
                    Lat::Bottom
                }

                // Constant only if every operand is. Deliberately not restricted
                // derived predicate to resolve. Materialisation is gated below.
                op if is_pure(op) => Self::transfer_pure(graph, &lattice, node),

                _ => Lat::Bottom,
            };
            lattice.insert(node.id, lat);
        }

        (lattice, taken)
    }

    fn resolve_predicate(
        graph: &Graph,
        lattice: &HashMap<NodeId, Lat>,
        pred: NodeId,
    ) -> Option<bool> {
        let node = graph.node(resolve(lattice, pred));
        let bits = predicate_bits(graph, lattice, pred, node.shape.num_elements()?)?;
        if bits.is_empty() {
            return None;
        }
        if bits.iter().all(|&b| b) {
            Some(true)
        } else if bits.iter().all(|&b| !b) {
            Some(false)
        } else {
            None
        }
    }

    fn transfer_where(
        graph: &Graph,
        lattice: &HashMap<NodeId, Lat>,
        node: &mahbot_rlx_ir::Node,
    ) -> Lat {
        let (cond_id, t_id, f_id) = (node.inputs[0], node.inputs[1], node.inputs[2]);
        let cond_node = graph.node(resolve(lattice, cond_id));
        let Some(elems) = cond_node.shape.num_elements() else {
            return Lat::Bottom;
        };
        let Some(bits) = predicate_bits(graph, lattice, cond_id, elems) else {
            return Lat::Bottom;
        };
        if bits.is_empty() {
            return Lat::Bottom;
        }

        let all_true = bits.iter().all(|&b| b);
        let all_false = bits.iter().all(|&b| !b);

        if all_true || all_false {
            let chosen = if all_true { t_id } else { f_id };
            if graph.node(chosen).shape == node.shape {
                return Lat::Alias(chosen);
            }
        }

        if node.shape.dtype() != DType::F32 {
            return Lat::Bottom;
        }
        let (Some(t), Some(f)) = (value_of(lattice, t_id), value_of(lattice, f_id)) else {
            return Lat::Bottom;
        };
        if t.len() != elems || f.len() != elems || node.shape.num_elements() != Some(elems) {
            return Lat::Bottom;
        }
        Lat::Const(
            bits.iter()
                .enumerate()
                .map(|(i, &b)| if b { t[i] } else { f[i] })
                .collect(),
        )
    }

    fn transfer_pure(
        graph: &Graph,
        lattice: &HashMap<NodeId, Lat>,
        node: &mahbot_rlx_ir::Node,
    ) -> Lat {
        if node.inputs.is_empty() {
            return Lat::Bottom;
        }
        let Some(values): Option<Vec<&Vec<f32>>> =
            node.inputs.iter().map(|&i| value_of(lattice, i)).collect()
        else {
            return Lat::Bottom;
        };
        let Some(dims): Option<Vec<Vec<usize>>> = node
            .inputs
            .iter()
            .map(|&i| static_dims(&graph.node(resolve(lattice, i)).shape))
            .collect()
        else {
            return Lat::Bottom;
        };
        match evaluate(node, &values, &dims) {
            Some(result) => Lat::Const(result),
            None => Lat::Bottom,
        }
    }
}

impl Pass for SCCPPass {
    fn name(&self) -> &str {
        "sccp"
    }

    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::Where, OpKind::If]
    }

    fn run(&self, graph: Graph) -> Graph {
        self.run_with_status(graph).graph
    }

    fn run_with_status(&self, graph: Graph) -> PassResult {
        if !self.can_fire(&graph) {
            return PassResult::unchanged(graph);
        }
        let (lattice, taken_branch) = Self::analyze(&graph);

        // Nothing to do unless a node improved in a way the rebuild acts on.
        let actionable = graph.nodes().iter().any(|n| {
            taken_branch.contains_key(&n.id)
                || match lattice.get(&n.id) {
                    Some(Lat::Alias(_)) => true,
                    Some(Lat::Const(_)) => !n.op.is_leaf() && n.shape.dtype() == DType::F32,
                    _ => false,
                }
        });
        if !actionable {
            return PassResult::unchanged(graph);
        }

        let mut out = Graph::new(&graph.name);
        let mut id_map: HashMap<NodeId, NodeId> = HashMap::with_capacity(graph.len());

        for node in graph.nodes() {
            if let Some(&take_then) = taken_branch.get(&node.id)
                && let Op::If {
                    then_branch,
                    else_branch,
                } = &node.op
            {
                let captures: Vec<NodeId> = node.inputs[1..]
                    .iter()
                    .map(|i| id_map[&resolve(&lattice, *i)])
                    .collect();
                let body = if take_then { then_branch } else { else_branch };
                let inlined = mahbot_rlx_fusion::control_flow::inline_subgraph_into(
                    body, &captures, &mut out,
                );
                id_map.insert(node.id, inlined);
                continue;
            }

            let new_id = match lattice.get(&node.id) {
                Some(Lat::Alias(target)) => id_map[&resolve(&lattice, *target)],

                Some(Lat::Const(values))
                    if !node.op.is_leaf() && node.shape.dtype() == DType::F32 =>
                {
                    out.add_node(
                        Op::Constant {
                            data: encode_f32(values),
                        },
                        vec![],
                        node.shape.clone(),
                    )
                }

                _ => {
                    let inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
                    let id = out.add_node(node.op.clone(), inputs, node.shape.clone());
                    if node.name.is_some() || node.origin.is_some() {
                        let n = out.node_mut(id);
                        n.name = node.name.clone();
                        n.origin = node.origin.clone();
                    }
                    id
                }
            };
            id_map.insert(node.id, new_id);
        }

        out.set_outputs(graph.outputs.iter().map(|o| id_map[o]).collect());
        PassResult::from_status(out, IRStatus::Changed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::op::{Activation, CmpOp};
    use mahbot_rlx_ir::{DType, Shape};

    fn f32s(dims: &[usize]) -> Shape {
        Shape::new(dims, DType::F32)
    }

    fn f32_const(g: &mut Graph, values: &[f32]) -> NodeId {
        g.add_node(
            Op::Constant {
                data: encode_f32(values),
            },
            vec![],
            f32s(&[values.len()]),
        )
    }

    fn bool_const(g: &mut Graph, bits: &[bool]) -> NodeId {
        g.add_node(
            Op::Constant {
                data: bits.iter().map(|&b| u8::from(b)).collect(),
            },
            vec![],
            Shape::new(&[bits.len()], DType::Bool),
        )
    }

    fn constant_values(g: &Graph, id: NodeId) -> Option<Vec<f32>> {
        match &g.node(id).op {
            Op::Constant { data } => Some(decode_f32(data)),
            _ => None,
        }
    }

    #[test]
    fn a_constant_predicate_resolves_however_it_was_computed() {
        let builders: [fn(&mut Graph) -> NodeId; 3] = [
            |g| bool_const(g, &[true, true]),
            |g| {
                let seed = f32_const(g, &[1.0]);
                g.add_node(
                    Op::Expand {
                        target_shape: vec![2],
                    },
                    vec![seed],
                    f32s(&[2]),
                )
            },
            |g| {
                let lo = f32_const(g, &[1.0, 1.0]);
                let hi = f32_const(g, &[2.0, 2.0]);
                g.add_node(
                    Op::Compare(CmpOp::Lt),
                    vec![lo, hi],
                    Shape::new(&[2], DType::Bool),
                )
            },
        ];
        for build in builders {
            let mut g = Graph::new("where_true");
            let x = g.input("x", f32s(&[2]));
            let pred = build(&mut g);
            let t = f32_const(&mut g, &[7.0, 7.0]);
            let w = g.add_node(Op::Where, vec![pred, t, x], f32s(&[2]));
            g.set_outputs(vec![w]);

            let out = SCCPPass.run(g);
            assert_eq!(constant_values(&out, out.outputs[0]), Some(vec![7.0, 7.0]));
        }
    }
    fn if_graph(pred: impl FnOnce(&mut Graph) -> NodeId) -> Graph {
        let shape = f32s(&[4]);
        let branch = |act: Activation| {
            let mut b = Graph::new("branch");
            let c = b.input("cap", shape.clone());
            let y = b.add_node(Op::Activation(act), vec![c], shape.clone());
            b.set_outputs(vec![y]);
            Box::new(b)
        };
        let mut g = Graph::new("cond");
        let x = g.input("x", shape.clone());
        let p = pred(&mut g);
        let node = g.add_node(
            Op::If {
                then_branch: branch(Activation::Gelu),
                else_branch: branch(Activation::Relu),
            },
            vec![p, x],
            shape,
        );
        g.set_outputs(vec![node]);
        g
    }

    #[test]
    fn a_constant_if_inlines_only_the_reachable_branch() {
        let cases: [(fn(&mut Graph) -> NodeId, Option<Activation>); 5] = [
            (|g| bool_const(g, &[true; 4]), Some(Activation::Gelu)),
            (|g| bool_const(g, &[false; 4]), Some(Activation::Relu)),
            (|g| g.input("p", Shape::new(&[4], DType::Bool)), None),
            (|g| bool_const(g, &[true, false, true, false]), None),
            (
                |g| {
                    let seed = f32_const(g, &[0.0]);
                    g.add_node(
                        Op::Expand {
                            target_shape: vec![4],
                        },
                        vec![seed],
                        f32s(&[4]),
                    )
                },
                Some(Activation::Relu),
            ),
        ];
        for (pred, taken) in cases {
            let out = SCCPPass.run(if_graph(pred));
            let has = |act: Activation| {
                out.nodes()
                    .iter()
                    .any(|n| matches!(n.op, Op::Activation(a) if a == act))
            };
            match taken {
                Some(taken) => {
                    assert!(has(taken), "the taken branch must be inlined");
                    assert!(
                        !out.nodes().iter().any(|n| matches!(n.op, Op::If { .. })),
                        "the If must be resolved away"
                    );
                    assert!(
                        !has(match taken {
                            Activation::Gelu => Activation::Relu,
                            _ => Activation::Gelu,
                        }),
                        "the unreachable branch must never be materialised"
                    );
                }
                None => {
                    assert!(out.nodes().iter().any(|n| matches!(n.op, Op::If { .. })));
                    assert!(!has(Activation::Gelu) && !has(Activation::Relu));
                }
            }
        }
    }
}
