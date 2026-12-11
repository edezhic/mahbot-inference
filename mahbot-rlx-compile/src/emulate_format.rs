// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Run a graph as if every value were stored in a narrower float format.
//!
//! [`emulate_float_format`] inserts `Op::RoundToFormat` after the weights and
//! after every compute op producing a float tensor; arithmetic inside an op
//! still accumulates in f32, as FP8/FP4 tensor cores do. Graph inputs,
//! constants, data movement, non-float tensors, graph outputs and position
//! tables are skipped on purpose — see [`EmulateOptions`].

use std::collections::HashMap;

use mahbot_rlx_ir::op::{Activation, ReduceOp};
use mahbot_rlx_ir::*;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EmulateOptions {
    /// Also round graph inputs (off by default; see the module docs).
    pub round_inputs: bool,
    /// Also round `Op::Constant`s (off by default; see the module docs).
    pub round_constants: bool,
    pub round_softmax_inputs: bool,
    pub params_in_graph: bool,
    pub params_prerounded: bool,
    /// Parameter names whose outputs are still rounded; matched by substring.
    pub keep_params: Vec<String>,
    /// Op kinds whose outputs are not rounded.
    pub keep_ops: Vec<OpKind>,
    pub round_residual: Option<bool>,
}

impl EmulateOptions {
    fn keeps_param(&self, name: &str) -> bool {
        self.keep_params.iter().any(|k| name.contains(k.as_str()))
    }
}

fn is_data_movement(op: &Op) -> bool {
    matches!(
        op.kind(),
        OpKind::Reshape
            | OpKind::Transpose
            | OpKind::Narrow
            | OpKind::Concat
            | OpKind::Gather
            | OpKind::Expand
            | OpKind::RoundToFormat
    )
}

pub fn emulate_float_format(
    graph: Graph,
    format: FloatFormat,
    scaling: FormatScaling,
    opts: &EmulateOptions,
) -> Graph {
    let f = Some((format, scaling));
    emulate_number_format(graph, f, f, opts)
}

/// Emulate `format` with explicit per-side options, including a `None` that rounds
/// nothing. Values computed from params alone are rounded here; params rounded on
/// upload never reach this pass.
pub fn emulate_number_format(
    graph: Graph,
    weights: Option<(FloatFormat, FormatScaling)>,
    activations: Option<(FloatFormat, FormatScaling)>,
    opts: &EmulateOptions,
) -> Graph {
    let softmax_feed = if opts.round_softmax_inputs {
        std::collections::HashSet::new()
    } else {
        softmax_feeds(&graph)
    };
    let tables = position_table_params(&graph);
    let mut weight_derived: std::collections::HashSet<NodeId> = std::collections::HashSet::new();
    for n in graph.nodes() {
        let derived = match &n.op {
            Op::Param { .. } | Op::Constant { .. } => true,
            Op::Input { .. } => false,
            _ => !n.inputs.is_empty() && n.inputs.iter().all(|i| weight_derived.contains(i)),
        };
        if derived {
            weight_derived.insert(n.id);
        }
    }
    let narrow = activations.is_some_and(|(f, _)| 1 + f.exp_bits as u32 + f.man_bits as u32 <= 8);
    let residual = if opts.round_residual.unwrap_or(!narrow) {
        std::collections::HashSet::new()
    } else {
        norm_inputs(&graph)
    };
    let weight_fmt = |shape: &Shape| weights.filter(|&(f, _)| rounds_param_shape(f, shape));
    let mut out = Graph::new(&graph.name);
    let mut map: HashMap<NodeId, (NodeId, Option<(FloatFormat, FormatScaling)>)> = HashMap::new();
    // (a graph output) never gets one.
    let mut rounded: HashMap<NodeId, NodeId> = HashMap::new();

    for node in graph.nodes() {
        let inputs: Vec<NodeId> = node
            .inputs
            .iter()
            .map(|i| match map[i] {
                (raw, Some((f, sc))) => *rounded
                    .entry(raw)
                    .or_insert_with(|| round_node(&mut out, raw, f, sc)),
                (raw, None) => raw,
            })
            .collect();
        let raw = out.add_node(node.op.clone(), inputs, node.shape.clone());
        let fmt = if !node.shape.dtype().is_float()
            || is_data_movement(&node.op)
            || softmax_feed.contains(&node.id)
            || residual.contains(&node.id)
            || opts.keep_ops.contains(&node.op.kind())
        {
            None
        } else {
            match &node.op {
                Op::Param { name } => {
                    if !opts.params_in_graph
                        || opts.params_prerounded
                        || opts.keeps_param(name)
                        || tables.contains(name)
                    {
                        None
                    } else {
                        weight_fmt(&node.shape)
                    }
                }
                Op::Input { .. } => activations.filter(|_| opts.round_inputs),
                Op::Constant { .. } => activations.filter(|_| opts.round_constants),
                _ if weight_derived.contains(&node.id) => weight_fmt(&node.shape),
                _ => activations,
            }
        };
        map.insert(node.id, (raw, fmt));
    }

    let outputs: Vec<NodeId> = graph.outputs.iter().map(|o| map[o].0).collect();
    out.set_outputs(outputs);
    out
}

fn softmax_feeds(graph: &Graph) -> std::collections::HashSet<NodeId> {
    let mut consumers: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for n in graph.nodes() {
        for &i in &n.inputs {
            consumers.entry(i).or_default().push(n.id);
        }
    }
    let outputs: std::collections::HashSet<NodeId> = graph.outputs.iter().copied().collect();
    let mut feeds = std::collections::HashSet::new();
    for n in graph.nodes().iter().rev() {
        let Some(users) = consumers.get(&n.id) else {
            continue;
        };
        if outputs.contains(&n.id) {
            continue;
        }
        let all_feed = users.iter().all(|&u| {
            let op = &graph.node(u).op;
            matches!(op, Op::Softmax { .. })
                || (feeds.contains(&u)
                    && (matches!(op, Op::Binary(_) | Op::Activation(_)) || is_data_movement(op)))
        });
        if all_feed {
            feeds.insert(n.id);
        }
    }
    feeds
}

pub fn rounds_param_shape(format: FloatFormat, shape: &Shape) -> bool {
    1 + format.exp_bits as u32 + format.man_bits as u32 > 8 || shape.rank() >= 2
}

/// Params read only as a `Rope` op's cos/sin tables (index 1 and 2, an extent equal
/// to the table's length). They are position encodings, not weights.
pub fn position_table_params(graph: &Graph) -> std::collections::HashSet<String> {
    let mut consumers: HashMap<NodeId, Vec<(NodeId, usize)>> = HashMap::new();
    for n in graph.nodes() {
        for (k, &i) in n.inputs.iter().enumerate() {
            consumers.entry(i).or_default().push((n.id, k));
        }
    }
    let outputs: std::collections::HashSet<NodeId> = graph.outputs.iter().copied().collect();
    fn only_tables(
        graph: &Graph,
        consumers: &HashMap<NodeId, Vec<(NodeId, usize)>>,
        outputs: &std::collections::HashSet<NodeId>,
        id: NodeId,
        depth: usize,
    ) -> bool {
        let Some(users) = consumers.get(&id) else {
            return false;
        };
        if outputs.contains(&id) || depth > 8 {
            return false;
        }
        users.iter().all(|&(u, k)| match &graph.node(u).op {
            Op::Rope { .. } => k >= 1,
            // A gathered row of the table, not the indices.
            Op::Gather { .. } if k != 0 => false,
            op if is_data_movement(op) => only_tables(graph, consumers, outputs, u, depth + 1),
            _ => false,
        })
    }
    graph
        .nodes()
        .iter()
        .filter_map(|n| match &n.op {
            Op::Param { name } if only_tables(graph, &consumers, &outputs, n.id, 0) => {
                Some(name.clone())
            }
            _ => None,
        })
        .collect()
}

fn norm_inputs(graph: &Graph) -> std::collections::HashSet<NodeId> {
    graph
        .nodes()
        .iter()
        .filter(|n| {
            matches!(
                n.op.kind(),
                OpKind::RmsNorm
                    | OpKind::LayerNorm
                    | OpKind::LayerNorm2d
                    | OpKind::GroupNorm
                    | OpKind::BatchNormInference
            )
        })
        .filter_map(|n| {
            let mut x = *n.inputs.first()?;
            while is_data_movement(&graph.node(x).op) {
                x = *graph.node(x).inputs.first()?;
            }
            Some(x)
        })
        .collect()
}

pub fn round_node(g: &mut Graph, x: NodeId, format: FloatFormat, scaling: FormatScaling) -> NodeId {
    let shape = g.shape(x).clone();
    let mut inputs = vec![x];
    if scaling == FormatScaling::PerTensor {
        let abs = g.activation(Activation::Abs, x, shape.clone());
        let axes: Vec<usize> = (0..shape.rank()).collect();
        let rshape = shape::reduce_shape(&shape, &axes, false).expect("reduce shape");
        inputs.push(g.reduce(abs, ReduceOp::Max, axes, false, rshape));
    }
    g.add_node(Op::RoundToFormat { format, scaling }, inputs, shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_graph() -> Graph {
        let mut g = Graph::new("t");
        let x = g.add_node(
            Op::Input { name: "x".into() },
            vec![],
            Shape::new(&[2, 4], DType::F32),
        );
        let w = g.add_node(
            Op::Param { name: "w".into() },
            vec![],
            Shape::new(&[4, 3], DType::F32),
        );
        let y = g.add_node(Op::MatMul, vec![x, w], Shape::new(&[2, 3], DType::F32));
        let t = g.add_node(
            Op::Transpose { perm: vec![1, 0] },
            vec![y],
            Shape::new(&[3, 2], DType::F32),
        );
        let z = g.activation(Activation::Silu, t, Shape::new(&[3, 2], DType::F32));
        g.set_outputs(vec![z]);
        g
    }

    fn count_rounds(g: &Graph) -> usize {
        g.nodes()
            .iter()
            .filter(|n| matches!(n.op, Op::RoundToFormat { .. }))
            .count()
    }

    #[test]
    fn rounds_producers_not_movement_or_outputs() {
        let g = emulate_float_format(
            tiny_graph(),
            FloatFormat::F16,
            FormatScaling::None,
            &EmulateOptions::default(),
        );
        assert_eq!(count_rounds(&g), 1);
        let with_inputs = emulate_float_format(
            tiny_graph(),
            FloatFormat::F16,
            FormatScaling::None,
            &EmulateOptions {
                round_inputs: true,
                params_in_graph: true,
                ..Default::default()
            },
        );
        assert_eq!(count_rounds(&with_inputs), 3);
        let out = g.outputs[0];
        assert!(matches!(g.node(out).op, Op::Activation(Activation::Silu)));
    }
}
