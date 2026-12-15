// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use mahbot_rlx_ir::{DType, Graph, NodeId, Op, Shape};
use std::collections::HashMap;

/// Declared boundary dtypes from the user graph (before f32 promotion).
#[derive(Debug, Clone, Default)]
pub struct IoDtypeManifest {
    #[allow(dead_code)]
    pub inputs: HashMap<String, DType>,
    #[allow(dead_code)]
    pub params: HashMap<String, DType>,
    pub outputs: Vec<DType>,
}

impl IoDtypeManifest {
    pub fn from_graph(g: &Graph) -> Self {
        let mut inputs = HashMap::new();
        let mut params = HashMap::new();
        for node in g.nodes() {
            match &node.op {
                Op::Input { name } => {
                    inputs.insert(name.clone(), node.shape.dtype());
                }
                Op::Param { name } => {
                    params.insert(name.clone(), node.shape.dtype());
                }
                _ => {}
            }
        }
        let outputs = g
            .outputs
            .iter()
            .map(|&id| g.node(id).shape.dtype())
            .collect();
        Self {
            inputs,
            params,
            outputs,
        }
    }

    pub fn output_dtype(&self, idx: usize, fallback: DType) -> DType {
        self.outputs.get(idx).copied().unwrap_or(fallback)
    }
}

/// Capture boundary dtypes, then promote F16/BF16 graphs to F32 for GPU/CPU exec.
#[allow(dead_code)]
pub fn prepare_f32_exec_graph(graph: Graph) -> (Graph, IoDtypeManifest) {
    let manifest = IoDtypeManifest::from_graph(&graph);
    let exec = if needs_f32_exec(&graph) {
        promote_to_f32(graph)
    } else {
        graph
    };
    (exec, manifest)
}

/// Widen integer *control* `Param` nodes (duration carry, masks, trip counts)
#[allow(dead_code)]
pub fn widen_integer_control_params_to_f32(mut graph: Graph) -> Graph {
    for node in graph.nodes_mut() {
        if !matches!(node.op, Op::Param { .. }) {
            continue;
        }
        let old = node.shape.dtype();
        if matches!(
            old,
            DType::I32 | DType::I64 | DType::U32 | DType::Bool | DType::I16
        ) {
            node.shape = node.shape.clone().with_dtype(DType::F32);
        }
    }
    graph
}

pub fn needs_f32_exec(g: &Graph) -> bool {
    g.nodes().iter().any(|n| {
        if !matches!(n.shape.dtype(), DType::F16 | DType::BF16) {
            return false;
        }
        !matches!(
            &n.op,
            Op::Custom { .. } | Op::Constant { .. } | Op::Input { .. } | Op::Param { .. }
        )
    })
}

fn promote_dtype(dt: DType) -> DType {
    match dt {
        DType::F16 | DType::BF16 => DType::F32,
        other => other,
    }
}

fn promote_shape(shape: &Shape) -> Shape {
    shape.clone().with_dtype(promote_dtype(shape.dtype()))
}

fn widen_constant_bytes(data: &[u8], from: DType) -> Vec<u8> {
    match from {
        DType::F16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|c| {
                let v = half::f16::from_le_bytes([c[0], c[1]]).to_f32();
                v.to_le_bytes()
            })
            .collect(),
        DType::BF16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|c| {
                let v = half::bf16::from_le_bytes([c[0], c[1]]).to_f32();
                v.to_le_bytes()
            })
            .collect(),
        _ => data.to_vec(),
    }
}

fn is_lowp_layout_op(op: &Op) -> bool {
    matches!(
        op,
        Op::Concat { .. }
            | Op::Narrow { .. }
            | Op::Reshape { .. }
            | Op::Transpose { .. }
            | Op::Expand { .. }
            | Op::KvAppend { .. }
    )
}

/// [`crate::HalfCasts::Round`]: make every `Cast` to `f16` / `bf16` round.
pub fn round_half_casts(graph: Graph) -> Graph {
    use mahbot_rlx_ir::number_format::{FloatFormat, FormatScaling};
    let narrowing = |n: &mahbot_rlx_ir::Node, g: &Graph| match n.op {
        Op::Cast {
            to: to @ (DType::F16 | DType::BF16),
        } => {
            let from = g.node(n.inputs[0]).shape.dtype();
            (!matches!(from, DType::F16 | DType::BF16)).then_some(to)
        }
        _ => None,
    };
    if !graph.nodes().iter().any(|n| narrowing(n, &graph).is_some()) {
        return graph;
    }
    let mut out = Graph::new(graph.name.clone());
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    for node in graph.nodes() {
        let mut inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        if let Some(to) = narrowing(node, &graph) {
            let src = inputs[0];
            let src_shape = out.node(src).shape.clone();
            let f32_shape = src_shape.clone().with_dtype(DType::F32);
            let x32 = if src_shape.dtype() == DType::F32 {
                src
            } else {
                out.add_node(Op::Cast { to: DType::F32 }, vec![src], f32_shape.clone())
            };
            let format = if to == DType::F16 {
                FloatFormat::F16
            } else {
                FloatFormat::BF16
            };
            let r = out.add_node(
                Op::RoundToFormat {
                    format,
                    scaling: FormatScaling::None,
                },
                vec![x32],
                f32_shape,
            );
            inputs[0] = r;
        }
        let new_id = out.add_node(node.op.clone(), inputs, node.shape.clone());
        id_map.insert(node.id, new_id);
    }
    out.set_outputs(graph.outputs.iter().map(|o| id_map[o]).collect());
    out.set_output_names(
        graph
            .output_names()
            .iter()
            .map(|(i, n)| (*i, n.clone()))
            .collect(),
    );
    out
}

/// Rewrite F16/BF16 node shapes (and constant payloads) to F32 for CPU exec.
pub fn promote_to_f32(graph: Graph) -> Graph {
    promote(graph, Keep::NOTHING)
}

#[cfg(any(feature = "cpu", test))]
pub fn promote_to_f32_keeping_half_weights(graph: Graph) -> Graph {
    promote(
        graph,
        Keep {
            weights: true,
            tables: true,
        },
    )
}

/// Which half params [`promote`] leaves half.
#[derive(Clone, Copy)]
struct Keep {
    /// A `Param` read only as a matmul's weight.
    weights: bool,
    /// … or also as an axis-0 `Gather`'s table.
    tables: bool,
}

impl Keep {
    const NOTHING: Keep = Keep {
        weights: false,
        tables: false,
    };
}

fn promote(graph: Graph, keep: Keep) -> Graph {
    if !needs_f32_exec(&graph) {
        return graph;
    }
    let mut out = Graph::new(format!("{}_f32_exec", graph.name));
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();

    let mut consumers: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for n in graph.nodes() {
        for &i in &n.inputs {
            consumers.entry(i).or_default().push(n.id);
        }
    }
    let boundary_stays_lowp = |id: NodeId| -> bool {
        let weight_only = keep.weights
            && matches!(graph.node(id).op, Op::Param { .. })
            && consumers.get(&id).is_some_and(|cs| {
                cs.iter().all(|&c| {
                    let cn = graph.node(c);
                    let matmul_weight = matches!(cn.op, Op::MatMul)
                        && cn.inputs.get(1) == Some(&id)
                        && cn.inputs.first() != Some(&id);
                    let table = keep.tables
                        && matches!(cn.op, Op::Gather { axis: 0 })
                        && cn.inputs.first() == Some(&id)
                        && cn.inputs.get(1) != Some(&id);
                    matmul_weight || table
                })
            });
        if weight_only {
            return true;
        }
        match consumers.get(&id) {
            None => true,
            Some(cs) => {
                // An `Op::Attention` reads its K/V operands at the width they declare, so a plane
                // it reads stays lowp as a layout op's operand does.
                cs.iter().all(|&c| {
                    let cn = graph.node(c);
                    matches!(cn.op, Op::Attention { .. })
                        || (is_lowp_layout_op(&cn.op)
                            && matches!(cn.shape.dtype(), DType::F16 | DType::BF16))
                })
            }
        }
    };
    let mut kept_lowp: std::collections::HashSet<NodeId> = std::collections::HashSet::new();
    for node in graph.nodes() {
        let inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let is_boundary =
            matches!(&node.op, Op::Param { .. } | Op::Input { .. }) && boundary_stays_lowp(node.id);
        let is_layout_of_lowp = is_lowp_layout_op(&node.op)
            && matches!(node.shape.dtype(), DType::F16 | DType::BF16)
            && !node.inputs.is_empty()
            && node.inputs.iter().all(|&i| {
                kept_lowp.contains(&i)
                    || matches!(graph.node(i).shape.dtype(), DType::F16 | DType::BF16)
            });
        // A narrowing cast feeds a plane the layout ops write at half width, so it stays lowp too.
        let is_lowp_cast = matches!(
            node.op,
            Op::Cast {
                to: DType::F16 | DType::BF16
            }
        ) && consumers.get(&node.id).is_some_and(|cs| {
            cs.iter().all(|&c| {
                let cn = graph.node(c);
                is_lowp_layout_op(&cn.op) && matches!(cn.shape.dtype(), DType::F16 | DType::BF16)
            })
        });
        let keep_dtype = is_boundary || is_layout_of_lowp || is_lowp_cast;
        let shape = if keep_dtype {
            node.shape.clone()
        } else {
            promote_shape(&node.shape)
        };
        if keep_dtype && matches!(shape.dtype(), DType::F16 | DType::BF16) {
            kept_lowp.insert(node.id);
        }
        let op = match &node.op {
            Op::Constant { data } => Op::Constant {
                data: widen_constant_bytes(data, node.shape.dtype()),
            },
            Op::Cast { to } if !keep_dtype => Op::Cast {
                to: promote_dtype(*to),
            },
            other => other.clone(),
        };
        let new_id = out.add_node(op, inputs, shape);
        id_map.insert(node.id, new_id);
    }
    out.set_outputs(graph.outputs.iter().map(|o| id_map[o]).collect());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::GraphExt;

    #[test]
    fn a_low_precision_kv_append_is_not_promoted() {
        for dt in [DType::F16, DType::BF16] {
            let mut g = Graph::new("kv");
            let cache = g.input("cache", Shape::new(&[1, 8, 4], dt));
            let row = g.input("row", Shape::new(&[1, 1, 4], dt));
            let out = g.add_node(
                Op::KvAppend { axis: 1, pos: 3 },
                vec![cache, row],
                Shape::new(&[1, 4, 4], dt),
            );
            g.set_outputs(vec![out]);

            let promoted = promote_to_f32(g);
            let node = promoted.node(promoted.outputs[0]);
            assert!(
                matches!(node.op, Op::KvAppend { .. }),
                "{dt:?}: the append itself vanished"
            );
            assert_eq!(
                node.shape.dtype(),
                dt,
                "{dt:?}: KvAppend was promoted away from its cache's dtype"
            );
        }
    }

    #[test]
    fn a_half_row_cast_and_the_plane_attention_reads_stay_half() {
        for dt in [DType::F16, DType::BF16] {
            let mut g = Graph::new("plane");
            // The resident plane, read by attention at the width it declares.
            let k = g.input("k", Shape::new(&[1, 8, 4], dt));
            let v = g.input("v", Shape::new(&[1, 8, 4], dt));
            let q = g.input("q", Shape::new(&[1, 1, 2, 4], DType::F32));
            let mask = g.input("mask", Shape::new(&[1, 8], DType::F32));
            let attn = g.add_node(
                Op::Attention {
                    num_heads: 2,
                    head_dim: 4,
                    v_head_dim: None,
                    mask_kind: mahbot_rlx_ir::op::MaskKind::Causal,
                    score_scale: None,
                    attn_logit_softcap: None,
                    kv_pack: None,
                },
                vec![q, k, v, mask],
                Shape::new(&[1, 1, 2, 4], DType::F32),
            );
            // The row a step appends: the f32 projection narrowed to the plane's width.
            let proj = g.input("proj", Shape::new(&[1, 1, 4], DType::F32));
            let row = g.add_node(Op::Cast { to: dt }, vec![proj], Shape::new(&[1, 1, 4], dt));
            let appended = g.add_node(
                Op::KvAppend { axis: 1, pos: 3 },
                vec![k, row],
                Shape::new(&[1, 8, 4], dt),
            );
            g.set_outputs(vec![attn, appended]);

            let promoted = promote_to_f32_keeping_half_weights(g);
            let dtype = |name: &str| {
                promoted
                    .nodes()
                    .iter()
                    .find(|n| matches!(&n.op, Op::Input { name: n } if n == name))
                    .map(|n| n.shape.dtype())
            };
            assert_eq!(dtype("k"), Some(dt), "{dt:?}: the plane attention reads");
            assert_eq!(dtype("v"), Some(dt), "{dt:?}: the value plane");
            let cast = promoted
                .nodes()
                .iter()
                .find(|n| matches!(n.op, Op::Cast { .. }))
                .expect("the row cast survived");
            assert_eq!(
                cast.op,
                Op::Cast { to: dt },
                "{dt:?}: the narrowing cast was widened"
            );
            assert_eq!(
                promoted.node(promoted.outputs[1]).shape.dtype(),
                dt,
                "{dt:?}: the append was promoted away from its cache's dtype"
            );
        }
    }

    #[test]
    fn a_half_matmul_weight_stays_half_on_cpu_only() {
        let build = |extra_use: bool| {
            let mut g = Graph::new("mm");
            let x = g.input("x", Shape::new(&[2, 4], DType::F32));
            let w = g.param("w", Shape::new(&[4, 3], DType::F16));
            let y = g.add_node(Op::MatMul, vec![x, w], Shape::new(&[2, 3], DType::F16));
            let mut outs = vec![y];
            if extra_use {
                outs.push(g.add_node(
                    Op::Activation(mahbot_rlx_ir::op::Activation::Relu),
                    vec![w],
                    Shape::new(&[4, 3], DType::F16),
                ));
            }
            g.set_outputs(outs);
            g
        };
        let param = |g: &Graph| {
            g.nodes()
                .iter()
                .find(|n| matches!(n.op, Op::Param { .. }))
                .map(|n| n.shape.dtype())
                .unwrap()
        };
        let cpu = promote_to_f32_keeping_half_weights(build(false));
        assert_eq!(param(&cpu), DType::F16);
        let mut g = Graph::new("embed");
        let ids = g.input("ids", Shape::new(&[2], DType::I32));
        let t = g.param("table", Shape::new(&[5, 3], DType::F16));
        let rows = g.gather(t, ids, 0, Shape::new(&[2, 3], DType::F16));
        g.set_outputs(vec![rows]);
        let cpu_embed = promote_to_f32_keeping_half_weights(g);
        assert_eq!(param(&cpu_embed), DType::F16);
        assert_eq!(
            cpu_embed.node(cpu_embed.outputs[0]).shape.dtype(),
            DType::F32
        );
        assert_eq!(cpu.node(cpu.outputs[0]).shape.dtype(), DType::F32);
        assert_eq!(
            param(&promote_to_f32_keeping_half_weights(build(true))),
            DType::F32
        );
        assert_eq!(param(&promote_to_f32(build(false))), DType::F32);
    }

    #[test]
    fn arithmetic_over_the_same_operands_still_promotes() {
        let mut g = Graph::new("mul");
        let a = g.input("a", Shape::new(&[4], DType::F16));
        let b = g.input("b", Shape::new(&[4], DType::F16));
        let out = g.mul(a, b);
        g.set_outputs(vec![out]);

        let promoted = promote_to_f32(g);
        assert_eq!(promoted.node(promoted.outputs[0]).shape.dtype(), DType::F32);
    }
}
