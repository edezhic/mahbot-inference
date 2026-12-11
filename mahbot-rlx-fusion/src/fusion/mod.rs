// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fusion passes — pattern-match and replace subgraphs with fused ops.

use mahbot_rlx_ir::op::*;
use mahbot_rlx_ir::*;

use crate::graph_rewrite::Rewriter;

mod ada_layer_norm;
mod attention_block;
mod conv_bias_act;
mod gated_residual;
mod mark_elementwise;
mod matmul_bias_act;
mod matmul_residual;
mod residual_ln;
mod residual_rmsnorm;
mod rmsnorm_reshape;
mod shared_input_matmul;
mod swiglu;
mod swiglu_dual;
mod transformer_layer;
mod unfuse_elementwise;

pub use ada_layer_norm::*;
pub use attention_block::*;
pub use conv_bias_act::*;
pub use gated_residual::*;
pub use mark_elementwise::*;
pub use matmul_bias_act::*;
pub use matmul_residual::*;
pub use residual_ln::*;
pub use residual_rmsnorm::*;
pub use rmsnorm_reshape::*;
pub use shared_input_matmul::*;
pub use swiglu::*;
pub use swiglu_dual::*;
pub use transformer_layer::*;
pub use unfuse_elementwise::*;

fn fusible_mm_bias_epilogue_activation(act: Activation) -> bool {
    matches!(act, Activation::Gelu | Activation::Silu)
}

fn leading_flatten_shape(in_shape: &Shape, new_shape: &[i64]) -> Option<Shape> {
    mahbot_rlx_ir::shape::leading_flatten_shape(in_shape, new_shape)
}

fn sole_consumer(graph: &Graph, id: NodeId) -> Option<NodeId> {
    graph
        .nodes()
        .iter()
        .find(|n| n.inputs.contains(&id))
        .map(|n| n.id)
}

fn narrow_parent(node: &Node) -> Option<(NodeId, usize, usize, usize)> {
    match &node.op {
        Op::Narrow { axis, start, len } => Some((node.inputs[0], *axis, *start, *len)),
        _ => None,
    }
}

fn fused_mm_bias_none(node: &Node) -> Option<(NodeId, NodeId, NodeId)> {
    if let Op::FusedMatMulBiasAct { activation: None } = &node.op
        && node.inputs.len() == 3
    {
        return Some((node.inputs[0], node.inputs[1], node.inputs[2]));
    }
    None
}

fn fused_residual_ln_no_bias(node: &Node) -> Option<(NodeId, NodeId, NodeId, NodeId, f32)> {
    if let Op::FusedResidualLN {
        has_bias: false,
        eps,
    } = &node.op
        && node.inputs.len() == 4
    {
        return Some((
            node.inputs[0],
            node.inputs[1],
            node.inputs[2],
            node.inputs[3],
            *eps,
        ));
    }
    None
}

fn fused_mm_bias_act(node: &Node) -> Option<(NodeId, NodeId, NodeId, Activation)> {
    if let Op::FusedMatMulBiasAct {
        activation: Some(a),
    } = &node.op
        && node.inputs.len() == 3
    {
        return Some((node.inputs[0], node.inputs[1], node.inputs[2], *a));
    }
    None
}

fn fused_attn_block_bert(
    node: &Node,
) -> Option<(usize, usize, NodeId, NodeId, NodeId, NodeId, NodeId, NodeId)> {
    if let Op::FusedAttentionBlock {
        num_heads,
        head_dim,
        has_bias: true,
        has_rope: false,
    } = &node.op
        && node.inputs.len() == 6
    {
        return Some((
            *num_heads,
            *head_dim,
            node.inputs[0],
            node.inputs[1],
            node.inputs[2],
            node.inputs[3],
            node.inputs[4],
            node.inputs[5],
        ));
    }
    None
}

pub fn clip_elementwise_regions(graph: Graph, limits: crate::limits::FusionLimits) -> Graph {
    let oversize = |n: &mahbot_rlx_ir::Node| -> bool {
        matches!(
            &n.op,
            Op::ElementwiseRegion {
                chain,
                num_inputs,
                ..
            } if *num_inputs > limits.max_elementwise_inputs
                || chain.len() as u32 > limits.max_elementwise_steps
        )
    };
    if !graph.nodes().iter().any(oversize) {
        return graph;
    }

    let mut rw = Rewriter::new(&graph.name);
    for node in graph.nodes() {
        if !oversize(node) {
            rw.copy_node(node);
            continue;
        }

        let Op::ElementwiseRegion {
            chain,
            num_inputs: _,
            scalar_input_mask: _,
            input_modulus: _,
            prologue: _,
            prologue_input: _,
        } = &node.op
        else {
            unreachable!();
        };

        let region_inputs: Vec<NodeId> = node.inputs.iter().map(|id| rw.map(*id)).collect();
        let mut step_ids: Vec<NodeId> = Vec::with_capacity(chain.len());
        let region_shape = node.shape.clone();
        let region_dims: Vec<_> = region_shape.dims().to_vec();
        let mut step_dtypes: Vec<mahbot_rlx_ir::DType> = Vec::with_capacity(chain.len());
        let region_dtype = region_shape.dtype();
        let dtype_of = |op: &ChainOperand,
                        ins: &[NodeId],
                        step_dt: &[mahbot_rlx_ir::DType],
                        rw: &Rewriter|
         -> mahbot_rlx_ir::DType {
            match *op {
                ChainOperand::Input(i) => rw.new_graph.node(ins[i as usize]).shape.dtype(),
                ChainOperand::Step(i) => step_dt[i as usize],
            }
        };
        let shape_of =
            |op: &ChainOperand, ins: &[NodeId], step_ids: &[NodeId], rw: &Rewriter| -> Shape {
                match *op {
                    ChainOperand::Input(i) => rw.new_graph.node(ins[i as usize]).shape.clone(),
                    ChainOperand::Step(i) => rw.new_graph.node(step_ids[i as usize]).shape.clone(),
                }
            };
        for step in chain {
            let resolve = |op: &ChainOperand| -> NodeId {
                match *op {
                    ChainOperand::Input(i) => region_inputs[i as usize],
                    ChainOperand::Step(i) => step_ids[i as usize],
                }
            };
            let (new_id, dt) = match step {
                ChainStep::Activation(a, src) => {
                    let s = resolve(src);
                    let dt = dtype_of(src, &region_inputs, &step_dtypes, &rw);
                    let src_shape = shape_of(src, &region_inputs, &step_ids, &rw);
                    let dims: Vec<_> = src_shape.dims().to_vec();
                    let shape = Shape::from_dims(&dims, dt);
                    (
                        rw.new_graph.add_node(Op::Activation(*a), vec![s], shape),
                        dt,
                    )
                }
                ChainStep::Cast(to, src) => {
                    let s = resolve(src);
                    let src_shape = shape_of(src, &region_inputs, &step_ids, &rw);
                    let dims: Vec<_> = src_shape.dims().to_vec();
                    let shape = Shape::from_dims(&dims, *to);
                    (
                        rw.new_graph.add_node(Op::Cast { to: *to }, vec![s], shape),
                        *to,
                    )
                }
                ChainStep::Binary(op, lhs, rhs) => {
                    let l = resolve(lhs);
                    let r = resolve(rhs);
                    let dt = dtype_of(lhs, &region_inputs, &step_dtypes, &rw);
                    let l_shape = shape_of(lhs, &region_inputs, &step_ids, &rw);
                    let r_shape = shape_of(rhs, &region_inputs, &step_ids, &rw);
                    let bcast = l_shape
                        .broadcast_with(&r_shape)
                        .unwrap_or_else(|e| panic!("clip_elementwise_regions: {e}"));
                    let dims: Vec<_> = bcast.dims().to_vec();
                    let shape = Shape::from_dims(&dims, dt);
                    (
                        rw.new_graph.add_node(Op::Binary(*op), vec![l, r], shape),
                        dt,
                    )
                }
                ChainStep::Compare(op, lhs, rhs) => {
                    let l = resolve(lhs);
                    let r = resolve(rhs);
                    let l_shape = shape_of(lhs, &region_inputs, &step_ids, &rw);
                    let r_shape = shape_of(rhs, &region_inputs, &step_ids, &rw);
                    let bcast = l_shape
                        .broadcast_with(&r_shape)
                        .unwrap_or_else(|e| panic!("clip_elementwise_regions: {e}"));
                    let dims: Vec<_> = bcast.dims().to_vec();
                    let shape = Shape::from_dims(&dims, mahbot_rlx_ir::DType::U8);
                    (
                        rw.new_graph.add_node(Op::Compare(*op), vec![l, r], shape),
                        mahbot_rlx_ir::DType::U8,
                    )
                }
                ChainStep::Where(cond, x, y) => {
                    let cn = resolve(cond);
                    let xn = resolve(x);
                    let yn = resolve(y);
                    let dt = dtype_of(x, &region_inputs, &step_dtypes, &rw);
                    let x_shape = shape_of(x, &region_inputs, &step_ids, &rw);
                    let y_shape = shape_of(y, &region_inputs, &step_ids, &rw);
                    let c_shape = shape_of(cond, &region_inputs, &step_ids, &rw);
                    let bcast_xy = x_shape
                        .broadcast_with(&y_shape)
                        .unwrap_or_else(|e| panic!("clip_elementwise_regions: {e}"));
                    let bcast = c_shape.broadcast_with(&bcast_xy).unwrap_or_else(|e| {
                        panic!("clip_elementwise_regions: cannot broadcast cond {c_shape:?} ⊗ {bcast_xy:?} for Where: {e}")
                    });
                    let dims: Vec<_> = bcast.dims().to_vec();
                    let shape = Shape::from_dims(&dims, dt);
                    (
                        rw.new_graph.add_node(Op::Where, vec![cn, xn, yn], shape),
                        dt,
                    )
                }
            };
            step_ids.push(new_id);
            step_dtypes.push(dt);
        }
        let _ = (region_dtype, region_dims);
        let last = *step_ids
            .last()
            .expect("oversize region has non-empty chain");
        rw.replace(node.id, last);
    }
    rw.finish(&graph.outputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pass::Pass;
    use mahbot_rlx_ir::infer::GraphExt;

    fn f32_shape(dims: &[usize]) -> Shape {
        Shape::new(dims, DType::F32)
    }

    fn count(g: &Graph, f: impl Fn(&Op) -> bool) -> usize {
        g.nodes().iter().filter(|n| f(&n.op)).count()
    }

    fn regions(g: &Graph) -> usize {
        count(g, |op| matches!(op, Op::ElementwiseRegion { .. }))
    }

    fn narrows(g: &Graph) -> usize {
        count(g, |op| matches!(op, Op::Narrow { .. }))
    }

    #[test]
    fn a_matmul_bias_epilogue_fuses_only_a_fusible_activation() {
        for (act, len) in [
            (Some(Activation::Gelu), 4),
            (None, 4),
            (Some(Activation::Exp), 5),
        ] {
            let mut g = Graph::new("test");
            let x = g.input("x", f32_shape(&[4, 15, 384]));
            let w = g.param("w", f32_shape(&[384, 384]));
            let b = g.param("b", f32_shape(&[384]));
            let mm = g.mm(x, w);
            let add = g.add(mm, b);
            let out = match act {
                Some(a) => g.activation(a, add, f32_shape(&[4, 15, 384])),
                None => add,
            };
            g.set_outputs(vec![out]);

            let fused = FuseMatMulBiasAct.run(g);
            assert_eq!(fused.len(), len, "{act:?}");
            let out_node = fused.node(fused.outputs[0]);
            if act == Some(Activation::Exp) {
                assert!(matches!(out_node.op, Op::Activation(Activation::Exp)));
                assert!(matches!(
                    fused.node(out_node.inputs[0]).op,
                    Op::FusedMatMulBiasAct { activation: None }
                ));
            } else {
                let Op::FusedMatMulBiasAct { activation } = out_node.op else {
                    panic!("expected FusedMatMulBiasAct, got {}", out_node.op)
                };
                assert_eq!(activation, act);
            }
        }
    }

    #[test]
    fn a_scalar_bias_is_not_a_per_column_bias() {
        // The epilogue adds one value per output column; a rank-0 bias would
        // keep only the first column's addend.
        let mut g = Graph::new("test");
        let x = g.input("x", f32_shape(&[2, 8]));
        let w = g.param("w", f32_shape(&[8, 4]));
        let b = g.param("b", f32_shape(&[]));
        let mm = g.mm(x, w);
        let out = g.add(mm, b);
        g.set_outputs(vec![out]);
        let before = g.len();

        let fused = FuseMatMulBiasAct.run(g);
        assert_eq!(fused.len(), before);
        assert_eq!(
            count(&fused, |op| matches!(op, Op::FusedMatMulBiasAct { .. })),
            0
        );
    }

    #[test]
    fn a_residual_add_feeding_a_norm_fuses_to_one_node() {
        for rms in [false, true] {
            let mut g = Graph::new("test");
            let x = g.input("x", f32_shape(&[4, 15, 384]));
            let residual = g.input("residual", f32_shape(&[4, 15, 384]));
            let gamma = g.param("gamma", f32_shape(&[384]));
            let beta = g.param("beta", f32_shape(&[384]));
            let add = g.add(x, residual);
            let norm = if rms {
                g.rms_norm(add, gamma, beta, 1e-6)
            } else {
                g.ln(add, gamma, beta, 1e-12)
            };
            g.set_outputs(vec![norm]);
            assert_eq!(g.len(), 6);

            let fused = if rms {
                FuseResidualRmsNorm.run(g)
            } else {
                FuseResidualLN.run(g)
            };
            assert_eq!(fused.len(), 5);
            let out_node = fused.node(fused.outputs[0]);
            let fused_ok = if rms {
                matches!(
                    out_node.op,
                    Op::FusedResidualRmsNorm {
                        has_bias: false,
                        ..
                    }
                )
            } else {
                matches!(
                    out_node.op,
                    Op::FusedResidualLN {
                        has_bias: false,
                        ..
                    }
                )
            };
            assert!(fused_ok, "rms={rms}: {}", out_node.op);
        }
    }

    #[test]
    fn a_live_residual_add_is_not_fused() {
        let mut g = Graph::new("post_attn_reuse");
        let h0 = g.input("h", f32_shape(&[1, 512]));
        let attn = g.input("attn", f32_shape(&[1, 512]));
        let ffn = g.input("ffn", f32_shape(&[1, 512]));
        let gamma = g.param("gamma", f32_shape(&[512]));
        let beta = g.param("beta", f32_shape(&[512]));
        let h = g.add(h0, attn);
        let _n = g.rms_norm(h, gamma, beta, 1e-6);
        let out = g.add(h, ffn);
        g.set_outputs(vec![out]);

        let fused = FuseResidualRmsNorm.run(g);
        assert_eq!(
            count(&fused, |op| matches!(op, Op::FusedResidualRmsNorm { .. })),
            0
        );
        assert_eq!(count(&fused, |op| matches!(op, Op::RmsNorm { .. })), 1);
    }

    fn two_shared_matmuls() -> Graph {
        let mut g = Graph::new("swiglu");
        let x = g.input("x", f32_shape(&[60, 768]));
        let w1 = g.param("fc11", f32_shape(&[768, 2048]));
        let w2 = g.param("fc12", f32_shape(&[768, 2048]));
        let mm1 = g.mm(x, w1);
        let mm2 = g.mm(x, w2);
        g.set_outputs(vec![mm1, mm2]);
        g
    }

    fn three_way_qkv() -> Graph {
        let mut g = Graph::new("qkv");
        let x = g.input("x", f32_shape(&[8, 512]));
        let wq = g.param("wq", f32_shape(&[512, 128]));
        let wk = g.param("wk", f32_shape(&[512, 128]));
        let wv = g.param("wv", f32_shape(&[512, 128]));
        let q = g.mm(x, wq);
        let k = g.mm(x, wk);
        let v = g.mm(x, wv);
        let outs = vec![q, k, v];
        g.set_outputs(outs);
        g
    }

    fn late_second_weight() -> Graph {
        let mut g = Graph::new("late_w2");
        let x = g.input("x", f32_shape(&[8, 16]));
        let w1 = g.param("w1", f32_shape(&[16, 8]));
        let mm1 = g.mm(x, w1);
        let w2 = g.param("w2", f32_shape(&[16, 8]));
        let mm2 = g.mm(x, w2);
        g.set_outputs(vec![mm1, mm2]);
        g
    }

    #[test]
    fn shared_input_matmuls_concatenate_into_one_matmul() {
        let cases: [(&str, fn() -> Graph, usize); 3] = [
            ("two", two_shared_matmuls, 2),
            ("qkv", three_way_qkv, 3),
            ("late_w2", late_second_weight, 2),
        ];
        for (label, build, expected) in cases {
            let fused = FuseSharedInputMatMul.run(build());
            assert_eq!(narrows(&fused), expected, "{label}: {fused}");
            for &out in &fused.outputs {
                assert!(
                    matches!(fused.node(out).op, Op::Narrow { .. }),
                    "{label}: {}",
                    fused.node(out).op
                );
            }
        }
    }

    #[test]
    fn an_oversized_shared_input_group_stays_unfused() {
        // A ~0.5 GiB Concat weight is worse than the unfused linears (F5 AdaLN).
        let mut g = Graph::new("adaln_pack");
        let x = g.input("t", f32_shape(&[1, 64]));
        let mut outs = Vec::new();
        for i in 0..8 {
            let w = g.param(format!("w{i}"), f32_shape(&[64, 128]));
            outs.push(g.mm(x, w));
        }
        g.set_outputs(outs);

        let fused = FuseSharedInputMatMul.run(g);
        assert_eq!(count(&fused, |op| matches!(op, Op::Concat { .. })), 0);
        for &out in &fused.outputs {
            assert!(matches!(fused.node(out).op, Op::MatMul), "{fused}");
        }
    }

    fn swiglu_from_concat(extra_user: bool) -> Graph {
        let mut g = Graph::new("nomic_ffn");
        let cat = g.input("cat", f32_shape(&[60, 4096]));
        let up = g.narrow_(cat, 1, 0, 2048);
        let gate = g.narrow_(cat, 1, 2048, 2048);
        let silu = g.silu(gate);
        let out = g.mul(up, silu);
        if extra_user {
            let extra = g.relu(up);
            g.set_outputs(vec![out, extra]);
        } else {
            g.set_outputs(vec![out]);
        }
        g
    }

    #[test]
    fn a_concat_swiglu_pattern_collapses_to_one_fused_node() {
        let g = swiglu_from_concat(false);
        let before = g.len();
        let fused = FuseSwiGLU.run(g);
        assert_eq!(fused.len(), before - 3);
        let out_node = fused.node(fused.outputs[0]);
        assert!(
            matches!(
                out_node.op,
                Op::FusedSwiGLU {
                    cast_to: None,
                    gate_first: false
                }
            ),
            "{}",
            out_node.op
        );
        assert!(matches!(
            fused.node(out_node.inputs[0]).op,
            Op::Input { .. }
        ));
    }

    #[test]
    fn a_narrow_with_a_second_user_blocks_swiglu() {
        let g = swiglu_from_concat(true);
        let before = g.len();
        let fused = FuseSwiGLU.run(g);
        assert_eq!(fused.len(), before);
        assert_eq!(count(&fused, |op| matches!(op, Op::FusedSwiGLU { .. })), 0);
    }

    fn elementwise_chain() -> Graph {
        let mut g = Graph::new("ew");
        let a = g.input("a", f32_shape(&[8]));
        let b = g.input("b", f32_shape(&[8]));
        let c = g.input("c", f32_shape(&[8]));
        let add = g.add(a, b);
        let mul = g.mul(add, c);
        let out = g.relu(mul);
        g.set_outputs(vec![out]);
        g
    }

    #[test]
    fn a_region_collapses_an_elementwise_chain() {
        let g = elementwise_chain();
        let before = g.len();
        let fused = MarkElementwiseRegions.run(g);

        assert_eq!(regions(&fused), 1);
        let region = fused.node(fused.outputs[0]);
        assert_eq!(region.inputs.len(), 3);
        let Op::ElementwiseRegion {
            chain, num_inputs, ..
        } = &region.op
        else {
            unreachable!();
        };
        assert_eq!(*num_inputs, 3);
        assert_eq!(chain.len(), 3);
        assert!(
            matches!(
                &chain[0],
                ChainStep::Binary(
                    BinaryOp::Add,
                    ChainOperand::Input(0),
                    ChainOperand::Input(1)
                )
            ),
            "{:?}",
            chain[0]
        );
        assert!(
            matches!(
                &chain[1],
                ChainStep::Binary(BinaryOp::Mul, ChainOperand::Step(0), ChainOperand::Input(2))
            ),
            "{:?}",
            chain[1]
        );
        assert!(
            matches!(
                &chain[2],
                ChainStep::Activation(Activation::Relu, ChainOperand::Step(1))
            ),
            "{:?}",
            chain[2]
        );
        assert!(fused.len() < before);

        let unfused = UnfuseElementwiseRegions::FOR_CPU.run(fused);
        assert_eq!(regions(&unfused), 0);
        assert_eq!(count(&unfused, |op| matches!(op, Op::Binary(_))), 2);
        assert_eq!(count(&unfused, |op| matches!(op, Op::Activation(_))), 1);
    }

    #[test]
    fn a_region_admits_only_modulus_expressible_broadcasts() {
        // A region reads a broadcast input at `gid % len`, which is the right
        // element only for a trailing slice.
        let full = f32_shape(&[2, 3, 4, 5]);
        let regions = |b_dims: &[usize]| {
            let mut g = Graph::new("bcast");
            let x = g.input("x", full.clone());
            let b = g.input("b", f32_shape(b_dims));
            let m = g.mul(x, b);
            let y = g.relu(m);
            g.set_outputs(vec![y]);
            regions(&MarkElementwiseRegions.run(g))
        };
        assert_eq!(regions(&[1, 3, 1, 1]), 0, "per-channel is not a modulus");
        assert_eq!(regions(&[2, 1, 4, 5]), 0, "mid-batch is not a modulus");
        assert_eq!(regions(&[4, 5]), 1, "trailing slice");
        assert_eq!(regions(&[1, 1, 4, 5]), 1, "trailing slice with leading 1s");
        assert_eq!(regions(&[1]), 1, "scalar");
        assert_eq!(regions(&[2, 3, 4, 5]), 1, "dense");
    }

    #[test]
    fn a_forking_chain_is_not_a_region() {
        let mut g = Graph::new("ew");
        let a = g.input("a", f32_shape(&[4]));
        let b = g.input("b", f32_shape(&[4]));
        let add = g.add(a, b);
        let relu = g.relu(add);
        let sig = g.sigmoid(add);
        g.set_outputs(vec![relu, sig]);

        let before = g.len();
        let fused = MarkElementwiseRegions.run(g);
        assert_eq!(regions(&fused), 0);
        assert_eq!(fused.len(), before);
    }

    fn attention_block(g: &mut Graph, hidden: NodeId, b: usize, s: usize) -> NodeId {
        let (nh, dh) = (4usize, 8usize);
        let h = nh * dh;
        let mask = g.input("attention_mask", f32_shape(&[b, s]));
        let qkv_w = g.param("qkv_w", f32_shape(&[h, 3 * h]));
        let qkv_b = g.param("qkv_b", f32_shape(&[3 * h]));
        let qkv_mm = g.mm(hidden, qkv_w);
        let qkv = g.add(qkv_mm, qkv_b);
        let sl = f32_shape(&[b, s, h]);
        let q = g.narrow_(qkv, 2, 0, h);
        let k = g.narrow_(qkv, 2, h, h);
        let v = g.narrow_(qkv, 2, 2 * h, h);
        let attn = g.attention(q, k, v, mask, nh, dh, sl);
        let out_w = g.param("out_w", f32_shape(&[h, h]));
        let out_b = g.param("out_b", f32_shape(&[h]));
        let out_mm = g.mm(attn, out_w);
        g.add(out_mm, out_b)
    }

    #[test]
    fn a_large_attention_block_is_not_fused() {
        let mut g = Graph::new("attn-block-large");
        let hidden = g.input("hidden", f32_shape(&[16, 128, 32]));
        let out = attention_block(&mut g, hidden, 16, 128);
        g.set_outputs(vec![out]);

        let fused = FuseAttentionBlock.run(FuseMatMulBiasAct.run(g));
        assert_eq!(
            count(&fused, |op| matches!(op, Op::FusedAttentionBlock { .. })),
            0
        );
    }

    #[test]
    fn a_full_bert_layer_collapses_into_one_fused_node() {
        let (b, s, h) = (1usize, 4usize, 32usize);
        let mut g = Graph::new("bert-layer");
        let hidden = g.input("hidden", f32_shape(&[b, s, h]));
        let attn_out = attention_block(&mut g, hidden, b, s);
        let res1 = g.add(attn_out, hidden);
        let ln1_g = g.param("ln1_g", f32_shape(&[h]));
        let ln1_b = g.param("ln1_b", f32_shape(&[h]));
        let h1 = g.ln(res1, ln1_g, ln1_b, 1e-12);

        let fc1_w = g.param("fc1_w", f32_shape(&[h, 4 * h]));
        let fc1_b = g.param("fc1_b", f32_shape(&[4 * h]));
        let fc1_mm = g.mm(h1, fc1_w);
        let fc1_add = g.add(fc1_mm, fc1_b);
        let fc1 = g.gelu(fc1_add);
        let fc2_w = g.param("fc2_w", f32_shape(&[4 * h, h]));
        let fc2_b = g.param("fc2_b", f32_shape(&[h]));
        let fc2_mm = g.mm(fc1, fc2_w);
        let ffn_out = g.add(fc2_mm, fc2_b);

        let res2 = g.add(ffn_out, h1);
        let ln2_g = g.param("ln2_g", f32_shape(&[h]));
        let ln2_b = g.param("ln2_b", f32_shape(&[h]));
        let out = g.ln(res2, ln2_g, ln2_b, 1e-12);
        g.set_outputs(vec![out]);

        let g = FuseMatMulBiasAct.run(g);
        let g = FuseResidualLN.run(g);
        let g = FuseAttentionBlock.run(g);
        let g = FuseTransformerLayer.run(g);

        assert_eq!(
            count(&g, |op| matches!(op, Op::FusedTransformerLayer { .. })),
            1
        );
        assert_eq!(
            count(&g, |op| matches!(op, Op::FusedAttentionBlock { .. })),
            0
        );
        assert_eq!(count(&g, |op| matches!(op, Op::FusedResidualLN { .. })), 0);
        assert_eq!(
            count(&g, |op| matches!(op, Op::FusedMatMulBiasAct { .. })),
            0
        );

        let out_node = g.node(g.outputs[0]);
        assert!(matches!(
            out_node.op,
            Op::FusedTransformerLayer {
                num_heads: 4,
                head_dim: 8,
                intermediate_size: 128,
                has_bias: true,
                ..
            }
        ));
        assert_eq!(out_node.inputs.len(), 14);
    }

    #[test]
    fn an_ada_layer_norm_with_one_plus_scale_fuses() {
        let (b, s, d) = (2usize, 4usize, 8usize);
        let mut g = Graph::new("ada");
        let x = g.input("x", f32_shape(&[b, s, d]));
        let scale = g.input("scale", f32_shape(&[b, 1, d]));
        let shift = g.input("shift", f32_shape(&[b, 1, d]));
        let gamma = g.full(&[d], 1.0, DType::F32);
        let beta = g.zeros(&[d], DType::F32);
        let n = g.layer_norm(x, gamma, beta, -1, 1e-5, f32_shape(&[b, s, d]));
        let target = vec![b as i64, s as i64, d as i64];
        let scale_e = g.add_node(
            Op::Expand {
                target_shape: target.clone(),
            },
            vec![scale],
            f32_shape(&[b, s, d]),
        );
        let one = g.full(&[1], 1.0, DType::F32);
        let one_plus = g.add(one, scale_e);
        let scaled = g.mul(n, one_plus);
        let shift_e = g.add_node(
            Op::Expand {
                target_shape: target,
            },
            vec![shift],
            f32_shape(&[b, s, d]),
        );
        let out = g.add(scaled, shift_e);
        g.set_outputs(vec![out]);

        let fused = FuseAdaLayerNorm.run(g);
        let out_node = fused.node(fused.outputs[0]);
        assert!(
            matches!(
                out_node.op,
                Op::AdaLayerNorm {
                    norm: AdaNormKind::LayerNorm,
                    ..
                }
            ),
            "{}",
            out_node.op
        );
        assert_eq!(out_node.inputs.len(), 3);
    }
}
