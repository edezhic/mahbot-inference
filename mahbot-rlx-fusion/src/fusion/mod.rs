// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fusion passes — pattern-match and replace subgraphs with fused ops.

use mahbot_rlx_ir::op::*;
use mahbot_rlx_ir::*;

mod conv_bias_act;
mod gated_residual;
mod matmul_bias_act;
mod residual_ln;
mod residual_rmsnorm;
mod rmsnorm_reshape;
mod shared_input_matmul;
mod swiglu;
mod swiglu_dual;

pub use conv_bias_act::*;
pub use gated_residual::*;
pub use matmul_bias_act::*;
pub use residual_ln::*;
pub use residual_rmsnorm::*;
pub use rmsnorm_reshape::*;
pub use shared_input_matmul::*;
pub use swiglu::*;
pub use swiglu_dual::*;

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
        // A ~0.5 GiB Concat weight is worse than the unfused linears.
        let mut g = Graph::new("shared_pack");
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
}
