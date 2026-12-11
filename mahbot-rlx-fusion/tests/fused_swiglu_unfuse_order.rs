// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The decomposition must read the half `gate_first` names as the gate.

use mahbot_rlx_ir::op::{Activation, BinaryOp};
use mahbot_rlx_ir::{DType, Graph, NodeId, Op, Shape};

const HALF: usize = 2;

fn narrow(g: &Graph, id: NodeId) -> (usize, usize) {
    match g.node(id).op {
        Op::Narrow { start, len, .. } => (start, len),
        ref other => panic!("the expansion's halves are narrows, not {other}"),
    }
}

#[test]
fn the_decomposition_reads_the_half_gate_first_names() {
    for gate_first in [false, true] {
        let mut g = Graph::new("swiglu_unfuse");
        let x = g.input("x", Shape::new(&[1, 2 * HALF], DType::F32));
        let y = g.add_node(
            Op::FusedSwiGLU {
                cast_to: None,
                gate_first,
            },
            vec![x],
            Shape::new(&[1, HALF], DType::F32),
        );
        g.set_outputs(vec![y]);
        let out = mahbot_rlx_fusion::unfuse::unfuse_fused_ops(g);

        let silu = out
            .nodes()
            .iter()
            .find(|n| matches!(n.op, Op::Activation(Activation::Silu)))
            .expect("the expansion computes one silu");
        let gate_start = if gate_first { 0 } else { HALF };
        assert_eq!(
            narrow(&out, silu.inputs[0]),
            (gate_start, HALF),
            "gate_first={gate_first}: the silu must read the gate half"
        );
        let mul = out
            .nodes()
            .iter()
            .find(|n| matches!(n.op, Op::Binary(BinaryOp::Mul)))
            .expect("the expansion multiplies the two halves");
        let up = mul
            .inputs
            .iter()
            .copied()
            .find(|&i| i != silu.id)
            .expect("the multiply pairs the silu with the other half");
        assert_eq!(
            narrow(&out, up),
            (if gate_first { HALF } else { 0 }, HALF),
            "gate_first={gate_first}: the multiply pairs the silu with the other half"
        );
    }
}
