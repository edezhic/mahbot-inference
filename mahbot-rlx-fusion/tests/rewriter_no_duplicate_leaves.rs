// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A hoisted operand reached again by the copy loop must not be emitted twice:
//! binding is by name, so a duplicate `Param` keeps the arena's zeros.

use mahbot_rlx_fusion::FuseSharedInputMatMul;
use mahbot_rlx_fusion::pass::Pass;
use mahbot_rlx_ir::op::BinaryOp;
use mahbot_rlx_ir::{DType, Graph, Shape, verify_unique_leaf_names};

/// The second weight is read again elsewhere, which keeps a duplicate live.
fn shared_input_graph() -> Graph {
    let f = DType::F32;
    let mut g = Graph::new("shared_input");
    let x = g.input("x", Shape::new(&[2, 3], f));
    let w1 = g.param("w1", Shape::new(&[3, 4], f));
    let a = g.matmul(x, w1, Shape::new(&[2, 4], f));
    // Declared after `a`, so the hoist must pull it backwards.
    let w2 = g.param("w2", Shape::new(&[3, 4], f));
    let b = g.matmul(x, w2, Shape::new(&[2, 4], f));
    // Without this second read the duplicate would be dead and invisible.
    let w2_sq = g.binary(BinaryOp::Mul, w2, w2, Shape::new(&[3, 4], f));
    g.set_outputs(vec![a, b, w2_sq]);
    g
}

#[test]
fn fuse_shared_input_matmul_does_not_duplicate_params() {
    let fired = FuseSharedInputMatMul.run(shared_input_graph());
    assert_eq!(
        fired
            .nodes()
            .iter()
            .filter(|n| matches!(n.op, mahbot_rlx_ir::Op::Concat { .. }))
            .count(),
        1,
        "expected the two weights to be concatenated into one matmul"
    );

    let graph = shared_input_graph();
    assert!(
        verify_unique_leaf_names(&graph).is_empty(),
        "the input graph should be well-formed to begin with"
    );

    let fused = FuseSharedInputMatMul.run(graph);
    let errors = verify_unique_leaf_names(&fused);
    assert!(
        errors.is_empty(),
        "fusion emitted duplicate leaves: {}",
        errors
            .iter()
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
            .join("; ")
    );
}
