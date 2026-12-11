// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! An over-limit region must be declined before the `NodeId(u32::MAX)` sentinels
//! are written, or the graph is left pointing at a node that does not exist.

use mahbot_rlx_fusion::fusion::MarkElementwiseRegions;
use mahbot_rlx_fusion::limits::{FusionLimits, with_fusion_limits};
use mahbot_rlx_ir::{DType, Graph, Shape, op::BinaryOp};

fn wide(n_inputs: usize) -> Graph {
    let s = Shape::new(&[64], DType::F32);
    let mut g = Graph::new("wide");
    let ids: Vec<_> = (0..n_inputs)
        .map(|i| g.input(format!("i{i}"), s.clone()))
        .collect();
    let mut cur = ids[0];
    for (k, id) in ids.iter().enumerate().skip(1) {
        let op = if k % 2 == 0 {
            BinaryOp::Add
        } else {
            BinaryOp::Mul
        };
        cur = g.binary(op, cur, *id, s.clone());
    }
    g.set_outputs(vec![cur]);
    g
}

fn deep(steps: usize) -> Graph {
    let s = Shape::new(&[64], DType::F32);
    let mut g = Graph::new("deep");
    let x = g.input("x", s.clone());
    let y = g.input("y", s.clone());
    let mut cur = x;
    for i in 0..steps {
        let op = if i % 2 == 0 {
            BinaryOp::Add
        } else {
            BinaryOp::Sub
        };
        cur = g.binary(op, cur, y, s.clone());
    }
    g.set_outputs(vec![cur]);
    g
}

fn mark(g: Graph) -> Graph {
    with_fusion_limits(FusionLimits::GPU_NATIVE, || {
        mahbot_rlx_fusion::pass::run_passes(g, &[&MarkElementwiseRegions], false)
    })
}

fn regions(g: &Graph) -> usize {
    g.nodes()
        .iter()
        .filter(|n| format!("{:?}", n.op.kind()).contains("ElementwiseRegion"))
        .count()
}

fn assert_every_region_within(g: &Graph, limits: FusionLimits) {
    for n in g.nodes() {
        if let mahbot_rlx_ir::Op::ElementwiseRegion {
            chain, num_inputs, ..
        } = &n.op
        {
            assert!(
                chain.len() as u32 <= limits.max_elementwise_steps,
                "region at {:?} has {} steps > cap {}",
                n.id,
                chain.len(),
                limits.max_elementwise_steps
            );
            assert!(
                *num_inputs <= limits.max_elementwise_inputs,
                "region at {:?} has {num_inputs} inputs > cap {}",
                n.id,
                limits.max_elementwise_inputs
            );
        }
    }
}

#[test]
fn an_over_limit_region_is_declined_and_the_graph_still_verifies() {
    for (label, ok, over) in [
        ("inputs", wide(16), wide(20)),
        ("steps", deep(32), deep(48)),
    ] {
        let ok = mark(ok);
        assert!(mahbot_rlx_ir::verify::verify(&ok).is_empty(), "{label}");
        assert_eq!(regions(&ok), 1, "{label}: the cap itself is admissible");

        let over = mark(over);
        let errs = mahbot_rlx_ir::verify::verify(&over);
        assert!(
            errs.is_empty(),
            "{label}: an over-limit region must be declined, not half-built: {errs:?}"
        );
        assert_every_region_within(&over, FusionLimits::GPU_NATIVE);
    }
}
