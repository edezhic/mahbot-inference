// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The elementwise in-place rule: a chain like `matmul → bias-add → activation`
//! must share one arena block, and every operand the rule cannot prove is the
//! same element must be refused. The refusals are what make it correct — an
//! accepted alias writes the bytes it read, so a wrong acceptance changes an
//! answer silently rather than raising a plan size.
//! `cargo test -p mahbot-rlx-compile --features hand-run --test elementwise_in_place_plan`

use mahbot_rlx_compile::memory::{
    ArenaWidthPolicy, BufferSlot, GuardedPlanner, MemoryPlan, MemoryPlanOptions,
    plan_memory_with_dequant_guard, plan_memory_with_options_policy,
};
use mahbot_rlx_compile::plan_check::{PlanFindingKind, check_plan};
use mahbot_rlx_ir::op::{Activation, ChainOperand, ChainStep, RegionPrologue};
use mahbot_rlx_ir::{DType, Graph, GraphExt, NodeId, Op, Shape};

const F: DType = DType::F32;

fn plain(g: &Graph) -> MemoryPlan {
    plan_memory_with_dequant_guard(g, 16, GuardedPlanner::F32Uniform, false, false)
}

fn in_place(g: &Graph) -> MemoryPlan {
    plan_memory_with_dequant_guard(g, 16, GuardedPlanner::F32Uniform, false, true)
}

/// Returns the three activation nodes in order.
fn chain() -> (Graph, NodeId, NodeId, NodeId) {
    let mut g = Graph::new("chain");
    let shape = Shape::new(&[8, 64], F);
    let x = g.input("x", shape.clone());
    let w = g.param("w", shape.clone());
    let mm = g.matmul(x, w, shape.clone());
    let b = g.param("b", shape.clone());
    let add = g.add(mm, b);
    let act = g.gelu(add);
    g.set_outputs(vec![act]);
    (g, mm, add, act)
}

#[test]
fn the_chain_shares_one_block_and_the_plan_is_clean() {
    let (g, mm, add, act) = chain();
    let plain = plain(&g);
    let in_place = in_place(&g);

    assert!(plain.in_place.is_empty(), "the plain planner never aliases");
    assert_eq!(in_place.in_place.len(), 2, "the add and the activation");
    let root = in_place.assignments[&mm].offset;
    assert_eq!(in_place.assignments[&add].offset, root);
    assert_eq!(in_place.assignments[&act].offset, root);
    assert_eq!(
        plain.arena_size - in_place.arena_size,
        8 * 64 * 4,
        "exactly the second block"
    );
    assert_eq!(
        plain.total_unshared_bytes() - in_place.total_unshared_bytes(),
        2 * 8 * 64 * 4,
        "a shared block is counted once, not once per member"
    );
    let report = check_plan(&g, &in_place);
    assert!(
        report.is_clean(),
        "the plan gate must resolve a deliberate in-place write:\n{}",
        report.render()
    );
}

#[test]
fn the_gate_catches_a_member_that_is_not_on_its_roots_block() {
    let (g, mm, add, _) = chain();
    let mut plan = in_place(&g);
    let slot = &plan.assignments[&mm];
    let off = slot.offset + slot.size;
    let size = slot.size;
    plan.assignments
        .insert(add, BufferSlot { offset: off, size });
    let report = check_plan(&g, &plan);
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.kind == PlanFindingKind::InPlaceSlotMismatch),
        "a member off its root's block is a finding:\n{}",
        report.render()
    );
}

#[test]
fn a_broadcast_operand_is_refused() {
    let mut g = Graph::new("broadcast");
    let x = g.input("x", Shape::new(&[1, 64], F));
    let w = g.param("w", Shape::new(&[1, 64], F));
    let narrow = g.matmul(x, w, Shape::new(&[1, 64], F));
    let p = g.param("p", Shape::new(&[8, 64], F));
    let dense = g.gelu(p);
    let add = g.add(narrow, dense);
    let act = g.gelu(add);
    g.set_outputs(vec![act]);
    assert_eq!(
        in_place(&g).in_place.get(&add),
        Some(&dense),
        "the broadcast operand is refused; the dense one is taken"
    );
}

/// Every operand the rule cannot prove is the element it read. Each builder
/// returns the graph and the node that must stay off the in-place map.
#[test]
fn every_unprovable_operand_is_refused() {
    let repeated = || {
        let mut g = Graph::new("repeated");
        let shape = Shape::new(&[8, 64], F);
        let x = g.input("x", shape.clone());
        let w = g.param("w", shape.clone());
        let y = g.matmul(x, w, shape.clone());
        let add = g.add(y, y);
        let act = g.gelu(add);
        g.set_outputs(vec![act]);
        (g, add)
    };
    // A tensor with a second reader is still needed after this step.
    let second_reader = || {
        let mut g = Graph::new("second_reader");
        let shape = Shape::new(&[8, 64], F);
        let x = g.input("x", shape.clone());
        let w = g.param("w", shape.clone());
        let y = g.matmul(x, w, shape.clone());
        let b = g.param("b", shape.clone());
        let first = g.gelu(y);
        let second = g.add(y, b);
        g.set_outputs(vec![first, second]);
        (g, first)
    };
    let output_root = || {
        let mut g = Graph::new("output_root");
        let shape = Shape::new(&[8, 64], F);
        let x = g.input("x", shape.clone());
        let w = g.param("w", shape.clone());
        let mm = g.matmul(x, w, shape.clone());
        let act = g.gelu(mm);
        g.set_outputs(vec![mm, act]);
        (g, mm)
    };
    let boundary_root = || {
        let mut g = Graph::new("boundary_root");
        let shape = Shape::new(&[8, 64], F);
        let x = g.input("x", shape.clone());
        let b = g.param("b", shape.clone());
        let add = g.add(x, b);
        let act = g.gelu(add);
        g.set_outputs(vec![act]);
        (g, add)
    };
    let narrow_view = || {
        let mut g = Graph::new("narrow_view");
        let shape = Shape::new(&[8, 64], F);
        let x = g.input("x", shape.clone());
        let w = g.param("w", shape.clone());
        let mm = g.matmul(x, w, shape.clone());
        let view = g.narrow_(mm, 0, 0, 8);
        let act = g.gelu(view);
        g.set_outputs(vec![act]);
        (g, act)
    };
    let fused_prologue = || {
        let mut g = Graph::new("prologue");
        let shape = Shape::new(&[8, 64], F);
        let x = g.input("x", shape.clone());
        let w = g.param("w", shape.clone());
        let mm = g.matmul(x, w, shape.clone());
        let region = g.add_node(
            Op::ElementwiseRegion {
                chain: vec![ChainStep::Activation(
                    Activation::Relu,
                    ChainOperand::Input(0),
                )],
                num_inputs: 1,
                scalar_input_mask: 0,
                input_modulus: [0; 16],
                prologue: RegionPrologue::ResizeNearest2x,
                prologue_input: 0,
            },
            vec![mm],
            shape.clone(),
        );
        g.set_outputs(vec![region]);
        (g, region)
    };
    let fused_modulus = || {
        let mut g = Graph::new("region_modulus");
        let shape = Shape::new(&[8, 64], F);
        let x = g.input("x", shape.clone());
        let w = g.param("w", shape.clone());
        let mm = g.matmul(x, w, shape.clone());
        let mut input_modulus = [0; 16];
        input_modulus[0] = 4;
        let region = g.add_node(
            Op::ElementwiseRegion {
                chain: vec![ChainStep::Activation(
                    Activation::Relu,
                    ChainOperand::Input(0),
                )],
                num_inputs: 1,
                scalar_input_mask: 0,
                input_modulus,
                prologue: RegionPrologue::None,
                prologue_input: 0,
            },
            vec![mm],
            shape.clone(),
        );
        g.set_outputs(vec![region]);
        (g, region)
    };

    let cases: [(&str, fn() -> (Graph, NodeId)); 7] = [
        ("repeated", repeated),
        ("second_reader", second_reader),
        ("output_root", output_root),
        ("boundary_root", boundary_root),
        ("narrow_view", narrow_view),
        ("fused_prologue", fused_prologue),
        ("fused_modulus", fused_modulus),
    ];
    for (name, build) in cases {
        let (g, node) = build();
        assert!(
            !in_place(&g).in_place.contains_key(&node),
            "{name}: the alias must be refused"
        );
    }
}

/// A member whose slot is narrower than its root's, at the same shape: only the size
/// check can refuse the alias.
#[test]
fn a_member_narrower_than_its_root_is_refused() {
    let mut g = Graph::new("half_widened");
    let shape = Shape::new(&[8, 64], DType::F16);
    let x = g.input("x", shape.clone());
    let wide = g.gelu(x);
    let native = g.gelu(wide);
    let c = g.add_node(
        Op::Custom {
            name: "test.passthrough".into(),
            num_inputs: 1,
            attrs: Vec::new(),
        },
        vec![native],
        shape.clone(),
    );
    g.set_outputs(vec![c]);
    let opts = MemoryPlanOptions {
        elementwise_in_place: true,
        ..MemoryPlanOptions::inference()
    };
    let plan = plan_memory_with_options_policy(&g, 16, opts, ArenaWidthPolicy::NativeHalfWidened);
    assert!(
        !plan.in_place.contains_key(&native),
        "the member's slot is half the root's, so the write would not fill it"
    );
}

/// A graph the rule cannot help keeps exactly the plain plan.
#[test]
fn a_graph_the_rule_cannot_help_is_planned_as_before() {
    let mut g = Graph::new("no_chain");
    let shape = Shape::new(&[8, 64], F);
    let x = g.input("x", shape.clone());
    let b = g.param("b", shape.clone());
    let add = g.add(x, b);
    g.set_outputs(vec![add]);
    let plan = in_place(&g);
    assert!(plan.in_place.is_empty());
    assert_eq!(plan.arena_size, plain(&g).arena_size);
    assert!(check_plan(&g, &plan).is_clean());
}
