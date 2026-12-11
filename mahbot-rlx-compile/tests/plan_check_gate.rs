// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The program-safety / schedule-semantics gate must fire on every defect it was
//! built for — each constructed by corrupting a real plan, because a checker
//! that only passes is indistinguishable from one that inspects nothing — and
//! stay silent on plans the planner actually produces, since slot reuse is the
//! planner's entire purpose.
//! `cargo test -p mahbot-rlx-compile --features hand-run --test plan_check_gate`

use mahbot_rlx_compile::memory::{
    BufferSlot, MemoryPlan, MemoryPlanOptions, plan_memory, plan_memory_with_options,
};
use mahbot_rlx_compile::plan_check::{PlanFindingKind, check_plan};
use mahbot_rlx_ir::{DType, Graph, GraphExt, Shape};

const F: DType = DType::F32;

fn chain_graph() -> Graph {
    let mut g = Graph::new("chain");
    let shape = Shape::new(&[64, 64], F);
    let x = g.input("x", shape.clone());
    let w = g.param("w", shape.clone());
    let a = g.matmul(x, w, shape.clone());
    let b = g.mul(a, a);
    let c = g.add(b, a);
    let d = g.mul(c, b);
    let e = g.add(d, c);
    g.set_outputs(vec![e]);
    g
}

fn reusing_plan(g: &Graph) -> MemoryPlan {
    let mut opts = MemoryPlanOptions::inference();
    opts.pin_output_ancestors = false;
    opts.dequant_host_fallback = false;
    plan_memory_with_options(g, 64, opts)
}

fn kinds(g: &Graph, p: &MemoryPlan) -> Vec<PlanFindingKind> {
    check_plan(g, p).findings.iter().map(|f| f.kind).collect()
}

#[test]
fn real_plans_are_clean() {
    let g = chain_graph();
    assert!(
        reusing_plan(&g).bytes_saved() > 0,
        "graph must exercise slot reuse or the clean-plan test proves nothing"
    );
    for plan in [plan_memory(&g), reusing_plan(&g)] {
        let report = check_plan(&g, &plan);
        assert!(
            report.is_clean(),
            "planner output flagged as unsafe:\n{}",
            report.render()
        );
        assert!(
            report.checked_nodes > 0,
            "gate inspected nothing — a clean report here would be vacuous"
        );
    }
}

/// Every hazard the gate must report, each built by corrupting a real plan.
#[test]
fn every_corruption_is_reported() {
    type Corrupt = fn(&Graph, &mut MemoryPlan);

    let aliased: Corrupt = |_, p| {
        let ids = p.schedule.clone();
        let (victim, other) = (ids[ids.len() - 1], ids[ids.len() - 2]);
        let slot = p.assignments[&other].clone();
        p.assignments.insert(
            victim,
            BufferSlot {
                offset: slot.offset,
                size: slot.size,
            },
        );
    };
    let out_of_arena: Corrupt = |_, p| {
        let id = p.schedule[0];
        let size = p.assignments[&id].size.max(1);
        p.assignments.insert(
            id,
            BufferSlot {
                offset: p.arena_size,
                size,
            },
        );
    };
    let reversed: Corrupt = |_, p| p.schedule.reverse();
    let duplicated: Corrupt = |_, p| {
        let dup = p.schedule[0];
        p.schedule.push(dup);
    };
    let dropped_output: Corrupt = |g, p| {
        let out = g.outputs[0];
        p.schedule.retain(|id| *id != out);
    };

    let cases: [(Corrupt, &[PlanFindingKind]); 5] = [
        (
            aliased,
            &[
                PlanFindingKind::LiveOverlap,
                PlanFindingKind::OutputClobbered,
            ],
        ),
        (out_of_arena, &[PlanFindingKind::OutOfArena]),
        (reversed, &[PlanFindingKind::OrderViolation]),
        (duplicated, &[PlanFindingKind::DuplicateSchedule]),
        (dropped_output, &[PlanFindingKind::OutputNotScheduled]),
    ];
    for (corrupt, want) in cases {
        let g = chain_graph();
        let mut plan = reusing_plan(&g);
        corrupt(&g, &mut plan);
        let found = kinds(&g, &plan);
        assert!(
            want.iter().any(|k| found.contains(k)),
            "expected one of {want:?}; got {found:?}"
        );
    }
}

/// The two categories name different repair targets, so both must be reachable.
#[test]
fn findings_split_into_the_two_gate_categories() {
    let g = chain_graph();
    let mut plan = reusing_plan(&g);
    let id = plan.schedule[0];
    let size = plan.assignments[&id].size.max(1);
    plan.assignments.insert(
        id,
        BufferSlot {
            offset: plan.arena_size,
            size,
        },
    );
    plan.schedule.push(id);

    let report = check_plan(&g, &plan);
    assert!(report.program_safety().count() > 0, "{}", report.render());
    assert!(
        report.schedule_semantics().count() > 0,
        "{}",
        report.render()
    );
}

/// An empty plan must not read as verified.
#[test]
fn a_clean_report_over_nothing_says_so() {
    let g = Graph::new("empty");
    let plan = MemoryPlan {
        arena_size: 0,
        assignments: Default::default(),
        schedule: Vec::new(),
        in_place: Default::default(),
    };
    let report = check_plan(&g, &plan);
    assert!(report.is_clean());
    assert_eq!(report.checked_nodes, 0);
    assert!(
        report.render().contains("not checked"),
        "{}",
        report.render()
    );
}
