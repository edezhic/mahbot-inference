// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pattern-driven rewriting — the boilerplate every `Lower*` pass shares,
//! written once.

use std::collections::HashMap;

use mahbot_rlx_ir::{Graph, Node, NodeId, Op, OpKind, Shape};

use crate::pass::{IRStatus, Pass, PassResult};

pub struct RewriteCtx<'a> {
    pub out: &'a mut Graph,
    pub inputs: &'a [NodeId],
}

impl RewriteCtx<'_> {
    pub fn emit(&mut self, op: Op, inputs: Vec<NodeId>, shape: Shape) -> NodeId {
        self.out.add_node(op, inputs, shape)
    }

    pub fn emit_named(
        &mut self,
        op: Op,
        inputs: Vec<NodeId>,
        shape: Shape,
        name: impl Into<String>,
    ) -> NodeId {
        let id = self.out.add_node(op, inputs, shape);
        self.out.node_mut(id).name = Some(name.into());
        id
    }

    pub fn input(&self, i: usize) -> NodeId {
        self.inputs[i]
    }
}

pub trait MatchRewrite {
    fn name(&self) -> &str;

    fn trigger_kinds(&self) -> &[OpKind] {
        &[]
    }

    fn matches(&self, _graph: &Graph, node: &Node) -> bool {
        self.trigger_kinds().contains(&node.op.kind())
    }

    fn rewrite(&self, node: &Node, ctx: &mut RewriteCtx) -> Option<NodeId>;

    fn max_rounds(&self) -> usize {
        4
    }
}

fn sweep<M: MatchRewrite + ?Sized>(rewrite: &M, graph: &Graph) -> (Graph, bool) {
    #[cfg(test)]
    tests::SWEEPS.with(|c| c.set(c.get() + 1));
    let mut out = Graph::new(&graph.name);
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::with_capacity(graph.len());
    let mut fired = false;

    for node in graph.nodes() {
        let inputs: Vec<NodeId> = node
            .inputs
            .iter()
            .filter_map(|i| id_map.get(i).copied())
            .collect();

        // A node whose operands did not all resolve means the input graph was
        // malformed. Copy it through untouched and let the verifier report it
        // at the right place rather than panicking here.
        let resolved = inputs.len() == node.inputs.len();

        let new_id = if resolved && rewrite.matches(graph, node) {
            let mut ctx = RewriteCtx {
                out: &mut out,
                inputs: &inputs,
            };
            match rewrite.rewrite(node, &mut ctx) {
                Some(id) => {
                    fired = true;
                    id
                }
                None => copy_node(&mut out, node, inputs),
            }
        } else {
            copy_node(&mut out, node, inputs)
        };

        id_map.insert(node.id, new_id);
    }

    let outputs = graph
        .outputs
        .iter()
        .filter_map(|o| id_map.get(o).copied())
        .collect();
    out.set_outputs(outputs);
    (out, fired)
}

fn any_match<M: MatchRewrite + ?Sized>(rewrite: &M, graph: &Graph) -> bool {
    let triggers = rewrite.trigger_kinds();
    graph.nodes().iter().any(|n| {
        (triggers.is_empty() || triggers.contains(&n.op.kind())) && rewrite.matches(graph, n)
    })
}

fn copy_node(out: &mut Graph, node: &Node, inputs: Vec<NodeId>) -> NodeId {
    let id = out.add_node(node.op.clone(), inputs, node.shape.clone());
    if node.name.is_some() || node.origin.is_some() {
        let n = out.node_mut(id);
        n.name = node.name.clone();
        n.origin = node.origin.clone();
    }
    id
}

pub fn apply_match_rewrite<M: MatchRewrite + ?Sized>(rewrite: &M, graph: Graph) -> PassResult {
    // Nothing to do unless some node matches. Asking the predicate directly,
    // rather than only checking trigger-kind presence, also skips the rebuild
    // when every candidate is declined by `matches` (wrong dtype, say).
    if !any_match(rewrite, &graph) {
        return PassResult::unchanged(graph);
    }

    let mut current = graph;
    let mut any_fired = false;

    for round in 0..rewrite.max_rounds().max(1) {
        let (next, fired) = sweep(rewrite, &current);
        current = next;
        if !fired {
            break;
        }
        any_fired = true;
        if !any_match(rewrite, &current) {
            break;
        }

        if round + 1 == rewrite.max_rounds().max(1) && mahbot_rlx_ir::env::flag("RLX_FUSION_REPORT")
        {
            eprintln!(
                "rewrite `{}` still matching after {} rounds — not converging",
                rewrite.name(),
                rewrite.max_rounds().max(1)
            );
        }
    }

    PassResult::from_status(current, IRStatus::from(any_fired))
}

impl<M: MatchRewrite> Pass for M {
    fn name(&self) -> &str {
        MatchRewrite::name(self)
    }

    fn trigger_kinds(&self) -> &[OpKind] {
        MatchRewrite::trigger_kinds(self)
    }

    fn run(&self, graph: Graph) -> Graph {
        apply_match_rewrite(self, graph).graph
    }

    fn run_with_status(&self, graph: Graph) -> PassResult {
        apply_match_rewrite(self, graph)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::op::{Activation, BinaryOp};
    use mahbot_rlx_ir::{DType, Shape};

    thread_local! {
        pub(super) static SWEEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    fn sweeps_during(f: impl FnOnce()) -> usize {
        let before = SWEEPS.with(|c| c.get());
        f();
        SWEEPS.with(|c| c.get()) - before
    }

    fn f32s(dims: &[usize]) -> Shape {
        Shape::new(dims, DType::F32)
    }

    struct LowerFma;
    impl MatchRewrite for LowerFma {
        fn name(&self) -> &str {
            "lower_fma"
        }
        fn trigger_kinds(&self) -> &[OpKind] {
            &[OpKind::Fma]
        }
        fn rewrite(&self, node: &Node, ctx: &mut RewriteCtx) -> Option<NodeId> {
            let (a, b, c) = (ctx.input(0), ctx.input(1), ctx.input(2));
            let prod = ctx.emit(Op::Binary(BinaryOp::Mul), vec![a, b], node.shape.clone());
            Some(ctx.emit(Op::Binary(BinaryOp::Add), vec![prod, c], node.shape.clone()))
        }
    }

    fn fma_graph() -> Graph {
        let mut g = Graph::new("fma");
        let s = f32s(&[8]);
        let a = g.input("a", s.clone());
        let b = g.input("b", s.clone());
        let c = g.input("c", s.clone());
        let fma = g.add_node(Op::Fma, vec![a, b, c], s);
        g.set_outputs(vec![fma]);
        g
    }

    #[test]
    fn rewrites_and_rewires_outputs() {
        let out = LowerFma.run(fma_graph());
        assert!(!out.nodes().iter().any(|n| n.op.kind() == OpKind::Fma));

        let add = out.node(out.outputs[0]);
        assert!(matches!(add.op, Op::Binary(BinaryOp::Add)));
        assert!(matches!(
            out.node(add.inputs[0]).op,
            Op::Binary(BinaryOp::Mul)
        ));
    }

    #[test]
    fn the_status_follows_what_the_pass_actually_did() {
        struct AlwaysDeclines;
        impl MatchRewrite for AlwaysDeclines {
            fn name(&self) -> &str {
                "declines"
            }
            fn trigger_kinds(&self) -> &[OpKind] {
                &[OpKind::Fma]
            }
            fn rewrite(&self, _: &Node, _: &mut RewriteCtx) -> Option<NodeId> {
                None
            }
        }

        let fired = LowerFma.run_with_status(fma_graph());
        assert_eq!(fired.ir_changed, IRStatus::Changed);

        let mut plain = Graph::new("plain");
        let x = plain.input("x", f32s(&[4]));
        plain.set_outputs(vec![x]);
        let quiet = LowerFma.run_with_status(plain);
        assert_eq!(quiet.ir_changed, IRStatus::Unchanged);

        let declined = AlwaysDeclines.run_with_status(fma_graph());
        assert_eq!(declined.ir_changed, IRStatus::Unchanged);
        assert_eq!(declined.graph.len(), 4);
        assert!(
            declined
                .graph
                .nodes()
                .iter()
                .any(|n| n.op.kind() == OpKind::Fma)
        );
    }

    /// Walks `Exp` → `Log` → `Sqrt` one step per sweep, so reaching `Sqrt`
    /// requires the driver to re-sweep.
    struct StepActivation;
    impl MatchRewrite for StepActivation {
        fn name(&self) -> &str {
            "step_activation"
        }
        fn trigger_kinds(&self) -> &[OpKind] {
            &[OpKind::Activation]
        }
        fn matches(&self, _graph: &Graph, node: &Node) -> bool {
            matches!(
                node.op,
                Op::Activation(Activation::Exp) | Op::Activation(Activation::Log)
            )
        }
        fn rewrite(&self, node: &Node, ctx: &mut RewriteCtx) -> Option<NodeId> {
            let next = match node.op {
                Op::Activation(Activation::Exp) => Activation::Log,
                Op::Activation(Activation::Log) => Activation::Sqrt,
                _ => return None,
            };
            let x = ctx.input(0);
            Some(ctx.emit(Op::Activation(next), vec![x], node.shape.clone()))
        }
    }

    fn exp_graph() -> Graph {
        let mut g = Graph::new("exp");
        let s = f32s(&[4]);
        let x = g.input("x", s.clone());
        let e = g.add_node(Op::Activation(Activation::Exp), vec![x], s);
        g.set_outputs(vec![e]);
        g
    }

    #[test]
    fn sweeps_run_to_convergence_within_the_round_budget() {
        let out = StepActivation.run(exp_graph());
        assert!(
            matches!(
                out.node(out.outputs[0]).op,
                Op::Activation(Activation::Sqrt)
            ),
            "two rewrites must happen in one pass, not one"
        );

        struct OneRound(StepActivation);
        impl MatchRewrite for OneRound {
            fn name(&self) -> &str {
                "one_round"
            }
            fn trigger_kinds(&self) -> &[OpKind] {
                MatchRewrite::trigger_kinds(&self.0)
            }
            fn matches(&self, g: &Graph, n: &Node) -> bool {
                self.0.matches(g, n)
            }
            fn rewrite(&self, n: &Node, ctx: &mut RewriteCtx) -> Option<NodeId> {
                self.0.rewrite(n, ctx)
            }
            fn max_rounds(&self) -> usize {
                1
            }
        }
        let out = OneRound(StepActivation).run(exp_graph());
        assert!(
            matches!(out.node(out.outputs[0]).op, Op::Activation(Activation::Log)),
            "a one-round budget stops after the first sweep"
        );

        assert_eq!(sweeps_during(|| drop(LowerFma.run(fma_graph()))), 1);
        assert_eq!(sweeps_during(|| drop(StepActivation.run(exp_graph()))), 2);
    }

    #[test]
    fn a_trigger_declined_by_matches_is_not_rebuilt() {
        struct NeverMatches;
        impl MatchRewrite for NeverMatches {
            fn name(&self) -> &str {
                "never"
            }
            fn trigger_kinds(&self) -> &[OpKind] {
                &[OpKind::Fma]
            }
            fn matches(&self, _: &Graph, _: &Node) -> bool {
                false
            }
            fn rewrite(&self, _: &Node, _: &mut RewriteCtx) -> Option<NodeId> {
                unreachable!()
            }
        }
        let mut status = IRStatus::Changed;
        let n = sweeps_during(|| status = NeverMatches.run_with_status(fma_graph()).ir_changed);
        assert_eq!((n, status), (0, IRStatus::Unchanged));
    }
}
