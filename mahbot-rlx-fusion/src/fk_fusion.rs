// RLX - versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! FKL-inspired batch fusion passes.

use crate::graph_rewrite::Rewriter;
use crate::pass::{Pass, PassResult};
use mahbot_rlx_ir::op::*;
use mahbot_rlx_ir::{Graph, NodeId, Op};
use std::collections::HashMap;

fn consumer_counts(graph: &Graph) -> HashMap<NodeId, usize> {
    let mut consumers: HashMap<NodeId, usize> = HashMap::new();
    for node in graph.nodes() {
        for &input in &node.inputs {
            *consumers.entry(input).or_insert(0) += 1;
        }
    }
    for &out in &graph.outputs {
        *consumers.entry(out).or_insert(0) += 1;
    }
    consumers
}

fn unary_region_step_from_op(graph: &Graph, node: &mahbot_rlx_ir::Node) -> Option<ChainStep> {
    match &node.op {
        // Such a step must never join a region: the kernel in force would compute it
        // as its own input (`mahbot_rlx_ir::region_encode::WGSL_REGION_KERNEL_ACTIVATION_SUBS`).
        Op::Activation(a) if crate::region_kernel::region_kernel_honours_activation(*a) => {
            Some(ChainStep::Activation(*a, ChainOperand::Input(0)))
        }
        Op::Activation(_) => None,
        Op::Cast { to } => {
            let in_dt = graph.shape(node.inputs[0]).dtype();
            if *to == in_dt {
                Some(ChainStep::Cast(*to, ChainOperand::Input(0)))
            } else {
                None
            }
        }
        _ => None,
    }
}

#[derive(Hash, PartialEq, Eq)]
struct RegionSignature {
    chain_len: usize,
    num_inputs: u32,
    scalar_input_mask: u32,
    modulus: [u32; 16],
}

fn region_signature(op: &Op) -> Option<RegionSignature> {
    let Op::ElementwiseRegion {
        chain,
        num_inputs,
        scalar_input_mask,
        input_modulus,
    } = op
    else {
        return None;
    };
    if !crate::region_kernel::region_kernel_honours_chain(chain) {
        return None;
    }
    Some(RegionSignature {
        chain_len: chain.len(),
        num_inputs: *num_inputs,
        scalar_input_mask: *scalar_input_mask,
        modulus: *input_modulus,
    })
}

fn narrow_batch_slice(graph: &Graph, input_id: NodeId) -> Option<(NodeId, usize, usize)> {
    let node = graph.node(input_id);
    let Op::Narrow { axis, start, len } = node.op else {
        return None;
    };
    if axis != 0 {
        return None;
    }
    if node.inputs.len() != 1 {
        return None;
    }
    Some((node.inputs[0], start, len))
}

fn shared_concat_consumer(graph: &Graph, region_ids: &[NodeId], axis: usize) -> Option<NodeId> {
    let mut consumer: Option<NodeId> = None;
    for &rid in region_ids {
        let users: Vec<_> = graph
            .nodes()
            .iter()
            .filter(|n| n.inputs.contains(&rid))
            .map(|n| n.id)
            .collect();
        if users.len() != 1 {
            return None;
        }
        match consumer {
            None => consumer = Some(users[0]),
            Some(c) if c == users[0] => {}
            _ => return None,
        }
    }
    let cid = consumer?;
    let concat = graph.node(cid);
    let Op::Concat { axis: a } = concat.op else {
        return None;
    };
    if a != axis {
        return None;
    }
    if concat.inputs.as_slice() != region_ids {
        return None;
    }
    Some(cid)
}

pub struct MarkBatchSliceRegions;

impl Pass for MarkBatchSliceRegions {
    fn name(&self) -> &str {
        "mark_batch_slice_regions"
    }

    fn run(&self, graph: Graph) -> Graph {
        self.run_with_status(graph).graph
    }

    fn run_with_status(&self, graph: Graph) -> PassResult {
        let consumers = consumer_counts(&graph);
        let mut rewrites: Vec<(NodeId, NodeId, Vec<ChainStep>)> = Vec::new();

        for node in graph.nodes() {
            let Op::Concat { axis } = node.op else {
                continue;
            };
            if axis != 0 || node.inputs.len() < 2 {
                continue;
            }
            let mut batch_parent: Option<NodeId> = None;
            let mut slice_plan: Vec<(NodeId, NodeId, ChainStep)> = Vec::new();
            let mut template: Option<ChainStep> = None;
            for &inp in &node.inputs {
                let unary = graph.node(inp);
                if matches!(unary.op, Op::ElementwiseRegion { .. }) {
                    slice_plan.clear();
                    break;
                }
                let step = match unary_region_step_from_op(&graph, unary) {
                    Some(s) => s,
                    None => {
                        slice_plan.clear();
                        break;
                    }
                };
                if consumers.get(&inp).copied() != Some(1) {
                    slice_plan.clear();
                    break;
                }
                if unary.inputs.len() != 1 {
                    slice_plan.clear();
                    break;
                }
                let narrow_id = unary.inputs[0];
                let Some((parent, _start, _len)) = narrow_batch_slice(&graph, narrow_id) else {
                    slice_plan.clear();
                    break;
                };
                match batch_parent {
                    None => batch_parent = Some(parent),
                    Some(p) if p == parent => {}
                    _ => {
                        slice_plan.clear();
                        break;
                    }
                }
                match &template {
                    None => template = Some(step.clone()),
                    Some(t) if chain_step_same(t, &step) => {}
                    _ => {
                        slice_plan.clear();
                        break;
                    }
                }
                slice_plan.push((inp, narrow_id, step));
            }
            if slice_plan.len() < 2 {
                continue;
            }
            let chain = vec![template.unwrap()];
            for (unary_id, narrow_id, _) in slice_plan {
                rewrites.push((unary_id, narrow_id, chain.clone()));
            }
        }

        if rewrites.is_empty() {
            return PassResult::unchanged(graph);
        }

        let mut rw = Rewriter::new(&graph.name);
        let rewrite_set: HashMap<NodeId, ()> = rewrites.iter().map(|(u, _, _)| (*u, ())).collect();
        for node in graph.nodes() {
            if let Some((_, narrow_id, chain)) = rewrites.iter().find(|(u, _, _)| *u == node.id) {
                let narrow = graph.node(*narrow_id);
                rw.ensure_mapped(&graph, std::slice::from_ref(narrow_id));
                let mapped_narrow = rw.map(*narrow_id);
                let region = rw.add_fused(
                    Op::ElementwiseRegion {
                        chain: chain.clone(),
                        num_inputs: 1,
                        scalar_input_mask: 0,
                        input_modulus: [0; 16],
                    },
                    std::slice::from_ref(&mapped_narrow),
                    narrow.shape.clone(),
                );
                rw.replace(node.id, region);
                continue;
            }
            if rewrite_set.contains_key(&node.id) {
                continue;
            }
            rw.copy_node(node);
        }
        rw.finish_reporting(&graph.outputs)
    }
}

fn chain_step_same(a: &ChainStep, b: &ChainStep) -> bool {
    match (a, b) {
        (ChainStep::Activation(x, _), ChainStep::Activation(y, _)) => x == y,
        (ChainStep::Cast(x, _), ChainStep::Cast(y, _)) => x == y,
        _ => false,
    }
}

pub struct FuseBatchPreprocess;

impl Pass for FuseBatchPreprocess {
    fn name(&self) -> &str {
        "fuse_batch_preprocess"
    }

    fn run(&self, graph: Graph) -> Graph {
        self.run_with_status(graph).graph
    }

    fn run_with_status(&self, graph: Graph) -> PassResult {
        let mut groups: HashMap<RegionSignature, Vec<NodeId>> = HashMap::new();
        for node in graph.nodes() {
            if let Some(sig) = region_signature(&node.op) {
                if node.inputs.len() != 1 {
                    continue;
                }
                groups.entry(sig).or_default().push(node.id);
            }
        }

        let mut batch_groups: Vec<(NodeId, Vec<NodeId>, NodeId)> = Vec::new();
        for (_sig, ids) in groups {
            if ids.len() < 2 {
                continue;
            }
            let mut by_parent: HashMap<NodeId, Vec<(NodeId, usize, usize)>> = HashMap::new();
            for id in ids {
                let node = graph.node(id);
                let Some((parent, start, len)) = narrow_batch_slice(&graph, node.inputs[0]) else {
                    continue;
                };
                by_parent.entry(parent).or_default().push((id, start, len));
            }
            for (parent, entries) in by_parent {
                if entries.len() < 2 {
                    continue;
                }
                // One slice extent for every input, which is what the lowering computes:
                // `batch_region_slice_elems` is `total / num_batch`, one number used as
                // both the kernel's loop bound and the stride between output slices.
                // Slices of unequal length would be lowered with a truncated extent and
                // mis-offset stores, so they are not merge candidates — refusing leaves
                // the graph on its per-slice path, which handles each `<len>` itself.
                //
                // The lowering addresses member `i` as `slice_elems * i` and never reads
                // the `Narrow`'s `start`, so the merged slices must be exactly the
                // consecutive `[0, len), [len, 2 len), …` windows in the group's own
                // order. Unordered, duplicated or gapped starts would be lowered at the
                // wrong offset even with equal lengths, so they are refused too.
                let slice_len = entries[0].2;
                let uniform = entries.iter().all(|(_, _, len)| *len == slice_len);
                let ordered = entries
                    .iter()
                    .enumerate()
                    .all(|(i, (_, start, _))| *start == i * slice_len);
                if !uniform || !ordered {
                    continue;
                }
                let region_ids: Vec<NodeId> = entries.iter().map(|(id, _, _)| *id).collect();
                let concat_id = shared_concat_consumer(&graph, &region_ids, 0);
                if let Some(concat) = concat_id {
                    batch_groups.push((parent, region_ids, concat));
                }
            }
        }

        if batch_groups.is_empty() {
            return PassResult::unchanged(graph);
        }

        let mut fused_away: HashMap<NodeId, ()> = HashMap::new();
        for (_, region_ids, concat_id) in &batch_groups {
            for &id in region_ids {
                fused_away.insert(id, ());
            }
            fused_away.insert(*concat_id, ());
        }

        let mut rw = Rewriter::new(&graph.name);
        for node in graph.nodes() {
            if fused_away.contains_key(&node.id) {
                if batch_groups.iter().any(|(_, ids, _)| ids[0] == node.id) {
                    let (parent, region_ids, concat_id) = batch_groups
                        .iter()
                        .find(|(_, ids, _)| ids[0] == node.id)
                        .unwrap();
                    let concat_node = graph.node(*concat_id);
                    let template = graph.node(region_ids[0]);
                    let Op::ElementwiseRegion {
                        chain,
                        num_inputs: _,
                        scalar_input_mask,
                        input_modulus: _,
                    } = &template.op
                    else {
                        unreachable!();
                    };
                    rw.ensure_mapped(&graph, std::slice::from_ref(parent));
                    let mut narrow_old: Vec<NodeId> = Vec::new();
                    for &rid in region_ids {
                        let narrow_id = graph.node(rid).inputs[0];
                        rw.ensure_mapped(&graph, std::slice::from_ref(&narrow_id));
                        narrow_old.push(narrow_id);
                    }
                    let fused = rw.add_fused(
                        Op::BatchElementwiseRegion {
                            chain: chain.clone(),
                            num_batch_inputs: narrow_old.len() as u32,
                            scalar_input_mask: *scalar_input_mask,
                            input_modulus: [0; 16],
                        },
                        &narrow_old,
                        concat_node.shape.clone(),
                    );
                    for &rid in region_ids {
                        rw.replace(rid, fused);
                    }
                    rw.replace(*concat_id, fused);
                }
                continue;
            }
            rw.copy_node(node);
        }
        rw.finish_reporting(&graph.outputs)
    }
}

/// Lower FKL-style fused regions to primitive MIR (Rust-only / fallback path).
pub struct DecomposeFusionRegions;

impl Pass for DecomposeFusionRegions {
    fn name(&self) -> &str {
        "decompose_fusion_regions"
    }

    fn run(&self, graph: Graph) -> Graph {
        self.run_with_status(graph).graph
    }

    fn run_with_status(&self, graph: Graph) -> PassResult {
        let any = graph
            .nodes()
            .iter()
            .any(|n| matches!(n.op, Op::BatchElementwiseRegion { .. }));
        if !any {
            return PassResult::unchanged(graph);
        }

        let mut rw = Rewriter::new(&graph.name);
        for node in graph.nodes() {
            match &node.op {
                Op::BatchElementwiseRegion {
                    chain,
                    num_batch_inputs,
                    scalar_input_mask,
                    input_modulus: _,
                } => {
                    rw.ensure_mapped(&graph, &node.inputs);
                    let mapped: Vec<NodeId> = node.inputs.iter().map(|id| rw.map(*id)).collect();
                    if mapped.len() != *num_batch_inputs as usize {
                        rw.copy_node(node);
                        continue;
                    }
                    let mut slice_ids = Vec::with_capacity(mapped.len());
                    for region_input in mapped {
                        let slice_shape = rw.new_graph.node(region_input).shape.clone();
                        let slice = rw.new_graph.add_node(
                            Op::ElementwiseRegion {
                                chain: chain.clone(),
                                num_inputs: 1,
                                scalar_input_mask: *scalar_input_mask,
                                input_modulus: [0; 16],
                            },
                            vec![region_input],
                            slice_shape,
                        );
                        slice_ids.push(slice);
                    }
                    if slice_ids.is_empty() {
                        rw.copy_node(node);
                        continue;
                    }
                    let concat = rw.new_graph.add_node(
                        Op::Concat { axis: 0 },
                        slice_ids,
                        node.shape.clone(),
                    );
                    rw.replace(node.id, concat);
                }
                _ => {
                    rw.copy_node(node);
                }
            }
        }
        rw.finish_reporting(&graph.outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fusion::MarkElementwiseRegions;
    use mahbot_rlx_ir::{DType, Shape};

    fn nchw(n: usize, c: usize, h: usize, w: usize) -> Shape {
        Shape::new(&[n, c, h, w], DType::F32)
    }

    fn has_elementwise_region(g: &Graph) -> bool {
        g.nodes()
            .iter()
            .any(|n| matches!(n.op, Op::ElementwiseRegion { .. }))
    }

    fn has_batch_region(g: &Graph) -> bool {
        g.nodes()
            .iter()
            .any(|n| matches!(n.op, Op::BatchElementwiseRegion { .. }))
    }

    fn has_a_region(g: &Graph) -> bool {
        has_elementwise_region(g) || has_batch_region(g)
    }

    fn count(g: &Graph, f: impl Fn(&Op) -> bool) -> usize {
        g.nodes().iter().filter(|n| f(&n.op)).count()
    }

    const KERNEL_SUBS: &[u32] = &[3];

    /// Both halves: with a kernel code set installed the shape must not form the
    /// region `forms` looks for, and with none installed it must.
    fn assert_the_judgement_decides(
        shape: &str,
        build: impl Fn() -> Graph,
        form: impl Fn(Graph) -> Graph,
        forms: impl Fn(&Graph) -> bool,
    ) {
        let with_judgement =
            crate::region_kernel::with_region_kernel_activation_subs(Some(KERNEL_SUBS), || {
                form(build())
            });
        assert!(
            !forms(&with_judgement),
            "with the judgement installed, {shape} must not form the region it would \
             compute as its own input"
        );
        assert!(
            forms(&form(build())),
            "without the judgement the same {shape} still forms its region — otherwise \
             the check above would be about the shape, not the consultation"
        );
    }

    fn form_batch_regions(g: Graph) -> Graph {
        let g = MarkBatchSliceRegions.run(g);
        FuseBatchPreprocess.run(g)
    }

    fn batch_narrow_activation(act: Activation) -> Graph {
        crate::fk_graphs::batch_narrow_activation_primitive_graph("t", act, 2, 3, 8, 8)
    }

    fn mul_then_activation_graph(act: Activation) -> Graph {
        let mut g = Graph::new("t");
        let x = g.input("x", nchw(1, 3, 8, 8));
        let sq = g.add_node(Op::Binary(BinaryOp::Mul), vec![x, x], nchw(1, 3, 8, 8));
        let out = g.add_node(Op::Activation(act), vec![sq], nchw(1, 3, 8, 8));
        g.set_outputs(vec![out]);
        g
    }

    #[test]
    fn a_code_the_region_kernel_lacks_forms_no_region() {
        let cases: [(&str, fn() -> Graph, fn(Graph) -> Graph, fn(&Graph) -> bool); 2] = [
            (
                "narrow → Recip → concat",
                || batch_narrow_activation(Activation::Recip),
                form_batch_regions,
                has_a_region,
            ),
            (
                "mul(x, x) → Round",
                || mul_then_activation_graph(Activation::Round),
                |g| MarkElementwiseRegions.run(g),
                has_elementwise_region,
            ),
        ];
        for (shape, build, form, forms) in cases {
            assert_the_judgement_decides(shape, build, form, forms);
        }
    }

    #[test]
    fn a_batch_merge_of_slices_on_a_code_the_kernel_lacks_is_declined() {
        let primitives = || {
            crate::fk_graphs::batch_narrow_activation_regions_graph(
                "t",
                Activation::Recip,
                2,
                3,
                8,
                8,
            )
        };
        let inside =
            crate::region_kernel::with_region_kernel_activation_subs(Some(KERNEL_SUBS), || {
                FuseBatchPreprocess.run(primitives())
            });
        assert!(!has_batch_region(&inside));
        assert!(has_batch_region(&FuseBatchPreprocess.run(primitives())));
    }

    fn fused_batch(name: &str, batch: usize, slices: &[(usize, usize)]) -> Graph {
        let order: Vec<usize> = (0..slices.len()).collect();
        fused_batch_concat_order(name, batch, slices, &order)
    }

    fn fused_batch_concat_order(
        name: &str,
        batch: usize,
        slices: &[(usize, usize)],
        order: &[usize],
    ) -> Graph {
        use mahbot_rlx_ir::infer::GraphExt;

        let mut g = Graph::new(name);
        let parent = g.input("batch", nchw(batch, 2, 2, 2));
        let mut sliced = Vec::with_capacity(slices.len());
        for &(start, len) in slices {
            let n = g.narrow_(parent, 0, start, len);
            sliced.push(g.relu(n));
        }
        let operands: Vec<_> = order.iter().map(|&i| sliced[i]).collect();
        let out = g.concat_(operands, 0);
        g.set_outputs(vec![out]);
        FuseBatchPreprocess.run(MarkBatchSliceRegions.run(g))
    }

    fn batch_region_count(g: &Graph) -> usize {
        count(g, |op| matches!(op, Op::BatchElementwiseRegion { .. }))
    }

    #[test]
    fn only_consecutive_equal_length_slices_merge_into_a_batch_region() {
        let cases: [(&str, usize, &[(usize, usize)], Option<&[usize]>, usize); 8] = [
            ("equal", 4, &[(0, 2), (2, 2)], None, 1),
            ("short_coverage", 5, &[(0, 2), (2, 2)], None, 1),
            ("unequal_remainder", 3, &[(0, 1), (1, 2)], None, 0),
            ("unequal_exact", 4, &[(0, 1), (1, 3)], None, 0),
            ("out_of_order", 4, &[(2, 2), (0, 2)], None, 0),
            ("duplicated_start", 4, &[(0, 2), (0, 2)], None, 0),
            ("gapped", 6, &[(0, 2), (4, 2)], None, 0),
            ("permuted_concat", 4, &[(0, 2), (2, 2)], Some(&[1, 0]), 0),
        ];
        for (name, batch, slices, order, expected) in cases {
            let out = match order {
                Some(order) => fused_batch_concat_order(name, batch, slices, order),
                None => fused_batch(name, batch, slices),
            };
            assert_eq!(batch_region_count(&out), expected, "{name}");
        }

        let merged = fused_batch("equal", 4, &[(0, 2), (2, 2)]);
        let region = merged
            .nodes()
            .iter()
            .find(|n| matches!(n.op, Op::BatchElementwiseRegion { .. }))
            .expect("region");
        match &region.op {
            Op::BatchElementwiseRegion {
                num_batch_inputs, ..
            } => assert_eq!(*num_batch_inputs, 2),
            other => panic!("expected a batch region, got {other:?}"),
        }
        assert_eq!(region.shape, nchw(4, 2, 2, 2));
        assert_eq!(count(&merged, |op| matches!(op, Op::Concat { .. })), 0);
    }
}
