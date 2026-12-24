// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `unfuse_elementwise` — extracted from the `fusion` module for navigability (see `mod.rs`).

use crate::pass::{Pass, PassResult};

use crate::graph_rewrite::Rewriter;

use super::*;

pub struct UnfuseElementwiseRegions {
    /// When `Some(subs)`, decompose a region only if its chain carries an activation
    /// code outside `subs` (`activation_sub` numbering); a region whose every code is
    /// inside `subs` is copied through untouched. That is the selective form the
    /// region-kernel expansion uses: a code the kernel has no arm for must be
    /// decomposed wherever it sits, while the regions the default contour deliberately
    /// keeps on the kernel stay where they are. `None` decomposes every region.
    pub expand_unimplemented: Option<&'static [u32]>,
}

impl UnfuseElementwiseRegions {
    pub const FOR_GPU: UnfuseElementwiseRegions = UnfuseElementwiseRegions {
        expand_unimplemented: None,
    };
    pub const FOR_CPU: UnfuseElementwiseRegions = UnfuseElementwiseRegions {
        expand_unimplemented: None,
    };
}

impl Pass for UnfuseElementwiseRegions {
    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::ElementwiseRegion]
    }

    fn name(&self) -> &str {
        "unfuse_elementwise_regions"
    }

    fn run(&self, graph: Graph) -> Graph {
        self.run_with_status(graph).graph
    }

    fn run_with_status(&self, graph: Graph) -> PassResult {
        let any_region = graph
            .nodes()
            .iter()
            .any(|n| matches!(n.op, Op::ElementwiseRegion { .. }));
        if !any_region {
            return PassResult::unchanged(graph);
        }

        let mut rw = Rewriter::new(&graph.name);
        for node in graph.nodes() {
            if let Op::ElementwiseRegion {
                chain,
                num_inputs: _,
                scalar_input_mask: _,
                input_modulus: _,
            } = &node.op
            {
                let decompose = match self.expand_unimplemented {
                    Some(subs) => {
                        !mahbot_rlx_ir::region_encode::activation_subs_cover_chain(subs, chain)
                    }
                    None => true,
                };
                if !decompose {
                    rw.copy_node(node);
                    continue;
                }
                let region_inputs: Vec<NodeId> = node.inputs.iter().map(|id| rw.map(*id)).collect();
                let mut step_ids: Vec<NodeId> = Vec::with_capacity(chain.len());
                let mut step_dtypes: Vec<mahbot_rlx_ir::DType> = Vec::with_capacity(chain.len());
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
                let shape_of = |op: &ChainOperand,
                                ins: &[NodeId],
                                step_ids: &[NodeId],
                                rw: &Rewriter|
                 -> Shape {
                    match *op {
                        ChainOperand::Input(i) => rw.new_graph.node(ins[i as usize]).shape.clone(),
                        ChainOperand::Step(i) => {
                            rw.new_graph.node(step_ids[i as usize]).shape.clone()
                        }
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
                            // Activation is element-wise: output shape
                            // == input shape (preserve broadcast-source shapes).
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
                            let lhs_shape = shape_of(lhs, &region_inputs, &step_ids, &rw);
                            let rhs_shape = shape_of(rhs, &region_inputs, &step_ids, &rw);
                            let bcast = mahbot_rlx_ir::shape::broadcast(&lhs_shape, &rhs_shape)
                                .unwrap_or_else(|e| {
                                    panic!(
                                        "unfuse_elementwise_regions: cannot broadcast \
                                         {lhs_shape:?} ⊗ {rhs_shape:?} for Binary({op:?}): {e}"
                                    )
                                });
                            let dims: Vec<_> = bcast.dims().to_vec();
                            let shape = Shape::from_dims(&dims, dt);
                            (
                                rw.new_graph.add_node(Op::Binary(*op), vec![l, r], shape),
                                dt,
                            )
                        }
                    };
                    step_ids.push(new_id);
                    step_dtypes.push(dt);
                }
                let last = *step_ids.last().expect("chain non-empty per pass invariant");
                rw.replace(node.id, last);
                continue;
            }
            rw.copy_node(node);
        }
        rw.finish_reporting(&graph.outputs)
    }
}
