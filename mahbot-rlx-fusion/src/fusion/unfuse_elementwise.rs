// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `unfuse_elementwise` — extracted from the `fusion` module for navigability (see `mod.rs`).

#![allow(unused_imports)]

use crate::pass::{Pass, PassResult};
use mahbot_rlx_ir::op::*;
use mahbot_rlx_ir::*;
use std::collections::HashMap;

// ── Helper: graph rewriter ──────────────────────────────────────────────

use crate::graph_rewrite::Rewriter;

// ── Pass 1: MatMul + Bias + Activation → FusedMatMulBiasAct ─────────────

use super::*;

pub struct UnfuseElementwiseRegions {
    /// When false, `ElementwiseRegion` nodes with an FKL prologue are kept
    /// for native GPU region kernels; when true (CPU), they decompose too.
    pub unfuse_prologue: bool,
    /// When `Some(subs)`, decompose a region only if its chain carries an activation
    /// code outside `subs` (`activation_sub` numbering); a region whose every code is
    /// inside `subs` is copied through untouched. That is the selective form the
    /// region-kernel expansion uses: a code the kernel has no arm for must be
    /// decomposed wherever it sits — prologue region included — while the regions the
    /// default contour deliberately keeps on the kernel stay where they are. `None`
    /// (both variants below) decomposes every region the prologue field allows, as
    /// before.
    pub expand_unimplemented: Option<&'static [u32]>,
}

impl UnfuseElementwiseRegions {
    /// wgpu: unfuse plain regions, keep resize prologue.
    pub const FOR_GPU: UnfuseElementwiseRegions = UnfuseElementwiseRegions {
        unfuse_prologue: false,
        expand_unimplemented: None,
    };
    /// CPU: decompose every region (no native region executor).
    pub const FOR_CPU: UnfuseElementwiseRegions = UnfuseElementwiseRegions {
        unfuse_prologue: true,
        expand_unimplemented: None,
    };
}

impl Pass for UnfuseElementwiseRegions {
    // Lifted from the scan `run` already performs: without these kinds
    // the pass rebuilds the graph node-for-node and returns it unchanged.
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
                prologue,
                prologue_input,
            } = &node.op
            {
                // Under the expansion form the judgement is the whole policy: exactly
                // the regions the kernel in force cannot run are decomposed and every
                // other one is copied through, prologue regions the contour keeps on
                // the kernel included. Otherwise the prologue field decides, as before.
                let decompose = match self.expand_unimplemented {
                    Some(subs) => {
                        !mahbot_rlx_ir::region_encode::activation_subs_cover_chain(subs, chain)
                    }
                    None => *prologue == RegionPrologue::None || self.unfuse_prologue,
                };
                if !decompose {
                    rw.copy_node(node);
                    continue;
                }
                let mut region_inputs: Vec<NodeId> =
                    node.inputs.iter().map(|id| rw.map(*id)).collect();
                if *prologue == RegionPrologue::ResizeNearest2x {
                    // The resize reads the region input `prologue_input` names — that is the
                    // operand `elementwise_region.wgsl`'s `region_resolve_row` sends to the
                    // prologue row — so the step must not be materialised on the first input,
                    // which would compute the chain from the wrong tensor.
                    let resize_src = *prologue_input as usize;
                    assert!(
                        resize_src < region_inputs.len(),
                        "ElementwiseRegion {}: prologue_input {} names no input of the {} it \
                         has, so the resize prologue's operand cannot be reproduced",
                        node.id,
                        resize_src,
                        region_inputs.len()
                    );
                    let in_shape = rw.new_graph.node(region_inputs[resize_src]).shape.clone();
                    let out_shape = if in_shape.rank() == 4 {
                        Shape::new(
                            &[
                                in_shape.dim(0).unwrap_static(),
                                in_shape.dim(1).unwrap_static(),
                                in_shape.dim(2).unwrap_static() * 2,
                                in_shape.dim(3).unwrap_static() * 2,
                            ],
                            in_shape.dtype(),
                        )
                    } else {
                        node.shape.clone()
                    };
                    region_inputs[resize_src] = rw.new_graph.add_node(
                        Op::ResizeNearest2x,
                        vec![region_inputs[resize_src]],
                        out_shape,
                    );
                }
                let mut step_ids: Vec<NodeId> = Vec::with_capacity(chain.len());
                let region_shape = node.shape.clone();
                let region_dims: Vec<_> = region_shape.dims().to_vec();
                // Per-step result dtype, indexed by step position.
                // The chain may pass through Cast steps that change the
                // dtype mid-chain; using `region_shape.dtype()` blindly
                // would mis-tag intermediate Activation/Binary/Where
                // shapes. Track the dtype propagated through each step.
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
                // Shape of an operand in the rewritten graph. Critical
                // for broadcast inputs: a region whose final shape is
                // `[8, 1]` can still have a scalar operand at some
                // step; tagging that step with region_dims would lie
                // about its element count and trip the binary/activation
                // kernels (which size their reads/writes off the IR
                // shape, not the broadcast-aware semantics the L2
                // region kernel would have used). Use the actual node
                // shape so the unfused pipeline matches what each op
                // semantically produces.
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
                            // == input shape (preserve broadcast-source
                            // shapes; do NOT promote to region_dims).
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
                            // Binary: NumPy-style broadcast of operands.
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
                        ChainStep::Compare(op, lhs, rhs) => {
                            let l = resolve(lhs);
                            let r = resolve(rhs);
                            let lhs_shape = shape_of(lhs, &region_inputs, &step_ids, &rw);
                            let rhs_shape = shape_of(rhs, &region_inputs, &step_ids, &rw);
                            let bcast = mahbot_rlx_ir::shape::broadcast(&lhs_shape, &rhs_shape)
                                .unwrap_or_else(|e| {
                                    panic!(
                                        "unfuse_elementwise_regions: cannot broadcast \
                                         {lhs_shape:?} ⊗ {rhs_shape:?} for Compare({op:?}): {e}"
                                    )
                                });
                            let dims: Vec<_> = bcast.dims().to_vec();
                            let shape = Shape::from_dims(&dims, mahbot_rlx_ir::DType::Bool);
                            (
                                rw.new_graph.add_node(Op::Compare(*op), vec![l, r], shape),
                                mahbot_rlx_ir::DType::Bool,
                            )
                        }
                        ChainStep::Where(c, x, y) => {
                            let cn = resolve(c);
                            let xn = resolve(x);
                            let yn = resolve(y);
                            let dt = dtype_of(x, &region_inputs, &step_dtypes, &rw);
                            // Where: broadcast across (cond, then, else).
                            let c_shape = shape_of(c, &region_inputs, &step_ids, &rw);
                            let x_shape = shape_of(x, &region_inputs, &step_ids, &rw);
                            let y_shape = shape_of(y, &region_inputs, &step_ids, &rw);
                            let bcast_xy = mahbot_rlx_ir::shape::broadcast(&x_shape, &y_shape)
                                .unwrap_or_else(|e| {
                                    panic!(
                                        "unfuse_elementwise_regions: cannot broadcast \
                                         then/else {x_shape:?} ⊗ {y_shape:?} for Where: {e}"
                                    )
                                });
                            let bcast = mahbot_rlx_ir::shape::broadcast(&c_shape, &bcast_xy)
                                .unwrap_or_else(|e| {
                                    panic!(
                                        "unfuse_elementwise_regions: cannot broadcast cond \
                                         {c_shape:?} ⊗ {bcast_xy:?} for Where: {e}"
                                    )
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
                let _ = region_dtype;
                let _ = region_dims;
                // The region's "output" (= last step) replaces the original
                // ElementwiseRegion node id.
                let last = *step_ids.last().expect("chain non-empty per pass invariant");
                rw.replace(node.id, last);
                continue;
            }
            rw.copy_node(node);
        }
        rw.finish_reporting(&graph.outputs)
    }
}
