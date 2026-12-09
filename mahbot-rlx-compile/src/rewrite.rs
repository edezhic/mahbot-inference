// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Auto-rewriter — decompose unsupported ops into primitives the backend claims.
//!
//! When [`legalize_for_backend`] fails, this module applies structural lowers
//! and fused-op unfuse passes until the graph legalizes or no progress is made.

use std::collections::{HashMap, HashSet};

use mahbot_rlx_fusion::control_flow::{LowerControlFlow, LowerScan};
use mahbot_rlx_fusion::fusion::UnfuseElementwiseRegions;
use mahbot_rlx_fusion::lower_attention::LowerAttention;
use mahbot_rlx_fusion::lower_axial_rope2d::LowerAxialRope2d;
use mahbot_rlx_fusion::lower_conv_im2col::LowerConvIm2col;
use mahbot_rlx_fusion::lower_conv_transpose2d::LowerConvTranspose2d;
use mahbot_rlx_fusion::lower_cumulative::LowerCumulative;
use mahbot_rlx_fusion::lower_dot_general::LowerDotGeneral;
use mahbot_rlx_fusion::lower_dynamic_update_slice::LowerDynamicUpdateSlice;
use mahbot_rlx_fusion::lower_fma::LowerFma;
use mahbot_rlx_fusion::lower_histogram::LowerHistogram;
use mahbot_rlx_fusion::lower_kv_append::LowerKvAppend;
use mahbot_rlx_fusion::lower_logical_kernels;
use mahbot_rlx_fusion::lower_pad::LowerPad;
use mahbot_rlx_fusion::lower_pocketfft::LowerPocketFft;
use mahbot_rlx_fusion::lower_reduce_axes::LowerNonLastAxisReduce;
use mahbot_rlx_fusion::lower_roll::LowerRoll;
use mahbot_rlx_fusion::lower_scatter_add::LowerScatterAddAxis;
use mahbot_rlx_fusion::lower_slice::LowerSlice;
use mahbot_rlx_fusion::lower_softmax::LowerSoftmaxAxis;
use mahbot_rlx_fusion::lower_structural::LowerStructural;
use mahbot_rlx_fusion::lower_vae_ops::{
    LowerBatchNormInference, LowerGroupNorm, LowerResizeNearest2x,
};
use mahbot_rlx_fusion::pass::Pass;
use mahbot_rlx_fusion::unfuse::unfuse_fused_ops;
use mahbot_rlx_ir::logical_kernel::{KernelDispatchConfig, KernelDispatchPolicy};
use mahbot_rlx_ir::{Graph, LowerContext, Node, NodeId, Op, OpKind, lookup_op};

use crate::legalize::legalize_for_backend;

// Kinds that trigger the `unfuse` pass (which holds their decomposition arm).
// Not all are "fused" — `AxialRope2d` is a plain op
// whose decomposition lives in `unfuse` and would otherwise never fire on a
// backend that lacks a native kernel (the op would hard-fail at legalization).
//
// The membership itself lives in `mahbot_rlx_ir::capability` as `OpCaps::FUSED`, so a
// new composite op is classified once, next to every other categorisation,
// rather than in a list here that nobody thinks to update.
fn needs_unfuse(kinds: &HashSet<OpKind>) -> bool {
    kinds.iter().any(|k| k.has(mahbot_rlx_ir::OpCaps::FUSED))
}

fn unsupported_kinds(graph: &Graph, supported: &[OpKind]) -> HashSet<OpKind> {
    legalize_for_backend(graph, supported)
        .err()
        .map(|bad| bad.into_iter().map(|(_, k)| k).collect())
        .unwrap_or_default()
}

/// Run `pass` over `graph` in place, recording whether it *actually* rewrote
/// anything.
///
/// The decomposition loop below dispatches a lowering whenever the offending
/// `OpKind` is present, but presence does not guarantee progress: a pass can
/// decline every node it sees (wrong dtype, unsupported configuration, an
/// already-lowered form). Reporting `changed` from the dispatch decision
/// rather than the outcome meant such a case spun the loop to its 16-round
/// cap before giving up. [`Pass::run_with_status`] answers the real question,
/// so the loop now terminates on the first round that makes no progress —
/// same final graph, same legalization error, without the wasted rounds.
fn apply(graph: &mut Graph, changed: &mut bool, pass: &dyn Pass) {
    let taken = std::mem::replace(graph, Graph::new(""));
    // Fingerprint-based detection is worth its cost here specifically: a
    // spurious `changed` keeps this loop rebuilding the whole graph for up to
    // 16 rounds, which dwarfs two hashes.
    let result = pass.run_detecting_change(taken);
    *graph = result.graph;
    *changed |= result.ir_changed.changed();
}

/// [`apply`] for the lowerings that are plain functions rather than [`Pass`]
/// implementations.
fn apply_fn(graph: &mut Graph, changed: &mut bool, lower: impl FnOnce(Graph) -> Graph) {
    let taken = std::mem::replace(graph, Graph::new(""));
    let before = taken.fingerprint();
    let out = lower(taken);
    *changed |= out.fingerprint() != before;
    *graph = out;
}

/// Copy a node into `out`, preserving its debug `name` and `origin`.
fn copy_node(out: &mut Graph, node: &Node, inputs: Vec<NodeId>) -> NodeId {
    let id = out.add_node(node.op.clone(), inputs, node.shape.clone());
    let n = out.node_mut(id);
    n.name = node.name.clone();
    n.origin = node.origin.clone();
    id
}

/// Decompose registered custom ops that provide an
/// [`OpExtension::lower`](mahbot_rlx_ir::OpExtension::lower) rule into primitive
/// subgraphs.
///
/// This is the middle extensibility tier for [`Op::Custom`]: an op with **no**
/// `lower` override stays opaque and is executed by its per-backend kernel (see
/// `mahbot-rlx-cpu/src/op_registry.rs`); an op **with** a `lower` override becomes
/// primitives here, so it fuses and runs on **every** backend with no kernel and
/// no edit to the closed core `Op` enum. Registering `lower` is opt-in — an op
/// that ships a hand-tuned native kernel simply doesn't implement it.
///
/// Rebuilds the graph node-by-node (the standard `HashMap<NodeId, NodeId>`
/// remap); a no-op when the graph contains no custom ops. Runs early in the
/// backend rewrite so the decomposition is visible to fusion.
pub fn lower_custom_ops(graph: Graph) -> Graph {
    if !graph
        .nodes()
        .iter()
        .any(|n| matches!(n.op, Op::Custom { .. }))
    {
        return graph;
    }
    let mut out = Graph::new(&graph.name);
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    for node in graph.nodes() {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = match &node.op {
            Op::Custom { name, .. } => {
                // `lower` emits the decomposition directly into `out` against the
                // already-remapped inputs and returns its output node. `None`
                // (the trait default, or a decline) keeps the op opaque.
                let lowered = lookup_op(name).and_then(|ext| {
                    let mut ctx = LowerContext {
                        inputs: &new_inputs,
                        out: &mut out,
                    };
                    ext.lower(node, &mut ctx)
                });
                match lowered {
                    Some(id) => id,
                    None => copy_node(&mut out, node, new_inputs),
                }
            }
            _ => copy_node(&mut out, node, new_inputs),
        };
        id_map.insert(node.id, new_id);
    }
    out.set_outputs(graph.outputs.iter().map(|o| id_map[o]).collect());
    out
}

/// Rewrite `graph` toward `supported` op kinds. Idempotent when already legal.
pub fn rewrite_for_backend(graph: Graph, supported: &[OpKind]) -> Graph {
    rewrite_for_backend_with_config(graph, supported, KernelDispatchConfig::default())
}

/// Like [`rewrite_for_backend`] but applies logical-kernel common lowers first.
pub fn rewrite_for_backend_with_dispatch(
    graph: Graph,
    supported: &[OpKind],
    dispatch: KernelDispatchPolicy,
) -> Graph {
    rewrite_for_backend_with_config(graph, supported, KernelDispatchConfig::new(dispatch))
}

/// Full dispatch control (policy + per-`OpKind` overrides).
pub fn rewrite_for_backend_with_config(
    mut graph: Graph,
    supported: &[OpKind],
    config: KernelDispatchConfig,
) -> Graph {
    graph = lower_logical_kernels(graph, supported, config);

    // Decompose registered custom ops that opt into a `lower` rule, on EVERY
    // backend (including empty-supported codegen targets below) — a no-op unless
    // the graph carries such an op. Runs before the `supported.is_empty()`
    // early-out so decomposition reaches the standalone/codegen paths too.
    graph = lower_custom_ops(graph);

    // Normalize `Op::ScatterAdd` to the axis-0, f32-index form every backend
    // kernel actually implements. This must run before the `supported`
    // early-outs: every backend *claims* `OpKind::ScatterAdd`, so the op never
    // appears in `bad` and the legalization loop below would never see it —
    // a graph with `axis: 2` would reach a kernel that scatters along axis 0
    // and silently produce the wrong tensor. Self-gating: one scan, and the
    // canonical case returns the graph untouched.
    graph = LowerScatterAddAxis.run(graph);

    // Same reasoning for Softmax: every backend claims it, so legalization
    // never fires, and every backend's kernel reduces contiguous runs — which
    // is the innermost axis and nothing else. Asked for any other axis the
    // kernel groups the wrong elements and returns a plausible tensor with no
    // error. Self-gating on the canonical form.
    graph = LowerSoftmaxAxis.run(graph);

    // Shape-driven, not capability-driven, so it runs BEFORE the early return
    // that fires when a backend supports everything: a `KvAppend` whose output
    // cannot alias the cache (anything before `axis` with extent > 1, i.e.
    // batch > 1) must go back to narrow + concat even on a backend with the
    // native row write, because the aliased prefix of a strided buffer is a
    // different tensor. Batch-1 decode is untouched — which is exactly why this
    // needs a shape guard rather than a capability one.
    graph = LowerKvAppend::NON_ALIASABLE.run(graph);

    if supported.is_empty() {
        return graph;
    }

    for _ in 0..16 {
        if legalize_for_backend(&graph, supported).is_ok() {
            return graph;
        }
        let bad = unsupported_kinds(&graph, supported);
        if bad.is_empty() {
            break;
        }

        let mut changed = false;

        if bad.contains(&OpKind::GroupNorm) {
            apply(&mut graph, &mut changed, &LowerGroupNorm);
        }
        if bad.contains(&OpKind::Attention) {
            // A backend without an attention kernel: matmul / softmax /
            // elementwise, matching the CPU kernel's masks and GQA.
            apply(&mut graph, &mut changed, &LowerAttention);
        }
        if bad.contains(&OpKind::BatchNormInference) {
            apply(&mut graph, &mut changed, &LowerBatchNormInference);
        }
        if bad.contains(&OpKind::ResizeNearest2x) {
            apply(&mut graph, &mut changed, &LowerResizeNearest2x);
        }
        if bad.contains(&OpKind::ConvTranspose2d) {
            // A backend that rejects the op outright would lose the whole
            // Real-CUGAN family (four transposed convolutions per model), so the
            // lowering is what keeps it runnable.
            apply(&mut graph, &mut changed, &LowerConvTranspose2d);
        }
        if bad.contains(&OpKind::Conv)
            && supported.contains(&OpKind::Im2Col)
            && supported.contains(&OpKind::MatMul)
        {
            // A GEMM engine with no convolution kernel: a convolution there is
            // im2col → matmul (depthwise: im2col → multiply → sum). Runs after
            // `LowerConvTranspose2d`, which emits `Conv`, so transposed
            // convolutions are covered too.
            apply(&mut graph, &mut changed, &LowerConvIm2col);
        }
        if bad.contains(&OpKind::Pad) {
            // A backend that does not claim `OpKind::Pad` lowers pad to
            // full/narrow/reverse/expand/concat here.
            apply(&mut graph, &mut changed, &LowerPad);
        }
        if bad.contains(&OpKind::Slice) {
            // Non-native backends lower strided slice to narrow/reverse/gather.
            apply(&mut graph, &mut changed, &LowerSlice);
        }
        if bad.contains(&OpKind::KvAppend) {
            // CPU and wgpu claim `OpKind::KvAppend` and keep the O(1)
            // single-row write; a backend that does not claim it gets
            // narrow + concat here.
            //
            // Without this the op would be unusable by a portable model, so
            // model crates would stay on `Concat` everywhere — including the
            // devices that have the fast path. Carbon-500M decode spent 36.9% of
            // its GPU time in exactly that concat, as much as every matmul
            // combined.
            apply(&mut graph, &mut changed, &LowerKvAppend::ALL);
        }
        if bad.contains(&OpKind::DynamicUpdateSlice) {
            // CPU writes the rows in place; wgpu gets a `ScatterNd` (a copy of
            // the operand) that yields the same tensor.
            apply(&mut graph, &mut changed, &LowerDynamicUpdateSlice);
        }
        if bad.contains(&OpKind::Roll) {
            // No backend claims `OpKind::Roll`, so this always fires when a
            // graph contains one: cyclic shift becomes narrow + concat.
            apply(&mut graph, &mut changed, &LowerRoll);
        }
        if bad.contains(&OpKind::AxialRope2d) {
            // Non-native backends lower SAM2 axial 2-D RoPE to a constant-table
            // `gather` + `mul`/`add` (bit-exact vs the CPU kernel).
            apply(&mut graph, &mut changed, &LowerAxialRope2d);
        }
        if bad.contains(&OpKind::Clamp)
            || bad.contains(&OpKind::Tile)
            || bad.contains(&OpKind::Trilu)
        {
            // Clamp/Tile/Trilu decompose to max/min, concat, mul-by-mask.
            apply(&mut graph, &mut changed, &LowerStructural);
        }
        if bad.contains(&OpKind::CumProd) || bad.contains(&OpKind::CumMax) {
            // CumProd/CumMax decompose to a masked reduce over an inserted
            // query axis (CPU claims them natively).
            apply(&mut graph, &mut changed, &LowerCumulative);
        }
        if bad.contains(&OpKind::Histogram) {
            // Only CPU claims Histogram natively; everywhere else it decomposes
            // to Compare + mul + Reduce::Sum + Concat.
            apply(&mut graph, &mut changed, &LowerHistogram);
        }
        if bad.contains(&OpKind::DotGeneral) {
            apply(&mut graph, &mut changed, &LowerDotGeneral);
        }
        if bad.contains(&OpKind::FftPocketFft) {
            // A backend without the pocketfft row kernel (all but CPU) replays
            // its passes as elementwise ops — the same bits wherever
            // `Binary`/`Fma` round as IEEE does (wgpu: measured).
            apply(&mut graph, &mut changed, &LowerPocketFft);
        }
        if bad.contains(&OpKind::Fma) {
            // Backends without a native single-rounding FMA fall back to
            // mul+add (two roundings — loses the compensated-arithmetic benefit).
            apply(&mut graph, &mut changed, &LowerFma);
        }
        if bad.contains(&OpKind::If) || bad.contains(&OpKind::While) {
            apply(&mut graph, &mut changed, &LowerControlFlow);
        }
        if bad.contains(&OpKind::Scan) {
            // A backend without a native scan gets Op::Scan unrolled into
            // inlined body replicas. A backend that lists `Scan` in its
            // supported set keeps it and host-fallbacks.
            apply(&mut graph, &mut changed, &LowerScan);
        }
        if bad.contains(&OpKind::ElementwiseRegion) {
            apply(&mut graph, &mut changed, &UnfuseElementwiseRegions::FOR_CPU);
        }
        if bad.contains(&OpKind::Reduce)
            || graph.nodes().iter().any(|n| {
                matches!(&n.op, Op::Reduce { axes, .. } if {
                    let rank = graph.shape(n.inputs[0]).rank();
                    axes.len() > 1 || (rank > 0 && axes.as_slice() != [rank - 1])
                })
            })
        {
            apply(&mut graph, &mut changed, &LowerNonLastAxisReduce);
        }
        if needs_unfuse(&bad) {
            apply_fn(&mut graph, &mut changed, unfuse_fused_ops);
        }
        if bad.contains(&OpKind::GatedDeltaNet) {
            // `unfuse_fused_ops` keeps GDN fused (the unrolled scan is ~32×
            // slower where a kernel exists); a device with no kernel needs the
            // expansion regardless.
            apply_fn(
                &mut graph,
                &mut changed,
                mahbot_rlx_fusion::unfuse::unfuse_gated_delta_net_always,
            );
        }

        if !changed {
            break;
        }
    }
    graph
}

/// Legalize, rewriting unsupported ops first when possible.
pub fn legalize_or_rewrite_for_backend(
    graph: Graph,
    supported: &[OpKind],
) -> Result<Graph, Vec<(mahbot_rlx_ir::NodeId, OpKind)>> {
    legalize_or_rewrite_for_backend_with_config(graph, supported, KernelDispatchConfig::default())
}

/// Legalize with explicit logical-kernel dispatch policy.
pub fn legalize_or_rewrite_for_backend_with_dispatch(
    graph: Graph,
    supported: &[OpKind],
    dispatch: KernelDispatchPolicy,
) -> Result<Graph, Vec<(mahbot_rlx_ir::NodeId, OpKind)>> {
    legalize_or_rewrite_for_backend_with_config(
        graph,
        supported,
        KernelDispatchConfig::new(dispatch),
    )
}

/// Legalize with full [`KernelDispatchConfig`].
pub fn legalize_or_rewrite_for_backend_with_config(
    graph: Graph,
    supported: &[OpKind],
    config: KernelDispatchConfig,
) -> Result<Graph, Vec<(mahbot_rlx_ir::NodeId, OpKind)>> {
    if supported.is_empty() {
        return Ok(graph);
    }
    let graph = rewrite_for_backend_with_config(graph, supported, config);
    legalize_for_backend(&graph, supported).map(|()| graph)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::infer::GraphExt;
    use mahbot_rlx_ir::*;

    #[test]
    fn lower_custom_op_decomposes_to_primitives_for_restricted_backend() {
        use mahbot_rlx_ir::op::BinaryOp;
        use mahbot_rlx_ir::{LowerContext, Node, NodeId, OpExtension, register_op};
        use std::sync::Arc;

        // A downstream-style custom op that opts into decomposition: `y = x + x`.
        struct DoubleOp;
        impl OpExtension for DoubleOp {
            fn name(&self) -> &str {
                "test_double_lower"
            }
            fn num_inputs(&self) -> usize {
                1
            }
            fn infer_shape(&self, inputs: &[&Shape], _: &[u8]) -> Shape {
                inputs[0].clone()
            }
            fn lower(&self, _node: &Node, ctx: &mut LowerContext) -> Option<NodeId> {
                let x = ctx.inputs[0];
                let shape = ctx.out.node(x).shape.clone();
                Some(
                    ctx.out
                        .add_node(Op::Binary(BinaryOp::Add), vec![x, x], shape),
                )
            }
        }
        register_op(Arc::new(DoubleOp));

        let f = DType::F32;
        let mut g = Graph::new("cust");
        let x = g.input("x", Shape::new(&[4], f));
        let y = g.custom_op("test_double_lower", vec![], vec![x]);
        g.set_outputs(vec![y]);

        // A restricted backend that does NOT claim `Custom` — before lowering the
        // graph is illegal for it; after, it decomposes to Input + Binary.
        let prims = &[OpKind::Input, OpKind::Binary];
        assert!(legalize_for_backend(&g, prims).is_err());

        let lowered = rewrite_for_backend(g, prims);
        assert!(
            legalize_for_backend(&lowered, prims).is_ok(),
            "custom op should legalize after lowering"
        );
        assert!(
            !lowered
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::Custom { .. })),
            "the Op::Custom node must be gone"
        );
        assert!(
            lowered
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::Binary(BinaryOp::Add))),
            "expected the decomposed Add primitive"
        );
    }

    #[test]
    fn unfuses_fused_matmul_for_minimal_cpu_set() {
        let f = DType::F32;
        let mut g = Graph::new("fused");
        let x = g.input("x", Shape::new(&[2, 8], f));
        let w = g.param("w", Shape::new(&[8, 4], f));
        let b = g.param("b", Shape::new(&[4], f));
        let out = g.fused_matmul_bias_act(x, w, b, None, Shape::new(&[2, 4], f));
        g.set_outputs(vec![out]);

        let supported = &[
            OpKind::Input,
            OpKind::Param,
            OpKind::MatMul,
            OpKind::Binary,
            OpKind::Expand,
            OpKind::Activation,
        ];
        assert!(legalize_for_backend(&g, supported).is_err());

        let rewritten = rewrite_for_backend(g, supported);
        assert!(legalize_for_backend(&rewritten, supported).is_ok());
        assert!(rewritten.nodes().iter().any(|n| matches!(n.op, Op::MatMul)));
        assert!(
            rewritten
                .nodes()
                .iter()
                .all(|n| !matches!(n.op, Op::FusedMatMulBiasAct { .. }))
        );
    }

    #[test]
    fn rewrite_lowers_group_norm_for_minimal_set() {
        let f = DType::F32;
        let mut g = Graph::new("gn");
        let x = g.input("x", Shape::new(&[1, 4, 2, 2], f));
        let gamma = g.param("g", Shape::new(&[4], f));
        let beta = g.param("b", Shape::new(&[4], f));
        let out = g.add_node(
            Op::GroupNorm {
                num_groups: 2,
                eps: 1e-6,
            },
            vec![x, gamma, beta],
            Shape::new(&[1, 4, 2, 2], f),
        );
        g.set_outputs(vec![out]);

        let supported = &[
            OpKind::Input,
            OpKind::Param,
            OpKind::Constant,
            OpKind::Reshape,
            OpKind::Reduce,
            OpKind::Binary,
            OpKind::Expand,
            OpKind::Activation,
            OpKind::Concat,
        ];
        let rewritten = rewrite_for_backend(g, supported);
        assert!(legalize_for_backend(&rewritten, supported).is_ok());
        assert!(
            !rewritten
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::GroupNorm { .. }))
        );
    }

    #[test]
    fn legalize_or_rewrite_returns_graph_on_success() {
        let g = {
            let f = DType::F32;
            let mut g = Graph::new("ok");
            let x = g.input("x", Shape::new(&[2], f));
            let y = g.input("y", Shape::new(&[2], f));
            let s = g.add(x, y);
            g.set_outputs(vec![s]);
            g
        };
        let supported = &[OpKind::Input, OpKind::Binary];
        let out = legalize_or_rewrite_for_backend(g, supported).expect("legal");
        assert_eq!(out.len(), 3);
    }
}
