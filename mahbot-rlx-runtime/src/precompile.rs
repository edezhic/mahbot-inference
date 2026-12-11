// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Graph cleanup before the fusion/backend pipeline: custom-op lowering, param specialization, simplify, DCE, constant folding — in that order.

use crate::CompileOptions;
use mahbot_rlx_fusion::Pass as _;
use mahbot_rlx_ir::Graph;

/// Param specialization, algebraic simplify, DCE, and constant folding.
pub fn precompile_cleanup(graph: Graph, options: &CompileOptions) -> Graph {
    let mut graph = mahbot_rlx_compile::lower_custom_ops(graph);
    if options
        .param_bindings
        .as_ref()
        .is_some_and(|b| !b.is_empty())
    {
        let bindings = options.param_bindings.as_ref().unwrap();
        graph = mahbot_rlx_compile::specialize_params(&graph, bindings);
    }
    post_specialize_cleanup(graph, options)
}

/// DCE / fold after fusion — skips param specialization (already applied pre-fusion).
pub fn post_fusion_cleanup(graph: Graph, options: &CompileOptions) -> Graph {
    post_specialize_cleanup(graph, options)
}

fn post_specialize_cleanup(graph: Graph, options: &CompileOptions) -> Graph {
    let graph = if options.simplify_transposes {
        mahbot_rlx_compile::SimplifyTransposes.run(graph)
    } else {
        graph
    };
    let mut graph = mahbot_rlx_compile::AlgebraicSimplify.run(graph);
    if options.constant_folding
        && mahbot_rlx_ir::env::var("RLX_DISABLE_SCCP").as_deref() != Some("1")
    {
        graph = mahbot_rlx_compile::sccp::SCCPPass.run(graph);
    }
    if mahbot_rlx_ir::env::var("RLX_DISABLE_CSE").as_deref() != Some("1") {
        graph = mahbot_rlx_compile::CommonSubexpressionElimination.run(graph);
    }
    if options.dce {
        graph = mahbot_rlx_compile::DeadCodeElimination.run(graph);
    }
    if options.constant_folding {
        graph = mahbot_rlx_compile::ConstantFolding.run(graph);
    }
    graph
}
