// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use mahbot_rlx_ir::Graph;
use mahbot_rlx_ir::dynamic::has_dynamic_dims;
use mahbot_rlx_ir::shape::DimBinding;

use super::*;

mod lower;

impl WgpuExecutable {
    /// Compile against an explicit `DimBinding`. Symbols not in the binding stay dynamic — and then
    /// `compile` will panic with the usual diagnostic.
    pub fn compile_with_bindings(graph: Graph, bindings: &DimBinding) -> Self {
        if bindings.is_empty() {
            return Self::compile(graph);
        }
        let mut fresh = Graph::new(&graph.name);
        for node in graph.nodes() {
            let bound = node.shape.bind(bindings);
            fresh.add_node(node.op.clone(), node.inputs.clone(), bound);
        }
        fresh.set_outputs(graph.outputs.clone());
        Self::compile(fresh)
    }

    pub fn compile(graph: Graph) -> Self {
        Self::compile_rng(graph, mahbot_rlx_ir::RngOptions::default())
    }

    pub fn compile_rng(graph: Graph, rng: mahbot_rlx_ir::RngOptions) -> Self {
        Self::compile_rng_with_gemm_coop(
            graph,
            rng,
            !mahbot_rlx_ir::env::flag("RLX_WGPU_GEMM_COOP_DISABLE"),
        )
    }

    pub fn compile_rng_with_gemm_coop(
        graph: Graph,
        rng: mahbot_rlx_ir::RngOptions,
        gemm_coop: bool,
    ) -> Self {
        use mahbot_rlx_fusion::Pass as _;
        let graph = mahbot_rlx_fusion::LowerIf.run(graph);
        let rng = std::sync::Arc::new(std::sync::RwLock::new(rng));
        if has_dynamic_dims(&graph) {
            return Self::deferred(graph, rng, gemm_coop);
        }
        Self::compile_static_inner(graph, rng, gemm_coop)
    }

    pub(crate) fn compile_static_inner(
        graph: Graph,
        rng: std::sync::Arc<std::sync::RwLock<mahbot_rlx_ir::RngOptions>>,
        gemm_coop: bool,
    ) -> Self {
        lower::compile_static_inner(graph, rng, gemm_coop)
    }
}
