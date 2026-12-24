// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use mahbot_rlx_ir::Graph;

use super::*;

mod lower;

impl WgpuExecutable {
    pub fn compile(graph: Graph) -> Self {
        Self::compile_with_gemm_coop(
            graph,
            !mahbot_rlx_ir::env::flag("RLX_WGPU_GEMM_COOP_DISABLE"),
        )
    }

    pub fn compile_with_gemm_coop(graph: Graph, gemm_coop: bool) -> Self {
        lower::compile_with_gemm_coop(graph, gemm_coop)
    }
}
