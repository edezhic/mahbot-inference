// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared HIR → MIR → LIR compile stages for runtime backends.

use crate::Device;
use mahbot_rlx_compile::{CompilePipeline, CompileResult};
use mahbot_rlx_fusion::FusionReport;
use mahbot_rlx_ir::Graph;
use mahbot_rlx_ir::GraphModule;
use mahbot_rlx_ir::OpKind;
use mahbot_rlx_ir::hir::HirModule;

use crate::CompileOptions;

/// Build a [`CompilePipeline`] from session/device options.
pub fn pipeline_for(device: Device, options: &CompileOptions) -> CompilePipeline {
    let mut opts = options.fusion_opts.merge_env();
    // This `CompileOptions` field wins over env values merged above; other keys still merge.
    opts.disable_conv_bias_act_fusion = options.disable_conv_bias_act_fusion;
    let supported_ops = options.supported_ops.or_else(|| {
        let backend = crate::registry::backend_for(device)?;
        let ops = backend.supported_ops();
        (!ops.is_empty()).then_some(ops)
    });
    CompilePipeline {
        opts,
        arena_alignment: options.arena_alignment,
        assert_fusion_clean: options.assert_fusion_clean,
        supported_ops,
        backend_label: Some(device.as_arg()),
        fusion_report: options.fusion_report,
    }
}

/// Attach a backend op claim set for backend-aware fusion.
pub fn options_with_supported_ops(
    options: &CompileOptions,
    supported_ops: &'static [OpKind],
) -> CompileOptions {
    let mut opts = options.clone();
    opts.supported_ops = Some(supported_ops);
    opts
}

pub fn compile_graph_stages(
    device: Device,
    graph: Graph,
    options: &CompileOptions,
) -> CompileResult {
    pipeline_for(device, options).compile_graph(graph)
}

/// Same as [`compile_graph_stages`] with an explicit backend op claim.
pub fn compile_graph_stages_for_backend(
    device: Device,
    graph: Graph,
    options: &CompileOptions,
    supported_ops: &'static [OpKind],
) -> CompileResult {
    let opts = options_with_supported_ops(options, supported_ops);
    compile_graph_stages(device, graph, &opts)
}

/// HIR → LIR with fusion diagnostics.
pub fn compile_hir_stages(
    device: Device,
    hir: HirModule,
    options: &CompileOptions,
) -> Result<CompileResult, mahbot_rlx_ir::hir::LowerError> {
    let pipe = pipeline_for(device, options);
    let mir = CompilePipeline::lower_hir(hir)?;
    let graph = crate::precompile::precompile_cleanup(mir.into_graph(), options);
    Ok(pipe.compile_graph(graph))
}

/// Compile a [`GraphModule`] (HIR or MIR stage) through the pipeline.
pub fn compile_module_stages(
    device: Device,
    module: GraphModule,
    options: &CompileOptions,
) -> Result<CompileResult, mahbot_rlx_ir::hir::LowerError> {
    match module.stage() {
        mahbot_rlx_ir::GraphStage::Hir => {
            let hir = module
                .into_hir()
                .expect("GraphModule stage() / into_hir mismatch");
            compile_hir_stages(device, hir, options)
        }
        _ => {
            let pipe = pipeline_for(device, options);
            pipe.compile_module(module)
        }
    }
}

/// Print fusion diagnostics when `RLX_FUSION_REPORT=1`.
pub fn maybe_log_fusion(report: &FusionReport) {
    if mahbot_rlx_ir::env::flag("RLX_FUSION_REPORT") {
        eprintln!("{report}");
    }
}
