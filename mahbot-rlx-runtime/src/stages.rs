// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared HIR/MIR optimization stages for runtime backends.

use crate::Device;
use mahbot_rlx_compile::CompilePipeline;
use mahbot_rlx_fusion::FusionReport;
use mahbot_rlx_ir::Graph;
use mahbot_rlx_ir::GraphModule;
use mahbot_rlx_ir::OpKind;
use mahbot_rlx_ir::hir::HirModule;
use mahbot_rlx_ir::mir::MirModule;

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

/// Optimize a MIR graph and return it with its fusion diagnostics, unplanned: the backend plans
/// its own lowered graph once.
pub fn optimize_graph(
    device: Device,
    graph: Graph,
    options: &CompileOptions,
) -> (MirModule, FusionReport) {
    pipeline_for(device, options).prepare_graph(graph)
}

/// Same as [`optimize_graph`] with an explicit backend op claim.
pub fn optimize_graph_for_backend(
    device: Device,
    graph: Graph,
    options: &CompileOptions,
    supported_ops: &'static [OpKind],
) -> (MirModule, FusionReport) {
    let opts = options_with_supported_ops(options, supported_ops);
    optimize_graph(device, graph, &opts)
}

/// HIR → optimized MIR with fusion diagnostics.
pub fn optimize_hir(
    device: Device,
    hir: HirModule,
    options: &CompileOptions,
) -> Result<(MirModule, FusionReport), mahbot_rlx_ir::hir::LowerError> {
    let pipe = pipeline_for(device, options);
    let mir = CompilePipeline::lower_hir(hir)?;
    let graph = crate::precompile::precompile_cleanup(mir.into_graph(), options);
    Ok(pipe.prepare_graph(graph))
}

/// Optimize a [`GraphModule`] (HIR or MIR stage) through the pipeline.
pub fn optimize_module(
    device: Device,
    module: GraphModule,
    options: &CompileOptions,
) -> Result<(MirModule, FusionReport), mahbot_rlx_ir::hir::LowerError> {
    match module.stage() {
        mahbot_rlx_ir::GraphStage::Hir => {
            let hir = module
                .into_hir()
                .expect("GraphModule stage() / into_hir mismatch");
            optimize_hir(device, hir, options)
        }
        _ => {
            let pipe = pipeline_for(device, options);
            Ok(pipe.prepare_mir(module.into_mir()?))
        }
    }
}

/// Print fusion diagnostics when `RLX_FUSION_REPORT=1`.
pub fn maybe_log_fusion(report: &FusionReport) {
    if mahbot_rlx_ir::env::flag("RLX_FUSION_REPORT") {
        eprintln!("{report}");
    }
}
