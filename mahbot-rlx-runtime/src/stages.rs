// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared HIR → MIR → LIR compile stages for runtime backends.

use mahbot_rlx_compile::{CompilePipeline, CompileResult, FusionTarget};
use mahbot_rlx_driver::Device;
use mahbot_rlx_fusion::FusionReport;
use mahbot_rlx_ir::Graph;
use mahbot_rlx_ir::GraphModule;
use mahbot_rlx_ir::OpKind;
use mahbot_rlx_ir::hir::HirModule;
use mahbot_rlx_ir::lir::LirModule;

use crate::CompileOptions;

/// Map a runtime [`Device`] to the fusion pass pipeline target.
pub fn fusion_target_for(device: Device) -> FusionTarget {
    match device {
        Device::Cpu => FusionTarget::Cpu,
        Device::Gpu => FusionTarget::Wgpu,
    }
}

pub fn region_kernel_activation_subs_for(device: Device) -> Option<&'static [u32]> {
    match device {
        Device::Gpu => Some(mahbot_rlx_ir::region_encode::WGSL_REGION_KERNEL_ACTIVATION_SUBS),
        _ => None,
    }
}

/// Build a [`CompilePipeline`] from session/device options.
pub fn pipeline_for(device: Device, options: &CompileOptions) -> CompilePipeline {
    let target = options
        .fusion_target
        .unwrap_or_else(|| fusion_target_for(device));
    let mut opts = options.fusion_opts.merge_env();
    if !opts.keep_elementwise_regions {
        if matches!(target, FusionTarget::Cpu | FusionTarget::Wgpu)
            && !opts.unfuse_elementwise_regions
        {
            opts.unfuse_elementwise_regions = true;
        }
    }
    let mut pipe = CompilePipeline::new(target);
    pipe.opts = opts;
    pipe.opts = pipe.opts.apply_native_fk_defaults(target);
    pipe.opts.region_kernel_activation_subs = region_kernel_activation_subs_for(device);
    pipe.opts.fusion_limits =
        mahbot_rlx_compile::fusion_pipeline::resolve_fusion_limits(target, &pipe.opts);
    pipe.arena_alignment = options.arena_alignment;
    pipe.assert_fusion_clean = options.assert_fusion_clean;
    pipe.backend_label = Some(device.as_arg());
    if let Some(ops) = options.supported_ops {
        pipe.supported_ops = Some(ops);
    } else if let Some(backend) = crate::registry::backend_for(device) {
        let ops = backend.supported_ops();
        if !ops.is_empty() {
            pipe.supported_ops = Some(ops);
        }
    }
    pipe.kernel_dispatch = options.kernel_dispatch;
    pipe.lint_numerics = options.lint_numerics;
    pipe.fusion_report = options.fusion_report;
    pipe.no_io_peaks_output = options.no_io_peaks_output;
    pipe.opts.disable_conv_bias_act_fusion = options.disable_conv_bias_act_fusion;
    pipe.opts.no_io_peaks_output = options.no_io_peaks_output;
    pipe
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
    let pipe = pipeline_for(device, options);
    maybe_specialize(pipe.compile_graph(graph), &pipe, options)
}

fn maybe_specialize(
    result: CompileResult,
    pipe: &CompilePipeline,
    options: &CompileOptions,
) -> CompileResult {
    match &options.dim_binding {
        Some(binding) => result.specialize(pipe, binding),
        None => result,
    }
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
    Ok(maybe_specialize(pipe.compile_graph(graph), &pipe, options))
}

/// Compile a [`GraphModule`] (HIR, MIR, or LIR stage) through the pipeline.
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
                .map(|r| maybe_specialize(r, &pipe, options))
        }
    }
}

/// Print fusion diagnostics when `RLX_FUSION_REPORT=1`.
pub fn maybe_log_fusion(report: &FusionReport) {
    if mahbot_rlx_ir::env::flag("RLX_FUSION_REPORT") {
        eprintln!("{report}");
    }
}

pub fn graph_from_lir(lir: LirModule) -> Graph {
    lir.into_graph()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_compile::FusionOptions;

    #[test]
    fn only_the_labels_that_run_the_wgsl_region_kernel_get_its_activation_set() {
        use mahbot_rlx_ir::region_encode::WGSL_REGION_KERNEL_ACTIVATION_SUBS;

        let wgsl = Some(WGSL_REGION_KERNEL_ACTIVATION_SUBS);
        let caller = CompileOptions::new().fusion_opts(FusionOptions {
            region_kernel_activation_subs: Some(&[3]),
            ..Default::default()
        });
        for (device, expected) in [(Device::Gpu, wgsl), (Device::Cpu, None)] {
            let installed = |opts: &CompileOptions| {
                pipeline_for(device, opts)
                    .opts
                    .region_kernel_activation_subs
            };
            assert_eq!(
                region_kernel_activation_subs_for(device),
                expected,
                "{device:?} either runs kernels/elementwise_region.wgsl or a kernel that \
                 keeps its present fusion decisions, and this mapping says which"
            );
            assert_eq!(
                installed(&CompileOptions::new()),
                expected,
                "the judgement a {device:?} compile runs under"
            );
            assert_eq!(
                installed(&caller),
                expected,
                "a caller-supplied set survived into a {device:?} compile, whose kernel is \
                 not the one it describes"
            );
        }
    }
}
