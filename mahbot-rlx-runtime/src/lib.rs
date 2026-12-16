// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! RLX Runtime — the user-facing API. A param-sharing scope shares read-only weights between the executables compiled inside it.

pub fn set_param_sharing_scope(label: &str) {
    #[cfg(feature = "gpu")]
    mahbot_rlx_wgpu::buffer::set_param_sharing_scope(label);
    #[cfg(feature = "cpu")]
    if cpu_sharing() {
        mahbot_rlx_cpu::shared_params::set_scope(Some(label.to_string()));
    }
    #[cfg(not(any(feature = "gpu", feature = "cpu")))]
    let _ = label;
}

#[cfg(feature = "cpu")]
fn cpu_sharing() -> bool {
    mahbot_rlx_ir::env::flag_or("RLX_CPU_SHARED_WEIGHTS", true)
}

pub fn with_param_sharing_scope<R>(label: &str, f: impl FnOnce() -> R) -> R {
    #[cfg(feature = "cpu")]
    let cpu_before = cpu_sharing().then(|| {
        let before = mahbot_rlx_cpu::shared_params::scope();
        mahbot_rlx_cpu::shared_params::set_scope(Some(label.to_string()));
        before
    });
    let out = {
        let _ = label;
        f()
    };
    #[cfg(feature = "cpu")]
    if let Some(before) = cpu_before {
        mahbot_rlx_cpu::shared_params::set_scope(before);
    }
    out
}

pub mod aot_cache;
pub mod backend;
pub mod binding_limit;
pub mod capabilities;
pub mod compiled;
pub mod cost;
mod cpu_low_precision;
mod deferred;
pub mod device_bench;
pub mod device_ext;
pub mod device_parse;
pub mod device_policy;
pub mod graph_devices;
pub mod io_check;
pub mod onnx_active;
pub mod options;
pub mod precision;
pub mod precompile;
pub mod registry;
pub mod session;
pub mod stages;
pub mod try_compile;

pub use mahbot_rlx_ir::perfetto;

pub use aot_cache::{AotCache, AotCacheError};
pub use backend::{Backend, ExecutableGraph, compile_hir, compile_module};
pub use binding_limit::{
    binding_arena_bytes, binding_largest_tensor_bytes, device_binding_limit, device_stripe_reserve,
    planned_graph_bytes,
};
pub use capabilities::ExecutableCapabilities;
pub use compiled::CompiledGraph;
pub use cost::fastest_device_for;
pub use device_bench::{DeviceBenchResult, benchmark_devices, warm_all};
pub use device_ext::{
    available_devices, devices_for, dispatch_report_for_device,
    dispatch_report_for_device_with_options, fastest_device, feature_compiled,
    first_unsupported_op, first_unsupported_op_with_options, is_available,
    legalize_graph_for_device, legalize_graph_for_device_with_options,
    legalize_graph_for_device_with_report, supports, supports_graph, supports_graph_with_options,
    supports_run_slots,
};
pub use device_parse::{ParseDeviceError, device_label, parse_device, parse_device_list};
pub use device_policy::{
    DeviceCandidate, DeviceFallbackError, DevicePickStrategy, DevicePolicy, advisory_capabilities,
    device_chain_from_env, device_chain_from_env_key, device_from_env, device_from_env_key,
    device_report, devices_for_with_policy, resolve_device, resolve_device_chain,
    run_with_fallback,
};
pub use graph_devices::{GraphDevices, graph_param_names};
pub use io_check::{IoError, TensorInfo};
pub use mahbot_rlx_compile::CapacityRefusal;
/// Native low-precision GEMM config for [`CompileOptions::scaled_quant`].
pub use mahbot_rlx_compile::scaled_quant_insert::ScaledQuantConfig;
pub use mahbot_rlx_driver::{Buffer, BufferHandle, CommandStream, Device, DeviceArena, SyncStream};
pub use options::{CompileOptions, HalfCasts};
pub use precision::Precision;
pub use registry::{BackendFactory, backend_for, register_backend, registered_devices};
pub use try_compile::CompileError;

#[cfg(feature = "cpu")]
pub use mahbot_rlx_cpu::moe_residency::MoeResidencyStats;
#[cfg(not(feature = "cpu"))]
#[derive(Debug, Clone, Default)]
pub struct MoeResidencyStats;
#[cfg(feature = "cpu")]
pub use mahbot_rlx_cpu::moe_topk_capture::MoeTopkCapture;

/// Worker width the CPU backend's pool actually runs with.
#[cfg(feature = "cpu")]
#[inline]
pub fn cpu_pool_width() -> usize {
    mahbot_rlx_cpu::pool::num_threads()
}

pub use mahbot_rlx_ir::env::{self, RlxEnv, RuntimeOverrides};
pub use session::Session;
pub use stages::{
    compile_graph_stages, compile_graph_stages_for_backend, compile_hir_stages,
    compile_module_stages, fusion_target_for, maybe_log_fusion, options_with_supported_ops,
    pipeline_for,
};

pub use mahbot_rlx_ir::{AsyncCopy, BarrierToken, DoubleBuffer, SyncCopy};
pub use mahbot_rlx_ir::{CacheBuster, Tick, time_ns};

pub use mahbot_rlx_compile::FusionOptions;
pub use mahbot_rlx_compile::{OpKind, PrecisionPolicy};
pub use mahbot_rlx_compile::{PipelineInspect, inspect_pipeline};
pub use mahbot_rlx_ir::{
    inspect_graph, inspect_hir, inspect_hir_stats, inspect_lir, inspect_mir, inspect_mir_stats,
};

pub use mahbot_rlx_compile::emulate_format;
pub use mahbot_rlx_ir::logical_kernel::{KernelDispatchConfig, KernelDispatchPolicy};
pub use mahbot_rlx_ir::op;
pub use mahbot_rlx_ir::{
    BindingManifest, CompilationMode, DType, Graph, HirExtensionFn, IoBindingEntry, ModelComponent,
    ModelPhase, ModelVariant, Node, NodeId, Op, RngBackend, RngOptions, Shape, WeightBlock,
    apply_hir_extensions, register_hir_extension, registered_hir_extensions,
};
/// Number formats for [`CompileOptions::number_format`].
pub use mahbot_rlx_ir::{FloatFormat, FormatScaling, NumberFormat};

pub fn set_gpu_fast_math(on: bool) {
    #[cfg(feature = "gpu")]
    mahbot_rlx_wgpu::set_fast_math(on);
    #[cfg(not(feature = "gpu"))]
    let _ = on;
}

pub const HAS_GPU_BACKEND: bool = cfg!(feature = "gpu");
