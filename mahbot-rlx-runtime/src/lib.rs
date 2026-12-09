// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! RLX Runtime — the user-facing API.
//!
//! Provides a unified [`Session`] that compiles and executes IR graphs
//! on the selected backend. Backend selection is via Cargo features:
//!
//! ```toml
//! [dependencies]
//! mahbot-rlx-runtime = { version = "0.3", features = ["cpu"] }   # CPU (default)
//! mahbot-rlx-runtime = { version = "0.3", features = ["gpu"] }   # GPU via wgpu
//! ```
//!
//! # Example
//! ```rust,no_run
//! use mahbot_rlx_runtime::*;
//! use mahbot_rlx_ir::*;
//!
//! // Build a graph
//! let mut g = Graph::new("example");
//! let x = g.input("x", Shape::new(&[2, 4], DType::F32));
//! let w = g.param("w", Shape::new(&[4, 3], DType::F32));
//! let b = g.param("b", Shape::new(&[3], DType::F32));
//! let mm = g.matmul(x, w, Shape::new(&[2, 3], DType::F32));
//! let out = g.binary(op::BinaryOp::Add, mm, b, Shape::new(&[2, 3], DType::F32));
//! g.set_outputs(vec![out]);
//!
//! // Compile and execute
//! let session = Session::new(Device::Cpu);
//! let mut compiled = session.compile(g);
//! compiled.set_param("w", &[1.0f32; 12]);
//! compiled.set_param("b", &[0.0f32; 3]);
//! let result = compiled.run(&[("x", &[1.0f32; 8])]);
//! ```

// Driver-layer concerns (device, arena, handle, stream, buffer) live in
// mahbot-rlx-driver; re-exported below so callers need not depend on it directly.
/// Declare which compiles belong to the same model, for backends that can share
/// parameter storage between executables.
///
/// A model that compiles several graphs (a prefill graph plus decode buckets)
/// otherwise re-uploads every weight per graph. Sharing that storage means
/// skipping the re-upload, which is only sound when the same parameter name and
/// size really is the same tensor — and nothing in a graph establishes that,
/// since parameter *content* arrives later via `set_param`. So the caller
/// declares it: pass a stable label per model (a weights path works well).
///
/// No-op unless a backend that supports sharing is compiled in. Today: `wgpu`,
/// which skips re-uploading a parameter whose bytes a previous compile for the same
/// label already placed in the process-wide shared weight buffer (see
/// `mahbot_rlx_wgpu::buffer::set_param_sharing_scope`), and the CPU, whose read-only
/// weights live on pages shared by the scope's executables
/// (`mahbot_rlx_cpu::shared_params`, `RLX_CPU_SHARED_WEIGHTS=0` keeps a copy each).
///
/// The label reaches the processor **per thread**, because that is the unit a compile
/// belongs to: a graph is compiled on the thread that declared the scope, and a process-wide
/// label let a graph compiled for no model inherit whichever one was set last — see
/// `mahbot_rlx_cpu::shared_params`. The graphics label stays process-wide.
pub fn set_param_sharing_scope(label: &str) {
    #[cfg(feature = "gpu")]
    mahbot_rlx_wgpu::buffer::set_param_sharing_scope(label);
    // Without this the processor keeps a private copy of every weight in each
    // executable's arena — a prefill and a decode of the same body held the model twice.
    #[cfg(feature = "cpu")]
    if cpu_sharing() {
        mahbot_rlx_cpu::shared_params::set_scope(Some(label.to_string()));
    }
    #[cfg(not(any(feature = "gpu", feature = "cpu")))]
    let _ = label;
}

/// The processor's sharing switch, read the way its registry entry declares it:
/// `EnvKind::BoolOr { default: true }`, so `0`, `false`, `off` and `no` turn it off and
/// anything else — including nothing at all — leaves it on.
#[cfg(feature = "cpu")]
fn cpu_sharing() -> bool {
    mahbot_rlx_ir::env::flag_or("RLX_CPU_SHARED_WEIGHTS", true)
}

/// `f` with [`set_param_sharing_scope`]`(label)` in force, the scope before
/// it restored after: for a model that compiles its graphs at different times
/// (a package's prompt function and decode step), alongside other models
/// with their own scopes. The graphics label is process-wide, so compiles on
/// other threads during `f` see it too; the processor's is this thread's, so
/// two of these may nest without either seeing the other's.
pub fn with_param_sharing_scope<R>(label: &str, f: impl FnOnce() -> R) -> R {
    // CPU: read-only weights on pages shared by the scope's executables
    // (`mahbot_rlx_cpu::shared_params`); `RLX_CPU_SHARED_WEIGHTS=0` keeps a copy each.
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

/// PLAN L3 — Perfetto / chrome-trace JSON tracing. Lives in `mahbot-rlx-ir`
/// (alongside the `Tick` cycle counter it depends on) so every backend
/// can instrument per-thunk without crate-dep gymnastics. Re-exported
/// here so callers see one consistent `mahbot_rlx_runtime::perfetto::TraceSpan`.
pub use mahbot_rlx_ir::perfetto;

// Driver-layer types — re-exported from mahbot-rlx-driver.
pub use aot_cache::{AotCache, AotCacheError};
pub use backend::{Backend, ExecutableGraph, compile_hir, compile_module};
pub use binding_limit::{
    binding_arena_bytes, binding_largest_tensor_bytes, device_binding_limit, device_stripe_reserve,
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
/// Native low-precision GEMM config for [`CompileOptions::scaled_quant`].
pub use mahbot_rlx_compile::scaled_quant_insert::ScaledQuantConfig;
pub use mahbot_rlx_driver::{Buffer, BufferHandle, CommandStream, Device, DeviceArena, SyncStream};
pub use options::{CompileOptions, HalfCasts};
pub use precision::Precision;
pub use registry::{BackendFactory, backend_for, register_backend, registered_devices};
pub use try_compile::CompileError;

#[cfg(feature = "cpu")]
pub use mahbot_rlx_cpu::moe_residency::MoeResidencyStats;
/// Stub for builds without the `cpu` backend feature. The MoE-residency
/// backend trait methods reference `crate::MoeResidencyStats` unconditionally but only
/// ever return `None` off the CPU path, so an empty type keeps the API compiling.
#[cfg(not(feature = "cpu"))]
#[derive(Debug, Clone, Default)]
pub struct MoeResidencyStats;
#[cfg(feature = "cpu")]
pub use mahbot_rlx_cpu::moe_topk_capture::MoeTopkCapture;

/// Worker width the CPU backend's pool actually runs with.
///
/// The pool is process-wide and sized once (`RLX_WORKERS`, else the tuned
/// default); this is the width *in effect*, which differs from the requested one
/// when another Rayon user created the shared pool first. Reading it creates the
/// pool if nothing has yet, exactly as the first CPU dispatch would.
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

// Cycle-accurate timing primitive lives in mahbot-rlx-ir (lowest crate); re-export
// here so `mahbot_rlx_runtime::Tick` works without forcing callers to add the IR
// crate as a direct dep.
pub use mahbot_rlx_ir::{AsyncCopy, BarrierToken, DoubleBuffer, SyncCopy};
pub use mahbot_rlx_ir::{CacheBuster, Tick, time_ns};

// Re-export precision policy from mahbot-rlx-compile for convenience
pub use mahbot_rlx_ir::{
    inspect_graph, inspect_hir, inspect_hir_stats, inspect_lir, inspect_mir, inspect_mir_stats,
};
// `CompileOptions::fusion_opts` takes a `FusionOptions`, so a downstream
// crate has to be able to name one.
pub use mahbot_rlx_compile::FusionOptions;
pub use mahbot_rlx_compile::{OpKind, PrecisionPolicy};
pub use mahbot_rlx_compile::{PipelineInspect, inspect_pipeline};

// Re-export IR types for convenience
/// The graph rewrite behind [`CompileOptions::number_format`], for callers that
/// apply it to part of a graph themselves.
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

/// Opt the wgpu backend (`Device::Gpu`) into fast arithmetic: native WGSL `/`,
/// `sqrt` and `1/sqrt` instead of the correctly-rounded forms, so GPU results are
/// no longer bit-identical to the CPU (within about 1 ULP). Exact is the
/// default. Call before the first GPU compile; see `mahbot_rlx_wgpu::set_fast_math`.
/// Without the `gpu` feature this does nothing.
pub fn set_gpu_fast_math(on: bool) {
    #[cfg(feature = "gpu")]
    mahbot_rlx_wgpu::set_fast_math(on);
    #[cfg(not(feature = "gpu"))]
    let _ = on;
}

/// Whether this build carries the graphics backend, as a `const` so the product crate can assert
/// it where it is required (in `mahbot-inference`, which asks for the feature).
pub const HAS_GPU_BACKEND: bool = cfg!(feature = "gpu");
