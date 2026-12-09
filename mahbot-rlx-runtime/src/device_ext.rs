// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Engine-layer extensions for [`mahbot_rlx_driver::Device`].
//!
//! `is_available` and `available_devices` consult the runtime's
//! backend registry + Cargo features, both of which are
//! engine-layer concerns. Keeping them here preserves the
//! one-way dep direction (driver doesn't know about engine).

use mahbot_rlx_driver::Device;
use mahbot_rlx_ir::{Graph, Op};

use crate::CompileOptions;

/// Preferred probe order for ML workloads (highest throughput first).
///
/// Used by [`fastest_device`] and by [`crate::cost::fastest_device_for`] when
/// calibrated cost models are unavailable for every candidate backend.
pub(crate) const DEVICE_PRIORITY: &[Device] = &[Device::Gpu, Device::Cpu];

/// Whether [`crate::CompiledGraph::run_slots`] + [`crate::CompiledGraph::arena_ptr`]
/// are implemented (host readback layout; not a GPU-mapped arena).
pub fn supports_run_slots(device: Device) -> bool {
    matches!(device, Device::Cpu)
}

/// Whether this build was *compiled* with the backend feature for `device`.
///
/// Distinct from [`is_available`], which additionally requires the hardware /
/// driver to be present. Splitting the two lets callers say which of the
/// two is actually missing: "enable the `gpu` feature" is actively misleading
/// on a headless box where the feature IS on and there is simply no adapter.
pub fn feature_compiled(device: Device) -> bool {
    match device {
        Device::Cpu => cfg!(feature = "cpu"),
        Device::Gpu => crate::HAS_GPU_BACKEND,
    }
}

pub fn is_available(device: Device) -> bool {
    #[cfg(feature = "gpu")]
    if device == Device::Gpu {
        return mahbot_rlx_wgpu::is_available();
    }

    let feature_gated = feature_compiled(device);
    if feature_gated {
        return true;
    }
    crate::registry::registered_devices().contains(&device)
}

/// Every variant currently available — Cargo-feature-gated or
/// runtime-registered.
pub fn available_devices() -> Vec<Device> {
    Device::all()
        .iter()
        .copied()
        .filter(|d| is_available(*d))
        .collect()
}

/// Intersection of [`available_devices`] and [`supports_graph`]. Use with
/// [`crate::GraphDevices`] or [`crate::DevicePolicy`] to restrict the set.
pub fn devices_for(graph: &Graph) -> Vec<Device> {
    crate::device_policy::devices_for_with_policy(graph, &crate::DevicePolicy::default())
}

/// Highest-priority backend that is compiled in and live on this host.
///
/// Probes `DEVICE_PRIORITY` in order (GPU → CPU). Use this when you want a
/// sensible default `Session` target without building a graph first. For
/// workload-specific selection, prefer [`crate::cost::fastest_device_for`].
/// Under [`mahbot_rlx_ir::reproducible`] it is the CPU: the host's GPU does not pick.
pub fn fastest_device() -> Device {
    let available = available_devices();
    if mahbot_rlx_ir::reproducible::reproducible() && available.contains(&Device::Cpu) {
        return Device::Cpu;
    }
    fastest_among(&available)
}

/// Pick the highest-priority entry from `candidates` (see `DEVICE_PRIORITY`).
pub fn fastest_among(candidates: &[Device]) -> Device {
    for &d in DEVICE_PRIORITY {
        if candidates.contains(&d) {
            return d;
        }
    }
    candidates.first().copied().unwrap_or(Device::Cpu)
}

// ── Per-device op-support introspection ──────────────────────────
//
// Callers that want to dispatch graphs to a particular device need
// to know up front whether the device's backend has every op the
// graph uses wired up. Before this API, the only signal was a
// runtime panic ("not yet implemented"), which forced downstream
// crates to bake hand-maintained "what's missing on X" tables into
// their own source — those drift the moment a backend lands the
// missing op.
//
// [`supports`] consults the backend-side knowledge (CPU is the
// reference and assumed complete; wgpu names the ops it claims) so
// consumers can ask once and stop re-implementing the table.

/// Is `op` lowerable by the backend for `device` *in this build*?
///
/// - CPU is the reference; always returns `true`.
/// - GPU backends return `false` only for the specific ops/variants
///   their lowering currently rejects. As backends close gaps, the
///   matches here shrink and consumers automatically pick them up.
/// - For devices not feature-gated in, returns `false` (you can't
///   dispatch to a backend that isn't compiled in regardless).
pub fn supports(device: Device, op: &Op) -> bool {
    if !is_available(device) {
        return false;
    }
    match device {
        Device::Cpu => true, // reference backend; ground truth
        Device::Gpu => gpu_supports(op),
    }
}

/// Is every op in `graph` lowerable by `device`?
///
/// When a backend is registered, uses the same rewrite + legalization probe as
/// [`legalize_graph_for_device`] (see [`KernelDispatchReport::compile_ready`](mahbot_rlx_compile::KernelDispatchReport::compile_ready)).
/// Otherwise falls back to per-op [`supports`] heuristics.
pub fn supports_graph(device: Device, graph: &Graph) -> bool {
    supports_graph_with_options(device, graph, &CompileOptions::default())
}

/// Like [`supports_graph`] with explicit [`CompileOptions::kernel_dispatch`].
pub fn supports_graph_with_options(
    device: Device,
    graph: &Graph,
    options: &CompileOptions,
) -> bool {
    if !is_available(device) {
        return false;
    }
    if let Some(backend) = crate::registry::backend_for(device) {
        let (_, report) = mahbot_rlx_compile::prepare_graph_for_backend_with_report(
            graph.clone(),
            device.name(),
            backend.supported_ops(),
            options.kernel_dispatch,
        );
        return report.compile_ready;
    }
    graph.nodes().iter().all(|n| supports(device, &n.op))
}

/// Legalize `graph` for `device` using that backend's claimed `OpKind` set.
///
/// Applies the same rewrite + legalization path as `Backend::compile`.
/// Returns an error when the backend feature is not enabled or the graph
/// contains unsupported ops.
///
/// Does not require a live GPU adapter — only that the backend crate is
/// compiled in.
pub fn legalize_graph_for_device(graph: Graph, device: Device) -> Result<Graph, String> {
    let (graph, _report) = legalize_graph_for_device_with_report(graph, device)?;
    Ok(graph)
}

/// Like [`legalize_graph_for_device`] but returns a [`KernelDispatchReport`](mahbot_rlx_compile::KernelDispatchReport) for tooling.
pub fn legalize_graph_for_device_with_report(
    graph: Graph,
    device: Device,
) -> Result<(Graph, mahbot_rlx_compile::KernelDispatchReport), String> {
    legalize_graph_for_device_with_options(graph, device, &CompileOptions::default())
}

/// Like [`legalize_graph_for_device_with_report`] using [`CompileOptions::kernel_dispatch`]
/// (and the same rewrite path as `Backend::compile`).
pub fn legalize_graph_for_device_with_options(
    graph: Graph,
    device: Device,
    options: &CompileOptions,
) -> Result<(Graph, mahbot_rlx_compile::KernelDispatchReport), String> {
    let backend = crate::registry::backend_for(device).ok_or_else(|| {
        format!(
            "no backend registered for {device:?} — enable the matching \
             `mahbot-rlx-runtime` Cargo feature (`cpu` or `gpu`)"
        )
    })?;
    let ops = backend.supported_ops();
    let (graph, report) = mahbot_rlx_compile::prepare_graph_for_backend_with_report(
        graph,
        device.name(),
        ops,
        options.kernel_dispatch,
    );
    if !report.compile_ready {
        return Err(format!(
            "{}\n{}",
            mahbot_rlx_compile::format_legalize_error(device.name(), &report.still_unsupported),
            mahbot_rlx_compile::format_dispatch_report(&report)
        ));
    }
    Ok((graph, report))
}

/// Dispatch report for `graph` on `device` without mutating the graph (static common-ir probe).
pub fn dispatch_report_for_device(
    graph: &Graph,
    device: Device,
) -> Result<mahbot_rlx_compile::KernelDispatchReport, String> {
    dispatch_report_for_device_with_options(graph, device, &CompileOptions::default())
}

/// Like [`dispatch_report_for_device`] with explicit [`CompileOptions::kernel_dispatch`].
pub fn dispatch_report_for_device_with_options(
    graph: &Graph,
    device: Device,
    options: &CompileOptions,
) -> Result<mahbot_rlx_compile::KernelDispatchReport, String> {
    let backend = crate::registry::backend_for(device)
        .ok_or_else(|| format!("no backend registered for {device:?}"))?;
    Ok(mahbot_rlx_compile::analyze_dispatch(
        graph,
        device.name(),
        backend.supported_ops(),
        options.kernel_dispatch,
    ))
}

/// First op in `graph` that `device` cannot lower after rewrite, or `None`.
///
/// Prefer the backend claim-set probe when registered; otherwise [`supports`].
pub fn first_unsupported_op(device: Device, graph: &Graph) -> Option<(usize, &Op)> {
    first_unsupported_op_with_options(device, graph, &CompileOptions::default())
}

/// Like [`first_unsupported_op`] with explicit [`CompileOptions::kernel_dispatch`].
pub fn first_unsupported_op_with_options<'a>(
    device: Device,
    graph: &'a Graph,
    options: &CompileOptions,
) -> Option<(usize, &'a Op)> {
    if !is_available(device) {
        return graph.nodes().first().map(|n| (0, &n.op));
    }
    if let Some(backend) = crate::registry::backend_for(device) {
        let (_, report) = mahbot_rlx_compile::prepare_graph_for_backend_with_report(
            graph.clone(),
            device.name(),
            backend.supported_ops(),
            options.kernel_dispatch,
        );
        if let Some((id, kind)) = report.still_unsupported.first() {
            let idx = graph.nodes().iter().position(|n| n.id == *id).unwrap_or(0);
            let op = graph
                .nodes()
                .iter()
                .find(|n| n.id == *id)
                .map(|n| &n.op)
                .unwrap_or(&graph.nodes()[0].op);
            let _ = kind;
            return Some((idx, op));
        }
        return None;
    }
    graph
        .nodes()
        .iter()
        .enumerate()
        .find_map(|(i, n)| (!supports(device, &n.op)).then_some((i, &n.op)))
}

/// Per-op support for the wgpu backend: the ops its own `SUPPORTED_OPS` list
/// claims, which is what `legalize_or_rewrite_for_backend` and the compiler's
/// check consult. A build without the `gpu` feature keeps the permissive
/// answer, since there is no list to consult and nothing will dispatch there.
#[allow(unused_variables)]
fn gpu_supports(op: &Op) -> bool {
    let kind = op.kind();
    let _ = kind;
    #[cfg(feature = "gpu")]
    {
        mahbot_rlx_wgpu::SUPPORTED_OPS.contains(&kind)
    }
    #[cfg(not(feature = "gpu"))]
    {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::op::{Activation, BinaryOp};
    use mahbot_rlx_ir::{DType, Graph, Shape};

    fn scalar_shape() -> Shape {
        Shape::new(&[1], DType::F32)
    }

    #[test]
    fn cpu_supports_everything_built_in() {
        assert!(supports(Device::Cpu, &Op::Activation(Activation::Sin)));
        assert!(supports(Device::Cpu, &Op::Activation(Activation::Cos)));
        assert!(supports(Device::Cpu, &Op::Activation(Activation::Exp)));
        assert!(supports(Device::Cpu, &Op::Binary(BinaryOp::Add)));
    }

    #[test]
    fn graph_walk_reports_first_blocker() {
        let mut g = Graph::new("walk");
        let s = scalar_shape();
        let x = g.input("x", s.clone());
        let _e = g.activation(Activation::Exp, x, s.clone());
        let _sin = g.activation(Activation::Sin, x, s);
        // CPU always supports.
        assert!(supports_graph(Device::Cpu, &g));
        assert!(first_unsupported_op(Device::Cpu, &g).is_none());
    }

    #[test]
    fn fastest_device_returns_cpu_when_only_cpu_is_available() {
        let pick = fastest_device();
        assert!(is_available(pick));
        assert_eq!(pick, fastest_among(&available_devices()));
    }

    #[test]
    fn fastest_among_respects_priority_order() {
        let pick = fastest_among(&[Device::Cpu, Device::Gpu]);
        assert_eq!(pick, Device::Gpu);
    }

    #[test]
    fn devices_for_is_subset_of_available() {
        let mut g = Graph::new("id");
        let x = g.input("x", scalar_shape());
        g.set_outputs(vec![x]);
        for d in devices_for(&g) {
            assert!(is_available(d));
            assert!(supports_graph(d, &g));
        }
    }
}

#[cfg(test)]
mod feature_compiled_tests {
    use super::*;

    /// The CPU needs no hardware probe, so "compiled" and "available" must
    /// agree; when they disagreed the panic message named the wrong fix.
    #[test]
    fn cpu_feature_compiled_matches_availability() {
        assert_eq!(feature_compiled(Device::Cpu), is_available(Device::Cpu));
        assert_eq!(feature_compiled(Device::Cpu), cfg!(feature = "cpu"));
    }
}
