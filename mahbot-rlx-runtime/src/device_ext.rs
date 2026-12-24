// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Engine-layer extensions for [`crate::Device`].

use crate::Device;
use mahbot_rlx_ir::{Graph, Op};

/// Preferred probe order for ML workloads (highest throughput first).
pub(crate) const DEVICE_PRIORITY: &[Device] = &[Device::Gpu, Device::Cpu];

/// Whether this build was *compiled* with the backend feature for `device`.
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

pub fn available_devices() -> Vec<Device> {
    Device::all()
        .iter()
        .copied()
        .filter(|d| is_available(*d))
        .collect()
}

/// Highest-priority backend that is compiled in and live on this host.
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

/// Is `op` lowerable by the backend for `device` *in this build*?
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
pub fn supports_graph(device: Device, graph: &Graph) -> bool {
    if !is_available(device) {
        return false;
    }
    if let Some(backend) = crate::registry::backend_for(device) {
        let rewritten =
            mahbot_rlx_compile::rewrite_for_backend(graph.clone(), backend.supported_ops());
        return mahbot_rlx_compile::legalize_for_backend(&rewritten, backend.supported_ops())
            .is_ok();
    }
    graph.nodes().iter().all(|n| supports(device, &n.op))
}

/// First op in `graph` that `device` cannot lower after rewrite, or `None`.
///
/// Prefer the backend claim-set probe when registered; otherwise [`supports`].
pub fn first_unsupported_op(device: Device, graph: &Graph) -> Option<(usize, &Op)> {
    if !is_available(device) {
        return graph.nodes().first().map(|n| (0, &n.op));
    }
    if let Some(backend) = crate::registry::backend_for(device) {
        let rewritten =
            mahbot_rlx_compile::rewrite_for_backend(graph.clone(), backend.supported_ops());
        if let Err(errors) =
            mahbot_rlx_compile::legalize_for_backend(&rewritten, backend.supported_ops())
            && let Some((id, _kind)) = errors.first()
        {
            let idx = graph.nodes().iter().position(|n| n.id == *id).unwrap_or(0);
            let op = graph
                .nodes()
                .iter()
                .find(|n| n.id == *id)
                .map(|n| &n.op)
                .unwrap_or(&graph.nodes()[0].op);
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
}

#[cfg(test)]
mod feature_compiled_tests {
    use super::*;

    #[test]
    fn cpu_feature_compiled_matches_availability() {
        assert_eq!(feature_compiled(Device::Cpu), is_available(Device::Cpu));
        assert_eq!(feature_compiled(Device::Cpu), cfg!(feature = "cpu"));
    }
}
