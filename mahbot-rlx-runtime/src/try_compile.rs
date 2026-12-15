// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! [`Session::try_compile`]: compile, or say why not, without panicking.

use std::panic::{AssertUnwindSafe, catch_unwind};

use mahbot_rlx_compile::CapacityRefusal;
use mahbot_rlx_ir::{Graph, NodeId, OpKind, VerifyError};

use crate::{CompileOptions, CompiledGraph, Device, Session};

/// Why a graph did not compile.
#[derive(Debug)]
pub enum CompileError {
    /// The graph fails IR verification.
    Invalid(Vec<VerifyError>),
    /// The device is not built into this binary, or not present on this host.
    DeviceUnavailable { device: Device, compiled_in: bool },
    /// An op the device cannot lower, even after rewriting.
    Unsupported {
        device: Device,
        node: NodeId,
        op: OpKind,
        name: Option<String>,
    },
    /// The graph does not fit the device's buffer admission at its current shape.
    Capacity(CapacityRefusal),
    /// The backend panicked while compiling.
    Backend(String),
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CompileError::Invalid(errs) => {
                write!(f, "rlx: the graph is invalid ({} error(s))", errs.len())?;
                for e in errs.iter().take(5) {
                    write!(f, "\n  {e}")?;
                }
                if errs.len() > 5 {
                    write!(f, "\n  … {} more", errs.len() - 5)?;
                }
                Ok(())
            }
            CompileError::DeviceUnavailable {
                device,
                compiled_in,
            } => {
                if *compiled_in {
                    write!(
                        f,
                        "rlx: {device:?} is built in but not available on this host"
                    )
                } else {
                    write!(
                        f,
                        "rlx: {device:?} is not built into this binary — enable its cargo \
                         feature (e.g. `--features {}`)",
                        device.as_arg()
                    )
                }
            }
            CompileError::Unsupported {
                device,
                node,
                op,
                name,
            } => {
                write!(f, "rlx: {device:?} cannot lower {op:?} (node {node:?}")?;
                if let Some(n) = name {
                    write!(f, " `{n}`")?;
                }
                write!(f, "); try another device")
            }
            CompileError::Capacity(refusal) => {
                write!(f, "rlx: the device cannot hold this graph: {refusal}")
            }
            CompileError::Backend(msg) => write!(f, "rlx: backend compile failed: {msg}"),
        }
    }
}

impl std::error::Error for CompileError {}

fn unavailable(device: Device) -> CompileError {
    CompileError::DeviceUnavailable {
        device,
        compiled_in: crate::feature_compiled(device),
    }
}

impl Session {
    pub fn try_new(device: Device) -> Result<Self, CompileError> {
        if !crate::is_available(device) {
            return Err(unavailable(device));
        }
        Ok(Self::new(device))
    }

    /// [`Self::compile`] that returns a [`CompileError`] instead of panicking.
    pub fn try_compile(&self, graph: Graph) -> Result<CompiledGraph, CompileError> {
        self.try_compile_with(graph, &CompileOptions::default())
    }

    pub fn try_compile_with(
        &self,
        graph: Graph,
        options: &CompileOptions,
    ) -> Result<CompiledGraph, CompileError> {
        let errs = mahbot_rlx_ir::verify_all(&graph);
        if !errs.is_empty() {
            return Err(CompileError::Invalid(errs));
        }
        let device = self.device();
        if !crate::is_available(device) {
            return Err(unavailable(device));
        }
        if let Some((idx, op)) = crate::first_unsupported_op_with_options(device, &graph, options) {
            let node = &graph.nodes()[idx];
            return Err(CompileError::Unsupported {
                device,
                node: node.id,
                op: op.kind(),
                name: node.name.clone(),
            });
        }
        let quiet = cfg!(panic = "unwind");
        let prev = quiet.then(std::panic::take_hook);
        if quiet {
            std::panic::set_hook(Box::new(|_| {}));
        }
        let r = catch_unwind(AssertUnwindSafe(|| self.compile_with(graph, options)));
        if let Some(prev) = prev {
            std::panic::set_hook(prev);
        }
        r.map_err(|p| {
            if let Some(refusal) = p.downcast_ref::<CapacityRefusal>() {
                return CompileError::Capacity(refusal.clone());
            }
            CompileError::Backend(
                p.downcast_ref::<String>()
                    .cloned()
                    .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "<non-string panic payload>".into()),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::{DType, GraphExt, Op, Shape};

    fn ok_graph() -> Graph {
        let mut g = Graph::new("ok");
        let x = g.input("x", Shape::new(&[2, 3], DType::F32));
        let y = g.relu(x);
        g.set_outputs(vec![y]);
        g
    }

    #[test]
    fn compiles_a_valid_graph() {
        let mut c = Session::new(Device::Cpu).try_compile(ok_graph()).unwrap();
        assert_eq!(
            c.run(&[("x", &[-1.0, 2.0, -3.0, 4.0, -5.0, 6.0])])[0][1],
            2.0
        );
    }

    #[test]
    fn reports_an_invalid_graph() {
        let mut g = Graph::new("bad");
        let x = g.input("x", Shape::new(&[2, 3], DType::F32));
        let w = g.param("w", Shape::new(&[4, 5], DType::F32));
        let y = g.add_node(Op::MatMul, vec![x, w], Shape::new(&[2, 5], DType::F32));
        g.set_outputs(vec![y]);
        let e = Session::new(Device::Cpu)
            .try_compile(g)
            .err()
            .expect("must fail");
        assert!(matches!(e, CompileError::Invalid(_)), "{e}");
        assert!(
            e.to_string().starts_with("rlx: the graph is invalid"),
            "{e}"
        );
    }

    #[test]
    fn reports_a_device_not_built_in() {
        let _ = ok_graph;
        if crate::feature_compiled(Device::Gpu) {
            return;
        }
        let e = Session::try_new(Device::Gpu).err().expect("must fail");
        assert!(e.to_string().contains("not built into this binary"), "{e}");
    }
}
