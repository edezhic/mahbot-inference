// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Check a graph against a backend's `supported_ops` claim set and report the
//! nodes whose op it does not claim, so a compiler refuses to lower a graph it
//! cannot run faithfully.

use mahbot_rlx_ir::{Graph, NodeId, OpKind};

pub type LegalizeResult = Result<(), Vec<(NodeId, OpKind)>>;

pub fn legalize_for_backend(graph: &Graph, supported: &[OpKind]) -> LegalizeResult {
    if supported.is_empty() {
        return Ok(());
    }
    let mut bad = Vec::new();
    for node in graph.nodes() {
        let k = node.op.kind();
        if !supported.contains(&k) {
            bad.push((node.id, k));
        }
    }
    if bad.is_empty() { Ok(()) } else { Err(bad) }
}

pub fn format_legalize_error(backend_name: &str, errors: &[(NodeId, OpKind)]) -> String {
    use std::fmt::Write as _;
    let mut s = format!(
        "mahbot-rlx-compile: backend {backend_name:?} doesn't claim support for {} op kind(s):\n",
        errors.len(),
    );
    for (id, kind) in errors {
        let _ = writeln!(s, "  - node {id:?}: {kind:?}");
    }
    s.push_str(
        "  Backend::supported_ops() must include each kind, or rewrite \
         the graph upstream to remove them.",
    );
    if errors.iter().any(|(_, k)| *k == OpKind::Custom) {
        s.push_str(
            "\n  `Op::Custom` is registered by name via `mahbot_rlx_ir::register_op` \
             (routes shape inference and the `lower` rule). To make it runnable, do ONE \
             of:\n\
             \x20  - Provide an `OpExtension::lower` rule — it decomposes to \
             primitives and runs on EVERY backend with no kernel (preferred; \
             also keeps it visible to fusion).\n\
             \x20  - Register a per-backend kernel: \
             `mahbot_rlx_cpu::op_registry::register_cpu_kernel` (CPU). A registered \
             CPU kernel additionally runs on wgpu via host staging.",
        );
    }
    if errors
        .iter()
        .any(|(_, k)| matches!(k, OpKind::RngNormal | OpKind::RngUniform))
    {
        s.push_str(
            "\n  `Op::RngNormal` / `Op::RngUniform` require host-side RNG fill. \
             Pin random-op graphs to `Device::Cpu` or `Device::Gpu`.",
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::infer::GraphExt;
    use mahbot_rlx_ir::*;

    fn tiny_graph() -> Graph {
        let f = DType::F32;
        let mut g = Graph::new("legalize");
        let a = g.input("a", Shape::new(&[4], f));
        let b = g.input("b", Shape::new(&[4], f));
        let s = g.add(a, b);
        let r = g.relu(s);
        g.set_outputs(vec![r]);
        g
    }

    /// An empty claim set accepts anything; a partial one reports exactly the
    /// kinds it does not claim.
    #[test]
    fn unsupported_op_kinds_are_reported() {
        let g = tiny_graph();
        assert!(legalize_for_backend(&g, &[]).is_ok());
        assert!(
            legalize_for_backend(&g, &[OpKind::Input, OpKind::Binary, OpKind::Activation]).is_ok()
        );

        let cases: [(&[OpKind], &[OpKind]); 2] = [
            (&[OpKind::Input, OpKind::Binary], &[OpKind::Activation]),
            (&[OpKind::Input], &[OpKind::Binary, OpKind::Activation]),
        ];
        for (supported, want) in cases {
            let errors = legalize_for_backend(&g, supported).expect_err("should fail");
            let kinds: Vec<OpKind> = errors.iter().map(|(_, k)| *k).collect();
            assert_eq!(kinds.len(), want.len());
            for k in want {
                assert!(kinds.contains(k), "missing {k:?} in {kinds:?}");
            }
        }
    }
}
