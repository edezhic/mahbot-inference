// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! HIR → MIR: lower and optimize.
//!
//! [`CompilePipeline::prepare_mir`] stops after optimization: the runtime backends plan
//! their own lowered graph once.

use mahbot_rlx_ir::Graph;
use mahbot_rlx_ir::hir::HirModule;
use mahbot_rlx_ir::mir::MirModule;

use crate::debug_assert_graph;
use crate::fusion_pipeline::{DEFAULT_SUPPORTED, FusionOptions, fusion_passes_for_supported};
use crate::legalize::{format_legalize_error, legalize_for_backend};
use crate::rewrite::rewrite_for_backend;
use mahbot_rlx_fusion::fusion_report::FusionReport;
use mahbot_rlx_fusion::pass::run_passes;
use mahbot_rlx_ir::OpKind;

#[derive(Debug, Clone, Copy)]
pub struct CompilePipeline {
    pub opts: FusionOptions,
    pub assert_fusion_clean: bool,
    pub supported_ops: Option<&'static [OpKind]>,
    pub backend_label: Option<&'static str>,
    pub fusion_report: bool,
}

impl Default for CompilePipeline {
    fn default() -> Self {
        Self {
            opts: FusionOptions::default(),
            assert_fusion_clean: false,
            supported_ops: None,
            backend_label: None,
            fusion_report: mahbot_rlx_ir::env_registry::flag("RLX_FUSION_REPORT"),
        }
    }
}

/// (`panic!("..")` / `assert!` produce `&str` or `String`).
fn panic_payload_message(payload: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

impl CompilePipeline {
    pub fn lower_hir(hir: HirModule) -> Result<MirModule, mahbot_rlx_ir::hir::LowerError> {
        let name = hir.name.clone();
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Self::lower_hir_inner(hir)))
        {
            Ok(r) => r,
            Err(payload) => Err(mahbot_rlx_ir::hir::LowerError::Panicked {
                message: format!("lower of '{name}': {}", panic_payload_message(&payload)),
            }),
        }
    }

    fn lower_hir_inner(hir: HirModule) -> Result<MirModule, mahbot_rlx_ir::hir::LowerError> {
        let mut mir = hir.lower_to_mir()?;
        mahbot_rlx_ir::infer_shape::sync_graph_shapes(mir.as_graph_mut());
        // Validate the lowered graph. This used to be `debug_assert_graph!`, which
        // can't unwind (`__rust_start_panic` fails → hard process abort, which even
        // `catch_unwind` can't intercept). Return the verifier failure as an error
        // than a daemon crash. Debug-only, matching the old assert's cost profile.
        #[cfg(debug_assertions)]
        {
            let errors = mahbot_rlx_ir::verify::verify_all(mir.as_graph());
            if !errors.is_empty() {
                let msg = errors
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("\n  ");
                return Err(mahbot_rlx_ir::hir::LowerError::Panicked {
                    message: format!("IR verifier failed at `hir→mir`:\n  {msg}"),
                });
            }
        }
        Ok(mir)
    }

    fn effective_supported(&self) -> &'static [OpKind] {
        self.supported_ops.unwrap_or(DEFAULT_SUPPORTED)
    }

    fn backend_name(&self) -> &'static str {
        self.backend_label.unwrap_or("unknown backend")
    }

    /// Refuses duplicate leaf names first, before any pass can prune them.
    pub fn optimize_with_report(&self, mir: MirModule) -> (MirModule, FusionReport) {
        Self::assert_unique_leaf_names(&mir);
        let need_fusion_diff = self.assert_fusion_clean || self.fusion_report;
        let before = need_fusion_diff.then(|| mir.as_graph().clone());
        let opts = self.opts;
        let passes = fusion_passes_for_supported(self.effective_supported(), opts);
        let graph = run_passes(mir.into_graph(), &passes, false);
        debug_assert_graph!(&graph, "fusion");
        let graph = mahbot_rlx_fusion::pass::run_registered_ir_passes(graph);
        let mut graph = self.legalize_after_fusion(graph);
        mahbot_rlx_ir::infer_shape::sync_graph_shapes(&mut graph);
        debug_assert_graph!(&graph, "legalize");
        let mir = MirModule::from_graph(graph);
        let fusion = if let Some(ref before) = before {
            mahbot_rlx_fusion::FusionReport::analyze(before, mir.as_graph())
        } else {
            mahbot_rlx_fusion::FusionReport::scan(mir.as_graph())
        };
        (mir, fusion)
    }

    pub(crate) fn legalize_after_fusion(&self, graph: Graph) -> Graph {
        let Some(supported) = self.supported_ops else {
            return graph;
        };
        if supported.is_empty() {
            return graph;
        }
        let graph = rewrite_for_backend(graph, supported);
        if let Err(errors) = legalize_for_backend(&graph, supported) {
            panic!("{}", format_legalize_error(self.backend_name(), &errors));
        }
        graph
    }

    pub fn optimize(&self, mir: MirModule) -> MirModule {
        self.optimize_with_report(mir).0
    }

    /// Refuse a graph whose leaf names are not unique: `set_param` / `run` bind by
    /// name and reach a single declaration. Not debug-gated.
    fn assert_unique_leaf_names(mir: &MirModule) {
        let dup = mahbot_rlx_ir::verify_unique_leaf_names(mir.as_graph());
        if dup.is_empty() {
            return;
        }
        let msg = dup
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n  ");
        panic!(
            "graph '{}' declares duplicate leaf names; binding is by name so only \
             one declaration would ever be fed:\n  {msg}",
            mir.name()
        );
    }

    fn finish_checks(&self, mir: &MirModule, fusion: &FusionReport) {
        Self::assert_unique_leaf_names(mir);
        debug_assert_graph!(mir.as_graph(), "prepared");
        if self.assert_fusion_clean && !fusion.missed.is_empty() {
            panic!(
                "fusion contract violated: {} missed patterns\n{fusion}",
                fusion.missed.len()
            );
        }
    }

    /// Optimize and check a MIR graph without planning buffers. The runtime backends plan
    /// their own lowered graph once.
    pub fn prepare_mir(&self, mir: MirModule) -> (MirModule, FusionReport) {
        let (mir, fusion) = self.optimize_with_report(mir);
        self.finish_checks(&mir, &fusion);
        (mir, fusion)
    }

    /// [`Self::prepare_mir`] from a MIR graph.
    pub fn prepare_graph(&self, graph: Graph) -> (MirModule, FusionReport) {
        self.prepare_mir(MirModule::from_graph(graph))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::DType;
    use mahbot_rlx_ir::Op;
    use mahbot_rlx_ir::Shape;
    use mahbot_rlx_ir::hir::FusionPolicy;

    fn f32_shape(d: &[usize]) -> Shape {
        Shape::new(d, DType::F32)
    }
    #[test]
    fn direct_hir_swiglu_emits_fused_op() {
        let ffn = |policy| {
            let mut hir = HirModule::new("ffn").with_fusion_policy(policy);
            let x = hir.input("x", f32_shape(&[4, 768]));
            let up_w = hir.param("up", f32_shape(&[768, 2048]));
            let gate_w = hir.param("gate", f32_shape(&[768, 2048]));
            let down_w = hir.param("down", f32_shape(&[2048, 768]));
            let out = hir.swiglu_ffn(x, up_w, gate_w, down_w, f32_shape(&[4, 768]));
            hir.outputs = vec![out];
            hir
        };
        let pipe = CompilePipeline::default();
        let (direct, _) =
            pipe.prepare_mir(CompilePipeline::lower_hir(ffn(FusionPolicy::Direct)).expect("lower"));
        assert!(
            direct
                .as_graph()
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::FusedSwiGLU { .. })),
            "direct HIR SwiGLU should lower to FusedSwiGLU"
        );

        let mir = CompilePipeline::lower_hir(ffn(FusionPolicy::Fusable)).expect("lower");
        assert!(
            mir.as_graph()
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::MatMul))
        );
        let (_, fusion) = pipe.prepare_mir(mir);
        assert!(fusion.fused_swiglu >= 1);
    }
}
