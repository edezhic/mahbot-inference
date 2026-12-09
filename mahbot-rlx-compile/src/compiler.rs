// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! HIR → MIR → LIR compiler pipeline.
//!
//! Explicit staging for the RLX compiler:
//!
//! ```text
//! HIR (blocks)  ──lower──▶  MIR (tensor DAG)  ──opt──▶  MIR  ──plan──▶  LIR
//! ```
//!
//! Backends consume [`CompileResult`] / [`LirModule`] (optimized MIR +
//! buffer plan + fusion report) and lower to device-specific thunks.

use mahbot_rlx_ir::dynamic::collect_dynamic_symbols;
use mahbot_rlx_ir::hir::HirModule;
use mahbot_rlx_ir::lir::{LirBufferPlan, LirBufferSlot, LirIoManifest, LirModule, LirViewAlias};
use mahbot_rlx_ir::mir::MirModule;
use mahbot_rlx_ir::phase::derive_phases;
use mahbot_rlx_ir::{Graph, GraphModule, GraphStage};

use crate::DeadCodeElimination;
use crate::debug_assert_graph;
use crate::fusion_pipeline::{
    FusionOptions, FusionTarget, fusion_limits_for_target, fusion_passes_for_supported,
    supported_for_target,
};
use crate::fusion_target::with_fusion_context;
use crate::legalize::{format_legalize_error, legalize_for_backend};
use crate::memory::{self, MemoryPlan};
use crate::rewrite::rewrite_for_backend_with_config;
use mahbot_rlx_fusion::fusion_report::FusionReport;
use mahbot_rlx_fusion::pass::run_passes;
use mahbot_rlx_fusion::{clip_elementwise_regions, with_fusion_limits};
use mahbot_rlx_ir::OpKind;
use mahbot_rlx_ir::logical_kernel::KernelDispatchConfig;

/// End-to-end compiler output: optimized LIR + fusion diagnostics.
#[derive(Debug, Clone)]
pub struct CompileResult {
    pub lir: LirModule,
    pub fusion: FusionReport,
}

impl CompileResult {
    pub fn has_dynamic_dims(&self) -> bool {
        self.lir.has_dynamic_dims()
    }

    pub fn dynamic_symbols(&self) -> &[u32] {
        self.lir.dynamic_symbols()
    }

    /// Re-plan buffers after binding symbolic dims to concrete sizes.
    pub fn specialize(
        &self,
        pipeline: &CompilePipeline,
        binding: &mahbot_rlx_ir::DimBinding,
    ) -> Self {
        Self {
            lir: pipeline.specialize_lir(&self.lir, binding),
            fusion: self.fusion.clone(),
        }
    }
}

/// End-to-end compiler pipeline configuration.
#[derive(Debug, Clone, Copy)]
pub struct CompilePipeline {
    pub target: FusionTarget,
    pub opts: FusionOptions,
    pub arena_alignment: usize,
    /// When true, `compile_hir` / `compile_graph` panic if fusion
    /// diagnostics report missed block-level patterns.
    pub assert_fusion_clean: bool,
    /// Backend op claim set. When `Some` and non-empty, fusion passes
    /// are gated on these kinds and the optimized graph is legalized
    /// afterward. When `None`, [`supported_for_target`] is used.
    pub supported_ops: Option<&'static [OpKind]>,
    /// Override the legalize-error backend label. When `None`, derived from
    /// `target`.
    pub backend_label: Option<&'static str>,
    /// Native vs common IR lowering for logical kernels (see `mahbot_rlx_ir::logical_kernel`).
    pub kernel_dispatch: KernelDispatchConfig,
    /// Static NaN/Inf lint (`RLX_LINT_NUMERICS` / `CompileOptions::lint_numerics`).
    pub lint_numerics: bool,
    /// Fusion before/after report (`RLX_FUSION_REPORT`).
    pub fusion_report: bool,
    /// Disable IO-gated peaks-only fusion (`RLX_NO_IO_PEAKS_OUTPUT`).
    pub no_io_peaks_output: bool,
}

impl Default for CompilePipeline {
    fn default() -> Self {
        Self {
            target: FusionTarget::Cpu,
            opts: FusionOptions::for_cpu(),
            arena_alignment: 64,
            assert_fusion_clean: false,
            supported_ops: None,
            backend_label: None,
            kernel_dispatch: KernelDispatchConfig::from_env(),
            lint_numerics: mahbot_rlx_ir::env_registry::flag("RLX_LINT_NUMERICS"),
            fusion_report: mahbot_rlx_ir::env_registry::flag("RLX_FUSION_REPORT"),
            no_io_peaks_output: mahbot_rlx_ir::env_registry::flag("RLX_NO_IO_PEAKS_OUTPUT"),
        }
    }
}

/// Extract a human-readable message from a `catch_unwind` panic payload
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
    pub fn new(target: FusionTarget) -> Self {
        let mut opts = FusionOptions::for_target(target);
        opts.fusion_limits = fusion_limits_for_target(target);
        Self {
            target,
            opts,
            ..Self::default()
        }
    }

    pub fn with_assert_fusion_clean(mut self, assert: bool) -> Self {
        self.assert_fusion_clean = assert;
        self
    }

    /// HIR → MIR (block lowering only). **Panic-isolated** (see `compile_hir`):
    /// `lower_hir` is also called directly (bypassing `compile_hir`) from parallel
    /// model-build threads, and the `debug_assert_graph!` verifier `panic!`s on an
    /// invalid graph — catch it here so it returns `LowerError::Panicked` rather
    /// than unwinding into a caller thread and aborting the process.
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
        mahbot_rlx_ir::dynamic::sync_graph_shapes(mir.as_graph_mut());
        // Validate the lowered graph. This used to be `debug_assert_graph!`, which
        // `panic!`s — but callers lower graphs on parallel threads where the panic
        // can't unwind (`__rust_start_panic` fails → hard process abort, which even
        // `catch_unwind` can't intercept). Return the verifier failure as an error
        // instead, so an invalid model graph is a recoverable compile error rather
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

    /// Optional cleanup before fusion (DCE + control-flow lowering).
    pub fn preprocess_mir(mir: MirModule) -> MirModule {
        use mahbot_rlx_fusion::pass::Pass as _;
        let graph = mahbot_rlx_fusion::control_flow::LowerControlFlow.run(mir.into_graph());
        let graph = DeadCodeElimination.run(graph);
        MirModule::from_graph(graph)
    }

    pub fn with_supported_ops(mut self, ops: &'static [OpKind]) -> Self {
        self.supported_ops = Some(ops);
        self
    }

    pub fn with_backend_label(mut self, label: &'static str) -> Self {
        self.backend_label = Some(label);
        self
    }

    pub fn with_kernel_dispatch(
        mut self,
        policy: mahbot_rlx_ir::logical_kernel::KernelDispatchPolicy,
    ) -> Self {
        self.kernel_dispatch.policy = policy;
        self
    }

    pub fn with_kernel_dispatch_config(mut self, config: KernelDispatchConfig) -> Self {
        self.kernel_dispatch = config;
        self
    }

    fn effective_supported(&self) -> &'static [OpKind] {
        self.supported_ops
            .unwrap_or_else(|| supported_for_target(self.target))
    }

    fn backend_name(&self) -> &'static str {
        if let Some(label) = self.backend_label {
            return label;
        }
        match self.target {
            FusionTarget::Cpu => "cpu",
            FusionTarget::Wgpu => "wgpu",
        }
    }

    /// Run fusion + cleanup passes on MIR, returning fusion diagnostics.
    ///
    /// Refuses duplicate leaf names first, before any pass can prune them.
    pub fn optimize_with_report(&self, mir: MirModule) -> (MirModule, FusionReport) {
        Self::assert_unique_leaf_names(&mir);
        let need_fusion_diff = self.assert_fusion_clean || self.fusion_report;
        let before = need_fusion_diff.then(|| mir.as_graph().clone());
        let opts = self.opts;
        let passes = fusion_passes_for_supported(self.effective_supported(), opts, self.target);
        let limits = self.opts.fusion_limits;
        let graph = with_fusion_context(self.target, self.opts, || {
            with_fusion_limits(limits, || run_passes(mir.into_graph(), &passes, false))
        });
        let graph = clip_elementwise_regions(graph, limits);
        debug_assert_graph!(&graph, "fusion");
        // Downstream-registered fusion / rewrite passes (empty by default). Run
        // after the built-in fusion pipeline so core invariants hold, but before
        // legalize so their output is still lowered/legalized for the backend.
        let graph = mahbot_rlx_fusion::pass::run_registered_ir_passes(graph);
        let mut graph = self.legalize_after_fusion(graph);
        mahbot_rlx_ir::dynamic::sync_graph_shapes(&mut graph);
        debug_assert_graph!(&graph, "legalize");
        let mir = MirModule::from_graph(graph);
        // Static NaN-source lint (opt-in): report provable compile-time
        // non-finite values with provenance before the graph ever runs.
        if self.lint_numerics {
            for lint in crate::numeric_lint::lint_numerics(mir.as_graph()) {
                eprintln!("rlx numeric-lint: {lint}");
            }
        }
        let fusion = if let Some(ref before) = before {
            mahbot_rlx_fusion::FusionReport::analyze(before, mir.as_graph())
        } else {
            mahbot_rlx_fusion::FusionReport::scan(mir.as_graph())
        };
        (mir, fusion)
    }

    /// Rewrite / legalize fused IR against the backend op claim set.
    /// Runs when [`supported_ops`](Self::supported_ops) is set (including
    /// auto-wiring from [`Backend::supported_ops`] in [`crate::stages::pipeline_for`]).
    pub(crate) fn legalize_after_fusion(&self, graph: Graph) -> Graph {
        let Some(supported) = self.supported_ops else {
            if self.kernel_dispatch.force_common_kinds.is_empty()
                && self.kernel_dispatch.policy
                    == mahbot_rlx_ir::logical_kernel::KernelDispatchPolicy::PreferNative
            {
                return graph;
            }
            return rewrite_for_backend_with_config(graph, &[], self.kernel_dispatch);
        };
        if supported.is_empty() {
            return graph;
        }
        let graph = rewrite_for_backend_with_config(graph, supported, self.kernel_dispatch);
        if let Err(errors) = legalize_for_backend(&graph, supported) {
            panic!("{}", format_legalize_error(self.backend_name(), &errors));
        }
        graph
    }

    /// Run fusion + cleanup passes on MIR.
    pub fn optimize(&self, mir: MirModule) -> MirModule {
        self.optimize_with_report(mir).0
    }

    /// MIR → LIR (memory plan + schedule + phases + I/O manifest).
    pub fn plan_lir(&self, mir: MirModule) -> LirModule {
        self.plan_lir_with_options(mir, memory::MemoryPlanOptions::default())
    }

    /// MIR → LIR with explicit boundary allocation policy.
    pub fn plan_lir_with_options(
        &self,
        mir: MirModule,
        opts: memory::MemoryPlanOptions,
    ) -> LirModule {
        let graph = mir.as_graph();
        let plan = memory::plan_memory_with_options(graph, self.arena_alignment, opts);
        let buffers = lir_buffer_plan_from_memory(graph, &plan, self.arena_alignment);
        LirModule::new(mir, buffers)
    }

    /// Bind symbolic dims and re-run buffer planning on specialized MIR.
    pub fn specialize_lir(
        &self,
        lir: &LirModule,
        binding: &mahbot_rlx_ir::DimBinding,
    ) -> LirModule {
        use mahbot_rlx_ir::dynamic::{
            bind_graph, sync_concat_shapes, sync_expand_ops, sync_graph_shapes, sync_narrow_ops,
            sync_reshape_ops,
        };
        let mut bound = bind_graph(lir.as_graph(), binding);
        sync_reshape_ops(&mut bound);
        sync_concat_shapes(&mut bound);
        sync_narrow_ops(&mut bound);
        sync_expand_ops(&mut bound);
        sync_graph_shapes(&mut bound);
        debug_assert_graph!(&bound, "specialize");
        self.plan_lir(MirModule::from_graph(bound))
    }

    /// Refuse a graph whose leaf names are not unique.
    ///
    /// **Not debug-gated.** `set_param` / `run` bind by name and reach a single
    /// node, so the second declaration is never fed: it reads zeros and every
    /// value flowing through it vanishes — no error, just a wrong answer — and
    /// the check is O(nodes). It runs before the passes as well as in
    /// [`Self::finish`]: a duplicate nothing consumes would otherwise be pruned
    /// by DCE before `finish` ever sees it, and a pass could introduce one after
    /// the first check.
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

    fn finish(&self, mir: MirModule, fusion: FusionReport) -> CompileResult {
        Self::assert_unique_leaf_names(&mir);
        debug_assert_graph!(mir.as_graph(), "pre-lir");
        if self.assert_fusion_clean && !fusion.missed.is_empty() {
            panic!(
                "fusion contract violated: {} missed patterns\n{fusion}",
                fusion.missed.len()
            );
        }
        CompileResult {
            lir: self.plan_lir(mir),
            fusion,
        }
    }

    /// HIR → LIR in one call with fusion report.
    /// Compile HIR → planned result. **Panic-isolated**: any panic during
    /// compilation (notably a `debug_assert_valid!` graph check firing on an
    /// invalid model graph) is caught and returned as
    /// [`LowerError::Panicked`](mahbot_rlx_ir::hir::LowerError::Panicked) instead of
    /// unwinding into the caller. Callers routinely compile many graphs on
    /// parallel threads (e.g. TTS model build); an escaping panic there aborts
    /// the whole process ("failed to initiate panic"), so we contain it at the
    /// compile boundary — below any FFI/thread frame — where the unwind is clean.
    pub fn compile_hir(
        &self,
        hir: HirModule,
    ) -> Result<CompileResult, mahbot_rlx_ir::hir::LowerError> {
        let name = hir.name.clone();
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.compile_hir_inner(hir)))
        {
            Ok(r) => r,
            Err(payload) => {
                let message = format!("compile of '{name}': {}", panic_payload_message(&payload));
                Err(mahbot_rlx_ir::hir::LowerError::Panicked { message })
            }
        }
    }

    fn compile_hir_inner(
        &self,
        hir: HirModule,
    ) -> Result<CompileResult, mahbot_rlx_ir::hir::LowerError> {
        if mahbot_rlx_ir::env::var("RLX_IR_DUMP").is_some() {
            let name = hir.name.clone();
            let dump = crate::inspect::inspect_pipeline(self, hir.clone())?;
            crate::inspect::maybe_dump_pipeline(&dump, &name);
        }
        let dbg = mahbot_rlx_ir::env::var("RLX_PHASE_TIMING").is_some();
        let t = if dbg {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mir = Self::lower_hir(hir)?;
        if let Some(t) = t {
            eprintln!("[phase]   lower_hir = {}ms", t.elapsed().as_millis());
        }
        let t = if dbg {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let (mir, fusion) = self.optimize_with_report(mir);
        if let Some(t) = t {
            eprintln!("[phase]   optimize = {}ms", t.elapsed().as_millis());
        }
        let t = if dbg {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let r = self.finish(mir, fusion);
        if let Some(t) = t {
            eprintln!("[phase]   finish(plan+lir) = {}ms", t.elapsed().as_millis());
        }
        Ok(r)
    }

    /// Legacy MIR entry: optimize + plan with fusion report.
    pub fn compile_mir(&self, mir: MirModule) -> CompileResult {
        let (mir, fusion) = self.optimize_with_report(mir);
        self.finish(mir, fusion)
    }

    /// Legacy entry: optimize an existing graph and plan buffers.
    pub fn compile_graph(&self, graph: Graph) -> CompileResult {
        self.compile_mir(MirModule::from_graph(graph))
    }

    /// Unified entry for [`GraphModule`] at any pipeline stage.
    pub fn compile_module(
        &self,
        module: GraphModule,
    ) -> Result<CompileResult, mahbot_rlx_ir::hir::LowerError> {
        match module.stage() {
            GraphStage::Hir => {
                let hir = module
                    .into_hir()
                    .expect("GraphModule stage() / into_hir mismatch");
                self.compile_hir(hir)
            }
            GraphStage::Mir => {
                let mir = module.into_mir()?;
                Ok(self.compile_mir(mir))
            }
            GraphStage::Lir => Ok(CompileResult {
                lir: module
                    .into_lir()
                    .expect("GraphModule stage() / into_lir mismatch"),
                fusion: FusionReport::default(),
            }),
        }
    }
}

impl From<&MemoryPlan> for LirBufferPlan {
    fn from(plan: &MemoryPlan) -> Self {
        // `in_place` is not carried: the LIR plan is built from the default
        // options, which never enable the rule, so there is no alias to record.
        LirBufferPlan {
            arena_size: plan.arena_size,
            assignments: plan
                .assignments
                .iter()
                .map(|(id, slot)| {
                    (
                        *id,
                        LirBufferSlot {
                            offset: slot.offset,
                            size: slot.size,
                        },
                    )
                })
                .collect(),
            schedule: plan.schedule.clone(),
            ..Default::default()
        }
    }
}

impl From<&LirBufferPlan> for MemoryPlan {
    fn from(plan: &LirBufferPlan) -> Self {
        MemoryPlan {
            arena_size: plan.arena_size,
            assignments: plan
                .assignments
                .iter()
                .map(|(id, slot)| {
                    (
                        *id,
                        memory::BufferSlot {
                            offset: slot.offset,
                            size: slot.size,
                        },
                    )
                })
                .collect(),
            schedule: plan.schedule.clone(),
            // LIR carries no in-place map: the compile pipeline plans with the
            // rule off, so the offsets it holds are never deliberate aliases.
            in_place: std::collections::HashMap::new(),
        }
    }
}

pub(crate) fn lir_buffer_plan_from_memory(
    graph: &Graph,
    plan: &MemoryPlan,
    alignment: usize,
) -> LirBufferPlan {
    let view_aliases = memory::collect_view_aliases(graph)
        .into_iter()
        .map(|(id, (root, byte_offset))| (id, LirViewAlias { root, byte_offset }))
        .collect();
    LirBufferPlan {
        arena_size: plan.arena_size,
        assignments: plan
            .assignments
            .iter()
            .map(|(id, slot)| {
                (
                    *id,
                    LirBufferSlot {
                        offset: slot.offset,
                        size: slot.size,
                    },
                )
            })
            .collect(),
        schedule: plan.schedule.clone(),
        view_aliases,
        phases: derive_phases(graph),
        io: LirIoManifest::collect(graph),
        alignment,
        dynamic_symbols: collect_dynamic_symbols(graph),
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
    fn pipeline_hir_to_lir() {
        let mut hir = HirModule::new("layer");
        let x = hir.input("x", f32_shape(&[2, 128]));
        let w = hir.param("w", f32_shape(&[128, 128]));
        let b = hir.param("b", f32_shape(&[128]));
        let h = hir.linear(x, w, Some(b), None, f32_shape(&[2, 128]));
        hir.outputs = vec![h];

        let pipe = CompilePipeline::new(FusionTarget::Cpu);
        let result = pipe.compile_hir(hir).expect("compile");
        assert!(result.lir.mir.len() <= 5);
        assert!(result.lir.arena_size() > 0);
        assert!(result.lir.buffers.bytes_saved() <= result.lir.buffers.total_unshared_bytes());
        assert!(result.fusion.fused_matmul_bias_act >= 1 || result.lir.mir.len() <= 5);
    }

    #[test]
    fn direct_hir_swiglu_emits_fused_op() {
        let mut hir = HirModule::new("ffn");
        let x = hir.input("x", f32_shape(&[4, 768]));
        let up_w = hir.param("up", f32_shape(&[768, 2048]));
        let gate_w = hir.param("gate", f32_shape(&[768, 2048]));
        let down_w = hir.param("down", f32_shape(&[2048, 768]));
        let out = hir.swiglu_ffn(x, up_w, gate_w, down_w, f32_shape(&[4, 768]));
        hir.outputs = vec![out];

        let pipe = CompilePipeline::new(FusionTarget::Cpu);
        let result = pipe.compile_hir(hir).expect("compile");
        let g = result.lir.mir.as_graph();
        assert!(
            g.nodes()
                .iter()
                .any(|n| matches!(n.op, Op::FusedSwiGLU { .. })),
            "direct HIR SwiGLU should lower to FusedSwiGLU"
        );
        assert!(result.fusion.missed_matmul_bias_act() == 0 || result.fusion.fused_swiglu >= 1);
    }

    #[test]
    fn compile_module_from_graph_define() {
        let module = GraphModule::define("ffn", |m| {
            let x = m.input("x", f32_shape(&[2, 64]));
            let w = m.param("w", f32_shape(&[64, 64]));
            m.linear(x, w, None, None, f32_shape(&[2, 64]))
        });
        assert_eq!(module.stage(), GraphStage::Hir);

        let pipe = CompilePipeline::new(FusionTarget::Cpu);
        let result = pipe.compile_module(module).expect("compile_module");
        assert!(result.lir.arena_size() > 0);
    }

    #[test]
    fn fusable_policy_leaves_room_for_passes() {
        let mut hir = HirModule::new("ffn").with_fusion_policy(FusionPolicy::Fusable);
        let x = hir.input("x", f32_shape(&[4, 768]));
        let up_w = hir.param("up", f32_shape(&[768, 2048]));
        let gate_w = hir.param("gate", f32_shape(&[768, 2048]));
        let down_w = hir.param("down", f32_shape(&[2048, 768]));
        let out = hir.swiglu_ffn(x, up_w, gate_w, down_w, f32_shape(&[4, 768]));
        hir.outputs = vec![out];

        let mir = CompilePipeline::lower_hir(hir).expect("lower");
        let g = mir.as_graph();
        assert!(g.nodes().iter().any(|n| matches!(n.op, Op::MatMul)));
        assert_eq!(g.len(), 9);

        let pipe = CompilePipeline::new(FusionTarget::Cpu);
        let result = pipe.compile_mir(mir);
        assert!(result.fusion.fused_swiglu >= 1);
    }

    #[test]
    fn lir_plan_includes_phases_io_and_fingerprint() {
        use mahbot_rlx_ir::phase::Phase;

        let mut hir = HirModule::new("stream");
        let x = hir.input("x", f32_shape(&[1, 8]));
        let w = hir.param("w", f32_shape(&[8, 4]));
        let mm = hir.linear(x, w, None, None, f32_shape(&[1, 4]));
        hir.set_outputs(vec![mm]);

        let result = CompilePipeline::new(FusionTarget::Cpu)
            .compile_hir(hir)
            .expect("compile");
        assert!(!result.lir.buffers.phases.is_empty());
        let input_id = result.lir.buffers.io.inputs[0].1;
        assert_eq!(
            result.lir.buffers.phases.get(input_id),
            Some(Phase::Prologue)
        );
        assert_eq!(result.lir.buffers.io.inputs.len(), 1);
        assert_eq!(result.lir.fingerprint(), result.lir.fingerprint());
        assert_eq!(result.lir.buffers.alignment, 64);
    }

    #[test]
    fn numeric_lint_catches_const_div_by_zero_through_pipeline() {
        // A constant `1.0 / 0.0` must be reported by the static lint whether
        // const-folding bakes it into an inf Constant or leaves the Div in
        // place — both are provable NaN sources with provenance.
        let mut g = Graph::new("bad");
        let one = g.add_node(
            Op::Constant {
                data: 1.0f32.to_le_bytes().to_vec(),
            },
            vec![],
            f32_shape(&[1]),
        );
        let zero = g.add_node(
            Op::Constant {
                data: 0.0f32.to_le_bytes().to_vec(),
            },
            vec![],
            f32_shape(&[1]),
        );
        let d = g.binary(mahbot_rlx_ir::op::BinaryOp::Div, one, zero, f32_shape(&[1]));
        g.set_outputs(vec![d]);

        let result = CompilePipeline::new(FusionTarget::Cpu).compile_graph(g);
        let lints = crate::numeric_lint::lint_numerics(result.lir.mir.as_graph());
        assert!(
            !lints.is_empty(),
            "compiled graph should surface the div-by-zero as a numeric lint"
        );
    }

    #[test]
    fn dynamic_graph_compiles_and_specializes() {
        use mahbot_rlx_ir::DimBinding;
        use mahbot_rlx_ir::infer::GraphExt as _;
        use mahbot_rlx_ir::sym;

        let mut g = Graph::new("dyn");
        let x = g.input("x", Shape::batch_seq_2d(sym::BATCH, sym::SEQ, DType::F32));
        // SEQ is this matmul's K, so the binding below has to agree with the
        // weight's row count. It did not: binding SEQ=16 against a `[4, 8]`
        // weight specialized to a `[2,16] × [4,8]` matmul, which the verifier
        // now rejects as `K mismatch: 16 vs 4`. Nothing caught it before —
        // `matmul_shape` said so all along and `infer_shape` dropped it at a
        // `.ok()`, so the test asserted that a K-mismatched graph plans and
        // sizes an arena, which it happily does.
        let w = g.param("w", Shape::new(&[16, 8], DType::F32));
        let y = g.mm(x, w);
        g.set_outputs(vec![y]);

        let pipe = CompilePipeline::new(FusionTarget::Cpu);
        let result = pipe.compile_graph(g);
        assert!(result.has_dynamic_dims());
        assert!(result.lir.buffers.dynamic_symbols.contains(&sym::SEQ));

        let bound = result.specialize(&pipe, &DimBinding::batch_seq(2, 16));
        assert!(bound.lir.is_fully_static());
        assert!(bound.lir.arena_size() > 0);
    }
}
