// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pass infrastructure — trait + pipeline runner.

use std::sync::{Arc, OnceLock, RwLock};

use mahbot_rlx_ir::{Graph, OpKind};

use crate::analysis::{AnalysisManager, OpKindIndex, PreservedAnalyses};

/// Whether a pass changed the IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IRStatus {
    /// The pass left the graph structurally identical.
    #[default]
    Unchanged,
    /// The pass rewrote the graph.
    Changed,
}

impl IRStatus {
    /// True when this is [`IRStatus::Changed`].
    pub fn changed(self) -> bool {
        self == IRStatus::Changed
    }
}

impl From<bool> for IRStatus {
    fn from(changed: bool) -> Self {
        if changed {
            IRStatus::Changed
        } else {
            IRStatus::Unchanged
        }
    }
}

impl From<IRStatus> for bool {
    fn from(status: IRStatus) -> Self {
        status.changed()
    }
}

impl std::ops::BitOr for IRStatus {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        IRStatus::from(self.changed() || rhs.changed())
    }
}

impl std::ops::BitOrAssign for IRStatus {
    fn bitor_assign(&mut self, rhs: Self) {
        *self = *self | rhs;
    }
}

/// What a pass produced, and what it did.
#[derive(Debug)]
pub struct PassResult {
    /// The transformed graph.
    pub graph: Graph,
    /// Whether [`graph`](Self::graph) differs from the input.
    pub ir_changed: IRStatus,
    /// Analyses the pass guarantees are still valid. Ignored when
    /// `ir_changed` is [`IRStatus::Unchanged`] — nothing can have gone stale.
    pub preserved: PreservedAnalyses,
}

impl PassResult {
    /// A result that changed nothing. Preserves every analysis.
    pub fn unchanged(graph: Graph) -> Self {
        Self {
            graph,
            ir_changed: IRStatus::Unchanged,
            preserved: PreservedAnalyses::all(),
        }
    }

    /// A result that rewrote the graph and invalidates every analysis.
    pub fn changed(graph: Graph) -> Self {
        Self {
            graph,
            ir_changed: IRStatus::Changed,
            preserved: PreservedAnalyses::none(),
        }
    }

    /// Build from an explicit status, choosing the matching default
    /// preservation set.
    pub fn from_status(graph: Graph, status: IRStatus) -> Self {
        match status {
            IRStatus::Unchanged => Self::unchanged(graph),
            IRStatus::Changed => Self::changed(graph),
        }
    }

    /// Narrow the preserved set (builder form).
    pub fn preserving(mut self, preserved: PreservedAnalyses) -> Self {
        self.preserved = preserved;
        self
    }
}

/// A graph-to-graph transformation pass.
pub trait Pass {
    /// Human-readable name for logging.
    fn name(&self) -> &str;

    /// Transform the graph. Returns a new graph (or the same if no changes).
    fn run(&self, graph: Graph) -> Graph;

    /// Transform the graph and report what happened. The default reports `Changed`: a
    /// fingerprint costs more than the whole-graph verification it would let the pass skip.
    fn run_with_status(&self, graph: Graph) -> PassResult {
        if !self.can_fire(&graph) {
            return PassResult::unchanged(graph);
        }
        PassResult::changed(self.run(graph))
    }

    /// Op kinds whose presence this pass requires in order to do anything.
    ///
    /// Declaring them is the cheap way to report status precisely: most
    /// `Lower*` passes already open `run` with exactly this scan and return the
    /// graph untouched, so lifting it here is behaviour-preserving and lets the
    /// runner skip re-verification and analysis invalidation for the ~18 of 19
    /// passes that do not fire on a typical graph.
    ///
    /// An empty slice (the default) means "no cheap pre-filter" — the pass is
    /// always run and conservatively reported as changing the IR.
    ///
    /// This is a **correctness claim**: naming a kind here asserts the pass is
    /// a no-op without it. Listing a kind the pass does not truly require would
    /// silently skip a lowering and surface later as a legalization failure, so
    /// only lift a scan the pass already performs.
    fn trigger_kinds(&self) -> &[OpKind] {
        &[]
    }

    /// Could this pass fire on `graph`? `true` when it declares no triggers.
    fn can_fire(&self, graph: &Graph) -> bool {
        let triggers = self.trigger_kinds();
        triggers.is_empty()
            || graph
                .nodes()
                .iter()
                .any(|n| triggers.contains(&n.op.kind()))
    }

    /// [`run_with_status`](Self::run_with_status) with access to cached
    /// analyses.
    ///
    /// The trigger check is answered from a cached [`OpKindIndex`] rather than
    /// walking the graph. That turns ~20 independent `O(n)` scans per pipeline
    /// into one index build plus `O(1)` lookups — and because a pass that does
    /// not fire preserves every analysis, the index survives to answer the
    /// next pass too.
    fn run_with_analyses(&self, graph: Graph, analyses: &mut AnalysisManager) -> PassResult {
        let triggers = self.trigger_kinds();
        if !triggers.is_empty() && !analyses.get::<OpKindIndex>(&graph).contains_any(triggers) {
            return PassResult::unchanged(graph);
        }
        self.run_after_gate(graph, analyses)
    }

    /// [`run_with_analyses`](Self::run_with_analyses) after the trigger gate.
    ///
    /// Passes that need cached analyses — such as
    /// [`UseCounts`](crate::analysis::UseCounts) — fetch them here; the default
    /// builds none and runs [`run_with_status`](Self::run_with_status).
    fn run_after_gate(&self, graph: Graph, _analyses: &mut AnalysisManager) -> PassResult {
        self.run_with_status(graph)
    }

    /// Run the pass and derive [`IRStatus`] by comparing structural
    /// fingerprints, ignoring whatever [`run_with_status`](Self::run_with_status)
    /// would report.
    ///
    /// Correct for any pass with no cooperation from it, at the price of two
    /// `O(graph)` hashes. Worth it only when a wrong "changed" costs more than
    /// that — the decomposition fixpoint in `mahbot_rlx_compile::rewrite` uses it
    /// because a spurious "changed" there means up to 16 wasted rebuild rounds.
    /// For ordinary pipeline use, prefer overriding `run_with_status`.
    fn run_detecting_change(&self, graph: Graph) -> PassResult {
        let before = graph.fingerprint();
        let graph = self.run(graph);
        let status = IRStatus::from(graph.fingerprint() != before);
        PassResult::from_status(graph, status)
    }
}

/// Registry of downstream-registered IR passes, run **after** the built-in
/// fusion pipeline (so core fusion invariants hold) but **before** backend
/// legalization (so a pass's output — e.g. a custom fused op — is still lowered
/// / legalized). Empty by default: zero cost until a downstream crate registers
/// one. This is the extension seam for custom fusion / rewrite rules without
/// editing the core pass list.
///
/// A registered pass should fast-path return the graph unchanged when its
/// trigger pattern is absent — it runs on *every* compiled graph in the process.
static IR_PASS_REGISTRY: OnceLock<RwLock<Vec<Arc<dyn Pass + Send + Sync>>>> = OnceLock::new();

fn ir_pass_registry() -> &'static RwLock<Vec<Arc<dyn Pass + Send + Sync>>> {
    IR_PASS_REGISTRY.get_or_init(|| RwLock::new(Vec::new()))
}

/// Register a downstream IR pass to run after the built-in fusion passes.
pub fn register_ir_pass(pass: Arc<dyn Pass + Send + Sync>) {
    ir_pass_registry().write().unwrap().push(pass);
}

/// Snapshot of registered downstream passes, in registration order.
pub fn registered_ir_passes() -> Vec<Arc<dyn Pass + Send + Sync>> {
    ir_pass_registry().read().unwrap().clone()
}

/// Run every registered downstream pass over `graph`, in registration order.
/// A no-op (returns the graph untouched) when none are registered.
pub fn run_registered_ir_passes(mut graph: Graph) -> Graph {
    for pass in registered_ir_passes() {
        let result = pass.run_with_status(graph);
        graph = result.graph;
        mahbot_rlx_ir::stamp_pass_origins(&mut graph, pass.name());
        // A pass that changed nothing cannot have broken an invariant that
        // held on entry, so the (debug-only, whole-graph) verifier is
        // redundant — and a no-op registered pass is the common case.
        if result.ir_changed.changed() {
            mahbot_rlx_ir::debug_assert_valid!(
                &graph,
                format!("after registered pass `{}`", pass.name())
            );
        }
    }
    graph
}

/// Run a sequence of passes, printing the graph after each if `verbose`.
///
/// When `RLX_FUSION_REPORT=1`, prints a `fusion_report::FusionReport`
/// comparing the input graph to the fused result.
///
/// In debug builds, the verifier (lifted from MAX) runs
/// after every pass via [`mahbot_rlx_ir::debug_assert_valid!`] — so any optimizer
/// bug that introduces a malformed graph is caught at the boundary where it
/// was introduced. In release builds the check is not compiled in.
pub fn run_passes(graph: Graph, passes: &[&dyn Pass], verbose: bool) -> Graph {
    let mut analyses = AnalysisManager::default();
    run_passes_tracked(graph, passes, verbose, &mut analyses).graph
}

/// [`run_passes`] threading an [`AnalysisManager`], and reporting whether any
/// pass in the sequence changed the IR.
///
/// The manager is invalidated per pass according to what that pass preserved,
/// so analyses computed by one pass survive into the next whenever it is sound
/// for them to. Callers that drive their own fixpoint loop (see
/// `mahbot_rlx_compile::rewrite`) should use this form: the returned [`IRStatus`] is
/// the loop's termination signal, replacing "did the unsupported-op set
/// shrink?" proxies.
pub fn run_passes_tracked(
    mut graph: Graph,
    passes: &[&dyn Pass],
    verbose: bool,
    analyses: &mut AnalysisManager,
) -> PassResult {
    let report = mahbot_rlx_ir::env::flag("RLX_FUSION_REPORT");
    let before = report.then(|| graph.clone());
    let mut overall = IRStatus::Unchanged;
    let mut fired: Vec<&str> = Vec::new();

    // The per-pass check below runs only after a pass that changed the IR, so
    // an invalid *input* graph used to be reported as broken "after pass X" —
    // whichever pass fired first. Record what was already wrong on entry (not
    // fatal: lowering passes legitimately repair some inputs, e.g. `LowerIf`)
    // so a failure that predates every pass is attributed to the input.
    #[cfg(debug_assertions)]
    let input_errors: Vec<String> = if passes.is_empty() {
        Vec::new()
    } else {
        mahbot_rlx_ir::verify::verify_all(&graph)
            .iter()
            .map(|e| e.to_string())
            .collect()
    };

    for pass in passes {
        if verbose {
            eprintln!("--- before {} ---\n{graph}", pass.name());
        }

        let result = pass.run_with_analyses(graph, analyses);
        graph = result.graph;
        overall |= result.ir_changed;

        // Unconditional: `stamp_pass_origins` only fills nodes whose origin is
        // still `None`, so it is idempotent and near-free once stamped — and
        // skipping it on the first pass would shift attribution.
        mahbot_rlx_ir::stamp_pass_origins(&mut graph, pass.name());

        if result.ir_changed.changed() {
            fired.push(pass.name());
            // Only re-verify what actually changed: a no-op pass cannot have
            // broken an invariant that held when it started.
            #[cfg(debug_assertions)]
            {
                let errors: Vec<String> = mahbot_rlx_ir::verify::verify_all(&graph)
                    .iter()
                    .map(|e| e.to_string())
                    .collect();
                if !errors.is_empty() {
                    let inherited = errors.iter().all(|e| input_errors.contains(e));
                    let stage = if inherited {
                        format!(
                            "the input graph (already invalid before any pass; first \
                             noticed after `{}`)",
                            pass.name()
                        )
                    } else {
                        format!("after pass `{}`", pass.name())
                    };
                    panic!("IR verifier failed at {stage}:\n  {}", errors.join("\n  "));
                }
            }
            analyses.retain(&result.preserved, || graph.fingerprint());
        }
    }

    if verbose {
        eprintln!("--- final ---\n{graph}");
    }
    if let Some(before) = before {
        eprintln!(
            "{}",
            crate::fusion_report::FusionReport::analyze(&before, &graph)
        );
        let (hits, misses) = analyses.stats();
        eprintln!(
            "passes: {} of {} changed the IR ({}); analyses: {hits} hits / {misses} computed",
            fired.len(),
            passes.len(),
            if fired.is_empty() {
                "none".to_string()
            } else {
                fired.join(", ")
            },
        );
    }

    PassResult {
        graph,
        ir_changed: overall,
        preserved: PreservedAnalyses::none(),
    }
}

#[cfg(test)]
mod status_tests {
    use super::*;
    use mahbot_rlx_ir::{DType, Op, Shape};

    fn one_node(name: &str) -> Graph {
        let mut g = Graph::new(name);
        let x = g.input("x", Shape::new(&[4], DType::F32));
        g.set_outputs(vec![x]);
        g
    }

    struct NoOp;
    impl Pass for NoOp {
        fn name(&self) -> &str {
            "noop"
        }
        fn run(&self, graph: Graph) -> Graph {
            graph
        }
        fn run_with_status(&self, graph: Graph) -> PassResult {
            PassResult::unchanged(graph)
        }
    }

    struct SilentNoOp;
    impl Pass for SilentNoOp {
        fn name(&self) -> &str {
            "silent_noop"
        }
        fn run(&self, graph: Graph) -> Graph {
            graph
        }
    }

    struct Rebuild;
    impl Pass for Rebuild {
        fn name(&self) -> &str {
            "rebuild"
        }
        fn run(&self, graph: Graph) -> Graph {
            let mut out = Graph::new(&graph.name);
            for node in graph.nodes() {
                out.add_node(node.op.clone(), node.inputs.clone(), node.shape.clone());
            }
            out.set_outputs(graph.outputs.clone());
            out
        }
        fn run_with_status(&self, graph: Graph) -> PassResult {
            PassResult::unchanged(self.run(graph))
        }
    }

    struct AppendNeg;
    impl Pass for AppendNeg {
        fn name(&self) -> &str {
            "append_neg"
        }
        fn run(&self, mut graph: Graph) -> Graph {
            let out = graph.outputs[0];
            let shape = graph.node(out).shape.clone();
            let neg = graph.add_node(
                Op::Activation(mahbot_rlx_ir::op::Activation::Neg),
                vec![out],
                shape,
            );
            graph.set_outputs(vec![neg]);
            graph
        }
    }

    #[test]
    fn the_detection_helper_reads_the_ir_not_the_value() {
        let noop = NoOp.run_detecting_change(one_node("g"));
        assert_eq!(noop.ir_changed, IRStatus::Unchanged);
        assert!(noop.preserved.is_all());

        let rebuilt = Rebuild.run_detecting_change(one_node("g"));
        assert_eq!(rebuilt.ir_changed, IRStatus::Unchanged);

        let edited = AppendNeg.run_detecting_change(one_node("g"));
        assert_eq!(edited.ir_changed, IRStatus::Changed);
        assert!(!edited.preserved.is_all());
    }

    #[test]
    fn the_default_is_conservative_not_clever() {
        // An unmodified `impl Pass` assumes the worst, so nothing downstream can
        // act on a stale analysis.
        let result = SilentNoOp.run_with_status(one_node("g"));
        assert_eq!(result.ir_changed, IRStatus::Changed);
        assert!(!result.preserved.is_all());

        assert_eq!(
            SilentNoOp.run_detecting_change(one_node("g")).ir_changed,
            IRStatus::Unchanged
        );
    }
}
