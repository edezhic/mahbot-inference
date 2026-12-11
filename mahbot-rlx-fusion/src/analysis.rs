// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Cached graph analyses with pass-driven invalidation.

use std::any::{Any, TypeId};
use std::collections::{HashMap, HashSet};

use mahbot_rlx_ir::{Graph, NodeId, OpKind};

/// A fact derived from a [`Graph`], cached by [`AnalysisManager`] until a pass
/// invalidates it.
///
/// Implementations must be pure functions of the graph — the cache assumes
/// that recomputing on an unchanged graph would produce an identical result.
pub trait Analysis: Any + Send + Sync {
    fn compute(graph: &Graph) -> Self
    where
        Self: Sized;

    fn name() -> &'static str
    where
        Self: Sized;
}

#[derive(Debug, Clone, Default)]
pub struct PreservedAnalyses {
    all: bool,
    ids: HashSet<TypeId>,
}

impl PreservedAnalyses {
    pub fn none() -> Self {
        Self {
            all: false,
            ids: HashSet::new(),
        }
    }

    pub fn all() -> Self {
        Self {
            all: true,
            ids: HashSet::new(),
        }
    }

    pub fn preserving<A: Analysis>() -> Self {
        Self::none().and::<A>()
    }

    pub fn and<A: Analysis>(mut self) -> Self {
        self.ids.insert(TypeId::of::<A>());
        self
    }

    pub fn preserves<A: Analysis>(&self) -> bool {
        self.all || self.ids.contains(&TypeId::of::<A>())
    }

    fn preserves_id(&self, id: TypeId) -> bool {
        self.all || self.ids.contains(&id)
    }

    pub fn is_all(&self) -> bool {
        self.all
    }
}

#[derive(Default)]
pub struct AnalysisManager {
    cache: HashMap<TypeId, Box<dyn Any + Send + Sync>>,
    /// Structural fingerprint the cached entries were computed against.
    ///
    /// Debug-only, and gated as such on purpose: it exists solely to serve the
    /// misuse assertion in [`get`](Self::get), while maintaining it costs a
    /// `graph.fingerprint()` — the most expensive hash in the crate. Left
    /// ungated it is computed and never read in release builds, which measured
    /// as ~20% of `fuse()` at 6k nodes.
    #[cfg(debug_assertions)]
    valid_for: Option<u64>,
    /// Debug-only: has the current baseline been checked against a real graph
    /// yet? Reset whenever the baseline moves. See [`AnalysisManager::get`].
    #[cfg(debug_assertions)]
    verified_against_baseline: bool,
    hits: usize,
    misses: usize,
}

impl AnalysisManager {
    /// Get `A` for `graph`, computing and caching it on first use.
    ///
    /// In debug builds this asserts that the graph has not silently changed
    /// underneath the cache — passing a rewritten graph without going through
    /// [`retain`](Self::retain) or [`invalidate_all`](Self::invalidate_all) is
    /// a bug that would otherwise surface as stale analysis data much later.
    ///
    /// The check runs **once per baseline**, not once per lookup: a structural
    /// fingerprint costs more than the analyses being cached, so verifying on
    /// every `get` would cost more than the cache saves even in debug builds.
    /// Each time [`retain`](Self::retain) re-baselines, the next `get`
    /// re-verifies.
    pub fn get<A: Analysis>(&mut self, graph: &Graph) -> &A {
        #[cfg(debug_assertions)]
        if !self.verified_against_baseline
            && let Some(expected) = self.valid_for
        {
            self.verified_against_baseline = true;
            debug_assert_eq!(
                expected,
                graph.fingerprint(),
                "AnalysisManager holds results for a different graph: the IR was \
                 rewritten without invalidating the cache. Run passes through \
                 `run_passes_tracked`, or call `invalidate_all` after an \
                 out-of-band edit."
            );
        }

        let id = TypeId::of::<A>();
        if !self.cache.contains_key(&id) {
            self.misses += 1;
            let computed = A::compute(graph);
            self.cache.insert(id, Box::new(computed));
            #[cfg(debug_assertions)]
            if self.valid_for.is_none() {
                self.valid_for = Some(graph.fingerprint());
            }
        } else {
            self.hits += 1;
        }

        self.cache
            .get(&id)
            .and_then(|boxed| boxed.downcast_ref::<A>())
            .expect("analysis cached under its own TypeId")
    }

    pub fn invalidate_all(&mut self) {
        self.cache.clear();
        #[cfg(debug_assertions)]
        {
            self.valid_for = None;
            self.verified_against_baseline = false;
        }
    }

    pub fn invalidate<A: Analysis>(&mut self) {
        self.cache.remove(&TypeId::of::<A>());
    }

    pub fn retain(&mut self, preserved: &PreservedAnalyses, fingerprint: impl FnOnce() -> u64) {
        if !preserved.is_all() {
            self.cache.retain(|id, _| preserved.preserves_id(*id));
        }
        #[cfg(debug_assertions)]
        {
            self.verified_against_baseline = false;
            self.valid_for = if self.cache.is_empty() {
                None
            } else {
                Some(fingerprint())
            };
        }
        #[cfg(not(debug_assertions))]
        let _ = fingerprint;
    }

    pub fn stats(&self) -> (usize, usize) {
        (self.hits, self.misses)
    }

    pub fn is_cached<A: Analysis>(&self) -> bool {
        self.cache.contains_key(&TypeId::of::<A>())
    }

    pub fn len(&self) -> usize {
        self.cache.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }
}

pub struct UseCounts {
    users: Vec<Vec<NodeId>>,
    counts: Vec<usize>,
    live: Vec<bool>,
    is_output: Vec<bool>,
}

impl Analysis for UseCounts {
    fn name() -> &'static str {
        "use_counts"
    }

    fn compute(graph: &Graph) -> Self {
        let n = graph.len();
        let mut users = vec![Vec::new(); n];
        let mut counts = vec![0usize; n];

        for node in graph.nodes() {
            let mut seen: Vec<NodeId> = Vec::with_capacity(node.inputs.len());
            for &input in &node.inputs {
                let idx = input.0 as usize;
                if idx >= n {
                    continue; // malformed graph; `verify` reports it properly
                }
                if !seen.contains(&input) {
                    seen.push(input);
                    users[idx].push(node.id);
                    counts[idx] += 1;
                }
            }
        }

        let mut live = vec![false; n];
        for out in &graph.outputs {
            if (out.0 as usize) < n {
                live[out.0 as usize] = true;
            }
        }
        for node in graph.nodes().iter().rev() {
            if live[node.id.0 as usize] {
                for &input in &node.inputs {
                    if (input.0 as usize) < n {
                        live[input.0 as usize] = true;
                    }
                }
            }
        }

        let mut is_output = vec![false; n];
        for out in &graph.outputs {
            if (out.0 as usize) < n {
                is_output[out.0 as usize] = true;
            }
        }

        Self {
            users,
            counts,
            live,
            is_output,
        }
    }
}

impl UseCounts {
    pub fn users(&self, id: NodeId) -> &[NodeId] {
        self.users
            .get(id.0 as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn use_count(&self, id: NodeId) -> usize {
        self.counts.get(id.0 as usize).copied().unwrap_or(0)
    }

    pub fn is_graph_output(&self, id: NodeId) -> bool {
        self.is_output.get(id.0 as usize).copied().unwrap_or(false)
    }

    /// True when `id` has exactly one consumer **and its value does not escape
    /// as a graph output** — the precondition almost every fusion pattern
    /// checks before absorbing a producer into its consumer.
    ///
    /// The output clause is load-bearing. Absorbing a producer deletes it, which
    /// is only sound when nothing else needs its value; an exported value is
    /// still needed even with a single consuming node. Without this, such a node
    /// is skipped during the rewrite with no replacement recorded, and
    /// `Rewriter::finish` panics mapping the outputs.
    ///
    /// Ordinary model graphs rarely export an interior value, which is why this
    /// went unnoticed. A graph that publishes activations as outputs —
    /// a checkpointing save half, or an instrumentation tap — hits
    /// it immediately.
    pub fn has_single_use(&self, id: NodeId) -> bool {
        self.use_count(id) == 1 && !self.is_graph_output(id)
    }

    pub fn is_live(&self, id: NodeId) -> bool {
        self.live.get(id.0 as usize).copied().unwrap_or(false)
    }

    pub fn dead_nodes(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.live
            .iter()
            .enumerate()
            .filter(|&(_, &live)| !live)
            .map(|(i, _)| NodeId(i as u32))
    }
}

/// [`UseCounts`] built on first use.
///
/// A fusion pass asks "how many consumers does this node have?" only once it
/// has a pattern candidate in hand — and most passes find no candidate at all
/// on any given graph. Building the relation eagerly at the top of every pass
/// costs an `O(edges)` sweep per pass to answer zero questions, which measured
/// as a **30% regression** on the CPU pipeline (6.4ms → 8.4ms at 6k nodes)
/// when it was done that way.
///
/// This defers the build to the first query, so a pass that never matches
/// pays nothing, and one that matches repeatedly still builds it once.
pub struct LazyUseCounts<'g> {
    source: Source<'g>,
    cell: std::cell::OnceCell<UseCounts>,
}

enum Source<'g> {
    Deferred(&'g Graph),
    Shared(&'g UseCounts),
}

impl<'g> LazyUseCounts<'g> {
    pub fn new(graph: &'g Graph) -> Self {
        Self {
            source: Source::Deferred(graph),
            cell: std::cell::OnceCell::new(),
        }
    }

    pub fn shared(uses: &'g UseCounts) -> Self {
        Self {
            source: Source::Shared(uses),
            cell: std::cell::OnceCell::new(),
        }
    }

    pub fn from_shared(shared: Option<&'g UseCounts>, graph: &'g Graph) -> Self {
        match shared {
            Some(uses) => Self::shared(uses),
            None => Self::new(graph),
        }
    }

    pub fn get(&self) -> &UseCounts {
        match self.source {
            Source::Shared(uses) => uses,
            Source::Deferred(graph) => self.cell.get_or_init(|| UseCounts::compute(graph)),
        }
    }

    pub fn was_built(&self) -> bool {
        self.cell.get().is_some()
    }

    pub fn users(&self, id: NodeId) -> &[NodeId] {
        self.get().users(id)
    }

    pub fn use_count(&self, id: NodeId) -> usize {
        self.get().use_count(id)
    }

    pub fn has_single_use(&self, id: NodeId) -> bool {
        self.get().has_single_use(id)
    }

    pub fn is_live(&self, id: NodeId) -> bool {
        self.get().is_live(id)
    }
}

pub struct OpKindIndex {
    by_kind: HashMap<OpKind, Vec<NodeId>>,
}

impl Analysis for OpKindIndex {
    fn name() -> &'static str {
        "op_kind_index"
    }

    fn compute(graph: &Graph) -> Self {
        let mut by_kind: HashMap<OpKind, Vec<NodeId>> = HashMap::new();
        for node in graph.nodes() {
            by_kind.entry(node.op.kind()).or_default().push(node.id);
        }
        Self { by_kind }
    }
}

impl OpKindIndex {
    pub fn contains(&self, kind: OpKind) -> bool {
        self.by_kind.contains_key(&kind)
    }

    pub fn contains_any(&self, kinds: &[OpKind]) -> bool {
        kinds.iter().any(|&k| self.contains(k))
    }

    pub fn nodes_of(&self, kind: OpKind) -> &[NodeId] {
        self.by_kind.get(&kind).map(Vec::as_slice).unwrap_or(&[])
    }

    pub fn distinct_kinds(&self) -> usize {
        self.by_kind.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::op::{Activation, BinaryOp};
    use mahbot_rlx_ir::{DType, Op, Shape};

    fn diamond() -> Graph {
        let mut g = Graph::new("diamond");
        let shape = Shape::new(&[4], DType::F32);
        let x = g.input("x", shape.clone());
        let gelu = g.add_node(Op::Activation(Activation::Gelu), vec![x], shape.clone());
        let relu = g.add_node(Op::Activation(Activation::Relu), vec![x], shape.clone());
        let add = g.add_node(Op::Binary(BinaryOp::Add), vec![gelu, relu], shape.clone());
        let _dead = g.add_node(Op::Activation(Activation::Neg), vec![x], shape);
        g.set_outputs(vec![add]);
        g
    }

    #[test]
    fn the_manager_caches_and_retains_only_what_is_preserved() {
        let g = diamond();
        let mut am = AnalysisManager::default();
        let _ = am.get::<UseCounts>(&g);
        let _ = am.get::<UseCounts>(&g);
        let _ = am.get::<OpKindIndex>(&g);
        assert_eq!(am.stats(), (1, 2), "one hit, two distinct computations");
        assert_eq!(am.len(), 2);

        am.retain(&PreservedAnalyses::preserving::<UseCounts>(), || {
            g.fingerprint()
        });
        assert_eq!(am.len(), 1);

        let (h0, m0) = am.stats();
        let _ = am.get::<UseCounts>(&g);
        let _ = am.get::<OpKindIndex>(&g);
        assert_eq!(am.stats(), (h0 + 1, m0 + 1));

        am.retain(&PreservedAnalyses::all(), || g.fingerprint());
        assert_eq!(am.len(), 2);
    }
}
