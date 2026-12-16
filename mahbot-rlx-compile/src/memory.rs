// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Memory planning — liveness analysis and buffer assignment.
//!
//! Tensors whose lifetimes do not overlap share arena bytes. The output is a
//! [`MemoryPlan`]: the arena's size and where each tensor lives within it.

use mahbot_rlx_ir::{Graph, NodeId, Op};
use std::collections::HashMap;

/// Extra bytes reserved after Input/Param/Constant slots so a kernel that writes
/// past its logical size cannot stomp the next arena slot.
const BOUNDARY_TAIL_GUARD_BYTES: usize = 128;

fn boundary_min_slot_bytes(op: &mahbot_rlx_ir::Op, alignment: usize) -> usize {
    if matches!(
        op,
        mahbot_rlx_ir::Op::Input { .. }
            | mahbot_rlx_ir::Op::Param { .. }
            | mahbot_rlx_ir::Op::Constant { .. }
    ) {
        alignment.max(1)
    } else {
        0
    }
}

fn boundary_tail_guard(op: &mahbot_rlx_ir::Op, alignment: usize) -> usize {
    if matches!(
        op,
        mahbot_rlx_ir::Op::Input { .. }
            | mahbot_rlx_ir::Op::Param { .. }
            | mahbot_rlx_ir::Op::Constant { .. }
    ) {
        alignment.max(BOUNDARY_TAIL_GUARD_BYTES)
    } else {
        0
    }
}

fn pure_view_offset(graph: &Graph, node: &mahbot_rlx_ir::Node) -> Option<(NodeId, usize)> {
    match &node.op {
        Op::Reshape { .. } => Some((node.inputs[0], 0)),
        Op::KvAppend { .. } => Some((node.inputs[0], 0)),
        Op::DynamicUpdateSlice { .. } => Some((node.inputs[0], 0)),
        Op::Cast { to } => {
            let parent = graph.node(node.inputs[0]);
            if parent.shape.dtype() == *to {
                Some((node.inputs[0], 0))
            } else {
                None
            }
        }
        Op::Narrow {
            axis,
            start,
            len: _,
        } if graph.node(node.inputs[0]).shape.dims()[..*axis]
            .iter()
            .all(|d| matches!(d, mahbot_rlx_ir::Dim::Static(1))) =>
        {
            let parent = graph.node(node.inputs[0]);
            let inner_elems: usize = (*axis + 1..parent.shape.rank())
                .map(|i| parent.shape.dim(i).unwrap_static())
                .product();
            let dt_bytes = parent.shape.dtype().size_bytes();
            Some((node.inputs[0], start * inner_elems * dt_bytes))
        }
        _ => None,
    }
}

pub fn is_pure_view(graph: &Graph, node: &mahbot_rlx_ir::Node) -> bool {
    !matches!(node.op, Op::KvAppend { .. } | Op::DynamicUpdateSlice { .. })
        && pure_view_offset(graph, node).is_some()
}

/// A `Transpose(bank, [0,2,1])` that every reader folds away must not reserve arena: the
/// transposed bank is a second full copy of the weights that is never written or read.
/// One predicate shared with the backend, because planner and compiler must agree on exactly
/// which nodes vanish. Gated by [`MemoryPlanOptions::elide_bank_transposes`].
pub fn is_elidable_bank_transpose(graph: &Graph, node: &mahbot_rlx_ir::Node) -> bool {
    is_elidable_bank_transpose_gated(graph, node, false)
}

pub fn is_elidable_bank_transpose_gated(
    graph: &Graph,
    node: &mahbot_rlx_ir::Node,
    require_small_m: bool,
) -> bool {
    if !matches!(&node.op, Op::Transpose { perm } if perm.as_slice() == [0, 2, 1])
        || node.shape.rank() != 3
        || node.shape.dtype() != mahbot_rlx_ir::DType::F32
        || graph.outputs.contains(&node.id)
    {
        return false;
    }
    let mut readers = 0usize;
    for n in graph.nodes() {
        for (slot, &i) in n.inputs.iter().enumerate() {
            if i != node.id {
                continue;
            }
            readers += 1;
            let folds = slot == 1
                && matches!(n.op, Op::GroupedMatMul)
                && n.shape.dtype() == mahbot_rlx_ir::DType::F32;
            if !folds {
                return false;
            }
        }
    }
    if require_small_m {
        // Every reader must also be small enough for the decode-path kernel.
        for n in graph.nodes() {
            if !n.inputs.contains(&node.id) {
                continue;
            }
            let small = mahbot_rlx_ir::shape::grouped_matmul_dims(
                &graph.node(n.inputs[0]).shape,
                &graph.node(n.inputs[1]).shape,
                Some(&n.shape),
            )
            .map(|gd| gd.m <= SMALL_M_GROUPED)
            .unwrap_or(false);
            if !small {
                return false;
            }
        }
    }
    readers > 0
}

/// The `m` below which a grouped matmul counts as a decode-shaped one, shared with
/// the encoder so the planner and it cannot disagree about which nodes vanish.
pub const SMALL_M_GROUPED: usize = 4;

pub fn is_elidable_matmul_transpose(graph: &Graph, node: &mahbot_rlx_ir::Node) -> bool {
    if !is_matmul_fold_transpose(graph, node) {
        return false;
    }
    let mut reader: Option<&mahbot_rlx_ir::Node> = None;
    for n in graph.nodes() {
        for &i in &n.inputs {
            if i != node.id {
                continue;
            }
            if reader.is_some() {
                return false; // more than one use
            }
            reader = Some(n);
        }
    }
    reader.is_some_and(|mm| folds_into_matmul(graph, mm))
}

pub fn is_elidable_matmul_transpose_indexed(
    graph: &Graph,
    node: &mahbot_rlx_ir::Node,
    readers: &ReaderIndex,
) -> bool {
    is_matmul_fold_transpose(graph, node)
        && readers
            .sole_reader(node.id)
            .is_some_and(|mm| folds_into_matmul(graph, graph.node(mm)))
}

fn is_matmul_fold_transpose(graph: &Graph, node: &mahbot_rlx_ir::Node) -> bool {
    matches!(&node.op, Op::Transpose { perm } if perm.as_slice() == [1, 0])
        && node.shape.rank() == 2
        && !graph.outputs.contains(&node.id)
}

fn folds_into_matmul(graph: &Graph, mm: &mahbot_rlx_ir::Node) -> bool {
    matches!(mm.op, Op::MatMul)
        && mm.shape.dtype() == mahbot_rlx_ir::DType::F32
        && mm.inputs.len() >= 2
        && graph.node(mm.inputs[0]).shape.rank() == 2
        && graph.node(mm.inputs[1]).shape.rank() == 2
}

/// For every node: how many input slots read it (a node reading it twice counts
/// twice) and the first node that does, in graph order.
pub struct ReaderIndex(HashMap<NodeId, (usize, NodeId)>);

impl ReaderIndex {
    pub fn new(graph: &Graph) -> Self {
        let mut readers: HashMap<NodeId, (usize, NodeId)> = HashMap::new();
        for n in graph.nodes() {
            for &i in &n.inputs {
                readers.entry(i).or_insert((0, n.id)).0 += 1;
            }
        }
        Self(readers)
    }

    pub fn sole_reader(&self, id: NodeId) -> Option<NodeId> {
        match self.0.get(&id) {
            Some(&(1, reader)) => Some(reader),
            _ => None,
        }
    }
}

pub fn is_elidable_folded_transpose(graph: &Graph, node: &mahbot_rlx_ir::Node) -> bool {
    is_elidable_folded_transpose_gated(graph, node, false)
}

pub fn is_elidable_folded_transpose_gated(
    graph: &Graph,
    node: &mahbot_rlx_ir::Node,
    require_small_m: bool,
) -> bool {
    is_elidable_bank_transpose_gated(graph, node, require_small_m)
        || (!require_small_m && is_elidable_matmul_transpose(graph, node))
}

#[derive(Debug, Clone)]
pub struct BufferSlot {
    pub offset: usize,
    pub size: usize,
}

#[derive(Debug, Clone)]
pub struct MemoryPlan {
    pub arena_size: usize,
    pub assignments: HashMap<NodeId, BufferSlot>,
    /// Node execution order (topological): the order ops run in.
    pub schedule: Vec<NodeId>,
    pub in_place: HashMap<NodeId, NodeId>,
}

impl MemoryPlan {
    pub fn total_unshared_bytes(&self) -> usize {
        self.assignments
            .iter()
            .filter(|(id, _)| !self.in_place.contains_key(id))
            .map(|(_, slot)| slot.size)
            .sum()
    }

    pub fn bytes_saved(&self) -> usize {
        self.total_unshared_bytes().saturating_sub(self.arena_size)
    }

    /// The node whose slot holds `id`'s bytes: `id` folded through its view parent
    /// and then through [`Self::in_place`]. Two ids with the same root share storage,
    /// and a consumer must compare roots, not ids.
    pub fn storage_root(
        &self,
        id: NodeId,
        view_aliases: &HashMap<NodeId, (NodeId, usize)>,
    ) -> NodeId {
        let root = view_aliases.get(&id).map_or(id, |(root, _)| *root);
        self.in_place.get(&root).copied().unwrap_or(root)
    }

    pub fn report(&self) -> String {
        let mut rows: Vec<(usize, usize, NodeId)> = self
            .assignments
            .iter()
            .map(|(id, slot)| (slot.offset, slot.size, *id))
            .collect();
        rows.sort();
        let mut out = String::new();
        out.push_str(&format!(
            "# arena_size={} total_unshared={} saved={}\n",
            self.arena_size,
            self.total_unshared_bytes(),
            self.bytes_saved()
        ));
        out.push_str("# offset\tsize\tnode\n");
        for (off, sz, id) in rows {
            out.push_str(&format!("{off}\t{sz}\t{id}\n"));
        }
        out
    }
}

pub use mahbot_rlx_ir::arena_range::ByteRange;

#[derive(Debug, Clone, Copy)]
pub struct ScheduleRead {
    pub range: ByteRange,
    pub produced_at: usize,
}

#[derive(Debug, Clone, Default)]
pub struct StepIo {
    pub label: &'static str,
    pub writes: Vec<ByteRange>,
    pub reads: Vec<ScheduleRead>,
    /// Set when this step's IO could not be enumerated: reported as
    /// [`ScheduleHazard::Unverifiable`], never as touching nothing.
    pub opaque: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduleHazard {
    Clobbered {
        read_step: usize,
        produced_at: usize,
        clobber_step: usize,
        clobber_label: &'static str,
        /// The overlapping bytes.
        range: ByteRange,
    },
    InPlace {
        step: usize,
        label: &'static str,
        /// The overlapping bytes.
        range: ByteRange,
    },
    AliasedWrites {
        step: usize,
        label: &'static str,
        /// The overlapping bytes.
        range: ByteRange,
    },
    Unverifiable {
        step: usize,
        label: &'static str,
    },
}

/// The planner reasons about the op order it was *given*; backends then rewrite
/// that order (fusing, unfusing, eliding, hoisting) after planning, so
/// runs. The shared invariant:
/// catches none of it — a step's write set is not the node it nominally computes.
pub fn schedule_hazards(steps: &[StepIo]) -> Vec<ScheduleHazard> {
    let mut out = Vec::new();
    let mut opaque_reported = vec![false; steps.len()];
    for (c, step) in steps.iter().enumerate() {
        for (i, a) in step.writes.iter().enumerate() {
            for b in &step.writes[i + 1..] {
                if a.overlaps(b) {
                    out.push(ScheduleHazard::AliasedWrites {
                        step: c,
                        label: step.label,
                        range: *a,
                    });
                }
            }
        }
        for r in &step.reads {
            for w in &step.writes {
                if r.range.overlaps(w) {
                    out.push(ScheduleHazard::InPlace {
                        step: c,
                        label: step.label,
                        range: *w,
                    });
                }
            }
        }
        for r in &step.reads {
            let lo = r.produced_at.saturating_add(1);
            for (m, mid) in steps.iter().enumerate().take(c).skip(lo) {
                if mid.opaque {
                    if !opaque_reported[m] {
                        opaque_reported[m] = true;
                        out.push(ScheduleHazard::Unverifiable {
                            step: m,
                            label: mid.label,
                        });
                    }
                    continue;
                }
                for w in &mid.writes {
                    if w.overlaps(&r.range) {
                        out.push(ScheduleHazard::Clobbered {
                            read_step: c,
                            produced_at: r.produced_at,
                            clobber_step: m,
                            clobber_label: mid.label,
                            range: *w,
                        });
                    }
                }
            }
        }
    }
    out
}

pub fn collect_view_aliases(graph: &Graph) -> HashMap<NodeId, (NodeId, usize)> {
    let mut out = HashMap::new();
    for node in graph.nodes() {
        if pure_view_offset(graph, node).is_some() {
            let (root, off) = resolve_view_root(graph, node.id);
            out.insert(node.id, (root, off));
        }
    }
    out
}

fn resolve_view_root(graph: &Graph, mut id: NodeId) -> (NodeId, usize) {
    let mut total_offset = 0usize;
    loop {
        let node = graph.node(id);
        match pure_view_offset(graph, node) {
            Some((parent, off)) => {
                total_offset += off;
                id = parent;
            }
            None => return (id, total_offset),
        }
    }
}

/// The planner is deliberately conservative (it extends liveness for every
/// folding one the planner did not extend corrupts.
#[derive(Debug, Default, Clone)]
pub struct Conv3dEpilogueFolds {
    /// `absorbed[n] = conv`: `n`'s buffer is written by `conv`, earlier in the
    /// schedule than `n`'s own step, so `n` must be live from `conv` onward.
    pub absorbed: HashMap<NodeId, NodeId>,
    /// `read_through[t] = conv`: `conv` gathers from `t` directly, after the node
    /// that nominally consumed `t` has run, so `t` must live to `conv`.
    pub read_through: HashMap<NodeId, NodeId>,
}

pub fn conv3d_epilogue_folds(graph: &Graph) -> Conv3dEpilogueFolds {
    use mahbot_rlx_ir::op::BinaryOp;
    let mut out = Conv3dEpilogueFolds::default();
    let mut uses: HashMap<NodeId, u32> = HashMap::new();
    for n in graph.nodes() {
        for &i in &n.inputs {
            *uses.entry(i).or_insert(0) += 1;
        }
    }
    let is_conv3d = |id: NodeId| {
        let n = graph.node(id);
        match &n.op {
            Op::Conv3d { .. } => true,
            Op::FusedConvBiasAct {
                activation: None,
                has_residual: false,
                ..
            } => n.shape.rank() == 5 && n.inputs.len() == 3,
            _ => false,
        }
    };
    let scalar_const = |id: NodeId| -> bool {
        matches!(&graph.node(id).op, Op::Constant { data } if data.len() == 4)
    };

    for node in graph.nodes() {
        if matches!(node.op, Op::Binary(BinaryOp::Max)) && node.inputs.len() == 2 {
            for (ci, mi) in [(0usize, 1usize), (1, 0)] {
                let (c, m) = (node.inputs[ci], node.inputs[mi]);
                if !is_conv3d(c) {
                    continue;
                }
                let mn = graph.node(m);
                if !matches!(mn.op, Op::Binary(BinaryOp::Mul)) || mn.inputs.len() != 2 {
                    continue;
                }
                let k = if mn.inputs[0] == c {
                    mn.inputs[1]
                } else if mn.inputs[1] == c {
                    mn.inputs[0]
                } else {
                    continue;
                };
                if !scalar_const(k) || uses.get(&c) != Some(&2) || uses.get(&m) != Some(&1) {
                    continue;
                }
                if graph.outputs.contains(&c) || graph.outputs.contains(&m) {
                    continue;
                }
                out.absorbed.insert(node.id, c);
                out.absorbed.insert(m, c);
                break;
            }
        }
        if is_conv3d(node.id) {
            let cat_id = node.inputs[0];
            let cat = graph.node(cat_id);
            if let Op::Concat { axis: 1 } = &cat.op
                && cat.inputs.len() == 2
                && uses.get(&cat_id) == Some(&1)
                && !graph.outputs.contains(&cat_id)
            {
                for &src in &cat.inputs {
                    out.read_through.insert(src, node.id);
                }
                let a = cat.inputs[0];
                if let Op::Reshape { .. } = &graph.node(a).op {
                    let e = graph.node(a).inputs[0];
                    if let Op::Expand { .. } = &graph.node(e).op {
                        let r = graph.node(e).inputs[0];
                        if let Op::Reshape { .. } = &graph.node(r).op {
                            out.read_through.insert(graph.node(r).inputs[0], node.id);
                        }
                    }
                }
            }
        }
    }
    out
}

fn extend_conv3d_epilogue_fold_liveness(
    graph: &Graph,
    ranges: &mut HashMap<NodeId, (usize, usize)>,
) {
    let folds = conv3d_epilogue_folds(graph);
    if mahbot_rlx_ir::env::flag("RLX_FOLD_LIVENESS_DEBUG") {
        eprintln!(
            "[fold-liveness] absorbed={} read_through={}",
            folds.absorbed.len(),
            folds.read_through.len()
        );
    }
    if folds.absorbed.is_empty() && folds.read_through.is_empty() {
        return;
    }
    let step_of: HashMap<NodeId, usize> = graph
        .nodes()
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id, i))
        .collect();
    // An absorbed node is written by its convolution, not at its own step.
    for (&absorbed, &conv) in &folds.absorbed {
        let Some(&cs) = step_of.get(&conv) else {
            continue;
        };
        if let Some(r) = ranges.get_mut(&absorbed) {
            r.0 = r.0.min(cs);
        }
    }
    // A read-through tensor must survive to the convolution that gathers it.
    for (&tensor, &conv) in &folds.read_through {
        let Some(&cs) = step_of.get(&conv) else {
            continue;
        };
        let (root, _) = resolve_view_root(graph, tensor);
        if let Some(r) = ranges.get_mut(&root) {
            r.1 = r.1.max(cs);
        }
        if root != tensor
            && let Some(r) = ranges.get_mut(&tensor)
        {
            r.1 = r.1.max(cs);
        }
    }
}

#[allow(dead_code)]
fn compute_live_ranges(graph: &Graph) -> HashMap<NodeId, (usize, usize)> {
    compute_live_ranges_opts(graph, true)
}

fn compute_live_ranges_opts(
    graph: &Graph,
    pin_output_ancestors: bool,
) -> HashMap<NodeId, (usize, usize)> {
    let mut ranges: HashMap<NodeId, (usize, usize)> = HashMap::new();

    for (step, node) in graph.nodes().iter().enumerate() {
        ranges.entry(node.id).or_insert((step, step));

        for &input in &node.inputs {
            let (root, _off) = resolve_view_root(graph, input);
            ranges.entry(root).and_modify(|r| r.1 = r.1.max(step));
            // Also track the view so it is not left dangling.
            if root != input {
                ranges.entry(input).and_modify(|r| r.1 = r.1.max(step));
            }
            // A transpose folded into this matmul is never executed: its input is
            // read here, not where the transpose stood.
            let src = graph.node(input);
            if is_elidable_folded_transpose(graph, src) {
                let (root, _off) = resolve_view_root(graph, src.inputs[0]);
                ranges.entry(root).and_modify(|r| r.1 = r.1.max(step));
                if root != src.inputs[0] {
                    ranges
                        .entry(src.inputs[0])
                        .and_modify(|r| r.1 = r.1.max(step));
                }
            }
        }
    }

    let last_step = graph.len();
    for &out in &graph.outputs {
        let (root, _off) = resolve_view_root(graph, out);
        ranges.entry(root).and_modify(|r| r.1 = last_step);
        if root != out {
            ranges.entry(out).and_modify(|r| r.1 = last_step);
        }
    }

    {
        let mut stack: Vec<NodeId> = graph.outputs.clone();
        let mut seen = std::collections::HashSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            let (root, _) = resolve_view_root(graph, id);
            ranges.entry(root).and_modify(|r| r.1 = last_step);
            if root != id {
                ranges.entry(id).and_modify(|r| r.1 = last_step);
            }
            // Walking the full transitive ancestor DAG pins almost every node of a
            // HiFi-GAN decoder hit a 5 GB arena). `pin_output_ancestors=false` keeps
            // only the read-back protection, which suffices for in-order executors.
            if pin_output_ancestors {
                for &input in &graph.node(id).inputs {
                    stack.push(input);
                }
            }
        }
    }

    for node in graph.nodes() {
        if matches!(
            node.op,
            mahbot_rlx_ir::Op::Param { .. }
                | mahbot_rlx_ir::Op::Input { .. }
                | mahbot_rlx_ir::Op::Constant { .. }
        ) {
            ranges.entry(node.id).and_modify(|r| {
                r.0 = 0;
                r.1 = last_step;
            });
        }
    }

    ranges
}

/// Keep packed `[B,S,3,H,D]` QKV parents alive through Attention: liveness ends
/// after the Narrow ops, but the fused paths still read Q/K/V from the parent.
fn extend_node_chain_liveness_to_end(
    graph: &Graph,
    ranges: &mut HashMap<NodeId, (usize, usize)>,
    start: NodeId,
    last_step: usize,
) {
    let mut stack = vec![start];
    let mut seen = std::collections::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let (root, _) = resolve_view_root(graph, id);
        ranges.entry(root).and_modify(|r| r.1 = last_step);
        if root != id {
            ranges.entry(id).and_modify(|r| r.1 = last_step);
        }
        for &input in &graph.node(id).inputs {
            stack.push(input);
        }
    }
}

/// `last_step`, stopping at the first node that owns its storage.
fn extend_view_chain_liveness_to_end(
    graph: &Graph,
    ranges: &mut HashMap<NodeId, (usize, usize)>,
    start: NodeId,
    last_step: usize,
) {
    let mut id = start;
    loop {
        ranges.entry(id).and_modify(|r| r.1 = last_step);
        match pure_view_offset(graph, graph.node(id)) {
            Some((parent, _)) => id = parent,
            None => break,
        }
    }
}

fn extend_static_weight_pack_liveness(graph: &Graph, ranges: &mut HashMap<NodeId, (usize, usize)>) {
    let last_step = graph.len();
    let mut memo: HashMap<NodeId, bool> = HashMap::new();
    for node in graph.nodes() {
        if !is_static_weight_tensor(graph, node.id, &mut memo) {
            continue;
        }
        // Params/Constants are already boundary-pinned; extend derived packs.
        if matches!(
            &node.op,
            Op::Param { .. } | Op::Constant { .. } | Op::Input { .. }
        ) {
            continue;
        }
        ranges
            .entry(node.id)
            .and_modify(|r| *r = (0usize, last_step));
    }
}

pub fn static_weight_pack_skip_enabled() -> bool {
    mahbot_rlx_ir::env::flag_or("RLX_STATIC_WEIGHT_PACK", true)
}

/// Public because a backend skipping a pack on later `run()`s relies on exactly
/// the pin this decides: a backend-local copy can drift, arming the skip for a
/// pack the planner never pinned. Necessary, not sufficient.
pub fn is_static_weight_tensor(
    graph: &Graph,
    id: NodeId,
    memo: &mut HashMap<NodeId, bool>,
) -> bool {
    if let Some(&v) = memo.get(&id) {
        return v;
    }
    let node = graph.node(id);
    let v = match &node.op {
        Op::Param { .. } | Op::Constant { .. } => true,
        Op::Input { .. } => false,
        Op::Cast { .. }
        | Op::Reshape { .. }
        | Op::Transpose { .. }
        | Op::Narrow { .. }
        | Op::Expand { .. }
        | Op::Activation(_)
        | Op::Concat { .. } => {
            !node.inputs.is_empty()
                && node
                    .inputs
                    .iter()
                    .all(|&inp| is_static_weight_tensor(graph, inp, memo))
        }
        Op::Binary(_) | Op::Where | Op::Fma => node
            .inputs
            .iter()
            .all(|&inp| is_static_weight_tensor(graph, inp, memo)),
        _ => false,
    };
    memo.insert(id, v);
    v
}

/// `RLX_ARENA_PIN_HOST_STRUCTURE=1` forces it on for debugging.
static PIN_HOST_STRUCTURE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub fn set_pin_host_structure(on: bool) {
    PIN_HOST_STRUCTURE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// One `RLX_ARENA_NO_REUSE_OPS` entry: an op-variant name, optionally narrowed to a
/// contiguous index range among the nodes of that kind in topo order.
#[derive(Debug, Clone)]
struct NoReuseSpec {
    name: String,
    range: Option<(usize, usize)>,
}

impl NoReuseSpec {
    fn selects(&self, idx: usize) -> bool {
        match self.range {
            None => true,
            Some((lo, hi)) => idx >= lo && idx <= hi,
        }
    }
}

fn no_reuse_op_filter() -> Option<Vec<NoReuseSpec>> {
    let raw = mahbot_rlx_ir::env::var("RLX_ARENA_NO_REUSE_OPS")?;
    let list: Vec<NoReuseSpec> = raw
        .split(',')
        .filter_map(|entry| {
            let entry = entry.trim();
            if entry.is_empty() {
                return None;
            }
            let (name, range) = match entry.split_once(':') {
                None => (entry, None),
                Some((n, span)) => {
                    let r = match span.split_once('-') {
                        Some((lo, hi)) => lo.trim().parse().ok().zip(hi.trim().parse().ok()),
                        None => span.trim().parse().ok().map(|i: usize| (i, i)),
                    };
                    (n, r)
                }
            };
            Some(NoReuseSpec {
                name: name.trim().to_ascii_lowercase(),
                range,
            })
        })
        .collect();
    (!list.is_empty()).then_some(list)
}

fn op_kind_name(op: &Op) -> &'static str {
    let dbg = format!("{op:?}");
    let name = dbg
        .split_once([' ', '(', '{'])
        .map(|(head, _)| head)
        .unwrap_or(dbg.as_str());
    OP_KIND_NAMES
        .iter()
        .copied()
        .find(|n| n.eq_ignore_ascii_case(name))
        .unwrap_or("Other")
}

const OP_KIND_NAMES: &[&str] = &[
    "Input",
    "Param",
    "Constant",
    "MatMul",
    "Binary",
    "Unary",
    "Activation",
    "Reduce",
    "Softmax",
    "Reshape",
    "Transpose",
    "Narrow",
    "Concat",
    "Expand",
    "Pad",
    "Slice",
    "Gather",
    "Cast",
    "LayerNorm",
    "RmsNorm",
    "GroupNorm",
    "Conv",
    "Pool",
    "Rope",
    "Attention",
    "Where",
    "Fma",
    "Compare",
    "ArgReduce",
    "ScatterAdd",
    "Tile",
    "Roll",
    "Clamp",
    "Trilu",
];

fn pin_host_structure() -> bool {
    PIN_HOST_STRUCTURE.load(std::sync::atomic::Ordering::Relaxed)
        || mahbot_rlx_ir::env::flag("RLX_ARENA_PIN_HOST_STRUCTURE")
}

fn extend_custom_op_input_liveness(
    graph: &Graph,
    ranges: &mut HashMap<NodeId, (usize, usize)>,
    dequant_host_fallback: bool,
) {
    let last_step = graph.len();
    for node in graph.nodes() {
        let Op::Custom {
            name, num_inputs, ..
        } = &node.op
        else {
            continue;
        };
        if !name.starts_with("onnx.") {
            continue;
        }
        let n = (*num_inputs as usize).min(node.inputs.len());
        for &input in &node.inputs[..n] {
            extend_node_chain_liveness_to_end(graph, ranges, input, last_step);
        }
    }
    if pin_host_structure() {
        for node in graph.nodes() {
            if matches!(
                &node.op,
                Op::Expand { .. } | Op::Concat { .. } | Op::Transpose { .. } | Op::Narrow { .. }
            ) {
                for &input in &node.inputs {
                    extend_view_chain_liveness_to_end(graph, ranges, input, last_step);
                }
                extend_view_chain_liveness_to_end(graph, ranges, node.id, last_step);
            }
        }
    }

    // ── diagnostic: pin slot reuse for selected op kinds only ───────────────
    // `RLX_ARENA_NO_REUSE_OPS=Transpose,Narrow` pins exactly those nodes and
    // their input chains, matching the `Op` variant name case-insensitively.
    if let Some(filter) = no_reuse_op_filter() {
        let mut matched = 0usize;
        // `Name:lo-hi` pins only the lo..=hi'th matching node in topo order.
        let mut seen: HashMap<&str, usize> = HashMap::new();
        for node in graph.nodes() {
            let kind = op_kind_name(&node.op);
            let lower = kind.to_ascii_lowercase();
            let Some(spec) = filter.iter().find(|f| f.name == lower) else {
                continue;
            };
            let idx = {
                let c = seen.entry(kind).or_insert(0);
                let i = *c;
                *c += 1;
                i
            };
            if !spec.selects(idx) {
                continue;
            }
            matched += 1;
            for &input in &node.inputs {
                extend_node_chain_liveness_to_end(graph, ranges, input, last_step);
            }
            extend_node_chain_liveness_to_end(graph, ranges, node.id, last_step);
        }
        let spec_list: Vec<String> = filter
            .iter()
            .map(|f| match f.range {
                None => f.name.clone(),
                Some((lo, hi)) => format!("{}:{lo}-{hi}", f.name),
            })
            .collect();
        eprintln!(
            "[arena] RLX_ARENA_NO_REUSE_OPS={} pinned {matched} node(s) of {}",
            spec_list.join(","),
            seen.iter()
                .map(|(k, v)| format!("{k}x{v}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        if matched == 0 {
            eprintln!(
                "[arena] WARNING: no node matched — the op names are Op variant names \
                 (Transpose, Narrow, Concat, Gather, MatMul, ...), so this run tells you nothing"
            );
        }
    }

    if dequant_host_fallback {
        for node in graph.nodes() {
            if matches!(
                &node.op,
                Op::DequantMatMul { .. } | Op::DequantGroupedMatMul { .. }
            ) && let Some(&x) = node.inputs.first()
            {
                extend_view_chain_liveness_to_end(graph, ranges, x, last_step);
            }
        }
    }
}

fn extend_onnx_duration_epilogue_liveness(
    graph: &Graph,
    ranges: &mut HashMap<NodeId, (usize, usize)>,
) {
    if !graph_exports_onnx_duration(graph) {
        return;
    }
    let last_step = graph.len();
    for &out in &graph.outputs {
        extend_node_chain_liveness_to_end(graph, ranges, out, last_step);
    }
    for node in graph.nodes() {
        let keep = match &node.op {
            Op::Custom { name, .. }
                if name == "onnx.ConcatFromSequence" || name == "onnx.KittenConcatFromSequence" =>
            {
                true
            }
            Op::Expand { .. } => node.shape.dtype() == mahbot_rlx_ir::DType::I64,
            Op::Cast { to, .. } => *to == mahbot_rlx_ir::DType::I64,
            Op::Where => node.shape.dtype() == mahbot_rlx_ir::DType::I64,
            Op::Binary(_) => node.shape.dtype() == mahbot_rlx_ir::DType::I64,
            _ => node.shape.dtype() == mahbot_rlx_ir::DType::I64 && node.shape.rank() <= 2,
        };
        if keep {
            extend_node_chain_liveness_to_end(graph, ranges, node.id, last_step);
            ranges.entry(node.id).and_modify(|r| r.1 = last_step);
        }
    }
}

fn graph_exports_onnx_duration(graph: &Graph) -> bool {
    graph
        .outputs
        .iter()
        .any(|&id| graph.node(id).shape.dtype() == mahbot_rlx_ir::DType::I64)
}

#[allow(dead_code)]
fn graph_uses_onnx_duration_epilogue(graph: &Graph) -> bool {
    if graph.nodes().iter().any(|node| {
        matches!(
            &node.op,
            Op::Custom { name, .. }
                if name == "onnx.ConcatFromSequence"
                    || name == "onnx.KittenConcatFromSequence"
        )
    }) {
        return true;
    }
    graph_exports_onnx_duration(graph)
}

fn extend_packed_qkv_parent_liveness(graph: &Graph, ranges: &mut HashMap<NodeId, (usize, usize)>) {
    for (step, node) in graph.nodes().iter().enumerate() {
        let mahbot_rlx_ir::Op::Attention { .. } = &node.op else {
            continue;
        };
        if node.inputs.len() < 3 {
            continue;
        }
        let Some((parent, _, _)) = mahbot_rlx_ir::detect_packed_bshd_qkv_attention(
            graph,
            node.inputs[0],
            node.inputs[1],
            node.inputs[2],
        ) else {
            continue;
        };
        let (root, _) = resolve_view_root(graph, parent);
        ranges.entry(root).and_modify(|r| r.1 = r.1.max(step));
        if root != parent {
            ranges.entry(parent).and_modify(|r| r.1 = r.1.max(step));
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryPlanOptions {
    pub allocate_params: bool,
    pub allocate_inputs: bool,
    pub allocate_constants: bool,
    pub arena_no_reuse: bool,
    /// When true (default), pin the *entire* transitive ancestor DAG of the graph
    /// outputs to the final step: conservative for out-of-order execution, but it
    /// destroys slot reuse on deep feed-forward graphs. In-order executors (CPU,
    /// wgpu) set it false — only the outputs are pinned.
    pub pin_output_ancestors: bool,
    pub dequant_host_fallback: bool,
    /// When true, do not reserve arena for transposes the backend will fold into
    /// GEMM trans-flags (see [`is_elidable_folded_transpose`]). Off by default: a
    /// backend that does not fold would execute into an unallocated buffer.
    pub elide_bank_transposes: bool,
    pub fold_conv3d_epilogue: bool,
    pub elide_requires_small_m: bool,
    /// Liveness alone cannot: an input dies at its consumer's step, so the ranges
    /// touch even though every elementwise step reads element `i` and writes
    /// element `i`. Refusals are listed on `elementwise_in_place_chains`.
    pub elementwise_in_place: bool,
}

impl MemoryPlanOptions {
    pub fn inference() -> Self {
        Self {
            allocate_params: true,
            allocate_inputs: true,
            allocate_constants: true,
            arena_no_reuse: mahbot_rlx_ir::env::var("RLX_ARENA_NO_REUSE")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
            pin_output_ancestors: true,
            dequant_host_fallback: true,
            elide_bank_transposes: false,
            fold_conv3d_epilogue: false,
            elide_requires_small_m: false,
            elementwise_in_place: false,
        }
    }
}

impl Default for MemoryPlanOptions {
    fn default() -> Self {
        Self::inference()
    }
}

#[inline]
fn plans_boundary_buffer(op: &mahbot_rlx_ir::Op, opts: MemoryPlanOptions) -> bool {
    match op {
        mahbot_rlx_ir::Op::Param { .. } => opts.allocate_params,
        mahbot_rlx_ir::Op::Input { .. } => opts.allocate_inputs,
        mahbot_rlx_ir::Op::Constant { .. } => opts.allocate_constants,
        _ => true,
    }
}

pub fn plan_memory(graph: &Graph) -> MemoryPlan {
    plan_memory_aligned(graph, 64)
}

pub fn plan_memory_with_options(
    graph: &Graph,
    alignment: usize,
    opts: MemoryPlanOptions,
) -> MemoryPlan {
    plan_memory_aligned_inner(graph, alignment, opts, ArenaWidthPolicy::Native)
}

/// [`plan_memory_with_options`] with the width policy spelled out, for a backend
/// whose kernel coverage is not plain [`ArenaWidthPolicy::Native`].
pub fn plan_memory_with_options_policy(
    graph: &Graph,
    alignment: usize,
    opts: MemoryPlanOptions,
    policy: ArenaWidthPolicy,
) -> MemoryPlan {
    plan_memory_aligned_inner(graph, alignment, opts, policy)
}

pub fn plan_memory_aligned(graph: &Graph, alignment: usize) -> MemoryPlan {
    plan_memory_aligned_inner(
        graph,
        alignment,
        MemoryPlanOptions::default(),
        ArenaWidthPolicy::Native,
    )
}

/// The output-ancestor pin [`plan_memory_f32_uniform`] derives — host indexing plus
/// the `RLX_PIN_OUTPUT_ANCESTORS` override that planner alone honours.
fn f32_uniform_output_ancestor_pin(graph: &Graph) -> bool {
    graph_has_host_indexing(graph)
        || mahbot_rlx_ir::env::var("RLX_PIN_OUTPUT_ANCESTORS").as_deref() == Some("1")
}

/// Liveness-aware planning with every slot sized as `num_elements * 4` bytes.
///
/// When the graph has host indexing (`ScatterNd` / `Gather*`), keep the
/// output-ancestor pin: unpinning lets later GPU ops reuse slots that a
/// mid-schedule CPU indexing thunk still needs to read.
pub fn plan_memory_f32_uniform(graph: &Graph, alignment: usize) -> MemoryPlan {
    let pin = f32_uniform_output_ancestor_pin(graph);
    let opts = MemoryPlanOptions {
        pin_output_ancestors: pin,
        ..MemoryPlanOptions::default()
    };
    plan_memory_aligned_inner(graph, alignment, opts, ArenaWidthPolicy::F32Uniform)
}

pub fn plan_memory_native(graph: &Graph, alignment: usize) -> MemoryPlan {
    let opts = MemoryPlanOptions {
        pin_output_ancestors: graph_has_host_indexing(graph),
        ..MemoryPlanOptions::default()
    };
    plan_memory_aligned_inner(graph, alignment, opts, ArenaWidthPolicy::Native)
}

/// [`plan_memory_native`] for a strictly in-order backend: a CPU executor runs every thunk in
/// schedule order and never defers a dequant, so the host-fallback pin buys nothing and only
/// destroys slot reuse (61.9 GB pinned vs ~4 GB reused on a qwen3.5 8K packed prefill).
pub fn plan_memory_native_in_order(graph: &Graph, alignment: usize) -> MemoryPlan {
    plan_memory_native_in_order_params(graph, alignment, true)
}

pub fn plan_memory_native_in_order_params(
    graph: &Graph,
    alignment: usize,
    allocate_params: bool,
) -> MemoryPlan {
    let opts = MemoryPlanOptions {
        allocate_params,
        pin_output_ancestors: mahbot_rlx_ir::env::var("RLX_PIN_OUTPUT_ANCESTORS").as_deref()
            == Some("1"),
        dequant_host_fallback: false,
        elide_bank_transposes: true,
        fold_conv3d_epilogue: false,
        ..MemoryPlanOptions::default()
    };
    plan_memory_aligned_inner(graph, alignment, opts, ArenaWidthPolicy::NativeHalfWidened)
}

/// Params and F16/BF16 activations keep their native width; every other node stays
/// f32-uniform, so the bool/int widen-at-compute path is safe and a mixed graph
/// packs without [`plan_memory_native`]'s integer-overrun risk.
pub fn plan_memory_hybrid(graph: &Graph, alignment: usize) -> MemoryPlan {
    let opts = MemoryPlanOptions {
        pin_output_ancestors: graph_has_host_indexing(graph),
        ..MemoryPlanOptions::default()
    };
    plan_memory_aligned_inner(graph, alignment, opts, ArenaWidthPolicy::Hybrid)
}

/// Comparing [`plan_memory_f32_uniform`] against [`plan_memory_aligned`] does not
/// do that: they also differ in `pin_output_ancestors`, so the delta mixes two
/// effects and comes out negative for an f32 graph, where width is free.
pub fn plan_memory_with_policy(
    graph: &Graph,
    alignment: usize,
    policy: ArenaWidthPolicy,
) -> MemoryPlan {
    let opts = MemoryPlanOptions {
        pin_output_ancestors: graph_has_host_indexing(graph),
        ..MemoryPlanOptions::default()
    };
    plan_memory_aligned_inner(graph, alignment, opts, policy)
}

/// Which named planner a [`plan_memory_with_dequant_guard`] call stands in for: the
/// variant fixes the width policy, parameter allocation and output-ancestor pin.
#[derive(Debug, Clone, Copy)]
pub enum GuardedPlanner {
    F32Uniform,
    F32UniformNoParams,
    Native,
    Hybrid,
    HybridNoParams,
}

impl GuardedPlanner {
    fn options(self, graph: &Graph, dequant_host_read_deferred: bool) -> MemoryPlanOptions {
        MemoryPlanOptions {
            allocate_params: !matches!(
                self,
                GuardedPlanner::F32UniformNoParams | GuardedPlanner::HybridNoParams
            ),
            pin_output_ancestors: match self {
                GuardedPlanner::F32Uniform => f32_uniform_output_ancestor_pin(graph),
                GuardedPlanner::F32UniformNoParams
                | GuardedPlanner::Native
                | GuardedPlanner::Hybrid
                | GuardedPlanner::HybridNoParams => graph_has_host_indexing(graph),
            },
            dequant_host_fallback: dequant_host_read_deferred,
            ..MemoryPlanOptions::default()
        }
    }

    fn width(self) -> ArenaWidthPolicy {
        match self {
            GuardedPlanner::F32Uniform | GuardedPlanner::F32UniformNoParams => {
                ArenaWidthPolicy::F32Uniform
            }
            GuardedPlanner::Native => ArenaWidthPolicy::Native,
            GuardedPlanner::Hybrid | GuardedPlanner::HybridNoParams => ArenaWidthPolicy::Hybrid,
        }
    }
}

pub fn plan_memory_f32_uniform_no_params(graph: &Graph, alignment: usize) -> MemoryPlan {
    let pin = graph_has_host_indexing(graph);
    let opts = MemoryPlanOptions {
        pin_output_ancestors: pin,
        allocate_params: false,
        ..MemoryPlanOptions::default()
    };
    plan_memory_aligned_inner(graph, alignment, opts, ArenaWidthPolicy::F32Uniform)
}

pub fn plan_memory_with_dequant_guard(
    graph: &Graph,
    alignment: usize,
    planner: GuardedPlanner,
    dequant_host_read_deferred: bool,
    elementwise_in_place: bool,
) -> MemoryPlan {
    let opts = MemoryPlanOptions {
        elementwise_in_place,
        ..planner.options(graph, dequant_host_read_deferred)
    };
    plan_memory_with_options_policy(graph, alignment, opts, planner.width())
}

/// True when the graph indexes with a **data-dependent** index tensor.
///
/// Such ops are hosted on several backends and a hosted step's arena write is
/// deferred to the next flush, so the "an operand dies at its last
/// consumer" rule stops describing when the buffer is actually free, so pinning
/// output ancestors is the conservative answer. Plain `Op::Gather` belongs here
/// and was missing: every embedding table and codebook lookup is one.
fn graph_has_host_indexing(graph: &Graph) -> bool {
    graph.nodes().iter().any(|n| {
        matches!(
            &n.op,
            Op::Gather { .. }
                | Op::ScatterNd { .. }
                | Op::ScatterElements { .. }
                | Op::GatherNd { .. }
                | Op::GatherElements { .. }
        )
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ArenaWidthPolicy {
    /// Every activation slot is 4 B/elem, except non-F32 `Param` weights which keep
    /// their native packed width. Bool/int activations widen to f32 at compute, so
    /// their slots must be f32-sized to avoid clobbering the neighbouring slot.
    #[default]
    F32Uniform,
    Native,
    Hybrid,
    NativeHalfWidened,
    NativeBf16Widened,
}

/// The arena width policy a backend actually plans with: one fact, read by both the
/// analysis in `mahbot_rlx_runtime::check` and the backend that does the planning, so
/// the two cannot disagree about what a graph will cost. wgpu plans an f32-uniform
/// arena and keeps a node out of it only where the op owns the layout
/// ([`native_width_nodes`]): a plane a graph declares half holds two bytes per element
/// there, and everything beside it stays four.
pub const fn arena_width_policy(target: crate::fusion_pipeline::FusionTarget) -> ArenaWidthPolicy {
    use crate::fusion_pipeline::FusionTarget as T;
    match target {
        T::Cpu => ArenaWidthPolicy::NativeHalfWidened,
        // f32-uniform arena; see the note above.
        T::Wgpu => ArenaWidthPolicy::F32Uniform,
    }
}

/// Nodes that must keep their native packed width even under a widening policy, because the op —
/// not the planner — owns the layout: `Op::Custom` kernels execute at the declared dtype, and
/// `Op::KvAppend`'s dtype fixes the cache row stride. A resident plane keeps its own width, whether
/// two bytes or one byte per element, under the graphics path's f32-uniform arena too — the plane is
/// told its width, and everything that sizes, plans or reads it follows that width. Closed over
/// alias families, since a view and its root share bytes; empty unless the policy widens.
pub fn native_width_nodes(
    graph: &Graph,
    policy: ArenaWidthPolicy,
) -> std::collections::HashSet<mahbot_rlx_ir::NodeId> {
    let mut seeds = std::collections::HashSet::new();
    let native_half = matches!(
        policy,
        ArenaWidthPolicy::NativeHalfWidened | ArenaWidthPolicy::NativeBf16Widened
    );
    if !native_half && policy != ArenaWidthPolicy::F32Uniform {
        return seeds;
    }
    for n in graph.nodes() {
        // The graphics path widens everything but packed weights; a plane is the one activation
        // that says otherwise, and it says so by its dtype — and a row the pack wrote is one byte an
        // element by construction, whether or not an append has taken it yet.
        let plane = policy == ArenaWidthPolicy::F32Uniform
            && (matches!(n.op, mahbot_rlx_ir::Op::KvPack { .. })
                || (matches!(
                    n.shape.dtype(),
                    mahbot_rlx_ir::DType::F16 | mahbot_rlx_ir::DType::U8
                ) && matches!(n.op, mahbot_rlx_ir::Op::KvAppend { .. })));
        let owned = matches!(
            n.op,
            mahbot_rlx_ir::Op::Custom { .. }
                | mahbot_rlx_ir::Op::KvAppend { .. }
                | mahbot_rlx_ir::Op::KvPack { .. }
        );
        if owned && (plane || native_half) {
            seeds.insert(n.id);
            seeds.extend(n.inputs.iter().copied());
        }
    }
    if policy == ArenaWidthPolicy::F32Uniform {
        // A packed chunk concatenates the resident plane with the chunk's packed rows before
        // unpacking them for attention. Those U8 rows and the concatenation keep one byte an
        // element too, without pulling unrelated U8 activations into narrow slots.
        loop {
            let mut added = false;
            for n in graph.nodes() {
                if n.shape.dtype() != mahbot_rlx_ir::DType::U8
                    || !matches!(n.op, mahbot_rlx_ir::Op::Concat { .. })
                    || !n.inputs.iter().any(|&id| {
                        seeds.contains(&id) || seeds.contains(&resolve_view_root(graph, id).0)
                    })
                {
                    continue;
                }
                added |= seeds.insert(n.id);
                for &id in &n.inputs {
                    if graph.node(id).shape.dtype() == mahbot_rlx_ir::DType::U8 {
                        added |= seeds.insert(id);
                        added |= seeds.insert(resolve_view_root(graph, id).0);
                    }
                }
            }
            if !added {
                break;
            }
        }
    }
    if seeds.is_empty() {
        return seeds;
    }
    let mut family: std::collections::HashMap<mahbot_rlx_ir::NodeId, Vec<mahbot_rlx_ir::NodeId>> =
        std::collections::HashMap::new();
    for n in graph.nodes() {
        family
            .entry(resolve_view_root(graph, n.id).0)
            .or_default()
            .push(n.id);
    }
    let mut out = seeds.clone();
    for (root, members) in family {
        if seeds.contains(&root) || members.iter().any(|m| seeds.contains(m)) {
            out.insert(root);
            out.extend(members);
        }
    }
    out
}

#[inline]
/// Bytes the arena must reserve for one node under `policy`.
fn node_slot_bytes(
    node: &mahbot_rlx_ir::Node,
    policy: ArenaWidthPolicy,
    keep_native: bool,
) -> usize {
    let native = node.shape.size_bytes().unwrap_or(0);
    let f32_wide = || native.max(node.shape.num_elements().unwrap_or(0) * 4);
    let is_param = matches!(node.op, mahbot_rlx_ir::Op::Param { .. });
    let non_f32_param = is_param && node.shape.dtype() != mahbot_rlx_ir::DType::F32;
    let widened_param = is_param && matches!(node.shape.dtype(), mahbot_rlx_ir::DType::F16);
    let low_prec_act = !is_param
        && matches!(
            node.shape.dtype(),
            mahbot_rlx_ir::DType::F16 | mahbot_rlx_ir::DType::BF16
        );
    match policy {
        ArenaWidthPolicy::Native => native,
        ArenaWidthPolicy::F32Uniform => {
            // packed / quantized WEIGHTS keep native (sub-4-B) width; a plane the graph declared
            // narrow keeps its own width too; all else f32.
            if keep_native || (non_f32_param && !widened_param) {
                native
            } else {
                f32_wide()
            }
        }
        ArenaWidthPolicy::Hybrid => {
            if non_f32_param || low_prec_act {
                native
            } else {
                f32_wide()
            }
        }
        ArenaWidthPolicy::NativeHalfWidened => {
            if low_prec_act && !keep_native {
                f32_wide()
            } else {
                native
            }
        }
        ArenaWidthPolicy::NativeBf16Widened => {
            let bf16_act = !is_param && node.shape.dtype() == mahbot_rlx_ir::DType::BF16;
            if bf16_act && !keep_native {
                f32_wide()
            } else {
                native
            }
        }
    }
}

thread_local! {
    static VERIFY_PLAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Elementwise steps that may write their result into the buffer they read: the
/// operand is not broadcast (same dims, dtype AND slot size — the shape test
/// misses the width policy splitting them), is read exactly once in the graph,
/// and reaches its root through a reshape or identity cast only.
fn elementwise_in_place_chains(
    graph: &Graph,
    width: ArenaWidthPolicy,
    keep_native: &std::collections::HashSet<NodeId>,
) -> HashMap<NodeId, NodeId> {
    let mut reads: HashMap<NodeId, usize> = HashMap::new();
    for node in graph.nodes() {
        if is_pure_view(graph, node) {
            continue;
        }
        for &input in &node.inputs {
            let (root, _) = resolve_view_root(graph, input);
            *reads.entry(root).or_default() += 1;
        }
    }
    let outputs: std::collections::HashSet<NodeId> = graph
        .outputs
        .iter()
        .map(|&out| resolve_view_root(graph, out).0)
        .collect();

    let mut in_place: HashMap<NodeId, NodeId> = HashMap::new();
    for node in graph.nodes() {
        if is_pure_view(graph, node) || !writes_one_element_per_read(&node.op) {
            continue;
        }
        let node_size = node_slot_bytes(node, width, keep_native.contains(&node.id));
        let candidate = node.inputs.iter().enumerate().find_map(|(slot, &input)| {
            let (root, _) = resolve_view_root(graph, input);
            let root_node = graph.node(root);
            let size = node_slot_bytes(root_node, width, keep_native.contains(&root));
            (root != node.id
                && size > 0
                && size == node_size
                && root_node.shape == node.shape
                && reads.get(&root).copied() == Some(1)
                && !matches!(
                    root_node.op,
                    Op::Param { .. } | Op::Input { .. } | Op::Constant { .. }
                )
                && !outputs.contains(&root)
                && operand_is_dense(node, slot)
                && reads_same_element(graph, input, root))
            .then_some(root)
        });
        let Some(root) = candidate else { continue };
        in_place.insert(node.id, in_place.get(&root).copied().unwrap_or(root));
    }
    in_place
}

fn writes_one_element_per_read(op: &Op) -> bool {
    match op {
        Op::ElementwiseRegion { prologue, .. } => {
            *prologue == mahbot_rlx_ir::op::RegionPrologue::None
        }
        Op::BatchElementwiseRegion { .. } => false,
        _ => op.is_elementwise(),
    }
}

fn operand_is_dense(node: &mahbot_rlx_ir::Node, slot: usize) -> bool {
    match &node.op {
        Op::ElementwiseRegion {
            input_modulus,
            num_inputs,
            ..
        } => slot < *num_inputs as usize && input_modulus.get(slot).copied() == Some(0),
        _ => true,
    }
}

fn reads_same_element(graph: &Graph, input: NodeId, root: NodeId) -> bool {
    let mut id = input;
    while id != root {
        let node = graph.node(id);
        match &node.op {
            Op::Reshape { .. } => id = node.inputs[0],
            Op::Cast { to } if graph.node(node.inputs[0]).shape.dtype() == *to => {
                id = node.inputs[0];
            }
            _ => return false,
        }
    }
    true
}

fn live_range(ranges: &HashMap<NodeId, (usize, usize)>, id: NodeId) -> (usize, usize) {
    *ranges
        .get(&id)
        .unwrap_or_else(|| panic!("in-place merge: {id} has no live range"))
}

fn merge_in_place_ranges(
    ranges: &mut HashMap<NodeId, (usize, usize)>,
    in_place: &HashMap<NodeId, NodeId>,
) {
    let mut group: HashMap<NodeId, (usize, usize)> = HashMap::new();
    for (&member, &root) in in_place {
        let (birth, death) = live_range(ranges, member);
        let entry = group
            .entry(root)
            .or_insert_with(|| live_range(ranges, root));
        entry.0 = entry.0.min(birth);
        entry.1 = entry.1.max(death);
    }
    for (&member, &root) in in_place {
        let range = group[&root];
        ranges.insert(member, range);
    }
    for (root, range) in group {
        ranges.insert(root, range);
    }
}

fn plan_memory_aligned_inner(
    graph: &Graph,
    alignment: usize,
    opts: MemoryPlanOptions,
    width: ArenaWidthPolicy,
) -> MemoryPlan {
    let plan = plan_memory_aligned_once(graph, alignment, opts, width);
    if !opts.elementwise_in_place || plan.in_place.is_empty() {
        return plan;
    }
    let plain = plan_memory_aligned_once(
        graph,
        alignment,
        MemoryPlanOptions {
            elementwise_in_place: false,
            ..opts
        },
        width,
    );
    let (chosen, rule) = if plain.arena_size < plan.arena_size {
        (plain, "off")
    } else {
        (plan, "on")
    };
    if mahbot_rlx_ir::env::flag("RLX_ARENA_REPORT") || mahbot_rlx_ir::env::flag("RLX_MEM_VERIFY") {
        eprintln!(
            "[arena-plan] in force: rule={rule} arena_size={}",
            chosen.arena_size
        );
    }
    chosen
}

fn plan_memory_aligned_once(
    graph: &Graph,
    alignment: usize,
    opts: MemoryPlanOptions,
    width: ArenaWidthPolicy,
) -> MemoryPlan {
    let mut ranges = compute_live_ranges_opts(graph, opts.pin_output_ancestors);
    extend_packed_qkv_parent_liveness(graph, &mut ranges);
    extend_custom_op_input_liveness(graph, &mut ranges, opts.dequant_host_fallback);
    extend_onnx_duration_epilogue_liveness(graph, &mut ranges);
    extend_static_weight_pack_liveness(graph, &mut ranges);
    if opts.fold_conv3d_epilogue {
        extend_conv3d_epilogue_fold_liveness(graph, &mut ranges);
    }
    let mut opts = opts;
    if graph_exports_onnx_duration(graph) {
        opts.arena_no_reuse = true;
    }
    struct BufInfo {
        id: NodeId,
        size: usize,
        birth: usize,
        death: usize,
    }

    let keep_native = native_width_nodes(graph, width);
    let in_place = if opts.elementwise_in_place && !opts.arena_no_reuse {
        elementwise_in_place_chains(graph, width, &keep_native)
    } else {
        HashMap::new()
    };
    if !in_place.is_empty() {
        merge_in_place_ranges(&mut ranges, &in_place);
    }
    let readers = opts.elide_bank_transposes.then(|| ReaderIndex::new(graph));
    let mut buffers: Vec<BufInfo> = Vec::new();
    for node in graph.nodes() {
        if pure_view_offset(graph, node).is_some() {
            continue;
        }
        if in_place.contains_key(&node.id) {
            continue;
        }
        // Folded into its consumers' GEMMs, so never written or read.
        if let Some(readers) = &readers
            && (is_elidable_bank_transpose_gated(graph, node, opts.elide_requires_small_m)
                || (!opts.elide_requires_small_m
                    && is_elidable_matmul_transpose_indexed(graph, node, readers)))
        {
            continue;
        }
        let raw_size = node_slot_bytes(node, width, keep_native.contains(&node.id));
        let size = if raw_size == 0 {
            boundary_min_slot_bytes(&node.op, alignment)
        } else {
            raw_size
        };
        if size > 0
            && let Some(&(birth, death)) = ranges.get(&node.id)
            && plans_boundary_buffer(&node.op, opts)
        {
            buffers.push(BufInfo {
                id: node.id,
                size,
                birth,
                death,
            });
        }
    }

    buffers.sort_by_key(|b| std::cmp::Reverse(b.size));

    let mut assignments: HashMap<NodeId, BufferSlot> = HashMap::new();
    let mut arena_size: usize = 0;

    let mut placed: Vec<(usize, usize, usize, usize)> = Vec::new(); // (offset, size, birth, death)

    for buf in &buffers {
        let align = alignment;
        let node = graph.node(buf.id);
        let tail_guard = boundary_tail_guard(&node.op, align);
        let placement_size = buf.size + tail_guard;
        let occupied = placed
            .iter()
            .filter(|&&(_, _, p_birth, p_death)| buf.birth <= p_death && buf.death >= p_birth)
            .map(|&(p_off, p_size, _, _)| (p_off, p_off + p_size));

        let mut cursor = 0usize;
        let mut best_offset: Option<usize> = None;
        for (start, end) in occupied {
            let aligned = (cursor + align - 1) & !(align - 1);
            if aligned + placement_size <= start {
                best_offset = Some(aligned);
                break;
            }
            cursor = cursor.max(end);
        }
        if best_offset.is_none() {
            // Past every time-overlapping buffer.
            best_offset = Some((cursor + align - 1) & !(align - 1));
        }

        if VERIFY_PLAN.with(|v| v.get()) || mahbot_rlx_ir::env::flag("RLX_PLAN_VERIFY") {
            let mut candidates = vec![0usize];
            for &(p_off, p_size, _, _) in &placed {
                candidates.push(p_off + p_size);
            }
            candidates.sort_unstable();
            candidates.dedup();
            let mut want: Option<usize> = None;
            for &cand in &candidates {
                let a = (cand + align - 1) & !(align - 1);
                let end = a + placement_size;
                let conflict = placed.iter().any(|&(p_off, p_size, p_birth, p_death)| {
                    a < p_off + p_size
                        && end > p_off
                        && buf.birth <= p_death
                        && buf.death >= p_birth
                });
                if !conflict && want.is_none_or(|w| a < w) {
                    want = Some(a);
                }
            }
            let want = want.unwrap_or_else(|| (arena_size + align - 1) & !(align - 1));
            assert_eq!(
                best_offset,
                Some(want),
                "plan sweep disagrees with the candidate scan for buffer {:?} \
                 (size {}, live {}..{})",
                buf.id,
                buf.size,
                buf.birth,
                buf.death
            );
        }

        let aligned = if opts.arena_no_reuse {
            (arena_size + align - 1) & !(align - 1)
        } else {
            best_offset.unwrap_or_else(|| (arena_size + align - 1) & !(align - 1))
        };
        assignments.insert(
            buf.id,
            BufferSlot {
                offset: aligned,
                size: buf.size,
            },
        );
        let at = placed.partition_point(|&(p_off, p_size, _, _)| {
            (p_off, p_off + p_size) <= (aligned, aligned + placement_size)
        });
        placed.insert(at, (aligned, placement_size, buf.birth, buf.death));
        arena_size = arena_size.max(aligned + placement_size);
    }

    // ── In-place safety pass ─────────────────────────────────
    // A node's output must never overlap one of its own inputs: an in-place
    // Correct planning never fires this.
    if !opts.arena_no_reuse {
        let ids: Vec<NodeId> = buffers.iter().map(|b| b.id).collect();
        for id in ids {
            let node = graph.node(id);
            let Some(out) = assignments.get(&id).cloned() else {
                continue;
            };
            let out_size = node_slot_bytes(node, width, keep_native.contains(&node.id)).max(1);
            let out_end = out.offset + out_size;
            let mut overlaps_input = false;
            for &inp in &node.inputs {
                let (root, _off) = resolve_view_root(graph, inp);
                if root == id {
                    continue;
                }
                if let Some(rs) = assignments.get(&root) {
                    // NOT `ByteRange::overlaps`: `.max(1)` keeps a zero-size buffer
                    // occupying one byte so it cannot be handed to two nodes at once.
                    let r_size =
                        node_slot_bytes(graph.node(root), width, keep_native.contains(&root))
                            .max(1);
                    if out.offset < rs.offset + r_size && out_end > rs.offset {
                        overlaps_input = true;
                        break;
                    }
                }
            }
            if overlaps_input {
                let align = alignment;
                let aligned = (arena_size + align - 1) & !(align - 1);
                let guard = boundary_tail_guard(&node.op, align);
                assignments.insert(
                    id,
                    BufferSlot {
                        offset: aligned,
                        size: out.size,
                    },
                );
                arena_size = arena_size.max(aligned + out.size + guard);
            }
        }
    }

    for (&member, &root) in &in_place {
        let root_slot = assignments.get(&root).cloned().expect(
            "an in-place root is always allocated: the rule refuses a boundary, \
             zero-size or output root, and an elementwise reader blocks transpose elision",
        );
        let size = node_slot_bytes(graph.node(member), width, keep_native.contains(&member));
        assignments.insert(
            member,
            BufferSlot {
                offset: root_slot.offset,
                size,
            },
        );
    }

    for node in graph.nodes() {
        if pure_view_offset(graph, node).is_some() {
            let (root, off) = resolve_view_root(graph, node.id);
            if let Some(root_slot) = assignments.get(&root).cloned() {
                let view_size = node_slot_bytes(node, width, keep_native.contains(&node.id));
                assignments.insert(
                    node.id,
                    BufferSlot {
                        offset: root_slot.offset + off,
                        size: view_size,
                    },
                );
            }
        }
    }

    if mahbot_rlx_ir::env::flag("RLX_ARENA_REPORT") {
        let mut rows: Vec<(usize, usize, NodeId)> = assignments
            .iter()
            .map(|(id, slot)| (slot.offset, slot.size, *id))
            .collect();
        rows.sort();
        eprintln!(
            "[arena-plan] rule={} arena_size={arena_size} slots={} buffers={} in_place={}",
            if opts.elementwise_in_place {
                "on"
            } else {
                "off"
            },
            rows.len(),
            buffers.len(),
            in_place.len()
        );
        eprintln!("[arena-plan] offset\tend\tsize\tnode\top\tbirth\tdeath\troot\tinputs");
        for (off, size, id) in rows {
            let node = graph.node(id);
            let (birth, death) = ranges.get(&id).copied().unwrap_or((0, 0));
            let root = match (in_place.get(&id), pure_view_offset(graph, node)) {
                (Some(&root), _) => format!("in place of {root}"),
                (None, Some(_)) => {
                    let (r, o) = resolve_view_root(graph, id);
                    format!("view of {r}+{o}")
                }
                (None, None) => String::from("-"),
            };
            let ins: Vec<String> = node.inputs.iter().map(|i| format!("{i}")).collect();
            eprintln!(
                "[arena-plan] {off}\t{}\t{size}\t{id}\t{}\t{birth}\t{death}\t{root}\t{}",
                off + size,
                op_kind_name(&node.op),
                ins.join(","),
            );
        }
    }

    // ── Optional invariant self-check (RLX_MEM_VERIFY) ───────
    if mahbot_rlx_ir::env::flag("RLX_MEM_VERIFY") {
        let mut violations = 0usize;
        for (i, a) in buffers.iter().enumerate() {
            let Some(sa) = assignments.get(&a.id) else {
                continue;
            };
            let a_end = sa.offset + a.size.max(1);
            for b in &buffers[i + 1..] {
                let Some(sb) = assignments.get(&b.id) else {
                    continue;
                };
                let b_end = sb.offset + b.size.max(1);
                // `.max(1)`'d, so a zero-size buffer still conflicts.
                let mem = sa.offset < b_end && a_end > sb.offset;
                let time = a.birth <= b.death && a.death >= b.birth;
                if mem && time {
                    violations += 1;
                    if violations <= 20 {
                        eprintln!(
                            "[mem-verify] OVERLAP {:?} off={}..{} live[{},{}] <> {:?} off={}..{} live[{},{}]",
                            a.id,
                            sa.offset,
                            a_end,
                            a.birth,
                            a.death,
                            b.id,
                            sb.offset,
                            b_end,
                            b.birth,
                            b.death,
                        );
                    }
                }
            }
        }
        eprintln!(
            "[mem-verify] {violations} live+memory overlaps among {} real buffers",
            buffers.len()
        );

        let mut read_after_death = 0usize;
        for (step, node) in graph.nodes().iter().enumerate() {
            for &input in &node.inputs {
                let (root, _off) = resolve_view_root(graph, input);
                if let Some(&(_b, d)) = ranges.get(&root) {
                    if d < step {
                        read_after_death += 1;
                        if read_after_death <= 20 {
                            eprintln!(
                                "[mem-verify] READ-AFTER-DEATH node {:?} step={step} reads {:?} (via {:?}) whose death={d}",
                                node.id, root, input,
                            );
                        }
                    }
                }
            }
        }
        eprintln!("[mem-verify] {read_after_death} reads-after-death");

        // Third check: a VIEW must fit inside its root's slot, or it reads past
        // the root into a neighbouring buffer — corruption the checks above miss,
        // since views are not in `buffers`.
        let mut view_ovf = 0usize;
        for node in graph.nodes() {
            if pure_view_offset(graph, node).is_none() {
                continue;
            }
            let (root, off) = resolve_view_root(graph, node.id);
            let view_size = node_slot_bytes(node, width, keep_native.contains(&node.id));
            let root_size = node_slot_bytes(graph.node(root), width, keep_native.contains(&root));
            if off + view_size > root_size {
                view_ovf += 1;
                if view_ovf <= 20 {
                    eprintln!(
                        "[mem-verify] VIEW-OVERFLOW node {:?} off={off}+size={view_size} > root {:?} size={root_size} (by {})",
                        node.id,
                        root,
                        (off + view_size) - root_size,
                    );
                }
            }
        }
        eprintln!("[mem-verify] {view_ovf} view-past-root overflows");
    }

    let schedule = graph.topo_order().collect();

    MemoryPlan {
        arena_size,
        assignments,
        schedule,
        in_place,
    }
}

#[cfg(test)]
fn with_plan_verify<R>(f: impl FnOnce() -> R) -> R {
    VERIFY_PLAN.with(|v| v.set(true));
    let r = f();
    VERIFY_PLAN.with(|v| v.set(false));
    r
}

#[cfg(test)]
mod schedule_hazard_tests {
    use super::*;

    fn r(off: usize, len: usize) -> ByteRange {
        ByteRange { off, len }
    }

    /// A step whose IO could not be enumerated.
    fn opaque(label: &'static str) -> StepIo {
        StepIo {
            label,
            opaque: true,
            ..Default::default()
        }
    }

    fn step(label: &'static str, writes: &[ByteRange], reads: &[(ByteRange, usize)]) -> StepIo {
        StepIo {
            label,
            writes: writes.to_vec(),
            reads: reads
                .iter()
                .map(|&(range, produced_at)| ScheduleRead { range, produced_at })
                .collect(),
            opaque: false,
        }
    }

    #[test]
    fn a_legal_schedule_is_silent() {
        let sequential = [
            step("produce", &[r(0, 64)], &[]),
            step("consume", &[r(64, 64)], &[(r(0, 64), 0)]),
            step("reuse", &[r(0, 64)], &[]),
            step("consume2", &[r(128, 64)], &[(r(0, 64), 2)]),
        ];
        assert!(schedule_hazards(&sequential).is_empty());
        let split = [step(
            "SplitLastAxis",
            &[r(0, 1536), r(1536, 1536), r(3072, 1536)],
            &[],
        )];
        assert!(schedule_hazards(&split).is_empty());
    }

    #[test]
    fn each_hazard_kind_is_detected() {
        let slice0 = r(0, 1536);
        let slice1 = r(1536, 1536);
        let scratch = r(1536, 768);
        let hoisted = [
            step("SplitLastAxis", &[slice0, slice1], &[]),
            step("Narrow(scratch)", &[scratch], &[(slice0, 0)]),
            step("Binary", &[r(8192, 768)], &[(scratch, 1)]),
            step("Transpose", &[r(16384, 1536)], &[(slice1, 0)]),
        ];
        let hz = schedule_hazards(&hoisted);
        assert!(
            hz.iter().any(|h| matches!(
                h,
                ScheduleHazard::Clobbered {
                    read_step: 3,
                    produced_at: 0,
                    clobber_step: 1,
                    ..
                }
            )),
            "the scratch write between slice1's production and its read must be flagged: {hz:?}"
        );

        let sink = r(4096, 428_032);
        let in_place = [
            step(
                "FusedMatMulBiasAct+qkv",
                &[sink, sink, sink],
                &[(r(0, 4096), 9999)],
            ),
            step("Transpose(q)", &[sink], &[(sink, 0)]),
        ];
        let hz = schedule_hazards(&in_place);
        assert!(
            hz.iter()
                .any(|h| matches!(h, ScheduleHazard::InPlace { step: 1, .. })),
            "a step whose output overlaps its own input must be flagged: {hz:?}"
        );

        // overlapping pairs among one step's own targets.
        let aliased = [step("FusedMatMulBiasAct+qkv", &[sink, sink, sink], &[])];
        let hz = schedule_hazards(&aliased);
        assert_eq!(
            hz.iter()
                .filter(|h| matches!(h, ScheduleHazard::AliasedWrites { step: 0, .. }))
                .count(),
            3,
            "three sinks on one offset is three overlapping pairs: {hz:?}"
        );
    }

    #[test]
    fn an_opaque_step_is_reported_once() {
        let v = r(0, 64);
        let sched = [
            step("produce", &[v], &[]),
            opaque("Custom"),
            step("consume1", &[r(128, 64)], &[(v, 0)]),
            step("consume2", &[r(256, 64)], &[(v, 0)]),
            step("consume3", &[r(384, 64)], &[(v, 0)]),
        ];
        assert_eq!(
            schedule_hazards(&sched),
            vec![ScheduleHazard::Unverifiable {
                step: 1,
                label: "Custom",
            }],
            "three reads over one opaque step is one finding, not three"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::*;

    #[test]
    fn arena_width_policies_size_slots() {
        let mut g = Graph::new("mix");
        let x = g.input("x", Shape::new(&[64, 64], DType::F32));
        let wbf = g.param("wbf", Shape::new(&[64, 64], DType::BF16));
        let abf = g.add_node(
            Op::Cast { to: DType::BF16 },
            vec![x],
            Shape::new(&[64, 64], DType::BF16),
        );
        let abool = g.add_node(
            Op::Cast { to: DType::Bool },
            vec![x],
            Shape::new(&[64, 64], DType::Bool),
        );
        let ne = 64 * 64;
        use ArenaWidthPolicy::*;

        for p in [F32Uniform, Native, Hybrid] {
            assert_eq!(
                node_slot_bytes(g.node(wbf), p, false),
                ne * 2,
                "bf16 param {p:?}"
            );
        }
        assert_eq!(node_slot_bytes(g.node(abf), F32Uniform, false), ne * 4);
        assert_eq!(node_slot_bytes(g.node(abf), Native, false), ne * 2);
        assert_eq!(node_slot_bytes(g.node(abf), Hybrid, false), ne * 2);
        assert_eq!(node_slot_bytes(g.node(abool), F32Uniform, false), ne * 4);
        assert_eq!(node_slot_bytes(g.node(abool), Native, false), ne);
        assert_eq!(node_slot_bytes(g.node(abool), Hybrid, false), ne * 4);
        for p in [F32Uniform, Native, Hybrid] {
            assert_eq!(
                node_slot_bytes(g.node(x), p, false),
                ne * 4,
                "f32 input {p:?}"
            );
        }
    }

    /// The sweep must place every buffer exactly where the cubic candidate scan
    /// did, and the answer must be sound.
    #[test]
    fn plan_sweep_matches_candidate_scan() {
        use mahbot_rlx_ir::infer::GraphExt;
        let opts = MemoryPlanOptions {
            pin_output_ancestors: false,
            elide_bank_transposes: true,
            ..MemoryPlanOptions::inference()
        };

        let mut g = Graph::new("deep");
        let mut x = g.input("x", Shape::new(&[32, 64], DType::F32));
        for i in 0..200 {
            let w = 32 + (i % 7) * 16;
            let p = g.param(format!("w{i}"), Shape::new(&[64, w], DType::F32));
            let m = g.mm(x, p);
            let r = g.relu(m);
            let p2 = g.param(format!("v{i}"), Shape::new(&[w, 64], DType::F32));
            x = g.mm(r, p2);
        }
        g.set_outputs(vec![x]);
        let plan = with_plan_verify(|| plan_memory_with_options(&g, 128, opts));
        assert!(
            plan.assignments.len() > 400,
            "expected a large plan, got {}",
            plan.assignments.len()
        );

        let ranges = compute_live_ranges_opts(&g, false);
        let placed: Vec<_> = plan
            .assignments
            .iter()
            .filter_map(|(id, slot)| ranges.get(id).map(|&(b, d)| (slot.offset, slot.size, b, d)))
            .collect();
        for (i, &(o1, s1, b1, d1)) in placed.iter().enumerate() {
            for &(o2, s2, b2, d2) in &placed[i + 1..] {
                let mem = o1 < o2 + s2 && o2 < o1 + s1;
                let time = b1 <= d2 && b2 <= d1;
                assert!(
                    !(mem && time),
                    "overlap: [{o1},{s1}) {b1}..{d1} vs [{o2},{s2}) {b2}..{d2}"
                );
            }
        }

        for seed in 0..6u64 {
            let mut rng = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mut next = |m: u64| {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (rng >> 33) % m
            };
            let mut g = Graph::new("branchy");
            let mut x = g.input("x", Shape::new(&[16, 32], DType::F32));
            let mut pending: Vec<(usize, NodeId, usize)> = Vec::new();
            for i in 0..60 {
                let p = g.param(format!("p{i}"), Shape::new(&[32, 32], DType::F32));
                let m = g.mm(x, p);
                x = g.relu(m);
                if next(3) == 0 {
                    let w = 8 + 8 * next(12) as usize;
                    let ps = g.param(format!("s{i}"), Shape::new(&[32, w], DType::F32));
                    let side = g.mm(x, ps);
                    pending.push((i + 1 + next(20) as usize, side, w));
                }
                let (due, rest): (Vec<_>, Vec<_>) =
                    pending.into_iter().partition(|&(at, _, _)| at <= i);
                pending = rest;
                for (_, side, w) in due {
                    let q = g.param(
                        format!("q{i}_{w}_{}", side.0),
                        Shape::new(&[w, 32], DType::F32),
                    );
                    let back = g.mm(side, q);
                    x = g.add(x, back);
                }
            }
            for (k, (_, side, w)) in pending.into_iter().enumerate() {
                let q = g.param(format!("tail{k}"), Shape::new(&[w, 32], DType::F32));
                let back = g.mm(side, q);
                x = g.add(x, back);
            }
            g.set_outputs(vec![x]);
            let _ = with_plan_verify(|| plan_memory_with_options(&g, 64, opts));
        }
    }

    #[test]
    #[should_panic(expected = "has no live range")]
    fn the_in_place_merge_refuses_a_member_without_a_range() {
        let root = NodeId(1);
        let member = NodeId(2);
        let mut ranges: HashMap<NodeId, (usize, usize)> = HashMap::new();
        ranges.insert(root, (0, 4));
        let in_place: HashMap<NodeId, NodeId> = [(member, root)].into_iter().collect();
        merge_in_place_ranges(&mut ranges, &in_place);
    }
}
