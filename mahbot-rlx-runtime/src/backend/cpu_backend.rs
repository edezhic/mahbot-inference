// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use mahbot_rlx_compile::memory::{self, MemoryPlan};
use mahbot_rlx_cpu::{arena::Arena, thunk};
use mahbot_rlx_driver::arena::{read_typed_to_f32, write_typed_from_f32};
use mahbot_rlx_ir::{DType, NodeId, Op};
use std::num::NonZeroUsize;

#[cfg(unix)]
unsafe extern "C" {
    fn madvise(
        addr: *mut core::ffi::c_void,
        len: usize,
        advice: core::ffi::c_int,
    ) -> core::ffi::c_int;
}

pub struct CpuBackend;

impl Backend for CpuBackend {
    fn supported_ops(&self) -> &'static [mahbot_rlx_ir::OpKind] {
        mahbot_rlx_cpu::SUPPORTED_OPS
    }

    fn compile(&self, graph: Graph, options: &CompileOptions) -> Box<dyn ExecutableGraph> {
        use mahbot_rlx_fusion::Pass as _;
        static ONNX_KERNELS: std::sync::Once = std::sync::Once::new();
        ONNX_KERNELS.call_once(mahbot_rlx_cpu::onnx_ref::register_onnx_reference_kernels);
        let graph = mahbot_rlx_fusion::LowerIf.run(graph);
        if let Err(errors) =
            mahbot_rlx_compile::legalize_for_backend(&graph, mahbot_rlx_cpu::SUPPORTED_OPS)
        {
            panic!(
                "{}",
                mahbot_rlx_compile::format_legalize_error("cpu", &errors)
            );
        }
        let policy = options.policy.clone();
        let _precision = options.precision;
        let cfg = mahbot_rlx_cpu::config::RuntimeConfig::global();

        let graph = crate::precompile::precompile_cleanup(graph, options);

        let mut compile_opts = options.clone();
        compile_opts.arena_alignment = cfg.arena_alignment;
        let compile_result = crate::stages::compile_graph_stages_for_backend(
            mahbot_rlx_driver::Device::Cpu,
            graph,
            &compile_opts,
            mahbot_rlx_cpu::SUPPORTED_OPS,
        );
        crate::stages::maybe_log_fusion(&compile_result.fusion);
        let fused = compile_result.lir.into_graph();
        let fused = mahbot_rlx_cpu::prepare_graph_for_thunks(fused);

        let fused = match policy {
            Some(p) => mahbot_rlx_compile::AutoMixedPrecision::new(p).run(fused),
            None => fused,
        };

        let io_manifest = cpu_low_precision::IoDtypeManifest::from_graph(&fused);
        let exec_graph = if cpu_low_precision::needs_f32_exec(&fused) {
            cpu_low_precision::promote_to_f32_keeping_half_weights(fused)
        } else {
            fused
        };

        let plan = memory::plan_memory_native_in_order(&exec_graph, cfg.arena_alignment);
        if mahbot_rlx_ir::env::flag("RLX_CPU_ARENA_REPORT") {
            eprint!("[rlx-arena-report]\n{}", plan.report());
        }
        if cfg.verbose >= 1 {
            eprintln!(
                "[rlx] arena: {} bytes, {} buffers, alignment: {}",
                plan.arena_size,
                plan.assignments.len(),
                cfg.arena_alignment
            );
        }
        Box::new(build_cpu_executable(
            exec_graph,
            plan,
            io_manifest,
            options.rng,
            cfg.arena_alignment,
        ))
    }

    fn compile_lir(&self, lir: LirModule, options: &CompileOptions) -> Box<dyn ExecutableGraph> {
        let prof = mahbot_rlx_ir::env::var_os("RLX_PROFILE_COMPILE").is_some();
        let tt = if prof {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let alignment = lir.buffers.alignment.max(options.arena_alignment);
        let mut graph = lir.into_graph();
        graph = mahbot_rlx_cpu::prepare_graph_for_thunks(graph);
        {
            use mahbot_rlx_fusion::Pass as _;
            graph = mahbot_rlx_compile::LegalizeBroadcast.run(graph);
        }
        if let Some(p) = options.policy.clone() {
            use mahbot_rlx_fusion::Pass;
            graph = mahbot_rlx_compile::AutoMixedPrecision::new(p).run(graph);
        }
        let io_manifest = cpu_low_precision::IoDtypeManifest::from_graph(&graph);
        let promote = cpu_low_precision::needs_f32_exec(&graph);
        let exec_graph = if promote {
            cpu_low_precision::promote_to_f32_keeping_half_weights(graph)
        } else {
            graph
        };
        let t_prep = tt.map(|t| t.elapsed());
        let t1 = if prof {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let plan = memory::plan_memory_native_in_order(&exec_graph, alignment);
        let t_plan = t1.map(|t| t.elapsed());
        if prof {
            eprintln!(
                "[compile_lir] {} nodes: into_graph+passes={:?} plan_memory={:?}",
                exec_graph.nodes().len(),
                t_prep.unwrap(),
                t_plan.unwrap(),
            );
        }
        let cfg = mahbot_rlx_cpu::config::RuntimeConfig::global();
        if cfg.verbose >= 1 {
            eprintln!(
                "[rlx] compile_lir: arena {} bytes ({} buffers, alignment {})",
                plan.arena_size,
                plan.assignments.len(),
                alignment,
            );
        }
        let t2 = if prof {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let exe = build_cpu_executable(exec_graph, plan, io_manifest, options.rng, alignment);
        if let Some(t2) = t2 {
            eprintln!("[compile_lir] build_thunks={:?}", t2.elapsed());
        }
        Box::new(exe)
    }
}

/// The ways a graph can end up keeping its own copy of the weights.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Refusal {
    /// The shared arena itself could not be mapped.
    ArenaUnmapped,
    /// The pool mapped, but declined some of the graph's weights.
    WeightsRefused,
}

/// Say why a graph kept its own copy of the weights, once per scope and refusal: a daemon that
/// recompiles for every prompt length does not repeat it, and a second model's refusal is not lost.
/// The graphics pool's twin is copied rather than shared: the two backends sit in crates with no
/// common home for it.
fn refused_once(scope: &str, refusal: Refusal, note: impl FnOnce() -> String) {
    static SAID: std::sync::Mutex<Vec<(String, Refusal)>> = std::sync::Mutex::new(Vec::new());
    let mut said = SAID
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if said
        .iter()
        .any(|(seen, seen_refusal)| seen == scope && *seen_refusal == refusal)
    {
        return;
    }
    said.push((scope.to_string(), refusal));
    eprintln!("[mahbot-rlx-cpu] {}", note());
}

fn build_cpu_executable(
    graph: Graph,
    plan: MemoryPlan,
    io_manifest: cpu_low_precision::IoDtypeManifest,
    rng: mahbot_rlx_ir::RngOptions,
    alignment: usize,
) -> CpuExecutable {
    crate::backend::claim_cpu_pool();
    let mut shared_present = std::collections::HashSet::new();
    let mut shared_to_write = std::collections::HashMap::new();
    let shared = mahbot_rlx_cpu::shared_params::scope()
        .filter(|_| mahbot_rlx_cpu::shared_params::SUPPORTED)
        .and_then(|scope| {
            let (plan, slots) = shared_weight_plan(&graph, &plan, alignment)?;
            let keys: Vec<(String, usize, usize)> = slots
                .iter()
                .map(|(name, nbytes, off)| (name.clone(), *nbytes, *off))
                .collect();
            let Some((arena, present)) = Arena::from_plan_shared(plan, &scope, &keys) else {
                refused_once(&scope, Refusal::ArenaUnmapped, || {
                    format!(
                        "the shared arena could not be mapped, so this graph keeps its own copy of \
                         its {} weights",
                        slots.len()
                    )
                });
                return None;
            };
            let refused: Vec<usize> = slots
                .iter()
                .zip(&present)
                .filter_map(|((_, nbytes, _), here)| here.is_none().then_some(*nbytes))
                .collect();
            if !refused.is_empty() {
                let bytes: usize = refused.iter().sum();
                refused_once(&scope, Refusal::WeightsRefused, || {
                    format!(
                        "the shared weight pool could not take {} of {} weights ({:.1} MiB), so this \
                         graph keeps its own copy of them — a second graph of the same model holds a \
                         second copy too; the pool holds at most {} MiB per process and a weight it \
                         cannot map stays out as well",
                        refused.len(),
                        slots.len(),
                        bytes as f64 / (1 << 20) as f64,
                        mahbot_rlx_cpu::shared_params::POOL_BYTES >> 20
                    )
                });
            }
            for ((name, _, offset), here) in slots.iter().zip(present) {
                match here {
                    Some(true) => {
                        shared_present.insert(name.to_string());
                    }
                    Some(false) => {
                        shared_to_write.insert(name.clone(), *offset);
                    }
                    None => {}
                }
            }
            if mahbot_rlx_ir::env::flag("RLX_VERBOSE") {
                eprintln!(
                    "[mahbot-rlx-cpu] shared weights: {} of {} mapped from another executable",
                    shared_present.len(),
                    slots.len()
                );
            }
            Some(arena)
        });
    let mut arena = match shared {
        Some(a) => a,
        None => Arena::from_plan(plan),
    };
    let mut input_ids = HashMap::new();
    let mut param_ids = HashMap::new();
    let mut node_dtypes: HashMap<NodeId, DType> = HashMap::new();
    for node in graph.nodes() {
        node_dtypes.insert(node.id, node.shape.dtype());
        match &node.op {
            Op::Input { name } => {
                input_ids.insert(name.clone(), node.id);
            }
            Op::Param { name } => {
                param_ids.insert(name.clone(), node.id);
            }
            _ => {}
        }
    }

    let schedule = thunk::compile_thunks_with_rng(&graph, &arena, rng);

    let mut input_slots = Vec::new();
    for node in graph.nodes() {
        if let Op::Input { name } = &node.op {
            let off = arena.byte_offset(node.id);
            let len = node.shape.num_elements().unwrap_or(0);
            input_slots.push((name.clone(), off, len, node.shape.dtype()));
        }
    }

    let output_slots: Vec<(usize, usize)> = graph
        .outputs
        .iter()
        .map(|&id| {
            let off = arena.byte_offset(id);
            let len = graph.node(id).shape.num_elements().unwrap_or(0);
            (off, len)
        })
        .collect();

    for node in graph.nodes() {
        if let Op::Constant { data } = &node.op
            && arena.has_buffer(node.id)
            && !data.is_empty()
        {
            match node.shape.dtype() {
                DType::F64
                | DType::F16
                | DType::BF16
                | DType::I64
                | DType::I32
                | DType::U32
                | DType::Bool
                | DType::U8
                | DType::I8 => {
                    let off = arena.byte_offset(node.id);
                    let buf = arena.raw_buf_mut();
                    let n = buf.len().saturating_sub(off).min(data.len());
                    buf[off..off + n].copy_from_slice(&data[..n]);
                }
                _ => {
                    let buf = arena.slice_mut(node.id);
                    let n_floats = data.len() / 4;
                    let n = buf.len().min(n_floats);
                    for i in 0..n {
                        let bytes = [
                            data[i * 4],
                            data[i * 4 + 1],
                            data[i * 4 + 2],
                            data[i * 4 + 3],
                        ];
                        buf[i] = f32::from_le_bytes(bytes);
                    }
                }
            }
        }
    }

    CpuExecutable {
        graph,
        arena,
        input_ids,
        param_ids,
        node_dtypes,
        io_manifest,
        schedule,
        input_slots,
        output_slots,
        handles: HashMap::new(),
        arena_handles: std::collections::HashSet::new(),
        kv_row_feeds: Vec::new(),
        state_feeds: Vec::new(),
        active_extent: None,
        moe_resident: None,
        moe_resident_layers: None,
        moe_topk_capture: None,
        baseline_written: false,
        keep_ranges: None,
        shared_present,
        shared_to_write,
    }
}

fn reads_weight_only(op: &Op) -> bool {
    matches!(
        op,
        Op::MatMul
            | Op::DotGeneral { .. }
            | Op::Gather { .. }
            | Op::DequantMatMul { .. }
            | Op::DequantGroupedMatMul { .. }
            | Op::GroupedMatMul
            | Op::Transpose { .. }
            | Op::Conv { .. }
            | Op::ConvTranspose2d { .. }
            | Op::Conv3d { .. }
            | Op::ConvTranspose3d { .. }
            | Op::FusedConvBiasAct { .. }
            | Op::FusedMatMulBiasAct { .. }
            | Op::FusedMatMulResidual
            | Op::FusedSwiGLU { .. }
            | Op::ScaledMatMul { .. }
    )
}

fn shared_weight_plan(
    graph: &Graph,
    full: &MemoryPlan,
    alignment: usize,
) -> Option<(MemoryPlan, Vec<(String, usize, usize)>)> {
    let views = memory::collect_view_aliases(graph);
    let mut readers_ok: HashMap<NodeId, bool> = HashMap::new();
    for node in graph.nodes() {
        if let Some(&(root, _)) = views.get(&node.id) {
            if matches!(node.op, Op::KvAppend { .. } | Op::DynamicUpdateSlice { .. }) {
                readers_ok.insert(root, false);
            }
            continue;
        }
        for &i in &node.inputs {
            let root = views.get(&i).map_or(i, |&(r, _)| r);
            if matches!(graph.node(root).op, Op::Param { .. }) {
                *readers_ok.entry(root).or_insert(true) &= reads_weight_only(&node.op);
            }
        }
    }
    let is_output = |id: NodeId| {
        graph
            .outputs
            .iter()
            .any(|&o| views.get(&o).map_or(o, |&(r, _)| r) == id)
    };
    let shared: Vec<&mahbot_rlx_ir::Node> = graph
        .nodes()
        .iter()
        .filter(|n| matches!(n.op, Op::Param { .. }))
        .filter(|n| readers_ok.get(&n.id).copied().unwrap_or(false) && !is_output(n.id))
        .collect();
    if shared.is_empty() {
        return None;
    }
    let mut shared = shared;
    shared.sort_by(|a, b| match (&a.op, &b.op) {
        (Op::Param { name: x }, Op::Param { name: y }) => x.cmp(y),
        _ => std::cmp::Ordering::Equal,
    });
    let page = mahbot_rlx_cpu::shared_params::page_size();
    let mut plan = memory::plan_memory_native_in_order_params(graph, alignment, false);
    let mut slots = Vec::with_capacity(shared.len());
    let mut weights_end = 0usize;
    let mut placed = HashMap::new();
    for node in &shared {
        let size = full.assignments[&node.id].size;
        let Op::Param { name } = &node.op else {
            unreachable!()
        };
        slots.push((name.clone(), size, weights_end));
        placed.insert(
            node.id,
            memory::BufferSlot {
                offset: weights_end,
                size,
            },
        );
        weights_end += size.next_multiple_of(page);
    }
    for slot in plan.assignments.values_mut() {
        slot.offset += weights_end;
    }
    plan.assignments.extend(placed);
    let shared_ids: std::collections::HashSet<NodeId> = shared.iter().map(|n| n.id).collect();
    let align = alignment.max(64);
    let mut tail = plan.arena_size + weights_end;
    for node in graph.nodes() {
        if !matches!(node.op, Op::Param { .. }) || shared_ids.contains(&node.id) {
            continue;
        }
        if let Some(slot) = full.assignments.get(&node.id) {
            tail = tail.next_multiple_of(align);
            plan.assignments.insert(
                node.id,
                memory::BufferSlot {
                    offset: tail,
                    size: slot.size,
                },
            );
            tail += slot.size;
        }
    }
    for (&view, &(root, off)) in &views {
        if matches!(graph.node(root).op, Op::Param { .. })
            && let (Some(r), Some(v)) = (plan.assignments.get(&root), full.assignments.get(&view))
        {
            let slot = memory::BufferSlot {
                offset: r.offset + off,
                size: v.size,
            };
            plan.assignments.insert(view, slot);
        }
    }
    plan.arena_size = tail;
    Some((plan, slots))
}

#[derive(Clone)]
struct CpuExecutable {
    graph: Graph,
    arena: Arena,
    input_ids: HashMap<String, NodeId>,
    param_ids: HashMap<String, NodeId>,
    node_dtypes: HashMap<NodeId, DType>,
    /// User-facing boundary dtypes (before f32 promotion for CPU exec).
    io_manifest: cpu_low_precision::IoDtypeManifest,
    schedule: thunk::ThunkSchedule,
    input_slots: Vec<(String, usize, usize, DType)>,
    /// Output (byte_offset, num_elements). dtype is in node_dtypes.
    output_slots: Vec<(usize, usize)>,
    /// Persistent buffer handles the arena does not hold — the only copy of those.
    handles: HashMap<String, Vec<f32>>,
    /// Handles whose graph input has an arena slot: that slot is their only copy.
    arena_handles: std::collections::HashSet<String>,
    kv_row_feeds: Vec<(String, usize, Option<NonZeroUsize>)>,
    /// State blocks fed back after a step: handle, output.
    state_feeds: Vec<(String, usize)>,
    active_extent: Option<(usize, usize)>,
    moe_resident: Option<std::sync::Arc<[bool]>>,
    moe_resident_layers: Option<std::sync::Arc<Vec<std::sync::Arc<[bool]>>>>,
    moe_topk_capture: Option<std::sync::Arc<mahbot_rlx_cpu::moe_topk_capture::MoeTopkCapture>>,
    baseline_written: bool,
    keep_ranges: Option<Vec<(usize, usize)>>,
    shared_present: std::collections::HashSet<String>,
    shared_to_write: std::collections::HashMap<String, usize>,
}

unsafe impl Send for CpuExecutable {}

impl CpuExecutable {
    fn mark_shared_written(&mut self, name: &str) {
        let Some(offset) = self.shared_to_write.get(name) else {
            return;
        };
        self.arena.mark_shared_written(*offset);
    }

    fn arena_report_if_requested(&self) {
        if !mahbot_rlx_ir::env::flag("RLX_CPU_ARENA_REPORT") {
            return;
        }
        let mut rows: Vec<(usize, NodeId, bool)> = Vec::new();
        for node in self.graph.nodes() {
            if !self.arena.has_buffer(node.id) {
                continue;
            }
            let dt = self
                .node_dtypes
                .get(&node.id)
                .copied()
                .unwrap_or(DType::F32);
            let bytes = node.shape.num_elements().unwrap_or(0) * dt.size_bytes();
            let persistent = matches!(
                node.op,
                Op::Param { .. } | Op::Input { .. } | Op::Constant { .. }
            );
            rows.push((bytes, node.id, persistent));
        }
        rows.sort_by_key(|b| std::cmp::Reverse(b.0));
        let persist: usize = rows.iter().filter(|r| r.2).map(|r| r.0).sum();
        let scratch: usize = rows.iter().filter(|r| !r.2).map(|r| r.0).sum();
        eprintln!(
            "[arena-report] {} buffers, persistent={}MB scratch={}MB",
            rows.len(),
            persist >> 20,
            scratch >> 20
        );
        for (b, id, p) in rows.iter().take(15) {
            eprintln!("  {:>6}MB  node {:>5}  persistent={}", b >> 20, id, p);
        }
    }

    fn dump_nodes_if_requested(&self) {
        self.arena_report_if_requested();
        if !mahbot_rlx_ir::env::flag("RLX_CPU_DUMP_NODES") {
            return;
        }
        let limit = mahbot_rlx_ir::env::parse_or("RLX_CPU_DUMP_NODES_LIMIT", 2000usize);
        let flat_probe = mahbot_rlx_ir::env::parse_or::<usize>("RLX_CPU_DUMP_FLAT", usize::MAX);
        eprintln!("[mahbot-rlx-cpu] per-node max |x| (topo order, limit={limit})");
        let buf = self.arena.raw_buf();
        if let Some(spec) = mahbot_rlx_ir::env::var("RLX_CPU_DUMP_NODE_DATA") {
            let dir = mahbot_rlx_ir::env::var("RLX_CPU_DUMP_DIR").unwrap_or_else(|| "/tmp".into());
            for want in spec.split(',').filter_map(|t| t.trim().parse::<u32>().ok()) {
                let Some(node) = self.graph.nodes().iter().find(|n| n.id.0 == want) else {
                    continue;
                };
                if !self.arena.has_buffer(node.id) {
                    continue;
                }
                let off = self.arena.byte_offset(node.id);
                let n = node.shape.num_elements().unwrap_or(0);
                let data: &[f32] =
                    unsafe { std::slice::from_raw_parts(buf.as_ptr().add(off) as *const f32, n) };
                let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
                let path = format!("{dir}/node_{want}.f32");
                match std::fs::write(&path, &bytes) {
                    Ok(()) => eprintln!(
                        "[mahbot-rlx-cpu] wrote {path} ({n} f32) byte_range=[{off}, {})",
                        off + n * 4
                    ),
                    Err(e) => eprintln!("[mahbot-rlx-cpu] {path}: {e}"),
                }
            }
        }
        let mut shown = 0usize;
        let (mut no_buf, mut skipped_op, mut not_f32) = (0usize, 0usize, 0usize);
        for (i, node) in self.graph.nodes().iter().enumerate() {
            if !self.arena.has_buffer(node.id) {
                no_buf += 1;
                continue;
            }
            if matches!(
                node.op,
                mahbot_rlx_ir::Op::Input { .. }
                    | mahbot_rlx_ir::Op::Param { .. }
                    | mahbot_rlx_ir::Op::Constant { .. }
                    | mahbot_rlx_ir::Op::Reshape { .. }
                    | mahbot_rlx_ir::Op::Cast { .. }
            ) {
                skipped_op += 1;
                continue;
            }
            if self
                .node_dtypes
                .get(&node.id)
                .copied()
                .unwrap_or(DType::F32)
                != DType::F32
            {
                not_f32 += 1;
                continue;
            }
            let off = self.arena.byte_offset(node.id);
            let n = node.shape.num_elements().unwrap_or(0);
            let data: &[f32] =
                unsafe { std::slice::from_raw_parts(buf.as_ptr().add(off) as *const f32, n) };
            let max = data.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let nz = data.iter().filter(|&&v| v != 0.0).count();
            let sum: f64 = data.iter().map(|&v| v as f64).sum();
            let row = node
                .shape
                .dims()
                .last()
                .and_then(|d| match d {
                    mahbot_rlx_ir::Dim::Static(n) => Some(*n),
                    mahbot_rlx_ir::Dim::Dynamic(_) => None,
                })
                .unwrap_or(data.len())
                .max(1);
            let tail = data
                .len()
                .checked_sub(row)
                .map(|o| data[o..].iter().fold(0f32, |m, &v| m.max(v.abs())))
                .unwrap_or(max);
            let tabs: f64 = data
                .len()
                .checked_sub(row)
                .map(|o| data[o..].iter().map(|&v| v.abs() as f64).sum())
                .unwrap_or(0.0);
            let flat_s = if flat_probe < data.len() {
                format!(" flat[{flat_probe}]={:.6}", data[flat_probe])
            } else {
                String::new()
            };
            eprintln!(
                "  [{i:>3}] in={:?} id={:?} name={:?} {:?} shape={:?} max={max:.6} tail={tail:.6} sum={sum:.6} tabs={tabs:.6} nonzero={nz}/{}{flat_s}",
                node.inputs.iter().map(|n| n.0).collect::<Vec<_>>(),
                node.id,
                node.name,
                node.op,
                node.shape.dims(),
                data.len()
            );
            if mahbot_rlx_ir::env::parse_or::<u32>("RLX_CPU_ROW_TABS", u32::MAX) == node.id.0 {
                for (r, chunk) in data.chunks(row).enumerate() {
                    let t: f64 = chunk.iter().map(|&v| v.abs() as f64).sum();
                    eprintln!("  rowtabs node={} row={r} tabs={t:.6}", node.id.0);
                }
            }
            shown += 1;
            if shown >= limit {
                break;
            }
        }
        eprintln!(
            "[mahbot-rlx-cpu] nodes={} shown={shown} no_buffer={no_buf} skipped_op={skipped_op} not_f32={not_f32}",
            self.graph.nodes().len()
        );
    }

    /// Write a f32 input slice into the arena, casting to the node's dtype.
    fn storage_dtype(&self, id: NodeId) -> DType {
        let declared = self.node_dtypes.get(&id).copied().unwrap_or(DType::F32);
        let n_elems = self.graph.node(id).shape.num_elements().unwrap_or(0);
        mahbot_rlx_ir::span::slot_storage_dtype(declared, n_elems, self.arena.byte_size(id))
    }

    fn write_input(&mut self, id: NodeId, data: &[f32]) {
        let dtype = self.storage_dtype(id);
        let off = self.arena.byte_offset(id);
        let buf = self.arena.raw_buf_mut();
        let elem_size = dtype.size_bytes();
        let max_elems = (buf.len() - off) / elem_size;
        unsafe {
            write_typed_from_f32(buf.as_mut_ptr().add(off), dtype, data, max_elems);
        }
    }

    fn write_input_elems(&mut self, id: NodeId, start: usize, data: &[f32]) {
        let n_elems = self.graph.node(id).shape.num_elements().unwrap_or(0);
        if start + data.len() > n_elems {
            return;
        }
        let dtype = self.storage_dtype(id);
        let off = self.arena.byte_offset(id) + start * dtype.size_bytes();
        let buf = self.arena.raw_buf_mut();
        unsafe {
            write_typed_from_f32(buf.as_mut_ptr().add(off), dtype, data, data.len());
        }
    }

    /// A U8 slot is a packed plane (raw quantized bytes, e.g. KV cache rows), not element-wise
    /// numbers, so it has no f32 readback.
    fn check_f32_readback(&self, id: NodeId, dtype: DType) {
        assert!(
            dtype != DType::U8,
            "mahbot-rlx-cpu: node {id:?} holds {} bytes of u8, which have no f32 readback",
            self.arena.byte_size(id)
        );
    }

    fn read_output(&self, id: NodeId) -> Vec<f32> {
        let dtype = self.storage_dtype(id);
        let off = self.arena.byte_offset(id);
        let buf = self.arena.raw_buf();
        let n_elems = self.graph.node(id).shape.num_elements().unwrap_or(0);
        self.check_f32_readback(id, dtype);
        unsafe { read_typed_to_f32(buf.as_ptr().add(off), dtype, n_elems) }
    }

    /// The byte span of `elems` elements starting at `start` in an arena slot, after checking the
    /// slot's extent and raw buffer bounds.
    fn node_span(&self, id: NodeId, start: usize, elems: usize) -> Option<(usize, usize, DType)> {
        let dtype = self.storage_dtype(id);
        let width = dtype.size_bytes().max(1);
        let slot_bytes = self.arena.byte_size(id);
        let total = self
            .graph
            .node(id)
            .shape
            .num_elements()
            .unwrap_or(slot_bytes / width);
        let end = start.checked_add(elems)?;
        if end > total {
            return None;
        }
        let byte_start = start.checked_mul(width)?;
        let byte_len = elems.checked_mul(width)?;
        if byte_start.checked_add(byte_len)? > slot_bytes {
            return None;
        }
        let off = self.arena.byte_offset(id).checked_add(byte_start)?;
        if off.checked_add(byte_len)? > self.arena.raw_buf().len() {
            return None;
        }
        Some((off, byte_len, dtype))
    }

    fn read_node_elems(&self, id: NodeId, start: usize, len: usize) -> Option<Vec<f32>> {
        let (off, _, dtype) = self.node_span(id, start, len)?;
        self.check_f32_readback(id, dtype);
        let buf = self.arena.raw_buf();
        Some(unsafe { read_typed_to_f32(buf.as_ptr().add(off), dtype, len) })
    }

    /// The arena slot that is the only copy of `name`, for a handle that has one.
    fn arena_slot(&self, name: &str) -> Option<NodeId> {
        if !self.arena_handles.contains(name) {
            return None;
        }
        let &id = self.input_ids.get(name)?;
        self.arena.has_buffer(id).then_some(id)
    }

    fn execute(&mut self, inputs: &[(&str, &[f32])]) {
        self.restore_arena_baseline();
        let handle_names: Vec<String> = self
            .handles
            .keys()
            .filter(|n| !self.arena_handles.contains(*n))
            .cloned()
            .collect();
        for name in handle_names {
            if let Some(&id) = self.input_ids.get(&name)
                && self.arena.has_buffer(id)
                && let Some(data) = self.handles.remove(&name)
            {
                self.write_input(id, &data);
                self.handles.insert(name, data);
            }
        }
        for &(name, data) in inputs {
            if let Some(&id) = self.input_ids.get(name)
                && self.arena.has_buffer(id)
            {
                self.write_input(id, data);
                if self.arena_handles.remove(name) {
                    self.keep_ranges = None;
                }
            }
        }

        let active_used = if let Some((actual, upper)) = self.active_extent {
            thunk::execute_thunks_active(&self.schedule, self.arena.raw_buf_mut(), actual, upper)
        } else {
            false
        };
        if !active_used {
            thunk::execute_thunks(&self.schedule, self.arena.raw_buf_mut());
        }

        self.dump_nodes_if_requested();

        for (idx, &out_id) in self.graph.outputs.iter().enumerate() {
            let name = format!("out{idx}");
            if self.handles.contains_key(&name) {
                let v = self.read_output(out_id);
                self.handles.insert(name, v);
            }
        }
    }

    /// Apply moves whose ranges were checked while they were read.
    fn commit_moves(&mut self, moves: Vec<(String, usize, Vec<f32>)>) {
        for (handle, at, block) in moves {
            if let Some(id) = self.arena_slot(&handle) {
                self.write_input_elems(id, at, &block);
            }
        }
    }
}

impl ExecutableGraph for CpuExecutable {
    fn param_already_set(&self, name: &str) -> bool {
        self.shared_present.contains(name)
    }

    fn param_resident(&self, name: &str, _len: usize) -> bool {
        self.param_already_set(name)
    }

    fn mark_param_written(&mut self, name: &str) {
        self.mark_shared_written(name);
    }

    fn capabilities(&self) -> crate::ExecutableCapabilities {
        crate::ExecutableCapabilities {
            clone: true,
            moe: true,
            persistent_handles: true,
            gpu_handles: true,
            kv_resident: true,
            typed_io: true,
            active_extent: true,
            ..crate::ExecutableCapabilities::NONE
        }
    }

    fn clone_box(&self) -> Box<dyn ExecutableGraph> {
        Box::new(self.clone())
    }
    fn set_param(&mut self, name: &str, data: &[f32]) {
        if let Some(&id) = self.param_ids.get(name)
            && self.arena.has_buffer(id)
        {
            let dtype = self.node_dtypes.get(&id).copied().unwrap_or(DType::F32);
            let off = self.arena.byte_offset(id);
            let buf = self.arena.raw_buf_mut();
            let elem_size = dtype.size_bytes();
            let max_elems = (buf.len() - off) / elem_size;
            unsafe {
                write_typed_from_f32(buf.as_mut_ptr().add(off), dtype, data, max_elems);
            }
            self.mark_shared_written(name);
        }
    }

    fn set_param_range(&mut self, name: &str, byte_offset: usize, data: &[u8]) -> bool {
        let Some(&id) = self.param_ids.get(name) else {
            return false;
        };
        if !self.arena.has_buffer(id) {
            return false;
        }
        if !matches!(
            self.node_dtypes.get(&id).copied().unwrap_or(DType::F32),
            DType::F32 | DType::U8
        ) {
            return false;
        }
        let size = self.arena.byte_size(id);
        let Some(end) = byte_offset.checked_add(data.len()) else {
            return false;
        };
        if end > size {
            return false;
        }
        let off = self.arena.byte_offset(id);
        self.arena.raw_buf_mut()[off + byte_offset..off + end].copy_from_slice(data);
        true
    }

    fn run(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        self.execute(inputs);
        self.graph
            .outputs
            .iter()
            .map(|&out_id| self.read_output(out_id))
            .collect()
    }

    fn run_read_outputs(
        &mut self,
        inputs: &[(&str, &[f32])],
        read_indices: Option<&[usize]>,
    ) -> Vec<Vec<f32>> {
        let Some(ix) = read_indices else {
            return self.run(inputs);
        };
        self.execute(inputs);
        ix.iter()
            .filter_map(|&i| self.graph.outputs.get(i).map(|&id| self.read_output(id)))
            .collect()
    }

    fn run_read_output_bytes(
        &mut self,
        inputs: &[(&str, &[f32])],
        read_indices: &[usize],
    ) -> Vec<Option<(Vec<u8>, DType)>> {
        self.execute(inputs);
        read_indices
            .iter()
            .map(|&i| {
                let id = *self.graph.outputs.get(i)?;
                if !self.arena.has_buffer(id) {
                    return None;
                }
                let off = self.arena.byte_offset(id);
                let size = self.arena.byte_size(id);
                let buf = self.arena.raw_buf();
                Some((buf[off..off + size].to_vec(), self.storage_dtype(id)))
            })
            .collect()
    }

    fn run_raw(&mut self, inputs: &[(&str, &[f32])]) -> Vec<(*const f32, usize)> {
        self.restore_arena_baseline();
        for &(name, data) in inputs {
            if let Some(&id) = self.input_ids.get(name)
                && self.arena.has_buffer(id)
            {
                self.write_input(id, data);
            }
        }
        thunk::execute_thunks(&self.schedule, self.arena.raw_buf_mut());
        self.graph
            .outputs
            .iter()
            .map(|&out_id| {
                let (ptr, len) = self.arena.raw_ptr(out_id);
                (ptr as *const f32, len)
            })
            .collect()
    }

    /// Fastest path: inputs by index (matching input_slots order), zero-copy output.
    fn run_slots(&mut self, inputs: &[&[f32]]) -> &[(usize, usize)] {
        self.restore_arena_baseline();
        let buf = self.arena.raw_buf_mut();
        for (i, &data) in inputs.iter().enumerate() {
            if i < self.input_slots.len() {
                let (_, off, max_len, dtype) = &self.input_slots[i];
                unsafe {
                    write_typed_from_f32(buf.as_mut_ptr().add(*off), *dtype, data, *max_len);
                }
            }
        }
        thunk::execute_thunks(&self.schedule, self.arena.raw_buf_mut());
        &self.output_slots
    }

    fn arena_ptr(&self) -> *const u8 {
        self.arena.raw_buf_mut_ptr()
    }

    fn bind_handle(&mut self, name: &str, data: &[f32]) -> bool {
        self.handles.insert(name.to_string(), data.to_vec());
        if self.arena_handles.remove(name) {
            self.keep_ranges = None;
        }
        true
    }

    fn read_handle(&self, name: &str) -> Option<Vec<f32>> {
        self.handles.get(name).cloned()
    }

    // ── Resident KV ─────────────────────────────────────────────────────

    fn bind_gpu_handle(&mut self, name: &str, data: &[f32]) -> bool {
        if let Some(id) = self
            .input_ids
            .get(name)
            .copied()
            .filter(|&id| self.arena.has_buffer(id))
        {
            self.write_input(id, data);
            self.handles.remove(name);
            if self.arena_handles.insert(name.to_string()) {
                self.keep_ranges = None;
            }
            return true;
        }
        self.bind_handle(name, data)
    }

    fn has_gpu_handle(&self, name: &str) -> bool {
        self.arena_slot(name).is_some() || self.handles.contains_key(name)
    }

    fn read_gpu_handle(&self, name: &str) -> Option<Vec<f32>> {
        match self.arena_slot(name) {
            Some(id) => Some(self.read_output(id)),
            None => self.handles.get(name).cloned(),
        }
    }

    /// The processor's resident figure: its arena alone, because an arena-resident handle lives
    /// there and nowhere else.
    fn wgpu_arena_bytes(&self) -> Option<u64> {
        Some(self.arena.size() as u64)
    }

    fn read_gpu_handle_row(&self, name: &str, row: usize, row_inner: usize) -> Option<Vec<f32>> {
        if let Some(id) = self.arena_slot(name) {
            return self.read_node_elems(id, row.checked_mul(row_inner)?, row_inner);
        }
        let &id = self.input_ids.get(name)?;
        let h = self.handles.get(name)?;
        let start = row.checked_mul(row_inner)?;
        let end = start.checked_add(row_inner)?;
        if end > mahbot_rlx_ir::span::declared_extent_elems(&self.graph, id, h.len()) {
            return None;
        }
        h.get(start..end).map(<[f32]>::to_vec)
    }

    fn read_gpu_handle_spans(&self, spans: &[(&str, usize, usize)]) -> Vec<Option<Vec<u8>>> {
        let read = |name: &str, elem_start: usize, elems: usize| -> Option<Vec<u8>> {
            if let Some(id) = self.arena_slot(name) {
                let (off, byte_len, _) = self.node_span(id, elem_start, elems)?;
                return Some(self.arena.raw_buf()[off..off + byte_len].to_vec());
            }
            let &id = self.input_ids.get(name)?;
            let h = self.handles.get(name)?;
            let node = self.graph.node(id);
            let declared = node.shape.dtype();
            let dtype = mahbot_rlx_ir::span::span_storage_dtype(
                declared,
                node.shape.num_elements().unwrap_or(0),
                (self.arena.has_buffer(id) && self.storage_dtype(id) == declared)
                    .then(|| self.arena.byte_size(id)),
            )?;
            let end = elem_start.checked_add(elems)?;
            if end > mahbot_rlx_ir::span::declared_extent_elems(&self.graph, id, h.len()) {
                return None;
            }
            mahbot_rlx_ir::span::narrow_span_bytes(&h[elem_start..end], dtype)
        };
        spans
            .iter()
            .map(|&(name, elem_start, elems)| read(name, elem_start, elems))
            .collect()
    }

    fn write_gpu_handle_rows(
        &mut self,
        name: &str,
        row: usize,
        row_elems: usize,
        rows: &[f32],
    ) -> bool {
        let Some(&id) = self.input_ids.get(name) else {
            return false;
        };
        if !self.arena.has_buffer(id) || self.storage_dtype(id).size_bytes() == 1 {
            return false;
        }
        let Some(extent) = self.graph.node(id).shape.num_elements() else {
            return false;
        };
        let Some(start) = row.checked_mul(row_elems) else {
            return false;
        };
        let Some(end) = start.checked_add(rows.len()) else {
            return false;
        };
        if end > extent {
            return false;
        }
        self.write_input_elems(id, start, rows);
        self.handles.remove(name);
        if self.arena_handles.insert(name.to_string()) {
            self.keep_ranges = None;
        }
        true
    }

    fn write_gpu_handle_bytes(
        &mut self,
        name: &str,
        row: usize,
        row_bytes: usize,
        bytes: &[u8],
    ) -> bool {
        let Some(&id) = self.input_ids.get(name) else {
            return false;
        };
        if !self.arena.has_buffer(id)
            || self.storage_dtype(id) != DType::U8
            || row_bytes == 0
            || bytes.is_empty()
            || !bytes.len().is_multiple_of(row_bytes)
        {
            return false;
        }
        let Some(extent) = self.graph.node(id).shape.size_bytes() else {
            return false;
        };
        let Some(start) = row.checked_mul(row_bytes) else {
            return false;
        };
        if start
            .checked_add(bytes.len())
            .is_none_or(|end| end > extent)
        {
            return false;
        }
        let off = self.arena.byte_offset(id) + start;
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.arena.raw_buf_mut().as_mut_ptr().add(off),
                bytes.len(),
            );
        }
        self.handles.remove(name);
        if self.arena_handles.insert(name.to_string()) {
            self.keep_ranges = None;
        }
        true
    }
    fn register_kv_row_feed(
        &mut self,
        handle_name: &str,
        output_index: usize,
        ring: Option<NonZeroUsize>,
    ) -> bool {
        self.kv_row_feeds.retain(|(h, _, _)| h != handle_name);
        self.kv_row_feeds
            .push((handle_name.to_string(), output_index, ring));
        true
    }

    fn feed_kv_row(&mut self, src_row: usize, dst_row: usize, row_elems: usize) -> bool {
        self.feed_kv_row_inner(src_row, dst_row, None, row_elems)
    }

    fn feed_kv_row_split(
        &mut self,
        src_row: usize,
        position: usize,
        whole_dst: usize,
        row_elems: usize,
    ) -> bool {
        self.feed_kv_row_inner(src_row, position, Some(whole_dst), row_elems)
    }

    /// Fold each registered feed's row `src_row` of its `[batch, src_seq_cap, row_elems]` output
    /// into the resident handle's `[batch, dst_seq_cap, row_elems]` lane at `dst_rows[b]`. Every
    /// move is read and range-checked before any of them is committed, so a feed that returns
    /// false has moved nothing. `dst_rows` address lanes, not one plane's positions, so a
    /// registered ring does not apply here.
    fn feed_kv_batch_major_ragged(
        &mut self,
        src_row: usize,
        src_seq_cap: usize,
        dst_rows: &[usize],
        dst_seq_cap: usize,
        row_elems: usize,
    ) -> bool {
        if self.kv_row_feeds.is_empty() || row_elems == 0 || dst_rows.is_empty() {
            return false;
        }
        debug_assert!(
            self.kv_row_feeds.iter().all(|(_, _, ring)| ring.is_none()),
            "a ringed plane cannot be fed by lane"
        );
        let mut moves: Vec<(String, usize, Vec<f32>)> =
            Vec::with_capacity(self.kv_row_feeds.len() * dst_rows.len());
        for (handle, out_idx, _) in &self.kv_row_feeds {
            let Some(&out_id) = self.graph.outputs.get(*out_idx) else {
                return false;
            };
            let Some(in_id) = self.arena_slot(handle) else {
                return false;
            };
            if !self.arena.has_buffer(out_id) {
                return false;
            }
            // A row past what the node declares is refused rather than copied from or into whatever
            // the arena holds beside the slots — the same rule the reads use, so a row the feed
            // copies is a row they answer.
            let Some(limit) = self.graph.node(in_id).shape.num_elements() else {
                return false;
            };
            for (b, &dst_first) in dst_rows.iter().enumerate() {
                let Some(src_at) = b
                    .checked_mul(src_seq_cap)
                    .and_then(|at| at.checked_add(src_row))
                else {
                    return false;
                };
                let Some(dst_at) = b
                    .checked_mul(dst_seq_cap)
                    .and_then(|at| at.checked_add(dst_first))
                else {
                    return false;
                };
                let (Some(src_start), Some(dst_start)) =
                    (src_at.checked_mul(row_elems), dst_at.checked_mul(row_elems))
                else {
                    return false;
                };
                if !dst_start
                    .checked_add(row_elems)
                    .is_some_and(|end| end <= limit)
                {
                    return false;
                }
                let Some(row) = self.read_node_elems(out_id, src_start, row_elems) else {
                    return false;
                };
                moves.push((handle.clone(), dst_start, row));
            }
        }
        self.commit_moves(moves);
        true
    }

    fn register_state_feed(&mut self, handle_name: &str, output_index: usize) -> bool {
        let (Some(&in_id), Some(&out_id)) = (
            self.input_ids.get(handle_name),
            self.graph.outputs.get(output_index),
        ) else {
            return false;
        };
        if self.graph.node(in_id).shape != self.graph.node(out_id).shape {
            return false;
        }
        self.state_feeds.retain(|(h, _)| h != handle_name);
        self.state_feeds
            .push((handle_name.to_string(), output_index));
        true
    }

    /// Copy each registered block into its arena slot. The block is the handle's own shape, so
    /// every lane's rows move untouched.
    fn feed_state(&mut self) -> bool {
        if self.state_feeds.is_empty() {
            return false;
        }
        let mut moves: Vec<(String, usize, Vec<f32>)> = Vec::with_capacity(self.state_feeds.len());
        for (handle, out_idx) in &self.state_feeds {
            let (Some(&out_id), Some(in_id)) =
                (self.graph.outputs.get(*out_idx), self.arena_slot(handle))
            else {
                return false;
            };
            if !self.arena.has_buffer(out_id) {
                return false;
            }
            let Some(span) = self.graph.node(in_id).shape.num_elements() else {
                return false;
            };
            if span == 0 {
                return false;
            }
            let Some(block) = self.read_node_elems(out_id, 0, span) else {
                return false;
            };
            moves.push((handle.clone(), 0, block));
        }
        self.commit_moves(moves);
        true
    }

    fn read_output_row(&self, out_idx: usize, row: usize, row_inner: usize) -> Option<Vec<f32>> {
        let &out_id = self.graph.outputs.get(out_idx)?;
        self.read_node_elems(out_id, row.checked_mul(row_inner)?, row_inner)
    }

    fn set_active_extent(&mut self, extent: Option<(usize, usize)>) {
        self.active_extent = extent;
    }

    fn release_scratch(&mut self) {
        self.release_scratch_pages();
    }

    fn set_rng(&mut self, rng: mahbot_rlx_ir::RngOptions) {
        *self.schedule.rng.write().unwrap() = rng;
    }

    fn rng(&self) -> mahbot_rlx_ir::RngOptions {
        *self.schedule.rng.read().unwrap()
    }

    /// Rewrite the draw seeds of this executable's `Sample` thunks, in order. Answers `false`
    /// (writing nothing) when the thunk `Sample` count is not `seeds.len()`. Greedy draws
    /// (`mahbot_rlx_ir::sample_is_greedy`) lower to `Thunk::ArgReduce`, so a greedy graph has no
    /// seedable `Sample` thunk and is asked with an empty slice.
    fn set_sample_seeds(&mut self, seeds: &[u64]) -> bool {
        let count = self
            .schedule
            .thunks
            .iter()
            .filter(|t| matches!(t, thunk::Thunk::Sample { .. }))
            .count();
        if count != seeds.len() {
            return false;
        }
        let mut i = 0;
        for t in &mut self.schedule.thunks {
            if let thunk::Thunk::Sample { seed, .. } = t {
                *seed = seeds[i];
                i += 1;
            }
        }
        true
    }

    fn set_moe_resident_experts(&mut self, mask: &[bool]) {
        self.moe_resident_layers = None;
        self.schedule.moe_resident_layers = None;
        self.moe_resident = Some(Arc::from(mask));
        self.schedule.moe_resident = self.moe_resident.clone();
    }

    fn set_moe_resident_experts_per_layer(&mut self, masks: &[&[bool]]) {
        self.moe_resident = None;
        self.schedule.moe_resident = None;
        let layers: Vec<Arc<[bool]>> = masks.iter().map(|m| Arc::from(*m)).collect();
        let arc = Arc::new(layers);
        self.moe_resident_layers = Some(arc.clone());
        self.schedule.moe_resident_layers = Some(arc);
    }

    fn enable_moe_topk_capture(&mut self, num_experts: usize) -> bool {
        let cap = mahbot_rlx_cpu::moe_topk_capture::MoeTopkCapture::new(num_experts);
        self.moe_topk_capture = Some(cap.clone());
        self.schedule.moe_topk_capture = Some(cap);
        true
    }

    fn take_moe_topk_capture(&mut self) -> Option<Vec<Vec<u32>>> {
        let cap = self.moe_topk_capture.as_ref()?;
        let layers = cap.take_layers();
        if layers.is_empty() {
            None
        } else {
            Some(layers)
        }
    }

    fn take_moe_residency_stats(&mut self) -> Option<crate::MoeResidencyStats> {
        mahbot_rlx_cpu::moe_residency::take_last_forward_stats()
    }

    fn set_param_typed(&mut self, name: &str, data: &[u8], dtype: mahbot_rlx_ir::DType) {
        if matches!(dtype, DType::F64 | DType::I64 | DType::I32 | DType::U32) {
            self.set_param_bytes(name, data, dtype);
            return;
        }
        if matches!(dtype, DType::U8 | DType::I8) {
            self.set_param_bytes(name, data, dtype);
            return;
        }
        if dtype == DType::F32 {
            let s = mahbot_rlx_ir::bytes::decode_le::<f32>(data);
            self.set_param(name, s.as_ref());
        } else {
            let f32_buf = super::widen_bytes_to_f32(data, dtype);
            self.set_param(name, &f32_buf);
        }
    }

    /// Typed run with mixed-dtype inputs/outputs.
    fn run_typed(
        &mut self,
        inputs: &[(&str, &[u8], mahbot_rlx_ir::DType)],
    ) -> Vec<(Vec<u8>, mahbot_rlx_ir::DType)> {
        let all_f64 = !inputs.is_empty() && inputs.iter().all(|(_, _, dt)| *dt == DType::F64);

        if all_f64 {
            for (name, data, _) in inputs {
                if let Some(&id) = self.input_ids.get(*name) {
                    if !self.arena.has_buffer(id) {
                        continue;
                    }
                    let off = self.arena.byte_offset(id);
                    let buf = self.arena.raw_buf_mut();
                    let n = data.len();
                    debug_assert!(
                        off + n <= buf.len(),
                        "run_typed: input '{name}' overflows arena slot"
                    );
                    buf[off..off + n].copy_from_slice(data);
                }
            }
            thunk::execute_thunks(&self.schedule, self.arena.raw_buf_mut());
        } else {
            let mut f32_owned: Vec<(String, Vec<f32>)> = Vec::new();
            for (name, data, dt) in inputs {
                let direct = matches!(
                    *dt,
                    DType::F64 | DType::I32 | DType::I64 | DType::U32 | DType::C64 | DType::C128
                );
                if direct {
                    if let Some(&id) = self.input_ids.get(*name) {
                        if !self.arena.has_buffer(id) {
                            continue;
                        }
                        let off = self.arena.byte_offset(id);
                        let buf = self.arena.raw_buf_mut();
                        buf[off..off + data.len()].copy_from_slice(data);
                    }
                } else {
                    let v = super::widen_bytes_to_f32(data, *dt);
                    f32_owned.push((name.to_string(), v));
                }
            }
            for (name, data) in &f32_owned {
                if let Some(&id) = self.input_ids.get(name.as_str()) {
                    if self.arena.has_buffer(id) {
                        self.write_input(id, data);
                    }
                }
            }
            let active_used = if let Some((actual, upper)) = self.active_extent {
                thunk::execute_thunks_active(
                    &self.schedule,
                    self.arena.raw_buf_mut(),
                    actual,
                    upper,
                )
            } else {
                false
            };
            if !active_used {
                thunk::execute_thunks(&self.schedule, self.arena.raw_buf_mut());
            }
        }

        self.dump_nodes_if_requested();

        self.graph
            .outputs
            .iter()
            .enumerate()
            .map(|(idx, &id)| {
                let exec_dtype = self.graph.node(id).shape.dtype();
                let declared = self.io_manifest.output_dtype(idx, exec_dtype);
                if matches!(
                    exec_dtype,
                    DType::F64 | DType::I32 | DType::I64 | DType::U32 | DType::C64 | DType::C128
                ) {
                    let n_elems = self.graph.node(id).shape.num_elements().unwrap_or(0);
                    let n_bytes = n_elems * exec_dtype.size_bytes();
                    let off = self.arena.byte_offset(id);
                    let bytes = self.arena.raw_buf()[off..off + n_bytes].to_vec();
                    return (bytes, declared);
                }
                let f32_vals = self.read_output(id);
                if declared != DType::F32 {
                    return (super::narrow_f32_to_bytes(&f32_vals, declared), declared);
                }
                let bytes = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                (bytes, declared)
            })
            .collect()
    }
}

impl CpuExecutable {
    fn feed_kv_row_inner(
        &mut self,
        src_row: usize,
        position: usize,
        whole_dst: Option<usize>,
        row_elems: usize,
    ) -> bool {
        let feeds = std::mem::take(&mut self.kv_row_feeds);
        for (handle, out_idx, ring) in &feeds {
            let Some(&out_id) = self.graph.outputs.get(*out_idx) else {
                continue;
            };
            let dst_row = match ring {
                Some(r) => position % r.get(),
                None => whole_dst.unwrap_or(position),
            };
            let Some(id) = self.arena_slot(handle) else {
                continue;
            };
            // A packed plane's row is the bytes the plane already holds: the move is the copy, not a
            // round trip through f32 that would have to re-quantise it.
            if self.storage_dtype(out_id) == mahbot_rlx_ir::DType::U8 {
                let (Some(src_extent), Some(dst_extent)) = (
                    self.graph.node(out_id).shape.size_bytes(),
                    self.graph.node(id).shape.size_bytes(),
                ) else {
                    self.kv_row_feeds = feeds;
                    return false;
                };
                if self.storage_dtype(id) != mahbot_rlx_ir::DType::U8 || row_elems == 0 {
                    self.kv_row_feeds = feeds;
                    return false;
                }
                let (Some(src_start), Some(dst_start)) = (
                    src_row.checked_mul(row_elems),
                    dst_row.checked_mul(row_elems),
                ) else {
                    self.kv_row_feeds = feeds;
                    return false;
                };
                if src_start
                    .checked_add(row_elems)
                    .is_none_or(|end| end > src_extent)
                    || dst_start
                        .checked_add(row_elems)
                        .is_none_or(|end| end > dst_extent)
                {
                    self.kv_row_feeds = feeds;
                    return false;
                }
                let at = |this: &Self, id: NodeId, start: usize| this.arena.byte_offset(id) + start;
                let (src, dst) = (at(self, out_id, src_start), at(self, id, dst_start));
                if src != dst {
                    let buf = self.arena.raw_buf_mut().as_mut_ptr();
                    unsafe {
                        std::ptr::copy_nonoverlapping(buf.add(src), buf.add(dst), row_elems);
                    }
                }
                continue;
            }
            let Some(row) = self.read_node_elems(out_id, src_row * row_elems, row_elems) else {
                continue;
            };
            self.write_input_elems(id, dst_row * row_elems, &row);
        }
        self.kv_row_feeds = feeds;
        true
    }

    fn persistent_ids(&self) -> std::collections::HashSet<NodeId> {
        let mut s: std::collections::HashSet<NodeId> = self.param_ids.values().copied().collect();
        for node in self.graph.nodes() {
            if matches!(node.op, Op::Constant { .. }) {
                s.insert(node.id);
            }
        }
        s.extend(
            self.arena_handles
                .iter()
                .filter_map(|name| self.input_ids.get(name).copied()),
        );
        s
    }

    /// Sorted, merged persistent (param + constant) byte ranges in the arena.
    #[cfg(unix)]
    fn persistent_keep_ranges(&self) -> Vec<(usize, usize)> {
        let persistent = self.persistent_ids();
        let mut keep: Vec<(usize, usize)> = self
            .graph
            .nodes()
            .iter()
            .filter_map(|node| {
                let id = node.id;
                if !persistent.contains(&id) || !self.arena.has_buffer(id) {
                    return None;
                }
                let dtype = self.node_dtypes.get(&id).copied().unwrap_or(DType::F32);
                let nbytes = node.shape.num_elements().unwrap_or(0) * dtype.size_bytes();
                let off = self.arena.byte_offset(id);
                Some((off, off + nbytes))
            })
            .collect();
        keep.sort_unstable();
        keep
    }

    #[allow(unused_variables)]
    fn release_scratch_pages(&self) {
        #[cfg(unix)]
        {
            const PAGE: usize = 16 * 1024;
            let keep = self.persistent_keep_ranges();
            let base = self.arena.raw_buf_mut_ptr() as usize;
            let total = self.arena.size();
            let mut cursor = 0usize;
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for &(s, e) in &keep {
                let s = s.min(total);
                if cursor < s {
                    spans.push((cursor, s));
                }
                cursor = cursor.max(e.min(total));
            }
            if cursor < total {
                spans.push((cursor, total));
            }
            for (s, e) in spans {
                let a = (base + s).div_ceil(PAGE) * PAGE;
                let b = (base + e) / PAGE * PAGE;
                if b > a {
                    #[cfg(target_os = "macos")]
                    const ADVICE: i32 = 7;
                    #[cfg(not(target_os = "macos"))]
                    const ADVICE: i32 = 4;
                    let advice = mahbot_rlx_ir::env::var("RLX_MADV")
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(ADVICE);
                    unsafe { madvise(a as *mut core::ffi::c_void, b - a, advice) };
                }
            }
        }
    }

    fn restore_arena_baseline(&mut self) {
        if !self.baseline_written {
            let constants: Vec<(NodeId, DType, Vec<u8>)> = self
                .graph
                .nodes()
                .iter()
                .filter_map(|node| {
                    if let Op::Constant { data } = &node.op
                        && self.arena.has_buffer(node.id)
                        && !data.is_empty()
                    {
                        Some((node.id, node.shape.dtype(), data.clone()))
                    } else {
                        None
                    }
                })
                .collect();
            for (id, dtype, data) in constants {
                self.write_constant_to_arena(id, dtype, &data);
            }
            self.baseline_written = true;
        }

        if self.keep_ranges.is_none() {
            let persistent = self.persistent_ids();
            let mut keep: Vec<(usize, usize)> = self
                .graph
                .nodes()
                .iter()
                .filter_map(|node| {
                    let id = node.id;
                    if !persistent.contains(&id) || !self.arena.has_buffer(id) {
                        return None;
                    }
                    let dtype = self.node_dtypes.get(&id).copied().unwrap_or(DType::F32);
                    let nbytes = node.shape.num_elements().unwrap_or(0) * dtype.size_bytes();
                    let off = self.arena.byte_offset(id);
                    Some((off, off + nbytes))
                })
                .collect();
            keep.sort_unstable();
            self.keep_ranges = Some(keep);
        }
        let keep = self.keep_ranges.as_deref().unwrap_or_default();

        let fill = if mahbot_rlx_ir::env::flag("RLX_POISON_ARENA") {
            0xFF
        } else {
            0
        };
        let buf = self.arena.raw_buf_mut();
        let len = buf.len();
        let mut cursor = 0usize;
        for &(start, end) in keep {
            let start = start.min(len);
            if cursor < start {
                buf[cursor..start].fill(fill);
            }
            cursor = cursor.max(end.min(len));
        }
        if cursor < len {
            buf[cursor..len].fill(fill);
        }
    }

    fn write_constant_to_arena(&mut self, id: NodeId, dtype: DType, data: &[u8]) {
        match dtype {
            DType::F64
            | DType::F16
            | DType::BF16
            | DType::U8
            | DType::I8
            | DType::Bool
            | DType::I64
            | DType::I32
            | DType::U32 => {
                let off = self.arena.byte_offset(id);
                let buf = self.arena.raw_buf_mut();
                let n = buf.len().saturating_sub(off).min(data.len());
                buf[off..off + n].copy_from_slice(&data[..n]);
            }
            _ => {
                let buf = self.arena.slice_mut(id);
                let n_floats = data.len() / 4;
                let n = buf.len().min(n_floats);
                for i in 0..n {
                    let bytes = [
                        data[i * 4],
                        data[i * 4 + 1],
                        data[i * 4 + 2],
                        data[i * 4 + 3],
                    ];
                    buf[i] = f32::from_le_bytes(bytes);
                }
            }
        }
    }

    fn set_param_bytes(&mut self, name: &str, data: &[u8], _dtype: mahbot_rlx_ir::DType) {
        self.write_param_bytes_to_arena(name, data);
    }

    fn write_param_bytes_to_arena(&mut self, name: &str, data: &[u8]) {
        if let Some(&id) = self.param_ids.get(name)
            && self.arena.has_buffer(id)
        {
            let off = self.arena.byte_offset(id);
            let buf = self.arena.raw_buf_mut();
            debug_assert!(
                off + data.len() <= buf.len(),
                "set_param_bytes: '{name}' would overflow arena slot"
            );
            buf[off..off + data.len()].copy_from_slice(data);
            self.mark_shared_written(name);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, Session};
    use mahbot_rlx_ir::{Graph, Shape};

    fn sampling(batch: usize, vocab: usize, seed: u64) -> crate::CompiledGraph {
        let mut g = Graph::new("sample");
        let logits = g.input("logits", Shape::new(&[batch, vocab], DType::F32));
        let y = g.sample(logits, 0, 1.0, 1.0, seed, Shape::new(&[batch], DType::F32));
        g.set_outputs(vec![y]);
        Session::new(Device::Cpu).compile(g)
    }

    /// Logits with a real spread, so a draw is not the same token under every seed.
    fn logits(batch: usize, vocab: usize) -> Vec<f32> {
        (0..batch * vocab)
            .map(|i| ((i % vocab) as f32 * 0.37).sin() * 3.0 + (i / vocab) as f32 * 0.1)
            .collect()
    }

    #[test]
    fn a_seed_rewrite_reaches_the_sample_step_and_a_wrong_count_writes_nothing() {
        let (batch, vocab) = (4usize, 64usize);
        let logits = logits(batch, vocab);
        let mut exe = sampling(batch, vocab, 7);

        assert!(exe.set_sample_seeds(&[11]), "one seed for one Sample step");
        let first = exe.run(&[("logits", &logits)]).pop().unwrap();
        assert!(
            exe.set_sample_seeds(&[12]),
            "a second seed for the same step"
        );
        let second = exe.run(&[("logits", &logits)]).pop().unwrap();
        assert_ne!(
            first, second,
            "the seed did not reach the draw: {first:?} both times"
        );

        assert!(
            !exe.set_sample_seeds(&[13, 14]),
            "two seeds for one Sample step"
        );
        let third = exe.run(&[("logits", &logits)]).pop().unwrap();
        assert_eq!(
            second, third,
            "a refused rewrite changed what the step draws"
        );
    }

    #[test]
    fn a_greedy_sample_lowers_to_argmax_and_takes_no_seeds() {
        let mut g = Graph::new("greedy_sample");
        let logits = g.input("logits", Shape::new(&[2, 4], DType::F32));
        let y = g.sample(logits, 0, 1.0, 0.0, 7, Shape::new(&[2], DType::F32));
        g.set_outputs(vec![y]);
        let mut exe = Session::new(Device::Cpu).compile(g);
        assert!(
            exe.set_sample_seeds(&[]),
            "a greedy Sample has no seedable thunk"
        );
        assert!(!exe.set_sample_seeds(&[1]), "a greedy Sample takes no seed");
        let values = [1.0f32, 5.0, 5.0, 2.0, 3.0, 3.0, 3.0, 3.0];
        let got = exe.run(&[("logits", &values)]).pop().unwrap();
        assert_eq!(got, vec![1.0, 0.0], "greedy ties pick the first index");
    }

    fn resident(rows: usize, width: usize) -> crate::CompiledGraph {
        let mut g = Graph::new("resident");
        let kv = g.input("kv", Shape::new(&[rows, width], DType::F32));
        g.set_outputs(vec![kv]);
        Session::new(Device::Cpu).compile(g)
    }

    #[test]
    fn a_row_write_fills_its_slot_and_a_write_past_the_extent_is_refused() {
        let (rows, width) = (2usize, 4usize);
        let mut exe = resident(rows, width);

        assert!(
            exe.write_gpu_handle_rows("kv", 1, width, &[5.0, 6.0, 7.0, 8.0]),
            "a row inside the slot"
        );
        assert_eq!(
            exe.read_gpu_handle_row("kv", 0, width).unwrap(),
            vec![0.0; width],
            "the row the write did not touch is still the zero the arena started with"
        );
        assert_eq!(
            exe.read_gpu_handle_row("kv", 1, width).unwrap(),
            vec![5.0, 6.0, 7.0, 8.0],
            "the arena holds the row that was written"
        );
        let mut want = vec![0.0; width];
        want.extend_from_slice(&[5.0, 6.0, 7.0, 8.0]);
        assert_eq!(
            exe.run(&[]).pop().unwrap(),
            want,
            "the arena the step reads holds the written row and zeros elsewhere"
        );

        for (row, data) in [
            (1usize, vec![1.0f32; width + 1]),
            (rows, vec![1.0f32; width]),
        ] {
            assert!(
                !exe.write_gpu_handle_rows("kv", row, width, &data),
                "row {row} with {} elements is past the slot",
                data.len()
            );
        }
        assert!(
            !exe.write_gpu_handle_rows("absent", 0, width, &[1.0; 4]),
            "a name no graph input carries"
        );
        assert_eq!(
            exe.run(&[]).pop().unwrap(),
            want,
            "a refused write wrote nothing"
        );
    }

    /// A batch-major output of `src_rows` rows folded into a resident `kv` handle of `src_rows`
    /// lanes of `seq_cap` rows each.
    fn kv_feed(src_rows: usize, seq_cap: usize, width: usize) -> crate::CompiledGraph {
        let mut g = Graph::new("kv-feed");
        let src = g.input("src", Shape::new(&[src_rows, width], DType::F32));
        let kv = g.input("kv", Shape::new(&[src_rows * seq_cap, width], DType::F32));
        g.set_outputs(vec![src, kv]);
        Session::new(Device::Cpu).compile(g)
    }

    #[test]
    fn a_batch_major_row_feed_lands_each_lane_at_its_own_row_and_a_row_past_the_slot_moves_nothing()
    {
        let (src_rows, seq_cap, width) = (3usize, 6usize, 4usize);
        let handle_rows = src_rows * seq_cap;
        let src: Vec<f32> = (1..=src_rows * width).map(|i| i as f32).collect();
        let dst_rows = [2usize, 0, 5];
        let mut exe = kv_feed(src_rows, seq_cap, width);
        assert!(
            exe.register_kv_row_feed("kv", 0, None),
            "the feed names the graph's first output"
        );
        assert!(
            exe.bind_gpu_handle("kv", &vec![0.0; handle_rows * width]),
            "a resident handle"
        );
        for (b, &row) in dst_rows.iter().enumerate() {
            assert!(
                exe.write_gpu_handle_rows("kv", b * seq_cap + row, width, &vec![-1.0; width]),
                "a seeded row the feed is about to overwrite"
            );
        }
        exe.run(&[("src", &src)]);

        assert!(
            exe.feed_kv_batch_major_ragged(0, 1, &dst_rows, seq_cap, width),
            "three lanes, each landing on its own row"
        );
        let mut want = vec![0.0f32; handle_rows * width];
        for (b, &row) in dst_rows.iter().enumerate() {
            let lane = &src[b * width..(b + 1) * width];
            let at = b * seq_cap + row;
            assert_eq!(
                exe.read_gpu_handle_row("kv", at, width).unwrap(),
                lane,
                "lane {b} landed in the handle at row {at}"
            );
            want[at * width..(at + 1) * width].copy_from_slice(lane);
        }
        assert_eq!(
            exe.run(&[]).pop().unwrap(),
            want,
            "the arena the step reads holds the same rows and nothing else"
        );

        assert!(
            !exe.feed_kv_batch_major_ragged(0, 1, &[2, 0, seq_cap], seq_cap, width),
            "a destination row past the lane"
        );
        assert_eq!(
            exe.read_gpu_handle("kv").unwrap(),
            want,
            "a refused feed left the handle as it was"
        );
        assert_eq!(
            exe.run(&[]).pop().unwrap(),
            want,
            "a refused feed left the arena as it was"
        );
    }

    #[test]
    fn a_ringed_row_feed_lands_the_position_at_its_slot() {
        let (rows, ring, width) = (6usize, 4usize, 4usize);
        let src: Vec<f32> = (1..=width).map(|i| i as f32).collect();
        let mut exe = kv_feed(1, rows, width);
        assert!(
            exe.register_kv_row_feed("kv", 0, NonZeroUsize::new(ring)),
            "a plane whose mask can still show four of its six rows"
        );
        assert!(
            exe.bind_gpu_handle("kv", &vec![0.0; rows * width]),
            "a resident handle"
        );
        exe.run(&[("src", &src)]);

        assert!(exe.feed_kv_row(0, 5, width), "position 5 of the ring");
        assert_eq!(
            exe.read_gpu_handle_row("kv", 5 % ring, width).unwrap(),
            src,
            "position 5 landed at slot 1"
        );
        assert_eq!(
            exe.read_gpu_handle_row("kv", 5, width).unwrap(),
            vec![0.0; width],
            "the slot the position wrapped past is untouched"
        );

        assert!(exe.feed_kv_row(0, 3, width), "position 3 of the ring");
        assert_eq!(
            exe.read_gpu_handle_row("kv", 3, width).unwrap(),
            src,
            "position 3 is its own slot"
        );
    }

    #[test]
    fn a_split_row_feed_lands_a_ringless_plane_at_the_whole_destination() {
        let (rows, ring, width) = (6usize, 4usize, 4usize);
        let src: Vec<f32> = (1..=width).map(|i| i as f32).collect();
        let mut g = Graph::new("kv-feed-split");
        let src_node = g.input("src", Shape::new(&[1, width], DType::F32));
        let ring_node = g.input("kv-ring", Shape::new(&[rows, width], DType::F32));
        let whole_node = g.input("kv-whole", Shape::new(&[rows, width], DType::F32));
        g.set_outputs(vec![src_node, ring_node, whole_node]);
        let mut exe = Session::new(Device::Cpu).compile(g);
        assert!(
            exe.register_kv_row_feed("kv-ring", 0, NonZeroUsize::new(ring)),
            "a ringed plane"
        );
        assert!(
            exe.register_kv_row_feed("kv-whole", 0, None),
            "a whole-context plane"
        );
        assert!(
            exe.bind_gpu_handle("kv-ring", &vec![0.0; rows * width]),
            "a resident ringed handle"
        );
        assert!(
            exe.bind_gpu_handle("kv-whole", &vec![0.0; rows * width]),
            "a resident whole-context handle"
        );
        exe.run(&[("src", &src)]);

        assert!(
            exe.feed_kv_row_split(0, 5, 3, width),
            "position 5 rings to slot 1 and the whole plane lands at 3"
        );
        assert_eq!(
            exe.read_gpu_handle_row("kv-ring", 5 % ring, width).unwrap(),
            src,
            "the ringed plane landed at position % ring"
        );
        assert_eq!(
            exe.read_gpu_handle_row("kv-whole", 3, width).unwrap(),
            src,
            "the ringless plane landed at whole_dst"
        );
        assert_eq!(
            exe.read_gpu_handle_row("kv-whole", 5, width).unwrap(),
            vec![0.0; width],
            "the whole-context plane did not land at the position"
        );
    }

    #[test]
    fn a_row_write_to_an_input_with_no_arena_slot_is_refused() {
        let (rows, width) = (2usize, 4usize);
        let mut g = Graph::new("dead");
        let kv = g.input("kv", Shape::new(&[rows, width], DType::F32));
        let _dead = g.input("dead", Shape::new(&[rows, width], DType::F32));
        g.set_outputs(vec![kv]);
        let mut exe = Session::new(Device::Cpu).compile(g);
        assert!(
            !exe.write_gpu_handle_rows("dead", 0, width, &[1.0; 4]),
            "a write the arena cannot take"
        );
    }

    #[test]
    fn handle_spans_answer_storage_bytes_and_accept_an_in_range_empty_span() {
        let mut g = Graph::new("spans");
        let kv = g.input("kv", Shape::new(&[2, 4], DType::F32));
        g.set_outputs(vec![kv]);
        let mut exe = Session::new(Device::Cpu).compile(g);
        let values: Vec<f32> = (1..=8).map(|i| i as f32).collect();
        assert!(exe.bind_handle("kv", &values));
        let answers = exe.read_gpu_handle_spans(&[
            ("kv", 0, 8),
            ("kv", 0, 0),
            ("kv", 8, 0),
            ("kv", 9, 0),
            ("kv", 0, 9),
            ("missing", 0, 0),
        ]);
        let want: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(answers[0].as_deref(), Some(want.as_slice()));
        assert_eq!(answers[1], Some(Vec::new()));
        assert_eq!(answers[2], Some(Vec::new()));
        assert_eq!(answers[3], None);
        assert_eq!(answers[4], None);
        assert_eq!(answers[5], None);
    }

    #[test]
    fn a_mirror_row_reader_agrees_with_the_declared_extent() {
        let mut g = Graph::new("mirror_rows");
        let kv = g.input("kv", Shape::new(&[2, 4], DType::F32));
        g.set_outputs(vec![kv]);
        let mut exe = Session::new(Device::Cpu).compile(g);
        let values: Vec<f32> = (1..=12).map(|i| i as f32).collect();
        assert!(exe.bind_handle("kv", &values));
        assert_eq!(
            exe.read_gpu_handle_row("kv", 1, 4),
            Some(vec![5.0, 6.0, 7.0, 8.0])
        );
        assert!(
            exe.read_gpu_handle_row("kv", 2, 4).is_none(),
            "the mirror holds more rows than the node declares, but the declared extent bounds the reader"
        );
    }

    #[test]
    fn a_one_element_half_input_is_widened_to_f32_in_its_slot() {
        let mut g = Graph::new("half_one");
        let kv = g.input("kv", Shape::new(&[1], DType::F16));
        g.set_outputs(vec![kv]);
        let mut exe = Session::new(Device::Cpu).compile(g);
        let want = 1.5f32.to_le_bytes().to_vec();
        assert!(exe.bind_handle("kv", &[1.5]));
        assert_eq!(
            exe.read_gpu_handle_spans(&[("kv", 0, 1)])[0],
            Some(want.clone()),
            "a non-resident one-element half mirror serialises the widened f32 slot"
        );
        assert!(exe.bind_gpu_handle("kv", &[1.5]));
        assert_eq!(
            exe.read_gpu_handle_spans(&[("kv", 0, 1)])[0],
            Some(want),
            "a resident one-element half input reads the widened f32 slot"
        );
    }

    #[test]
    fn narrow_outputs_are_encoded_at_their_declared_width() {
        let xs = [0.0f32, 1.0, -2.0, 300.0, -300.0, f32::NAN];
        let cases: &[(DType, &[f32])] = &[
            (DType::Bool, &[0.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
            (DType::I8, &[0.0, 1.0, -2.0, 127.0, -128.0, 0.0]),
            (DType::I16, &[0.0, 1.0, -2.0, 300.0, -300.0, 0.0]),
        ];
        for &(dt, want) in cases {
            let mut g = Graph::new("narrow_out");
            let x = g.input("x", Shape::new(&[xs.len()], DType::F32));
            let y = g.add_node(Op::Cast { to: dt }, vec![x], Shape::new(&[xs.len()], dt));
            g.set_outputs(vec![y]);
            let mut c = Session::new(Device::Cpu).compile(g);
            let input: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
            let outs = c.run_typed(&[("x", &input, DType::F32)]);
            let (bytes, out_dt) = &outs[0];
            assert_eq!(*out_dt, dt);
            assert_eq!(
                bytes.len(),
                xs.len() * dt.size_bytes(),
                "{dt:?} output must be encoded at its declared width"
            );
            let got: Vec<f32> = match dt {
                DType::Bool => bytes.iter().map(|&b| u8::from(b != 0) as f32).collect(),
                DType::I8 => bytes.iter().map(|&b| b as i8 as f32).collect(),
                DType::I16 => bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| i16::from_le_bytes(*c) as f32)
                    .collect(),
                _ => unreachable!(),
            };
            assert_eq!(got, want, "{dt:?}");
        }
    }

    #[test]
    fn a_non_resident_half_handle_serialises_as_f32_when_the_slot_is_not_half() {
        for elems in [1usize, 2] {
            let mut g = Graph::new("half_spans");
            let kv = g.input("kv", Shape::new(&[elems], DType::F16));
            g.set_outputs(vec![kv]);
            let mut exe = Session::new(Device::Cpu).compile(g);
            let values: Vec<f32> = (1..=elems).map(|i| i as f32).collect();
            assert!(exe.bind_handle("kv", &values));
            let answer = exe.read_gpu_handle_spans(&[("kv", 0, elems)])[0]
                .clone()
                .expect("the mirror answers an in-range span");
            assert_eq!(
                answer.len(),
                elems * 4,
                "a half input the processor widens serialises as f32"
            );
        }
    }
}
