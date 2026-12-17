// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Backend trait — the abstraction over CPU and GPU execution.

use crate::CompileOptions;
use mahbot_rlx_ir::Graph;
use mahbot_rlx_ir::hir::HirModule;
use mahbot_rlx_ir::lir::LirModule;
#[cfg(feature = "cpu")]
use std::collections::HashMap;
use std::num::NonZeroUsize;
#[cfg(feature = "cpu")]
use std::sync::Arc;

use crate::cpu_low_precision;

#[inline]
pub(crate) fn claim_cpu_pool() {
    #[cfg(feature = "cpu")]
    mahbot_rlx_cpu::pool::ensure_pool();
}

// ── Typed I/O helpers (shared across f32-arena backends) ────────────────

#[allow(dead_code)]
pub fn widen_bytes_to_f32(data: &[u8], dtype: mahbot_rlx_ir::DType) -> Vec<f32> {
    use mahbot_rlx_ir::DType;
    if data.is_empty() {
        return Vec::new();
    }
    match dtype {
        DType::F32 => mahbot_rlx_ir::bytes::decode_le_vec::<f32>(data),
        DType::F64 => mahbot_rlx_ir::bytes::decode_le::<f64>(data)
            .iter()
            .map(|&x| x as f32)
            .collect(),
        DType::F16 => {
            let bits = mahbot_rlx_ir::bytes::decode_le::<u16>(data);
            let bits = bits.as_ref();
            if bits.len() >= 1 << 20 {
                claim_cpu_pool();
                use rayon::prelude::*;
                bits.par_iter()
                    .map(|&b| half::f16::from_bits(b).to_f32())
                    .collect()
            } else {
                bits.iter()
                    .map(|&b| half::f16::from_bits(b).to_f32())
                    .collect()
            }
        }
        DType::BF16 => {
            let bits = mahbot_rlx_ir::bytes::decode_le::<u16>(data);
            let bits = bits.as_ref();
            if bits.len() >= 1 << 20 {
                claim_cpu_pool();
                use rayon::prelude::*;
                bits.par_iter()
                    .map(|&b| half::bf16::from_bits(b).to_f32())
                    .collect()
            } else {
                bits.iter()
                    .map(|&b| half::bf16::from_bits(b).to_f32())
                    .collect()
            }
        }
        DType::I64 => mahbot_rlx_ir::bytes::decode_le::<i64>(data)
            .iter()
            .map(|&x| x as f32)
            .collect(),
        DType::I32 => mahbot_rlx_ir::bytes::decode_le::<i32>(data)
            .iter()
            .map(|&x| x as f32)
            .collect(),
        DType::U32 => mahbot_rlx_ir::bytes::decode_le::<u32>(data)
            .iter()
            .map(|&x| x as f32)
            .collect(),
        DType::I8 => data.iter().map(|&b| b as i8 as f32).collect(),
        DType::U8 | DType::Bool => data.iter().map(|&b| b as f32).collect(),
        // ── Complex (shared f32-uniform GPU boundary) ───────────────────
        DType::C64 => mahbot_rlx_ir::bytes::decode_le_vec::<f32>(data),
        DType::C128 => {
            let split = |v: f64| -> (f32, f32) {
                let hi = v as f32;
                let lo = (v - hi as f64) as f32;
                (hi, lo)
            };
            let mut out = Vec::with_capacity((data.len() / 16) * 4);
            for elem in data.as_chunks::<16>().0 {
                let re = f64::from_le_bytes(elem[0..8].try_into().unwrap());
                let im = f64::from_le_bytes(elem[8..16].try_into().unwrap());
                let (re_hi, re_lo) = split(re);
                let (im_hi, im_lo) = split(im);
                out.push(re_hi);
                out.push(re_lo);
                out.push(im_hi);
                out.push(im_lo);
            }
            out
        }
        other => panic!(
            "widen_bytes_to_f32: dtype {other:?} unsupported on f32-arena backends \
             (only F32/F64/F16/BF16/I64/I32/U32/I8/U8/Bool/C64/C128 are accepted on the host I/O surface)"
        ),
    }
}

#[allow(dead_code)]
fn narrow_half(v: &[f32], f: impl Fn(f32) -> u16 + Sync) -> Vec<u8> {
    let mut bytes = vec![0u8; v.len() * 2];
    let fill = |(dst, src): (&mut [u8], &[f32])| {
        for (d, &x) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
            d.copy_from_slice(&f(x).to_le_bytes());
        }
    };
    if v.len() >= 1 << 20 {
        use rayon::prelude::*;
        bytes
            .par_chunks_mut(1 << 17)
            .zip(v.par_chunks(1 << 16))
            .for_each(fill);
    } else {
        fill((&mut bytes, v));
    }
    bytes
}

pub fn narrow_f32_to_bytes(v: &[f32], dt: mahbot_rlx_ir::DType) -> Vec<u8> {
    use mahbot_rlx_ir::DType;
    match dt {
        DType::F32 | DType::F16 | DType::U8 => {
            mahbot_rlx_ir::span::narrow_span_bytes(v, dt).expect("a span-contract dtype")
        }
        DType::BF16 => narrow_half(v, |x| half::bf16::from_f32(x).to_bits()),
        DType::F64 => {
            let mut bytes = Vec::with_capacity(v.len() * 8);
            for &x in v {
                bytes.extend_from_slice(&(x as f64).to_le_bytes());
            }
            bytes
        }
        DType::I8 => v.iter().map(|&x| x as i8 as u8).collect(),
        DType::I16 => {
            let mut bytes = Vec::with_capacity(v.len() * 2);
            for &x in v {
                bytes.extend_from_slice(&(x as i16).to_le_bytes());
            }
            bytes
        }
        DType::I32 => {
            let mut bytes = Vec::with_capacity(v.len() * 4);
            for &x in v {
                bytes.extend_from_slice(&(x as i32).to_le_bytes());
            }
            bytes
        }
        DType::U32 => {
            let mut bytes = Vec::with_capacity(v.len() * 4);
            for &x in v {
                bytes.extend_from_slice(&(x as u32).to_le_bytes());
            }
            bytes
        }
        DType::I64 => {
            let mut bytes = Vec::with_capacity(v.len() * 8);
            for &x in v {
                bytes.extend_from_slice(&(x as i64).to_le_bytes());
            }
            bytes
        }
        DType::Bool => v
            .iter()
            .map(|&x| if x != 0.0 { 1u8 } else { 0u8 })
            .collect(),
        DType::C64 => {
            let mut bytes = Vec::with_capacity(v.len() * 4);
            for &x in v {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
            bytes
        }
        DType::C128 => {
            let mut bytes = Vec::with_capacity((v.len() / 4) * 16);
            for lanes in v.as_chunks::<4>().0 {
                let re = lanes[0] as f64 + lanes[1] as f64;
                let im = lanes[2] as f64 + lanes[3] as f64;
                bytes.extend_from_slice(&re.to_le_bytes());
                bytes.extend_from_slice(&im.to_le_bytes());
            }
            bytes
        }
    }
}

#[cfg(all(test, feature = "cpu"))]
mod capabilities_tests {
    use super::*;
    use mahbot_rlx_ir::{DType, Graph, Shape};

    #[test]
    fn cpu_executable_declares_core_capabilities() {
        let mut g = Graph::new("caps");
        let x = g.input("x", Shape::new(&[2], DType::F32));
        g.set_outputs(vec![x]);
        let be = cpu_backend::CpuBackend;
        let exec = be.compile(g, &CompileOptions::default());
        let caps = exec.capabilities();
        assert!(caps.clone);
        assert!(caps.moe);
        assert!(caps.persistent_handles);
        assert!(caps.typed_io);
        assert!(caps.active_extent);
        assert!(caps.gpu_handles);
        assert!(caps.kv_resident);
        assert_eq!(
            caps.enabled_names(),
            vec![
                "clone",
                "moe",
                "persistent_handles",
                "gpu_handles",
                "kv_resident",
                "typed_io",
                "active_extent"
            ]
        );
    }
}

/// A compiled, ready-to-execute graph on a specific backend.
pub trait ExecutableGraph: Send {
    fn capabilities(&self) -> crate::ExecutableCapabilities {
        crate::ExecutableCapabilities::NONE
    }

    /// Set a named parameter (weight) buffer.
    fn set_param(&mut self, name: &str, data: &[f32]);

    fn set_param_range(&mut self, _name: &str, _byte_offset: usize, _data: &[u8]) -> bool {
        false
    }

    fn param_resident(&self, _name: &str, _len: usize) -> bool {
        false
    }

    fn mark_param_written(&mut self, _name: &str) {}

    /// Called after all params are uploaded (`set_param` / `set_param_typed`).
    /// Backends may warm caches here.
    fn finalize_params(&mut self) {}

    fn clone_box(&self) -> Box<dyn ExecutableGraph> {
        panic!("clone_box not implemented for this backend");
    }

    /// Execute the graph with named inputs. Returns output data (copies from arena).
    fn run(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>>;

    fn try_run(&mut self, inputs: &[(&str, &[f32])]) -> Result<Vec<Vec<f32>>, String> {
        Ok(self.run(inputs))
    }

    fn try_submit(&mut self, _inputs: &[(&str, &[f32])]) -> Option<Result<(), String>> {
        None
    }

    /// `None`: not supported here.
    #[allow(clippy::type_complexity)]
    fn try_submit_half(
        &mut self,
        _inputs: Vec<(String, Vec<u16>)>,
    ) -> Option<Result<Vec<(String, Vec<u16>)>, String>> {
        None
    }

    /// The outputs of the oldest [`Self::try_submit`]ted run.
    fn try_collect(&mut self) -> Result<Vec<Vec<f32>>, String> {
        Err("nothing submitted".into())
    }

    /// Like [`Self::run`] but only read back outputs at `read_indices`.
    /// GPU handle feeds still update for every output. Default: all outputs.
    fn run_read_outputs(
        &mut self,
        inputs: &[(&str, &[f32])],
        read_indices: Option<&[usize]>,
    ) -> Vec<Vec<f32>> {
        match read_indices {
            None => self.run(inputs),
            Some(ix) => {
                let all = self.run(inputs);
                ix.iter().filter_map(|&i| all.get(i).cloned()).collect()
            }
        }
    }

    /// Like [`Self::run_read_outputs`] but returns each requested output's raw bytes and dtype.
    fn run_read_output_bytes(
        &mut self,
        _inputs: &[(&str, &[f32])],
        read_indices: &[usize],
    ) -> Vec<Option<(Vec<u8>, mahbot_rlx_ir::DType)>> {
        read_indices.iter().map(|_| None).collect()
    }

    fn set_sample_seeds(&mut self, _seeds: &[u64]) -> bool {
        false
    }

    /// Execute and return raw pointers to output data in arena (zero-copy).
    fn run_raw(&mut self, inputs: &[(&str, &[f32])]) -> Vec<(*const f32, usize)> {
        let vecs = self.run(inputs);
        vecs.iter().map(|v| (v.as_ptr(), v.len())).collect()
    }

    /// Fastest: inputs by slot index, returns output (offset, len) pairs.
    /// Read output from arena via `arena_ptr().add(offset)`.
    fn run_slots(&mut self, _inputs: &[&[f32]]) -> &[(usize, usize)] {
        &[] // default: not supported
    }

    /// Get the raw arena buffer pointer for reading outputs after run_slots.
    fn arena_ptr(&self) -> *const u8 {
        std::ptr::null()
    }

    fn set_active_extent(&mut self, extent: Option<(usize, usize)>) {
        let _ = extent;
    }

    fn release_scratch(&mut self) {}

    /// Override RNG policy for in-graph random ops without recompiling.
    fn set_rng(&mut self, rng: mahbot_rlx_ir::RngOptions) {
        let _ = rng;
    }

    /// Current RNG policy (default when the backend does not override).
    fn rng(&self) -> mahbot_rlx_ir::RngOptions {
        mahbot_rlx_ir::RngOptions::default()
    }

    /// TIDE merged placement mask (union across MoE layers). CPU: stats + host path.
    fn set_moe_resident_experts(&mut self, _mask: &[bool]) {}

    /// Per MoE layer placement (`masks[layer][expert]`). Preferred over merged on CPU.
    fn set_moe_resident_experts_per_layer(&mut self, _masks: &[&[bool]]) {}

    /// Capture MoE router TopK indices on the next CPU forward (TIDE refresh).
    fn enable_moe_topk_capture(&mut self, _num_experts: usize) -> bool {
        false
    }

    /// Take captured per-layer expert indices (one vec per MoE TopK in order).
    fn take_moe_topk_capture(&mut self) -> Option<Vec<Vec<u32>>> {
        None
    }

    /// MoE GroupedMatMul residency accounting from the last forward (CPU).
    fn take_moe_residency_stats(&mut self) -> Option<crate::MoeResidencyStats> {
        None
    }

    /// Bind a persistent buffer handle (KV-cache, training state, etc.).
    /// The buffer lives across run() calls and is not in the arena.
    /// Returns true if the backend supports persistent handles.
    fn bind_handle(&mut self, _name: &str, _data: &[f32]) -> bool {
        false
    }

    /// Read a persistent buffer's current contents.
    fn read_handle(&self, _name: &str) -> Option<Vec<f32>> {
        None
    }

    fn bind_gpu_handle(&mut self, _name: &str, _data: &[f32]) -> bool {
        false
    }

    fn write_gpu_handle_rows(
        &mut self,
        _name: &str,
        _row: usize,
        _row_elems: usize,
        _rows: &[f32],
    ) -> bool {
        false
    }

    /// Write raw bytes into a resident handle's rows, for a plane whose row is not f32: a packed
    /// cache row is already in the form the plane holds, so nothing here converts it.
    fn write_gpu_handle_bytes(
        &mut self,
        _name: &str,
        _row: usize,
        _row_bytes: usize,
        _bytes: &[u8],
    ) -> bool {
        false
    }

    fn has_gpu_handle(&self, _name: &str) -> bool {
        false
    }

    fn set_gpu_handle_feed(&mut self, _handle_name: &str, _output_index: usize) -> bool {
        false
    }

    fn read_gpu_handle(&self, _name: &str) -> Option<Vec<f32>> {
        None
    }

    /// Copy the named inputs' device contents aside so [`Self::restore_inputs`]
    fn save_inputs(&mut self, _names: &[&str]) -> bool {
        false
    }

    /// Put back what [`Self::save_inputs`] copied aside.
    fn restore_inputs(&mut self) -> bool {
        false
    }

    /// Read one row from a resident GPU input handle without full-tensor D2H.
    fn read_gpu_handle_row(&self, _name: &str, _row: usize, _row_inner: usize) -> Option<Vec<f32>> {
        None
    }

    fn read_gpu_handle_rows(&self, rows: &[(&str, usize, usize)]) -> Vec<Option<Vec<f32>>> {
        rows.iter()
            .map(|&(name, row, row_inner)| self.read_gpu_handle_row(name, row, row_inner))
            .collect()
    }
    /// Read several resident handle byte spans in one batch, one answer per request: `elems`
    /// elements starting at `elem_start`, as raw little-endian bytes in the handle's own storage
    /// dtype (1 byte for U8, 2 for F16, 4 for F32); `None` when unknown, out of range or unsupported.
    fn read_gpu_handle_spans(&self, spans: &[(&str, usize, usize)]) -> Vec<Option<Vec<u8>>> {
        vec![None; spans.len()]
    }

    /// Point a resident handle's row feed at the graph output a step publishes, and state how the
    /// plane's rows are addressed: `ring` is the number of slots the plane's mask can still show,
    /// so the row a step writes lands at `position % ring`; `None` keeps row index and position the
    /// same.
    fn register_kv_row_feed(
        &mut self,
        _handle_name: &str,
        _output_index: usize,
        _ring: Option<NonZeroUsize>,
    ) -> bool {
        false
    }

    /// Fold each registered row feed's new-token row (`src_row` of its output)
    fn feed_kv_row(&mut self, _src_row: usize, _dst_row: usize, _row_elems: usize) -> bool {
        false
    }

    /// Fold each registered feed's new-token row into its resident handle: feeds registered
    /// with a ring receive at `position % ring`, whole-context feeds (no ring) at `whole_dst`.
    /// A backend that only implements [`Self::feed_kv_row`] serves the unsplit case, where the
    /// whole-context slot is the position itself.
    fn feed_kv_row_split(
        &mut self,
        src_row: usize,
        position: usize,
        whole_dst: usize,
        row_elems: usize,
    ) -> bool {
        if whole_dst == position {
            return self.feed_kv_row(src_row, position, row_elems);
        }
        false
    }

    fn feed_kv_batch_major(
        &mut self,
        dst_row: usize,
        batch: usize,
        seq_cap: usize,
        row_elems: usize,
    ) -> bool {
        if batch == 1 {
            return self.feed_kv_row(0, dst_row, row_elems);
        }
        let _ = (dst_row, seq_cap, row_elems);
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn feed_kv_batch_major_src(
        &mut self,
        src_row: usize,
        src_seq_cap: usize,
        dst_row: usize,
        batch: usize,
        dst_seq_cap: usize,
        row_elems: usize,
    ) -> bool {
        let _ = (src_row, src_seq_cap, dst_row, batch, dst_seq_cap, row_elems);
        false
    }

    fn feed_kv_batch_major_ragged(
        &mut self,
        src_row: usize,
        src_seq_cap: usize,
        dst_rows: &[usize],
        dst_seq_cap: usize,
        row_elems: usize,
    ) -> bool {
        let _ = (src_row, src_seq_cap, dst_rows, dst_seq_cap, row_elems);
        false
    }

    /// Register a resident handle as the destination of a step's state block: the step's
    /// `output_index` output is the block the next step reads, and it must be shaped exactly like
    /// the handle. A block is fixed-size — written whole every step, never grown — and its feed is
    /// its own list, so the key/value planes pay nothing for it. The handle must exist on the
    /// backend before the first feed — bound with its initial values, zeros included, or prepared
    /// resident ([`Self::prepare_resident_gpu_handle`]) — and one that was never bound is refused.
    /// This is the family a decode step uses; [`Self::set_gpu_handle_feed`] is the older
    /// whole-tensor feed, which clamps the copy to an active row extent and leaves an empty host
    /// mirror behind.
    fn register_state_feed(&mut self, _handle_name: &str, _output_index: usize) -> bool {
        false
    }

    /// Copy every registered state block into its resident handle. Each lane's rows move
    /// untouched, since the block is the handle's own shape. Every move is checked before any
    /// lands, so a refusal moves nothing — and a step with nothing registered answers `false`
    /// rather than doing nothing quietly.
    fn feed_state(&mut self) -> bool {
        false
    }

    /// Mark a graph input as a device-resident handle with no host mirror.
    fn prepare_resident_gpu_handle(&mut self, _name: &str) -> bool {
        false
    }

    /// Upload bound (non-resident) GPU handle mirrors into the arena.
    fn stage_bound_gpu_handles_to_arena(&mut self) {}

    fn seed_resident_kv_prefix_from(
        &mut self,
        _src: &dyn ExecutableGraph,
        _prefix_tokens: usize,
        _outgoing_upper: usize,
        _kv_dim: usize,
        _n_layers: usize,
    ) -> bool {
        false
    }

    /// D2D copy resident KV rows `[from_row..to_row)` from another executable.
    fn copy_resident_kv_rows_from(
        &mut self,
        _src: &dyn ExecutableGraph,
        _from_row: usize,
        _to_row: usize,
        _outgoing_upper: usize,
        _kv_dim: usize,
        _n_layers: usize,
    ) -> bool {
        false
    }

    /// Copy named parameter storage from another executable on the same backend.
    /// Used to avoid re-uploading packed U8 weights when compiling decode buckets.
    fn copy_params_from(&mut self, src: &dyn ExecutableGraph) -> bool {
        let _ = src;
        false
    }

    fn share_params_from(&mut self, src: &dyn ExecutableGraph) -> bool {
        let _ = src;
        false
    }

    fn param_already_set(&self, name: &str) -> bool {
        let _ = name;
        false
    }

    /// Downcast hook for [`Self::copy_params_from`]. Backends override when supported.
    fn executable_as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }

    /// Mutable downcast hook for [`Self::copy_params_from`].
    fn executable_as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        None
    }

    /// Read one row from a row-major graph output after `run` / `run_read_outputs`.
    /// Default returns `None` (caller falls back to a full read-back).
    fn read_output_row(&self, _out_idx: usize, _row: usize, _row_inner: usize) -> Option<Vec<f32>> {
        None
    }

    /// Run and refresh a GPU handle from `output_index`; returns that output on host.
    fn run_feed_gpu_handle(
        &mut self,
        inputs: &[(&str, &[f32])],
        _handle_name: &str,
        _output_index: usize,
    ) -> Option<Vec<f32>> {
        let _ = inputs;
        None
    }

    // ── Pipelined / async execution (Phase C) ─────────────────────────

    /// Encode + commit a forward pass without waiting for completion.
    fn commit_no_wait(&mut self, inputs: &[(&str, &[f32])]) {
        let _ = self.run(inputs);
    }

    /// Wait for every command queued by `commit_no_wait`.
    /// Default: no-op (synchronous backends have nothing pending).
    fn sync_pending(&mut self) {}

    /// Issue a batch of forward passes pipelined, returning per-run outputs.
    fn run_pipelined(&mut self, input_sets: &[Vec<(&str, &[f32])>]) -> Vec<Vec<Vec<f32>>> {
        input_sets.iter().map(|inputs| self.run(inputs)).collect()
    }

    // ── Typed (non-F32) host I/O ──────────────────────────────────

    /// Set a named parameter from raw bytes in the given dtype.
    fn set_param_typed(&mut self, name: &str, data: &[u8], dtype: mahbot_rlx_ir::DType) {
        if dtype != mahbot_rlx_ir::DType::F32 {
            panic!(
                "backend's default set_param_typed only handles F32; \
                    got {dtype:?}. Override on the backend for typed support."
            );
        }
        if !data.len().is_multiple_of(4) {
            panic!(
                "set_param_typed F32: data length {} not a multiple of 4",
                data.len()
            );
        }
        let f32_slice = mahbot_rlx_ir::bytes::decode_le::<f32>(data);
        self.set_param(name, f32_slice.as_ref());
    }

    fn run_typed(
        &mut self,
        inputs: &[(&str, &[u8], mahbot_rlx_ir::DType)],
    ) -> Vec<(Vec<u8>, mahbot_rlx_ir::DType)> {
        let mut owned: Vec<(String, Vec<f32>)> = Vec::with_capacity(inputs.len());
        for (name, data, dt) in inputs {
            if *dt != mahbot_rlx_ir::DType::F32 {
                panic!(
                    "backend's default run_typed only handles F32 inputs; \
                        got {dt:?} for input '{name}'"
                );
            }
            if data.len() % 4 != 0 {
                panic!(
                    "run_typed F32 input '{name}': len {} not multiple of 4",
                    data.len()
                );
            }
            owned.push((
                name.to_string(),
                mahbot_rlx_ir::bytes::decode_le_vec::<f32>(data),
            ));
        }
        let refs: Vec<(&str, &[f32])> = owned
            .iter()
            .map(|(n, d)| (n.as_str(), d.as_slice()))
            .collect();
        let outs = self.run(&refs);
        outs.into_iter()
            .map(|v| {
                let bytes =
                    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
                        .to_vec();
                (bytes, mahbot_rlx_ir::DType::F32)
            })
            .collect()
    }

    fn wgpu_host_summary(&self) -> Option<String> {
        None
    }

    fn wgpu_step_names(&self) -> Option<Vec<&'static str>> {
        None
    }

    fn wgpu_scratch_bytes(&self) -> Option<u64> {
        None
    }

    /// The backend's resident bytes: the arena's planned size on the graphics device, the arena
    /// alone on the processor, which holds a resident handle there and nowhere else.
    fn wgpu_arena_bytes(&self) -> Option<u64> {
        None
    }
}

/// Backend implementation trait.
pub trait Backend: Send + Sync {
    /// Compile a graph for this backend with the given options.
    fn compile(&self, graph: Graph, options: &CompileOptions) -> Box<dyn ExecutableGraph>;

    /// Compile pre-optimized LIR (HIR → MIR → LIR pipeline output).
    fn compile_lir(&self, lir: LirModule, options: &CompileOptions) -> Box<dyn ExecutableGraph> {
        self.compile(lir.into_graph(), options)
    }

    /// HIR-first compile: lower blocks, run fusion pipeline, emit executable.
    fn compile_hir(
        &self,
        hir: HirModule,
        device: mahbot_rlx_driver::Device,
        options: &CompileOptions,
    ) -> Result<Box<dyn ExecutableGraph>, mahbot_rlx_ir::hir::LowerError> {
        let result = crate::stages::compile_hir_stages(device, hir, options)?;
        crate::stages::maybe_log_fusion(&result.fusion);
        Ok(self.compile_lir(result.lir, options))
    }

    /// [`GraphModule`](mahbot_rlx_ir::GraphModule) compile — unified HIR/MIR/LIR entry.
    fn compile_module(
        &self,
        module: mahbot_rlx_ir::GraphModule,
        device: mahbot_rlx_driver::Device,
        options: &CompileOptions,
    ) -> Result<Box<dyn ExecutableGraph>, mahbot_rlx_ir::hir::LowerError> {
        let result = crate::stages::compile_module_stages(device, module, options)?;
        crate::stages::maybe_log_fusion(&result.fusion);
        Ok(self.compile_lir(result.lir, options))
    }

    /// PLAN L4: declare which `OpKind`s this backend can lower.
    fn supported_ops(&self) -> &'static [mahbot_rlx_ir::OpKind] {
        &[]
    }
}

/// Prepare a fused MIR graph from LIR for backend executable construction.
/// Skips the fusion pipeline — LIR must come from `compile_*_stages`.
#[allow(dead_code)]
fn prepare_fused_graph(
    graph: Graph,
    options: &CompileOptions,
    supported_ops: &[mahbot_rlx_ir::OpKind],
    backend_name: &str,
) -> Graph {
    let (mut graph, report) = mahbot_rlx_compile::prepare_graph_for_backend_with_report(
        graph,
        backend_name,
        supported_ops,
        options.kernel_dispatch,
    );
    mahbot_rlx_compile::maybe_log_dispatch_report(&report);
    if !report.compile_ready {
        panic!(
            "{}\n{}",
            mahbot_rlx_compile::format_legalize_error(backend_name, &report.still_unsupported),
            mahbot_rlx_compile::format_dispatch_report(&report)
        );
    }
    if supported_ops.contains(&mahbot_rlx_ir::OpKind::Scan) {
        graph = apply_scan_device_preference(graph, options);
    }
    graph = crate::precompile::post_fusion_cleanup(graph, options);
    if let Some(p) = options.policy.clone() {
        use mahbot_rlx_fusion::Pass as _;
        graph = mahbot_rlx_compile::AutoMixedPrecision::new(p).run(graph);
    }
    graph
}

/// Short-length + small-budget Scan unroll so GPU backends run the body on-device.
#[cfg_attr(not(feature = "cpu"), allow(unused_variables))]
fn apply_scan_device_preference(graph: Graph, options: &CompileOptions) -> Graph {
    #[cfg(feature = "cpu")]
    let graph = mahbot_rlx_cpu::rlx_maybe_unroll_scans!(graph, options.scan_unroll_max_length);
    mahbot_rlx_fusion::maybe_unroll_scans_budget(graph, 4096)
}

#[allow(dead_code)]
fn declared_output_dtypes(
    manifest: &cpu_low_precision::IoDtypeManifest,
    exec_dtypes: Vec<mahbot_rlx_ir::DType>,
) -> Vec<mahbot_rlx_ir::DType> {
    exec_dtypes
        .into_iter()
        .enumerate()
        .map(|(i, exec)| manifest.output_dtype(i, exec))
        .collect()
}

// ── Convenience helpers preserved from older API ──────────────────────

/// Compile at default options (F32, no policy).
pub fn compile(backend: &dyn Backend, graph: Graph) -> Box<dyn ExecutableGraph> {
    backend.compile(graph, &CompileOptions::default())
}

/// Compile HIR through the fusion-first pipeline.
pub fn compile_hir(
    backend: &dyn Backend,
    hir: HirModule,
    device: mahbot_rlx_driver::Device,
    options: &CompileOptions,
) -> Result<Box<dyn ExecutableGraph>, mahbot_rlx_ir::hir::LowerError> {
    backend.compile_hir(hir, device, options)
}

/// Compile a [`GraphModule`](mahbot_rlx_ir::GraphModule) through the fusion-first pipeline.
pub fn compile_module(
    backend: &dyn Backend,
    module: mahbot_rlx_ir::GraphModule,
    device: mahbot_rlx_driver::Device,
    options: &CompileOptions,
) -> Result<Box<dyn ExecutableGraph>, mahbot_rlx_ir::hir::LowerError> {
    backend.compile_module(module, device, options)
}

/// Compile at a specific precision (default policy = none).
pub fn compile_with_precision(
    backend: &dyn Backend,
    graph: Graph,
    precision: crate::Precision,
) -> Box<dyn ExecutableGraph> {
    backend.compile(graph, &CompileOptions::new().precision(precision))
}

fn _legacy_apply_policy(
    graph: Graph,
    policy: Option<mahbot_rlx_compile::PrecisionPolicy>,
) -> Graph {
    use mahbot_rlx_fusion::Pass as _;
    match policy {
        Some(p) => mahbot_rlx_compile::AutoMixedPrecision::new(p).run(graph),
        None => graph,
    }
}

// ── Backends ────────────────────────────────────────────────────────────

#[cfg(feature = "cpu")]
pub mod cpu_backend;

#[cfg(feature = "gpu")]
pub mod wgpu_backend;

#[cfg(test)]
mod alignment_tests {
    use super::widen_bytes_to_f32;
    use mahbot_rlx_ir::DType;

    fn skewed(dtype: DType, n_elems: usize, skew: usize) -> Vec<u8> {
        let mut out = vec![0xAAu8; skew];
        for i in 0..n_elems {
            let x = i as f64 - 3.5;
            match dtype {
                DType::F32 => out.extend_from_slice(&(x as f32).to_le_bytes()),
                DType::F64 => out.extend_from_slice(&x.to_le_bytes()),
                DType::F16 => out.extend_from_slice(&half::f16::from_f64(x).to_le_bytes()),
                DType::BF16 => out.extend_from_slice(&half::bf16::from_f64(x).to_le_bytes()),
                DType::I64 => out.extend_from_slice(&(i as i64).to_le_bytes()),
                DType::I32 => out.extend_from_slice(&(i as i32).to_le_bytes()),
                DType::U32 => out.extend_from_slice(&(i as u32).to_le_bytes()),
                DType::C64 => out.extend_from_slice(&(x as f32).to_le_bytes()),
                DType::C128 => {
                    out.extend_from_slice(&x.to_le_bytes());
                    out.extend_from_slice(&(-x).to_le_bytes());
                }
                other => panic!("skewed: unhandled {other:?}"),
            }
        }
        out
    }

    #[test]
    fn widen_is_bit_identical_on_misaligned_input() {
        const DTYPES: &[DType] = &[
            DType::F32,
            DType::F64,
            DType::F16,
            DType::BF16,
            DType::I64,
            DType::I32,
            DType::U32,
            DType::C64,
            DType::C128,
        ];
        for &dt in DTYPES {
            let n = 37;
            let reference = {
                let b = skewed(dt, n, 0);
                widen_bytes_to_f32(&b, dt)
            };
            assert!(!reference.is_empty(), "{dt:?}: empty reference");
            for skew in 1..8usize {
                let buf = skewed(dt, n, skew);
                let got = widen_bytes_to_f32(&buf[skew..], dt);
                assert_eq!(
                    got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    reference.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "{dt:?} at skew {skew} disagrees with the aligned decode"
                );
            }
        }
    }

    #[test]
    fn widen_byte_dtypes_ignore_skew() {
        for dt in [DType::U8, DType::I8, DType::Bool] {
            let mut buf = vec![0xAAu8; 3];
            buf.extend_from_slice(&[0u8, 1, 2, 3, 250]);
            assert_eq!(
                widen_bytes_to_f32(&buf[3..], dt),
                widen_bytes_to_f32(&[0u8, 1, 2, 3, 250], dt),
                "{dt:?}"
            );
        }
    }

    /// An empty typed input (an unused KV-cache slot passed as `Vec::new()`)
    #[test]
    fn widen_empty_is_empty() {
        for dt in [DType::F32, DType::F16, DType::I64, DType::C128] {
            assert!(widen_bytes_to_f32(&[], dt).is_empty(), "{dt:?}");
        }
    }
}

#[cfg(test)]
mod f64_boundary_tests {
    use super::{narrow_f32_to_bytes, widen_bytes_to_f32};
    use mahbot_rlx_ir::DType;

    #[test]
    fn widen_f64_narrows_without_panic() {
        let vals = [1.5f64, -2.25, 3.0, 4.5];
        let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
        let out = widen_bytes_to_f32(&bytes, DType::F64);
        assert_eq!(out, vec![1.5f32, -2.25, 3.0, 4.5]);
    }

    /// F64 output round-trips: narrow f32→f64-bytes then widen back.
    #[test]
    fn f64_boundary_round_trips() {
        let v = [0.5f32, -1.0, 2.0];
        let bytes = narrow_f32_to_bytes(&v, DType::F64);
        assert_eq!(bytes.len(), v.len() * 8);
        assert_eq!(widen_bytes_to_f32(&bytes, DType::F64), v.to_vec());
    }

    /// C64 widen is a pure reinterpret: N complex host elements (`[re,im]`
    #[test]
    fn c64_widen_is_reinterpret() {
        let comps = [1.5f32, 2.5, -3.0, 4.0];
        let bytes: Vec<u8> = comps.iter().flat_map(|x| x.to_le_bytes()).collect();
        let lanes = widen_bytes_to_f32(&bytes, DType::C64);
        assert_eq!(lanes, comps.to_vec());
        assert_eq!(narrow_f32_to_bytes(&lanes, DType::C64), bytes);
    }

    #[test]
    fn c128_df64_boundary_round_trips() {
        let reals = [
            std::f64::consts::PI,
            1.0 / 3.0,
            0.5,   // exactly f32-representable → bit-exact
            -2.25, // exactly f32-representable → bit-exact
            1.0e-12,
            123456.789012345,
        ];
        let mut host = Vec::new();
        for &r in &reals {
            host.extend_from_slice(&r.to_le_bytes());
            host.extend_from_slice(&(r * 2.0).to_le_bytes());
        }
        let lanes = widen_bytes_to_f32(&host, DType::C128);
        assert_eq!(lanes.len(), reals.len() * 4, "4 f32 lanes per C128 element");
        let back = narrow_f32_to_bytes(&lanes, DType::C128);
        assert_eq!(back.len(), host.len());
        for (k, &r) in reals.iter().enumerate() {
            let re = f64::from_le_bytes(back[k * 16..k * 16 + 8].try_into().unwrap());
            let im = f64::from_le_bytes(back[k * 16 + 8..k * 16 + 16].try_into().unwrap());
            let rel = |a: f64, b: f64| {
                if b == 0.0 {
                    a.abs()
                } else {
                    (a - b).abs() / b.abs()
                }
            };
            assert!(rel(re, r) <= 1e-14, "re[{k}]={re} vs {r}");
            assert!(rel(im, r * 2.0) <= 1e-14, "im[{k}]={im} vs {}", r * 2.0);
        }
        for &exact in &[0.5f64, -2.25] {
            let mut h = Vec::new();
            h.extend_from_slice(&exact.to_le_bytes());
            h.extend_from_slice(&0.0f64.to_le_bytes());
            let l = widen_bytes_to_f32(&h, DType::C128);
            let b = narrow_f32_to_bytes(&l, DType::C128);
            assert_eq!(
                b, h,
                "f32-exact C128 value {exact} must round-trip bit-exact"
            );
        }
    }
}
