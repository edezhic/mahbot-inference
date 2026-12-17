// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(unused_imports)]

use crate::buffer::{
    Arena, ReadbackLayout, ReadbackStaging, TinyReadbackStaging, decode_mapped_readback_f32,
    decode_tiny_mapped_f32, encode_readback_copies, plan_f32_uniform, read_f32_many_pooled,
    schedule_readback_map, use_tiny_readback, wait_readback_map,
};
use crate::device::wgpu_device;
use crate::kernels::{
    AdaLayerNormParams, ArgmaxParams, AttentionParams, BatchElementwiseRegionParams, BinaryParams,
    Conv1dParams, Conv2dParams, Conv3dParams, CopyParams, CumsumParams, DequantMatmulParams,
    ElementwiseRegionParams, ExpandParams, FRAMES_WORKGROUP, FmaParams, FramesParams,
    FusedResidualLnParams, FusedResidualLnTeeParams, FusedResidualRmsNormParams, FusedSwiGLUParams,
    GatedDeltaNetParams, GatedResidualParams, GatherAxisParams, GatherParams, GroupedMatmulParams,
    GruParams, Kernel, LayerNorm2dParams, LayerNormParams, Mamba2Params, MatmulParams,
    MatmulQkvParams, NORM_VEC4_LANES, NarrowConcatParams, Pool1dParams, Pool2dParams, Pool3dParams,
    ReduceParams, ReverseParams, RnnParams, RopeParams, SampleParams, ScatterAddParams,
    SelectiveScanParams, SoftmaxParams, TopKParams, TransposeParams, UnaryParams,
    WelchPeaksGpuParams, WhereParams, ada_layer_norm_kernel, argmax_kernel, attention_band_kernel,
    attention_band_rows_for, attention_band_threads, attention_decode_eligible,
    attention_decode_kernel, attention_decode_merge_kernel, attention_decode_online_kernel,
    attention_kernel, attention_mask_kernel, axial_rope2d_kernel, batch_elementwise_region_kernel,
    batch_norm_inference_kernel, binary_c64_kernel, binary_kernel, cast_f32_to_f16_kernel,
    cast_kernel, compare_kernel, complex_cast_kernel, complex_norm_sq_kernel, concat_kernel,
    concat_many_kernel, concat_vec4_kernel, conjugate_c64_kernel, conv_transpose2d_kernel,
    conv_transpose3d_kernel, conv1d_implicit_kernel, conv1d_kernel, conv1d_tiled_kernel,
    conv2d_kernel, conv3d_ctile_kernel, conv3d_kernel, copy_kernel, copy_sanitize_kernel,
    cum_scan_kernel, cumsum_kernel, dequant_matmul_kernel, dequant_matmul_mlx_kernel,
    dequantize_i8_kernel, double_single_kernel, elementwise_region_kernel,
    elementwise_region_spatial_kernel, expand_kernel, fft_butterfly_stage_kernel, fma_kernel,
    frames_kernel, fused_conv_bias_act_kernel, fused_residual_ln_kernel,
    fused_residual_ln_tee_kernel, fused_residual_ln_tee_vec4_kernel,
    fused_residual_rms_norm_kernel, fused_swiglu_kernel, gated_delta_net_kernel,
    gated_residual_kernel, gather_axis_kernel, gather_elements_kernel, gather_kernel,
    gather_nd_kernel, gather_packed_kernel, gather_split_kernel, group_norm_kernel,
    grouped_matmul_kernel, gru_kernel, im2col2d_kernel, layer_norm2d_kernel, layernorm_kernel,
    layernorm_vec4_kernel, lstm_kernel, mamba2_kernel, matmul_bf16w_kernel,
    matmul_coop_f16_f32acc_kernel, matmul_coop_f16_vulkan_active_kernel,
    matmul_coop_f32_active_kernel, matmul_coop_f32_direct_kernel, matmul_coop_f32_kernel_for,
    matmul_coop16_kernel, matmul_f16_compute_kernel, matmul_f16w_kernel, matmul_gemv_kernel,
    matmul_kernel, matmul_qkv_coop_f16_vk_active_kernel, matmul_qkv_coop_f32_kernel,
    matmul_qkv_kernel, matmul_wide_active_kernel, matmul_wide_kernel, narrow_kernel,
    narrow_split_kernel, narrow_vec4_kernel, norm_rope_kernel, note_attention_band_route,
    note_attention_decomposed_route, note_attention_route, pool1d_kernel, pool2d_kernel,
    pool3d_kernel, quantize_i8_kernel, reduce_kernel, resize_nearest2x_kernel, reverse_kernel,
    rnn_kernel, rope_kernel, round_to_format_kernel, sample_kernel, scaled_matmul_decode_kernel,
    scaled_quant_scale_kernel, scaled_quantize_kernel, scatter_add_kernel, scatter_elements_kernel,
    scatter_nd_reduce_kernel, selective_scan_kernel, snake_beta_kernel, softmax_kernel,
    topk_kernel, transpose_kernel, transpose_vec4_kernel, unary_f16_mirror_kernel, unary_kernel,
    welch_peaks_gpu_kernel, where_kernel,
};
use mahbot_rlx_ir::dynamic::{
    bind_graph, has_dynamic_dims, infer_bindings_from_f32_inputs, same_binding,
};
use mahbot_rlx_ir::op::{Activation, BinaryOp, CmpOp, MaskKind, ReduceOp};
use mahbot_rlx_ir::shape::DimBinding;
use mahbot_rlx_ir::{Graph, NodeId, Op};
use std::collections::HashMap;
use std::num::NonZeroU64;

use super::*;

impl WgpuExecutable {
    /// The run path's join decision for `step`: The answer is the ladder's, not the encode's: such a
    /// call can still be carried into an encode that refuses it — for Q8_0, whose per-row loop carries
    /// its one row alone, the refusal is recomputed by the entry point that owns it,
    /// [`crate::gguf_host`] included where a sharded arena or a parked weight lands it there — and the
    /// in-pass join arm owns that refusal (see its comment).
    fn joined_dequant_gguf(&self, step: &Step, scale: &impl Fn(u32) -> u32) -> bool {
        let Step::DequantMatmulGguf {
            m,
            k,
            scheme_id,
            x_byte_off,
            ..
        } = step
        else {
            return false;
        };
        crate::gguf_gpu::select_path(
            scale(*m) as usize,
            *k as usize,
            *scheme_id,
            *x_byte_off as usize,
            self.dequant_slab,
        )
        .is_provably_device_only()
    }

    /// Whether this run treats `self.schedule[step_i]` as a host boundary: every host-classified step
    /// is one except a device-only call this run joins into the enclosing batch — a provably
    /// device-only packed multiply ([`Self::joined_dequant_gguf`]) or a buffer copy whose route answer
    /// is the device one ([`CopyRoute::joins_batch`]), the two kinds
    /// [`super::step::step_may_join_batch`] names. A step this run *skips* never joins, whichever
    /// classification it carries: a baked static pack (`static_once_done`) is consumed by the pass loop
    /// or by the skip loop that follows the batch, so it is not work this boundary can hand to the
    /// enclosing run.
    fn step_breaks_batch(
        &self,
        step_i: usize,
        scale: &impl Fn(u32) -> u32,
        one_op_per_pass: bool,
        host_cache: &mahbot_rlx_gpu_host::HostTensorCache,
        dev: &crate::device::WgpuDevice,
    ) -> bool {
        let step = &self.schedule[step_i];
        let skipped = self.static_once_done && self.static_once_steps.contains(&step_i);
        let joins = !one_op_per_pass
            && !skipped
            && step_may_join_batch(step)
            && (self.joined_dequant_gguf(step, scale)
                || self
                    .buffer_copy_route_now(step, host_cache, dev)
                    .is_some_and(CopyRoute::joins_batch));
        step_is_tail_host(step) || (step_runs_on_host(step) && !joins)
    }

    /// The run path's route answer for a copy `step`, or `None` for every other step kind. **This is
    /// the one [`buffer_copy_route`] call the run path makes for a copy**: the batch boundary asks it
    /// (through [`CopyRoute::joins_batch`]) and the host arm routes by it, both from the same run state
    /// — so the boundary and the arm cannot disagree, which is what makes a join safe to take.
    fn buffer_copy_route_now(
        &self,
        step: &Step,
        host_cache: &mahbot_rlx_gpu_host::HostTensorCache,
        dev: &crate::device::WgpuDevice,
    ) -> Option<CopyRoute> {
        copy_route_for(
            step,
            &self.arena,
            &dev.device,
            host_cache.has_deferred_writes(),
        )
    }

    fn joined_copy_window(
        &self,
        step: &Step,
        one_op_per_pass: bool,
        host_cache: &mahbot_rlx_gpu_host::HostTensorCache,
        dev: &crate::device::WgpuDevice,
    ) -> Option<(u64, u64)> {
        if one_op_per_pass {
            return None;
        }
        self.buffer_copy_route_now(step, host_cache, dev)
            .filter(|route| route.joins_batch())
            .and_then(CopyRoute::join_window)
    }

    fn encode_arena_copy_dispatch(
        &self,
        dev: &crate::device::WgpuDevice,
        enc: &mut wgpu::CommandEncoder,
        src: u64,
        dst: u64,
        nbytes: u64,
        base: u64,
        size: u64,
        row: RowMove,
    ) {
        super::encode_arena_copy(
            dev,
            &self.arena,
            enc,
            src,
            dst,
            nbytes,
            base,
            size,
            row,
            "mahbot-rlx-wgpu arena_copy",
        );
    }

    pub fn register_kv_row_feed(
        &mut self,
        handle_name: &str,
        output_index: usize,
        ring: Option<NonZeroUsize>,
    ) -> bool {
        if !self.can_bind_gpu_handle(handle_name) {
            return false;
        }
        self.kv_row_feeds.insert(
            handle_name.to_string(),
            KvRowFeed {
                output: output_index,
                ring,
            },
        );
        true
    }

    /// Fold each registered feed's new-token row (`src_row` of its output) into the resident handle at
    /// `dst_row` — at its ring's slot, for a plane registered with one — device-side. Only a genuine
    /// no-op (same node AND same row) is skipped, and it stays a success: a consumer that folds a row
    /// where it already sits must not be pushed onto its host fallback.
    pub fn feed_kv_row(&mut self, src_row: usize, dst_row: usize, row_elems: usize) -> bool {
        self.kv_feed(src_row, 0, &[dst_row], 0, row_elems, None)
    }

    /// Fold each registered feed's new-token row into its resident handle: feeds registered with a
    /// ring receive at `position % ring`, whole-context feeds (no ring) at `whole_dst`.
    pub fn feed_kv_row_split(
        &mut self,
        src_row: usize,
        position: usize,
        whole_dst: usize,
        row_elems: usize,
    ) -> bool {
        self.kv_feed(src_row, 0, &[position], 0, row_elems, Some(whole_dst))
    }

    /// Fold one row of every registered feed's `[batch, src_seq_cap, row_elems]` output into its
    /// handle's lane `b` at `dst_rows[b]`. A ring belongs to a single-plane row feed; these
    /// destinations address lanes, so a ringed handle must not be fed through here.
    pub fn feed_kv_batch_major_ragged(
        &mut self,
        src_row: usize,
        src_seq_cap: usize,
        dst_rows: &[usize],
        dst_seq_cap: usize,
        row_elems: usize,
    ) -> bool {
        debug_assert!(
            self.kv_row_feeds.values().all(|feed| feed.ring.is_none()),
            "a ringed plane cannot be fed by lane"
        );
        self.kv_feed(src_row, src_seq_cap, dst_rows, dst_seq_cap, row_elems, None)
    }

    /// Register a resident handle as the destination of a step's state block, which must be the
    /// handle's own shape.
    pub fn register_state_feed(&mut self, handle_name: &str, output_index: usize) -> bool {
        let (Some(&in_id), Some(&out_id)) = (
            self.input_offsets.get(handle_name),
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

    /// Copy each registered block into its handle. The block is the handle's own shape, so every
    /// lane's rows move untouched. Every range is checked before any copy is encoded.
    pub fn feed_state(&mut self) -> bool {
        let Some(dev) = crate::device::wgpu_device() else {
            return false;
        };
        if self.state_feeds.is_empty() {
            return false;
        }
        let mut batch: Vec<(usize, usize, usize)> = Vec::with_capacity(self.state_feeds.len());
        for (name, out_idx) in &self.state_feeds {
            let (Some(&out_id), Some(&in_id)) = (
                self.graph.outputs.get(*out_idx),
                self.input_offsets.get(name.as_str()),
            ) else {
                return false;
            };
            let held = self.gpu_handle_resident.contains(name)
                || self.gpu_handles.get(name).is_some_and(|m| !m.is_empty());
            if !held {
                return false;
            }
            let Some(span) = self.graph.node(in_id).shape.num_elements() else {
                return false;
            };
            let (Some((src_off, src_bytes)), Some((dst_off, dst_bytes))) = (
                self.arena_span_range(out_id, 0, span),
                self.arena_span_range(in_id, 0, span),
            ) else {
                return false;
            };
            if src_bytes != dst_bytes {
                return false;
            }
            batch.push((src_off, dst_off, src_bytes));
        }
        self.commit_copies(dev, &batch);
        for (name, _) in &self.state_feeds {
            self.gpu_handle_resident.insert(name.clone());
            self.gpu_handles.insert(name.clone(), Vec::new());
        }
        true
    }

    /// [`Self::copy_staging`], grown to hold `bytes` and reused across moves.
    fn row_staging(&mut self, dev: &crate::device::WgpuDevice, bytes: u64) -> &wgpu::Buffer {
        let staging = self
            .copy_staging
            .get_or_insert_with(|| create_row_staging(dev, bytes));
        if staging.size() < bytes {
            *staging = create_row_staging(dev, bytes);
        }
        staging
    }

    /// Fold each registered feed's row into its handle device-side, at the ring's slot when the feed
    /// has one.
    fn kv_feed(
        &mut self,
        src_row: usize,
        src_seq_cap: usize,
        dst_rows: &[usize],
        dst_seq_cap: usize,
        row_elems: usize,
        whole_dst: Option<usize>,
    ) -> bool {
        let Some(dev) = crate::device::wgpu_device() else {
            return false;
        };
        if self.kv_row_feeds.is_empty() || row_elems == 0 || dst_rows.is_empty() {
            return false;
        }
        struct Move {
            src_off: usize,
            dst_off: usize,
            bytes: usize,
            no_op: bool,
        }
        let mut moves: Vec<Move> = Vec::with_capacity(self.kv_row_feeds.len() * dst_rows.len());
        for (name, feed) in &self.kv_row_feeds {
            let Some(&out_id) = self.graph.outputs.get(feed.output) else {
                return false;
            };
            let Some(&in_id) = self.input_offsets.get(name.as_str()) else {
                return false;
            };
            let held = self.gpu_handle_resident.contains(name)
                || self.gpu_handles.get(name).is_some_and(|m| !m.is_empty());
            if !held {
                return false;
            }
            // A feed moves bytes, so the row it copies and the row it lands on have to be the same
            // width — the graph's own shape rule keeps a plane and its row one dtype.
            if self.arena.elem_bytes(out_id) != self.arena.elem_bytes(in_id) {
                return false;
            }
            // A row past what its node declares is refused rather than copied from or into whatever the arena
            // holds beside the slots — the same rule the reads use, so a row the feed copies is a row they
            // answer.
            for (b, &dst_first) in dst_rows.iter().enumerate() {
                let dst = match feed.ring {
                    Some(ring) => dst_first % ring.get(),
                    None => whole_dst.unwrap_or(dst_first),
                };
                let (src_at, dst_at) = (b * src_seq_cap + src_row, b * dst_seq_cap + dst);
                let (Some((src_off, src_bytes)), Some((dst_off, _))) = (
                    self.arena_row_range(out_id, src_at, row_elems),
                    self.arena_row_range(in_id, dst_at, row_elems),
                ) else {
                    return false;
                };
                moves.push(Move {
                    src_off,
                    dst_off,
                    bytes: src_bytes,
                    no_op: in_id == out_id && src_at == dst_at,
                });
            }
        }
        let batch: Vec<(usize, usize, usize)> = moves
            .iter()
            .filter(|m| !m.no_op)
            .map(|m| (m.src_off, m.dst_off, m.bytes))
            .collect();
        self.commit_copies(dev, &batch);
        for name in self.kv_row_feeds.keys() {
            self.gpu_handle_resident.insert(name.clone());
            self.gpu_handles.insert(name.clone(), Vec::new());
        }
        true
    }

    /// Stage `batch` through the row staging buffer and issue it as one device-side copy pass.
    fn commit_copies(&mut self, dev: &crate::device::WgpuDevice, batch: &[(usize, usize, usize)]) {
        if let Some(bytes) = batch.iter().map(|m| m.2).max() {
            let staging = self.row_staging(dev, bytes as u64).clone();
            self.arena
                .copy_within_device_batch(&dev.device, &dev.queue, &staging, batch);
        }
    }

    pub fn step_kind_counts(&self) -> std::collections::BTreeMap<&'static str, usize> {
        let mut m = std::collections::BTreeMap::new();
        for s in &self.schedule {
            *m.entry(crate::backend::step::step_name(s)).or_insert(0) += 1;
        }
        m
    }

    /// `(steps marked static-once, skip armed)` — diagnostics for the weight-pack skip. A
    /// `Concat`/`Expand`/`Cast` over `Param`s (the fused QKV and gate+up packs the matmul-fusion passes
    /// build) is invariant across `run()`s, so lowering marks its steps and later runs skip them.
    pub fn static_once_report(&self) -> (usize, bool) {
        (self.static_once_steps.len(), self.static_once_done)
    }

    /// Arm the static-weight-pack skip: the schedule has run, so every pack has been materialised and
    /// later runs may skip re-computing it. Two of the five did this inline and three did not, so
    /// whether the optimisation engaged depended on which readback path the graph happened to take — a
    /// graph with small outputs returns via the "tiny" path and never armed, silently rebuilding its
    /// constant weight packs on every run.
    fn next_live_step(&self, mut i: usize) -> usize {
        while i < self.schedule.len()
            && self.static_once_done
            && self.static_once_steps.contains(&i)
            && step_runs_on_host(&self.schedule[i])
        {
            i += 1;
        }
        i
    }

    fn arm_static_once(&mut self) {
        crate::step_profile::end_run();
        if !mahbot_rlx_compile::memory::static_weight_pack_skip_enabled() {
            return;
        }
        if !self.static_once_done && !self.static_once_steps.is_empty() {
            self.static_once_done = true;
        }
    }

    pub fn run(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        self.run_read_outputs(inputs, None)
    }

    pub fn run_read_outputs(
        &mut self,
        inputs: &[(&str, &[f32])],
        read_indices: Option<&[usize]>,
    ) -> Vec<Vec<f32>> {
        if mahbot_rlx_ir::env::flag("RLX_WGPU_SNAPSHOT") && !self.in_snapshot {
            self.snapshot_nodes(inputs);
        }
        self.pending_read_indices = read_indices.map(|s| s.to_vec());
        let outs = self.run_inner(inputs);
        self.pending_read_indices = None;
        outs
    }

    fn snapshot_nodes(&mut self, inputs: &[(&str, &[f32])]) {
        let Some(dev) = crate::device::wgpu_device() else {
            return;
        };
        let total = self.schedule.len();
        let from = mahbot_rlx_ir::env::parse_or::<usize>("RLX_WGPU_SNAPSHOT_FROM", 0).max(1);
        let to = mahbot_rlx_ir::env::parse_or::<usize>("RLX_WGPU_SNAPSHOT_TO", total).min(total);
        if from > 1 || to < total {
            eprintln!(
                "[wgpu-snapshot] replaying steps {from}..={to} of {total} \
                 (window set by RLX_WGPU_SNAPSHOT_FROM/_TO)"
            );
        } else {
            eprintln!(
                "[wgpu-snapshot] replaying {total} steps, reading each node as it is produced"
            );
        }
        self.in_snapshot = true;
        for k in from..=to {
            self.snapshot_stop = Some(k);
            self.dispatch_only = true;
            let _ = self.run_inner(inputs);
            self.dispatch_only = false;
            let Some(&node) = self.step_nodes.get(k - 1) else {
                continue;
            };
            if !self.arena.has(node) {
                continue;
            }
            let data = self.read_f32(&dev.device, &dev.queue, node);
            let max = data.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let nz = data.iter().filter(|&&v| v != 0.0).count();
            // For a `[1, N, D]` activation, report the final row on its own. A fault confined to the last
            // token — TinyMyo's shape — shows up as this ratio departing from the rest of the tensor, which
            // needs no reference run and no cross-backend node-id alignment (node ids do not correspond across
            // backends, since each fuses differently).
            let dims: Vec<usize> = self
                .graph
                .node(node)
                .shape
                .dims()
                .iter()
                .map(|d| d.unwrap_static())
                .collect();
            let row = dims.last().copied().unwrap_or(data.len()).max(1);
            let sum: f64 = data.iter().map(|&v| v as f64).sum();
            let tail_row = data
                .len()
                .checked_sub(row)
                .map(|o| data[o..].iter().fold(0.0f32, |m, &v| m.max(v.abs())))
                .unwrap_or(max);
            let tabs: f64 = data
                .len()
                .checked_sub(row)
                .map(|o| data[o..].iter().map(|&v| v.abs() as f64).sum())
                .unwrap_or(0.0);
            if mahbot_rlx_ir::env::parse_or::<usize>("RLX_WGPU_ROW_TABS", usize::MAX) == k - 1 {
                for (r, chunk) in data.chunks(row).enumerate() {
                    let t: f64 = chunk.iter().map(|&v| v.abs() as f64).sum();
                    eprintln!("  rowtabs step={} row={r} tabs={t:.6}", k - 1);
                }
            }
            let tail = if dims.len() == 3
                && dims[0] == 1
                && dims[1] > 1
                && data.len() == dims[1] * dims[2]
            {
                let d = dims[2];
                let last = &data[data.len() - d..];
                let rest = &data[..data.len() - d];
                let lm = last.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let rm = rest.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-12);
                Some(format!("  tail_max={lm:.6} tail/rest={:.4}", lm / rm))
            } else {
                None
            };
            let watch = mahbot_rlx_ir::env::var("RLX_WGPU_SNAPSHOT_WATCH")
                .and_then(|v| v.parse::<u32>().ok())
                .map(mahbot_rlx_ir::NodeId)
                .filter(|w| self.arena.has(*w));
            let watched = watch.map(|w| {
                let d = self.read_f32(&dev.device, &dev.queue, w);
                let mx = d.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let n = d.iter().filter(|&&v| v != 0.0).count();
                format!("   watch[{}] max={mx:.6} nz={n}/{}", w.0, d.len())
            });
            eprintln!(
                "  step {:>3} node {:>4} {:<34} max={max:.6} tail={tail_row:.6} sum={sum:.6} tabs={tabs:.6} nonzero={nz}/{}{}",
                k - 1,
                node.0,
                format!("{:?}", self.graph.node(node).op.kind()),
                data.len(),
                watched.unwrap_or_default()
            );
            if let Some(t) = tail {
                eprintln!("{t}");
            }
        }
        self.snapshot_stop = None;
        self.in_snapshot = false;
    }

    /// True when the compiled schedule contains host-executed ops (GGUF dequant, LSTM/GRU, FFT-host,
    /// …). Read off the plan-time classification, deliberately: it stays pessimistic, and stays
    /// correct, because the host arms remain reachable in the run-time route ladder — a packed multiply
    /// and a buffer copy whose route answers `Device` are joined by a run-time decision, and either
    /// runs on the host whenever its own ladder answer is not device-only.
    pub fn requires_host_execution(&self) -> bool {
        self.schedule
            .iter()
            .any(|s| super::step_runs_on_host(s) || super::step_is_tail_host(s))
    }

    fn buffer_copy_is_gpu_only(&self, step: &Step) -> bool {
        let Some((src_byte_off, dst_byte_off, nbytes)) = step.copy_geometry().map(|c| c.extent())
        else {
            return false;
        };
        // The weight and two-window routes answer for a contiguous copy only; a row move's device
        // route is the single window over its extent.
        if !matches!(step, Step::BufferCopyRows { .. })
            && (weight_to_act_copy(src_byte_off, dst_byte_off)
                || buffer_copy_two_windows(&self.arena, src_byte_off, dst_byte_off, nbytes)
                    .is_some())
        {
            return true;
        }
        crate::device::wgpu_device().is_some_and(|dev| {
            buffer_copy_gpu_window(
                &self.arena,
                src_byte_off,
                dst_byte_off,
                nbytes,
                dev.device.limits().max_storage_buffer_binding_size,
            )
            .is_some()
        })
    }

    /// True when the schedule holds a step whose host arm reads the arena back to the CPU — a host
    /// op, or a copy no route can bind. The row move's host arm is one batched device copy and does
    /// not count.
    pub fn blocks_on_host(&self) -> bool {
        if mahbot_rlx_ir::env::flag("RLX_WGPU_STRIPE_VERBOSE") {
            for s in &self.schedule {
                if let Some((src_byte_off, dst_byte_off, bytes)) =
                    s.copy_geometry().map(|c| c.extent())
                    && !self.buffer_copy_is_gpu_only(s)
                {
                    eprintln!(
                        "[mahbot-rlx-wgpu] host {} {src_byte_off:#x} -> {dst_byte_off:#x} ({bytes} B), sharded {} shard {}",
                        step_name(s),
                        self.arena.is_sharded(),
                        self.arena.shard_size
                    );
                }
            }
        }
        self.schedule.iter().any(|s| {
            (super::step_runs_on_host(s)
                && !gguf_step_is_gpu_only(s, self.active_extent, self.dequant_slab)
                && !self.buffer_copy_is_gpu_only(s)
                && !matches!(s, Step::BufferCopyRows { .. }))
                || super::step_is_tail_host(s)
        })
    }

    pub fn host_plan(&self) -> super::HostPlan {
        super::host_plan(&self.schedule)
    }

    pub fn host_summary(&self) -> Option<String> {
        let plan = self.host_plan();
        (!plan.is_empty()).then(|| plan.summary())
    }

    pub(crate) fn run_tail_host_audio_ops(&self, dev: &crate::device::WgpuDevice) {
        if !self.schedule.iter().any(step_is_tail_host) {
            return;
        }
        for step in &self.schedule {
            if !step_is_tail_host(step) {
                continue;
            }
            match step {
                Step::WelchPeaksHost {
                    spec_byte_off,
                    dst_byte_off,
                    welch_batch,
                    n_fft,
                    n_segments,
                    k,
                } => {
                    crate::welch_peaks_host::run_welch_peaks(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *spec_byte_off as usize,
                        *dst_byte_off as usize,
                        *welch_batch as usize,
                        *n_fft as usize,
                        *n_segments as usize,
                        *k as usize,
                    );
                }
                Step::LogMelHost {
                    spec_byte_off,
                    filt_byte_off,
                    dst_byte_off,
                    outer,
                    n_fft,
                    n_bins,
                    n_mels,
                } => {
                    crate::log_mel_host::run_log_mel(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *spec_byte_off as usize,
                        *filt_byte_off as usize,
                        *dst_byte_off as usize,
                        *outer as usize,
                        *n_fft as usize,
                        *n_bins as usize,
                        *n_mels as usize,
                    );
                }
                _ => {}
            }
        }
    }

    pub(crate) fn run_inner(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        let mut report = RunReport::start(self.in_snapshot);
        if self.unresolved.is_some() {
            report.open(Phase::Compile, 0, &self.schedule);
            self.lazy_compile_for_inputs(inputs);
        }
        let _upload = crate::buffer::RunGuard::enter();
        report.open(Phase::Stage, 0, &self.schedule);
        let dev = wgpu_device().expect("mahbot-rlx-wgpu: device gone");
        self.stage_gpu_handle_inputs(dev, inputs);
        let _ = mahbot_rlx_ir::env::flag("RLX_WGPU_FORCE_INPUT_UPLOAD");
        for &(name, data) in inputs {
            if let Some(&id) = self.input_offsets.get(name)
                && self.arena.has(id)
            {
                self.arena.write_f32(&dev.queue, id, data);
            }
        }
        for &(act_id, act, ref src_name) in &self.coop_f16_host_activations {
            let src =
                host_tensor_f32(src_name, inputs, &self.stashed_params).unwrap_or_else(|| {
                    panic!("mahbot-rlx-wgpu CoopF16Vk host activation: missing tensor {src_name:?}")
                });
            let mirrored = apply_activation_host(act, src);
            self.arena.write_f32(&dev.queue, act_id, &mirrored);
        }
        if !self.coop_f16_host_activations.is_empty() {
            let flush = dev
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("mahbot-rlx-wgpu host mirror flush"),
                });
            crate::backend::note_device_submit();
            dev.queue.submit(std::iter::once(flush.finish()));
            crate::backend::note_device_wait();
            let _ = dev.device.poll(wgpu::PollType::wait_indefinitely());
        }

        let active = self.active_extent_in_effect();
        if mahbot_rlx_ir::env::flag("RLX_WGPU_ACTIVE_TRACE")
            && self.active_extent.is_some()
            && active.is_none()
        {
            let bad: Vec<_> = self
                .schedule
                .iter()
                .filter(|s| !s.safe_for_active_extent())
                .map(step_name)
                .collect();
            eprintln!(
                "[wgpu-active] extent={:?} DISABLED by unsafe steps: {bad:?}",
                self.active_extent
            );
        }
        let online = attention_route::decode_online();
        let scale = |full: u32| -> u32 {
            match active {
                Some((a, u)) if u > 0 => {
                    let f = full as usize;
                    (f * a).div_ceil(u).min(f) as u32
                }
                _ => full,
            }
        };

        let need_uniform_writes = self.uniforms_active_extent != Some(active);
        if need_uniform_writes {
            let mut gpu_ui = 0usize;
            for (step_i, step) in self.schedule.iter().enumerate() {
                if step_runs_on_host(step) {
                    continue;
                }
                if self.static_once_done && self.static_once_steps.contains(&step_i) {
                    if step_owns_slot(step) {
                        gpu_ui += 1;
                    }
                    continue;
                }
                if mahbot_rlx_ir::env::var("RLX_DBG_STEP").is_some() {
                    let usz = self.uniforms.get(gpu_ui).map(|u| u.size()).unwrap_or(0);
                    eprintln!("[wgpu-uni gpu_ui={gpu_ui} ubuf={usz}B] {}", step_name(step));
                }
                report.note_step(step);
                match step {
                    // Mode 0's uniform is written where the step is built — its f16 window is only
                    // known there. The in-arena modes carry everything in their own params.
                    Step::CastF32ToF16 { params } if params.mode != 0 => {
                        dev.queue.write_buffer(
                            &self.uniforms[gpu_ui],
                            0,
                            bytemuck::bytes_of(params),
                        );
                    }
                    Step::CastF32ToF16 { .. } => {}
                    Step::KvPack { params, .. } => {
                        dev.queue.write_buffer(
                            &self.uniforms[gpu_ui],
                            0,
                            bytemuck::bytes_of(params),
                        );
                    }
                    Step::KvUnpack { params, .. } => {
                        dev.queue.write_buffer(
                            &self.uniforms[gpu_ui],
                            0,
                            bytemuck::bytes_of(params),
                        );
                    }
                    Step::IndexingNd { params, .. } => {
                        dev.queue.write_buffer(
                            &self.uniforms[gpu_ui],
                            0,
                            bytemuck::bytes_of(params),
                        );
                    }
                    Step::ScaledLowp { params, .. } => {
                        dev.queue.write_buffer(
                            &self.uniforms[gpu_ui],
                            0,
                            bytemuck::bytes_of(params),
                        );
                    }
                    Step::QuantI8 { params, .. } => {
                        dev.queue.write_buffer(
                            &self.uniforms[gpu_ui],
                            0,
                            bytemuck::bytes_of(params),
                        );
                    }
                    Step::BatchNormInference { params, .. } => {
                        dev.queue.write_buffer(
                            &self.uniforms[gpu_ui],
                            0,
                            bytemuck::bytes_of(params),
                        );
                    }
                    Step::Matmul {
                        m,
                        k,
                        n,
                        n_geometry,
                        a_off_f32,
                        b_off_f32,
                        c_off_f32,
                        batch,
                        a_batch_stride,
                        b_batch_stride,
                        c_batch_stride,
                        has_bias,
                        bias_off_f32,
                        act_id,
                        ..
                    } => {
                        // PLAN L1 (safe at any batch — c_batch_stride is pre-baked at compile time at FULL m, so scaling
                        // params.m only changes per-thread bound checks).
                        let m_scaled = scale(*m);
                        let p = MatmulParams {
                            m: m_scaled,
                            k: *k,
                            n: *n,
                            a_off: *a_off_f32,
                            b_off: *b_off_f32,
                            c_off: *c_off_f32,
                            batch: *batch,
                            a_batch_stride: *a_batch_stride,
                            b_batch_stride: *b_batch_stride,
                            c_batch_stride: *c_batch_stride,
                            has_bias: *has_bias,
                            bias_off: *bias_off_f32,
                            act_id: *act_id,
                            _pad0: self.coop_f16_vk_a_off.get(&step_i).copied().unwrap_or(0),
                            // C's row stride: the whole column extent when this step is one chunk of a convolution GEMM
                            // route's, else `n` itself.
                            c_ld: geometry_extent(*n, *n_geometry),
                            _pad2: 0,
                        };
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Binary { params } | Step::Compare { params } => {
                        let mut p = *params;
                        p.n = scale(p.n);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::SnakeBeta { params } => {
                        let mut p = *params;
                        p.outer = scale(p.outer);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Unary { params, .. } => {
                        let mut p = *params;
                        p.n = scale(p.n);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Where { params } => {
                        let mut p = *params;
                        p.n = scale(p.n);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Fma { params } => {
                        let mut p = *params;
                        p.n = scale(p.n);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Reduce { params } => {
                        let mut p = *params;
                        p.outer = scale(p.outer);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Softmax { params } => {
                        let mut p = *params;
                        p.outer = scale(p.outer);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::AttentionMask { params } => {
                        dev.queue.write_buffer(
                            &self.uniforms[gpu_ui],
                            0,
                            bytemuck::bytes_of(params),
                        );
                    }
                    Step::LayerNorm { params } => {
                        let mut p = *params;
                        p.outer = scale(p.outer);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::GroupNorm { params } => {
                        dev.queue.write_buffer(
                            &self.uniforms[gpu_ui],
                            0,
                            bytemuck::bytes_of(params),
                        );
                    }
                    Step::LayerNorm2d { params } => {
                        // Same as GroupNorm: NCHW geometry is fixed and the step is never scaled, so the params go out
                        // verbatim.
                        dev.queue.write_buffer(
                            &self.uniforms[gpu_ui],
                            0,
                            bytemuck::bytes_of(params),
                        );
                    }
                    Step::FusedSwiGLU { params } => {
                        let mut p = *params;
                        p.outer = scale(p.outer);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Cumsum { params } => {
                        let mut p = *params;
                        p.outer = scale(p.outer);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::CumScan { params } => {
                        let mut p = *params;
                        p.outer = scale(p.outer);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Copy { params } => {
                        let mut p = *params;
                        p.n = scale(p.n);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Cast { params } => {
                        let mut p = *params;
                        p.n = scale(p.n);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::ComplexCast { params } => {
                        let mut p = *params;
                        p.n = scale(p.n);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::BinaryC64 { params } => {
                        let mut p = *params;
                        p.n = scale(p.n);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::ComplexNormSq { params } | Step::ConjugateC64 { params } => {
                        let mut p = *params;
                        p.n = scale(p.n);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::FftButterflyStage { params } => {
                        let mut p = *params;
                        p.batch = scale(p.batch);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::BufferCopy { .. } | Step::BufferCopyRows { .. } => {}
                    Step::ElementwiseRegion { params } => {
                        let mut p = *params;
                        p.len = scale(p.len);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::BatchElementwiseRegion { params } => {
                        let mut p = *params;
                        p.slice_len = scale(p.slice_len);
                        p.num_batch = scale(p.num_batch);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Transpose { params, .. } => {
                        let mut p = *params;
                        if p.bucket_outermost == 1 && p.out_dim_0 > 0 {
                            let scaled_d0 = scale(p.out_dim_0);
                            let inner = p.out_total / p.out_dim_0;
                            p.out_total = scaled_d0 * inner;
                        }
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Narrow { params } => {
                        let mut p = *params;
                        p.total = scale(p.total);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Concat { params } => {
                        let mut p = *params;
                        p.total = scale(p.total);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::ConcatMany { params } => {
                        dev.queue.write_buffer(
                            &self.uniforms[gpu_ui],
                            0,
                            bytemuck::bytes_of(params),
                        );
                    }
                    Step::Gather { params } => {
                        let mut p = *params;
                        p.n_out = scale(p.n_out);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::GatherAxis { params } => {
                        let mut p = *params;
                        p.total = scale(p.outer) * p.num_idx * p.trailing;
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::GatherPacked { params } => {
                        let mut p = *params;
                        p.n_idx = scale(p.n_idx);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Attention { params, .. } => {
                        // PLAN L1: scale seq_q + seq_k. Stride fields (seq_q_stride / seq_k_stride) stay at the
                        // compile-time full extent, so per-(batch, head) offset math in the WGSL stays correct.
                        let mut p = *params;
                        p.seq_q = scale(p.seq_q);
                        p.seq_k = scale(p.seq_k);
                        p.splits = attention_decode_key_splits(
                            p.seq_q,
                            p.seq_k,
                            p.batch.saturating_mul(p.heads),
                            p.head_dim,
                            p.v_head_dim,
                        );
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Rope { params } => {
                        // PLAN L1: scale `seq` and `n_total` proportionally. `seq_stride` and `batch` stay at compile-time
                        // values; the WGSL kernel uses them for buffer offsets while `seq` / `n_total` are loop bounds.
                        let mut p = *params;
                        let s_active = scale(p.seq);
                        p.seq = s_active;
                        p.n_total = p.batch * s_active * p.last_dim;
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::NarrowSplit { params } => {
                        // The row width is the step's whole extent and the active extent never shrinks it: written as
                        // planned.
                        dev.queue.write_buffer(
                            &self.uniforms[gpu_ui],
                            0,
                            bytemuck::bytes_of(params),
                        );
                    }
                    Step::NormRope { params } => {
                        let mut p = *params;
                        p.seq = scale(p.seq);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Expand { params, .. } => {
                        let mut p = *params;
                        if p.bucket_outermost == 1 && p.out_dim_0 > 0 {
                            let scaled_d0 = scale(p.out_dim_0);
                            let inner = p.out_total / p.out_dim_0;
                            p.out_total = scaled_d0 * inner;
                        }
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Reverse { params, .. } => {
                        let mut p = *params;
                        if p.scale_leading == 1 && p.dim_0 > 0 {
                            let scaled_d0 = scale(p.dim_0);
                            let inner = p.total / p.dim_0;
                            p.total = scaled_d0 * inner;
                        }
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Argmax { params } => {
                        let mut p = *params;
                        p.outer = scale(p.outer);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Pool2d { params } => {
                        let mut p = *params;
                        p.n = scale(p.n);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::ResizeNearest2x { params } => {
                        let mut p = *params;
                        p.planes = scale(p.planes);
                        p.n_total = p.planes * 4 * p.h * p.w;
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::AxialRope2d { params } => {
                        let mut p = *params;
                        p.batch = scale(p.batch);
                        p.n_total = p.batch * p.seq * p.hidden;
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::RoundToFormat { params } => {
                        let mut p = *params;
                        p.n = scale(p.n);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::DoubleSingle { params } => {
                        dev.queue.write_buffer(
                            &self.uniforms[gpu_ui],
                            0,
                            bytemuck::bytes_of(params),
                        );
                    }
                    Step::Conv2d { params } | Step::Conv2dTiled { params } => {
                        let mut p = *params;
                        p.n = scale(p.n);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::FusedConvBiasAct { params } => {
                        let mut p = *params;
                        p.n = scale(p.n);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Pool1d { params } => {
                        let mut p = *params;
                        p.n = scale(p.n);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Pool3d { params } => {
                        let mut p = *params;
                        p.n = scale(p.n);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Conv1d { params } => {
                        let mut p = *params;
                        p.n = scale(p.n);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Conv3d { params } => {
                        let mut p = *params;
                        p.n = scale(p.n);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::ConvTranspose2d { params } | Step::ConvTranspose2dTiled { params } => {
                        let mut p = *params;
                        p.n = scale(p.n);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::ConvTranspose3d { params } => {
                        let mut p = *params;
                        p.n = scale(p.n);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::ScatterAdd { params } => {
                        let mut p = *params;
                        if p.op == 1 {
                            p.num_updates = scale(p.num_updates);
                        }
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::TopK { params } => {
                        let mut p = *params;
                        p.outer = scale(p.outer);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::WelchPeaksGpu { params } => {
                        let mut p = *params;
                        p.welch_batch = scale(p.welch_batch);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Frames { params } => {
                        let mut p = *params;
                        p.total = scale(p.total);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::GroupedMatmul { params } => {
                        let mut p = *params;
                        p.m = scale(p.m);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Sample { params } => {
                        let mut p = *params;
                        p.outer = scale(p.outer);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::SelectiveScan { params } => {
                        let mut p = *params;
                        p.seq = scale(p.seq);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Mamba2 { params } => {
                        let mut p = *params;
                        p.seq = scale(p.seq);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Gru { params } => {
                        let mut p = *params;
                        p.seq = scale(p.seq);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Rnn { params } => {
                        let mut p = *params;
                        p.seq = scale(p.seq);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::LstmGpu { params } => {
                        let mut p = *params;
                        p.seq = scale(p.seq);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::GatedDeltaNet {
                        params,
                        use_gpu: true,
                        ..
                    } => {
                        let mut p = *params;
                        p.seq = scale(p.seq);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::DequantMatmul { params } => {
                        let mut p = *params;
                        p.m = scale(p.m);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::DequantMatmulMlx { params } => {
                        let mut p = *params;
                        p.m = scale(p.m);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::Im2ColGpu { .. }
                    | Step::Conv1dImplicit { .. }
                    | Step::GatherSplit { .. }
                    | Step::DequantMatmulGguf { .. }
                    | Step::DequantMatmulInt8Host { .. }
                    | Step::DequantMatmulMlxHost { .. }
                    | Step::Conv2dHost { .. }
                    | Step::DequantGroupedMatmulGguf { .. }
                    | Step::DequantGroupedMatmulMlxHost { .. }
                    | Step::GatedDeltaNet { use_gpu: false, .. }
                    | Step::Lstm { .. }
                    | Step::ConvTranspose2dHost { .. }
                    | Step::ConvTranspose3dHost { .. }
                    | Step::GroupNormHost { .. }
                    | Step::LayerNorm2dHost { .. }
                    | Step::ResizeNearest2xHost { .. }
                    | Step::ReverseHost { .. }
                    | Step::ArgReduceHost { .. }
                    | Step::AxialRope2dHost { .. }
                    | Step::GruHost { .. }
                    | Step::RnnHost { .. }
                    | Step::CustomHost { .. }
                    | Step::FftHost { .. }
                    | Step::FftQHost { .. }
                    | Step::ScanHost { .. }
                    | Step::HostOp { .. }
                    | Step::CpuIndexing { .. }
                    | Step::ConcatHost { .. }
                    | Step::ConcatHostPieces { .. }
                    | Step::TransposeHost { .. }
                    | Step::NarrowHost { .. }
                    | Step::ExpandHost { .. }
                    | Step::Im2ColHost { .. }
                    | Step::RngNormalHost { .. }
                    | Step::RngUniformHost { .. }
                    | Step::WelchPeaksHost { .. }
                    | Step::LogMelHost { .. } => {}
                    Step::FusedResidualLn { params } => {
                        let mut p = *params;
                        p.outer = scale(p.outer);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::FusedResidualLnTee { params } => {
                        let mut p = *params;
                        p.outer = scale(p.outer);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::FusedResidualRmsNorm { params } => {
                        let mut p = *params;
                        p.outer = scale(p.outer);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::AdaLayerNorm { params } => {
                        let mut p = *params;
                        p.outer = scale(p.outer);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::GatedResidual { params } => {
                        let mut p = *params;
                        p.outer = scale(p.outer);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::MatmulQkv { params, kind: _ } => {
                        let mut p = *params;
                        p.m = scale(p.m);
                        dev.queue
                            .write_buffer(&self.uniforms[gpu_ui], 0, bytemuck::bytes_of(&p));
                    }
                    Step::MatmulStrided { params } => {
                        dev.queue.write_buffer(
                            &self.uniforms[gpu_ui],
                            0,
                            bytemuck::bytes_of(params),
                        );
                    }
                    Step::WgpuGpuKernel { .. } => {}
                }
                if step_owns_slot(step) {
                    gpu_ui += 1;
                }
            }
            if mahbot_rlx_ir::env::flag("RLX_WGPU_DBG_COUNTERS") {
                let host = self
                    .schedule
                    .iter()
                    .filter(|s| step_runs_on_host(s))
                    .count();
                let tail = self
                    .schedule
                    .iter()
                    .filter(|s| step_is_tail_host(s))
                    .count();
                eprintln!(
                    "[wgpu-counters] steps={} host={host} tail_host={tail} uniforms={} \
                     bind_groups={} final_gpu_ui={gpu_ui}",
                    self.schedule.len(),
                    self.uniforms.len(),
                    self.bind_groups.len(),
                );
            }
            self.uniforms_active_extent = Some(active);
        }

        let mm_k = matmul_kernel(&dev.device);
        let mm_gemv = matmul_gemv_kernel(&dev.device);
        let no_gemv = mahbot_rlx_ir::env::flag("RLX_WGPU_NO_GEMV");
        let mm_w_active = matmul_wide_active_kernel(&dev.device);
        let mm_f16w = matmul_f16w_kernel(&dev.device);
        let mm_bf16w = matmul_bf16w_kernel(&dev.device);
        let mm_f16c = matmul_f16_compute_kernel(&dev.device);
        let mm_coop = matmul_coop16_kernel(&dev.device);
        let mm_coop_f16acc = matmul_coop_f16_f32acc_kernel(&dev.device);
        let mm_coop_f32 = matmul_coop_f32_active_kernel(&dev.device);
        let mm_coop_f32_direct = matmul_coop_f32_direct_kernel(&dev.device);
        let mm_cast = cast_f32_to_f16_kernel(&dev.device);
        let bk = binary_kernel(&dev.device);
        let sbk = snake_beta_kernel(&dev.device);
        let uk = unary_kernel(&dev.device);
        let ck = compare_kernel(&dev.device);
        let wk = where_kernel(&dev.device);
        let fk = fma_kernel(&dev.device);
        let one_op_per_pass = mahbot_rlx_ir::env::flag("RLX_WGPU_ONE_OP_PER_PASS")
            || self.snapshot_stop.is_some()
            || crate::step_profile::active();
        crate::step_profile::begin_run();
        // Steps one batch encodes before submitting it and carrying on in a fresh encoder. Bit-exact by
        // construction - dispatch order, arena and barriers are unchanged, only the command buffers they
        // are recorded in - and a boundary can only *narrow* a batch between passes, which
        // `step_needs_pass_flush` never forbids.
        let encode_chunk_steps =
            match mahbot_rlx_ir::env::parse_or("RLX_WGPU_ENCODE_CHUNK", 64usize) {
                0 => usize::MAX,
                n => n,
            };
        let mut enc_steps = 0usize;
        let mut step_i = 0;
        let mut gpu_bi = 0usize;
        let mut host_cache = mahbot_rlx_gpu_host::HostTensorCache::new();
        // The batch's encoder. Never `Some` when the loop exits: the loop condition keeps iterating until
        // the carried encoder has been submitted, and every other `break` out of the loop happens after a
        // submission — the snapshot break below is the one that does not, and it cannot see a carried
        // encoder because the snapshot forces `one_op_per_pass`, which makes the join inert.
        let mut pending_enc: Option<wgpu::CommandEncoder> = None;
        let mut pass_dispatched = false;
        while step_i < self.schedule.len() || pending_enc.is_some() {
            if self.snapshot_stop.is_some_and(|stop| step_i >= stop) {
                break;
            }
            let starting_on_host = pending_enc.is_none()
                && step_i < self.schedule.len()
                && self.step_breaks_batch(step_i, &scale, one_op_per_pass, &host_cache, dev);
            if !starting_on_host {
                report.open(Phase::Encode, step_i, &self.schedule);
                // Deferred host writes must reach the device before any GPU step reads them. The end-of-host-step
                // flush below does this, but the hosted `BufferCopy` branch `continue`s past it — so a KV append
                // deferred its row, the next section encoded the layer's attention against the old cache, and the
                // row landed one host step too late (wrong decode on discrete NVIDIA, where every copy is hosted).
                if host_cache.has_deferred_writes() {
                    let mut a = crate::host_stage::WgpuArena {
                        arena: &self.arena,
                        device: &dev.device,
                        queue: &dev.queue,
                        size_bytes: 0,
                    };
                    host_cache.flush_to_device(&mut a);
                }
                let mut enc = match pending_enc.take() {
                    Some(enc) => enc,
                    None => {
                        if pass_dispatched {
                            clear_mirror(&mut host_cache, &self.arena, dev);
                        }
                        pass_dispatched = false;
                        enc_steps = 0;
                        dev.device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("mahbot-rlx-wgpu run"),
                            })
                    }
                };
                let pass_start = step_i;
                {
                    let mut pass = if crate::step_profile::active() {
                        enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("mahbot-rlx-wgpu compute pass"),
                            timestamp_writes: crate::step_profile::pass_writes(),
                        })
                    } else {
                        report.begin_pass(&mut enc)
                    };
                    while step_i < self.schedule.len() {
                        if step_is_tail_host(&self.schedule[step_i]) {
                            step_i += 1;
                            continue;
                        }
                        if self.static_once_done && self.static_once_steps.contains(&step_i) {
                            let step = &self.schedule[step_i];
                            if step_runs_on_host(step) {
                                step_i += 1;
                                continue;
                            }
                            gpu_bi += 1;
                            step_i += 1;
                            continue;
                        }
                        if self.step_breaks_batch(step_i, &scale, one_op_per_pass, &host_cache, dev)
                        {
                            break;
                        }
                        // Vulkan/DX12: end the pass after unary/cast so f32→f16 mirrors are visible to the next step. Only
                        // split once we've dispatched in *this* pass — otherwise the step that needs the flush would never
                        // run (infinite empty passes).
                        if pass_dispatched
                            && step_i > 0
                            && step_needs_pass_flush(
                                &self.schedule[step_i],
                                &self.schedule[step_i - 1],
                            )
                        {
                            break;
                        }
                        // NOTE: the match arms below skip a dispatch whose scaled extent is zero (`if m_s == 0 { …
                        // continue; }` and ~78 siblings). Such a skip must still consume this step's bind group and
                        // advance the cursor — the same idiom as the `static_once` skip above — because the only `step_i
                        // += 1` for a dispatched step is at the very bottom of this loop.
                        let step = &self.schedule[step_i];
                        let _perf =
                            mahbot_rlx_ir::perfetto::TraceSpan::new(step_name(step), "wgpu");
                        if mahbot_rlx_ir::env::var("RLX_DBG_STEP").is_some() {
                            eprintln!("[wgpu-step] {}", step_name(step));
                        }
                        match step {
                            Step::CastF32ToF16 { params } => {
                                // Mode 0 is the side-buffer mirror (`cast_f32_to_f16`); the in-arena
                                // modes read and write the one arena the bind group holds.
                                let kernel = if params.mode == 0 {
                                    mm_cast
                                } else {
                                    crate::kernels::cast_arena_half_kernel(&dev.device)
                                };
                                if let Some(cast_k) = kernel {
                                    pass.set_pipeline(&cast_k.pipeline);
                                    pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                    let n = if params.mode == 1 {
                                        params.len / 2
                                    } else {
                                        params.len
                                    };
                                    let (gx, gy, gz) = dispatch_dims(n, 64);
                                    pass.dispatch_workgroups(gx, gy, gz);
                                }
                            }
                            Step::KvPack { params, pack } => {
                                let kernel = crate::kernels::kv_pack_kernel(&dev.device, *pack);
                                pass.set_pipeline(&kernel.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) =
                                    dispatch_dims(params.total.saturating_mul(params.rows), 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::KvUnpack { params, pack } => {
                                let kernel = crate::kernels::kv_unpack_kernel(&dev.device, *pack);
                                pass.set_pipeline(&kernel.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(params.total, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Matmul {
                                m,
                                k,
                                n,
                                n_geometry,
                                batch,
                                b_off_f32,
                                b_is_param,
                                has_bias,
                                act_id,
                                compute_precision,
                                ..
                            } =>
                            // The dispatch branches below use a chain of `is_some() && …unwrap()` to pick a pipeline because
                            // each variant cares about a different Option<Pipeline>.
                            {
                                #[allow(clippy::unnecessary_unwrap)]
                                // Safe at any batch (see safe_for_active_extent comment); scale m, output rows past m_s per batch
                                // retain prior values via c_batch_stride. A schedule carrying the 1×1 pointwise-conv GEMM never
                                // gets an active extent, so `scale` is the identity there.
                                let m_s = scale(*m);
                                // A conv GEMM route dispatches one chunk of its columns per step, and a chunk must not move the
                                // conv onto another kernel (or tuning bucket) than its whole extent takes.
                                let n_geom = geometry_extent(*n, *n_geometry);
                                if m_s == 0 {
                                    gpu_bi += 1;
                                    step_i += 1;
                                    continue;
                                }
                                // Resolved here so the arm is taken exactly when the dispatch has something to run: this is the
                                // resolution `derive_matmul_compute` admitted through, on the same `n`, so a refused variant
                                // leaves the cooperative arms and the next arm below that admits the step answers it, instead of
                                // the step reading B outside the bind window.
                                let coop_f16_vk = match *compute_precision {
                                    MatmulCompute::CoopF16Vk => {
                                        matmul_coop_f16_vulkan_active_kernel(&dev.device, n_geom)
                                    }
                                    _ => None,
                                };
                                let coop_f16_wide = coop_f16_vk.is_some()
                                    && crate::coop_f16_vk::use_wide_matmul(
                                        *b_off_f32,
                                        n_geom,
                                        &self.coop_f16_b_param,
                                        &self.coop_f16_vk_wide_b,
                                    );
                                pass.set_bind_group(
                                    0,
                                    coop_f16_vk_bind_group(self, step_i, gpu_bi, coop_f16_wide),
                                    &[],
                                );
                                // Kernel selection priority: 1. compute_precision == F16 + b_is_param + SHADER_F16 →
                                // matmul_f16_compute (f16 multiply, f32 acc — 2× ALU on Apple) 2. legacy RLX_WGPU_F16_WEIGHTS
                                // opt-in → matmul_f16w (storage-only f16; experimental, currently regresses on Apple) 3. wide-N
                                // (m≥32, n≥64) → matmul_wide 4. otherwise → matmul (small/skinny)
                                let f16w_opt_in = mahbot_rlx_ir::env::flag("RLX_WGPU_F16_WEIGHTS");
                                if *b_is_param && *compute_precision == MatmulCompute::Bf16Packed {
                                    crate::backend::bf16_packed_dispatch_inc();
                                    pass.set_pipeline(&mm_bf16w.pipeline);
                                    pass.dispatch_workgroups(
                                        n.div_ceil(32),
                                        m_s.div_ceil(32),
                                        *batch,
                                    );
                                } else if let Some(f16acc) = mm_coop_f16acc.as_ref()
                                    && (*compute_precision == MatmulCompute::CoopF16F32Acc
                                        || *compute_precision
                                            == MatmulCompute::CoopF16F32AccScratch)
                                    && (*b_is_param
                                        || *compute_precision
                                            == MatmulCompute::CoopF16F32AccScratch)
                                {
                                    // f16 operands, f32 cooperative accumulator, 64×64 output tile per 64-thread workgroup (two
                                    // 32-wide subgroups over 64×32 halves, A staged through a ping-pong workgroup buffer, B read as
                                    // f16). The admission is `coop_f16_f32acc_admits`: m % 64, n % 64 and k % 32, because a
                                    // cooperative store cannot be masked and a partial K stage has no bounds test.
                                    pass.set_pipeline(&f16acc.pipeline);
                                    let (gx, gy) = crate::kernels::coop_f16_f32acc_grid(m_s, *n);
                                    crate::backend::coop_f16_f32acc_dispatch_inc();
                                    pass.dispatch_workgroups(gx, gy, *batch);
                                } else if let Some(coop) = mm_coop.as_ref()
                                    && *b_is_param
                                    && *compute_precision == MatmulCompute::Coop16
                                {
                                    pass.set_pipeline(&coop.pipeline);
                                    pass.dispatch_workgroups(
                                        n.div_ceil(32),
                                        m_s.div_ceil(32),
                                        *batch,
                                    );
                                } else if let Some(coop_vk) = coop_f16_vk {
                                    if coop_f16_wide {
                                        dispatch_wide_f32_matmul(
                                            &mut pass,
                                            mm_w_active,
                                            mm_k,
                                            m_s,
                                            *n,
                                            *batch,
                                        );
                                    } else if let Some(k32) = (m_s.is_multiple_of(32)
                                        && n.is_multiple_of(32)
                                        && crate::kernels::coop_f16_vk_use_f32acc(&dev.device))
                                    .then(crate::coop_probe::f16_vk_32_kernel)
                                    .flatten()
                                    {
                                        pass.set_pipeline(&k32.pipeline);
                                        pass.dispatch_workgroups(m_s / 32, n / 32, *batch);
                                    } else {
                                        pass.set_pipeline(&coop_vk.pipeline);
                                        pass.dispatch_workgroups(
                                            m_s.div_ceil(16),
                                            n.div_ceil(16),
                                            *batch,
                                        );
                                    }
                                } else if let Some(coop_f32) = mm_coop_f32.as_ref()
                                    && *compute_precision == MatmulCompute::CoopF32
                                {
                                    coop_f32_dispatch_inc();
                                    let used_direct = coop_f32_direct_admitted(
                                        *has_bias,
                                        *act_id,
                                        m_s,
                                        *k,
                                        n_geom,
                                        *b_is_param,
                                    ) && mm_coop_f32_direct.is_some();
                                    if used_direct {
                                        crate::backend::coop_f32_direct_dispatch_inc();
                                    }
                                    let kernel = if used_direct {
                                        mm_coop_f32_direct.as_ref().unwrap()
                                    } else {
                                        coop_f32
                                    };
                                    pass.set_pipeline(&kernel.pipeline);
                                    let (gx, gy) = coop_f32_grid(m_s, *n);
                                    pass.dispatch_workgroups(gx, gy, *batch);
                                } else if let Some(f16c) = mm_f16c.as_ref()
                                    && *b_is_param
                                    && *compute_precision == MatmulCompute::F16
                                {
                                    pass.set_pipeline(&f16c.pipeline);
                                    pass.dispatch_workgroups(
                                        n.div_ceil(32),
                                        m_s.div_ceil(32),
                                        *batch,
                                    );
                                } else if let Some(f16w) = mm_f16w.as_ref()
                                    && *b_is_param
                                    && f16w_opt_in
                                {
                                    pass.set_pipeline(&f16w.pipeline);
                                    pass.dispatch_workgroups(
                                        n.div_ceil(32),
                                        m_s.div_ceil(32),
                                        *batch,
                                    );
                                } else if m_s <= 4 && !no_gemv {
                                    let cols = crate::kernels::gemv_cols_for(n_geom);
                                    let k = if cols == 32 {
                                        mm_gemv
                                    } else {
                                        crate::kernels::matmul_gemv_kernel_cols(&dev.device, cols)
                                    };
                                    pass.set_pipeline(&k.pipeline);
                                    pass.dispatch_workgroups(n.div_ceil(cols), 1, *batch);
                                } else if m_s >= 32 && n_geom >= 64 {
                                    // Wide path: whole row tiles, then one remainder tile for the rows the tile grid would otherwise
                                    // round up — so a 96-row node computes 96 rows, not 128.
                                    let grid = crate::kernels::wide_grid(
                                        crate::kernels::wide_variant(),
                                        m_s,
                                        *n,
                                    );
                                    pass.set_pipeline(&mm_w_active.pipeline);
                                    pass.dispatch_workgroups(grid.gx, grid.full, *batch);
                                    if grid.tail > 0
                                        && let Some(tail) =
                                            crate::kernels::matmul_wide_tail_kernel(&dev.device)
                                    {
                                        pass.set_pipeline(&tail.pipeline);
                                        pass.dispatch_workgroups(grid.gx, grid.tail, *batch);
                                    }
                                } else {
                                    pass.set_pipeline(&mm_k.pipeline);
                                    pass.dispatch_workgroups(
                                        n.div_ceil(32),
                                        m_s.div_ceil(32),
                                        *batch,
                                    );
                                }
                            }
                            Step::MatmulStrided { params } => {
                                let sk =
                                    crate::kernels::matmul_coop_f32_strided_kernel(&dev.device)
                                        .expect("matmul_coop_f32_strided needs cooperative matrix");
                                pass.set_pipeline(&sk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                pass.dispatch_workgroups(
                                    params.n.div_ceil(32),
                                    params.m.div_ceil(32),
                                    params.batch,
                                );
                            }
                            Step::Binary { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                pass.set_pipeline(&bk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(n_s, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::SnakeBeta { params } => {
                                let outer_s = scale(params.outer);
                                if outer_s == 0 || params.inner == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                pass.set_pipeline(&sbk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                pass.dispatch_workgroups(
                                    params.inner.div_ceil(crate::kernels::SNAKE_BETA_WG),
                                    outer_s,
                                    1,
                                );
                            }
                            Step::Compare { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                pass.set_pipeline(&ck.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(n_s, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Unary { params, f16_mirror } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                if *f16_mirror {
                                    if let Some(uk_f16) = unary_f16_mirror_kernel(&dev.device) {
                                        pass.set_pipeline(&uk_f16.pipeline);
                                    } else {
                                        pass.set_pipeline(&uk.pipeline);
                                    }
                                } else {
                                    pass.set_pipeline(&uk.pipeline);
                                }
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(n_s, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Where { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                pass.set_pipeline(&wk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(n_s, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Fma { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                pass.set_pipeline(&fk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(n_s, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Reduce { params } => {
                                let outer_s = scale(params.outer);
                                if outer_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let rk = reduce_kernel(&dev.device);
                                pass.set_pipeline(&rk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let total_out = outer_s.saturating_mul(params.inner);
                                if params.reduce_dim <= 64 {
                                    let (gx, gy, gz) = dispatch_dims(total_out, 64);
                                    pass.dispatch_workgroups(gx, gy, gz);
                                } else {
                                    let (gx, gy, gz) = workgroup_grid(total_out);
                                    pass.dispatch_workgroups(gx, gy, gz);
                                }
                            }
                            Step::Softmax { params } => {
                                let outer_s = scale(params.outer);
                                if outer_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let sk = softmax_kernel(&dev.device);
                                pass.set_pipeline(&sk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(outer_s.saturating_mul(64), 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::AttentionMask { params } => {
                                // Not active-extent scaled (the step vetoes that mode for the whole graph), so the rows are the
                                // planned ones — and a step reaching here is one the route took, which its own floor keeps
                                // non-empty.
                                let ak = attention_mask_kernel(&dev.device);
                                pass.set_pipeline(&ak.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) =
                                    dispatch_dims(params.rows.saturating_mul(64), 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                                note_attention_decomposed_route();
                            }
                            Step::LayerNorm { params } => {
                                let outer_s = scale(params.outer);
                                if outer_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let vec4 = params.vec4 != 0;
                                if vec4 {
                                    note_norm_vec4();
                                }
                                let lanes = if vec4 { NORM_VEC4_LANES } else { 64 };
                                let lk = if vec4 {
                                    layernorm_vec4_kernel(&dev.device)
                                } else {
                                    layernorm_kernel(&dev.device)
                                };
                                pass.set_pipeline(&lk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) =
                                    dispatch_dims(outer_s.saturating_mul(lanes), lanes);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::GroupNorm { params } => {
                                if params.groups_total == 0 || params.group_elems == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                if params.chunks > 1 {
                                    let [partial, apply, head] = if params.half != 0 {
                                        [
                                            "group_norm_partial",
                                            "group_norm_apply",
                                            "group_norm_head",
                                        ]
                                        .map(|e| {
                                            crate::kernels::half_kernel(
                                                &dev.device,
                                                e,
                                                params.split != 0,
                                                params.half,
                                            )
                                        })
                                    } else if params.split != 0 {
                                        [
                                            "group_norm_partial",
                                            "group_norm_apply",
                                            "group_norm_head",
                                        ]
                                        .map(|e| crate::kernels::two_window_kernel(&dev.device, e))
                                    } else {
                                        let k =
                                            crate::kernels::group_norm_split_kernels(&dev.device);
                                        [&k[0], &k[1], &k[2]]
                                    };
                                    let wgs = params.groups_total.saturating_mul(params.chunks);
                                    for (k, n) in
                                        [(partial, wgs), (apply, wgs), (head, params.groups_total)]
                                    {
                                        pass.set_pipeline(&k.pipeline);
                                        let (gx, gy, gz) =
                                            dispatch_dims(n.saturating_mul(256), 256);
                                        pass.dispatch_workgroups(gx, gy, gz);
                                    }
                                } else {
                                    let gk = if params.half != 0 {
                                        crate::kernels::half_kernel(
                                            &dev.device,
                                            "group_norm",
                                            params.split != 0,
                                            params.half,
                                        )
                                    } else if params.split != 0 {
                                        crate::kernels::two_window_kernel(&dev.device, "group_norm")
                                    } else {
                                        group_norm_kernel(&dev.device)
                                    };
                                    pass.set_pipeline(&gk.pipeline);
                                    let (gx, gy, gz) =
                                        dispatch_dims(params.groups_total.saturating_mul(256), 256);
                                    pass.dispatch_workgroups(gx, gy, gz);
                                }
                            }
                            Step::LayerNorm2d { params } => {
                                if params.positions == 0 || params.c == 0 {
                                    gpu_bi += 1;
                                    step_i += 1;
                                    continue;
                                }
                                let lk = layer_norm2d_kernel(&dev.device);
                                pass.set_pipeline(&lk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = workgroup_grid(params.positions);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::FusedSwiGLU { params } => {
                                let outer_s = scale(params.outer);
                                if outer_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let k = fused_swiglu_kernel(&dev.device);
                                pass.set_pipeline(&k.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) =
                                    dispatch_dims(outer_s.saturating_mul(params.n_half), 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Cumsum { params } => {
                                let outer_s = scale(params.outer);
                                if outer_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let ck2 = cumsum_kernel(&dev.device);
                                pass.set_pipeline(&ck2.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(outer_s, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::CumScan { params } => {
                                let outer_s = scale(params.outer);
                                if outer_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let ck2 = cum_scan_kernel(&dev.device);
                                pass.set_pipeline(&ck2.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(outer_s, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Copy { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let ck2 = copy_kernel(&dev.device);
                                pass.set_pipeline(&ck2.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(n_s, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Cast { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let cast_k = cast_kernel(&dev.device);
                                pass.set_pipeline(&cast_k.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(n_s, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::ComplexCast { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let k = complex_cast_kernel(&dev.device);
                                pass.set_pipeline(&k.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(n_s, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::BinaryC64 { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let k = binary_c64_kernel(&dev.device);
                                pass.set_pipeline(&k.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(n_s, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::ComplexNormSq { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let k = complex_norm_sq_kernel(&dev.device);
                                pass.set_pipeline(&k.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(n_s, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::ConjugateC64 { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let k = conjugate_c64_kernel(&dev.device);
                                pass.set_pipeline(&k.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(n_s, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::FftButterflyStage { params } => {
                                let batch_s = scale(params.batch);
                                let n = batch_s.saturating_mul(params.half);
                                if n == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let k = fft_butterfly_stage_kernel(&dev.device);
                                pass.set_pipeline(&k.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(n, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::DequantMatmulGguf {
                                m,
                                k,
                                n,
                                scheme_id,
                                x_byte_off,
                                w_byte_off,
                                out_byte_off,
                            } => {
                                // A packed multiply this run joined: its dispatches land in the pass already open, so no pass
                                // boundary is paid for it. The ladder's own refusal (nothing encoded) ends the batch here, exactly
                                // where the old host boundary did, and the host arm recomputes the call after this batch is
                                // submitted;
                                if host_cache.has_deferred_writes() {
                                    deliver_deferred(&mut host_cache, &self.arena, dev);
                                }
                                let encoded = crate::gguf_gpu::encode_dequant_matmul_gguf_into_pass(
                                    &self.arena,
                                    &dev.device,
                                    &dev.queue,
                                    &mut pass,
                                    scale(*m) as usize,
                                    *k as usize,
                                    *n as usize,
                                    *scheme_id,
                                    *x_byte_off as usize,
                                    *w_byte_off as usize,
                                    *out_byte_off as usize,
                                    Some(&self.gemv_setup),
                                    self.gemm_coop,
                                );
                                if encoded {
                                    step_i += 1;
                                    pass_dispatched = true;
                                    enc_steps += 1;
                                    continue;
                                }
                                break;
                            }
                            Step::BufferCopy { .. } | Step::BufferCopyRows { .. } => {
                                let (base, size) = self
                                    .joined_copy_window(step, one_op_per_pass, &host_cache, dev)
                                    .expect("a joined copy has a device window");
                                let copy = step.copy_geometry().expect("this arm is a copy step");
                                let (src, dst, bytes) = (copy.src, copy.dst, copy.bytes);
                                let row = copy.row;
                                let (ck, bg, vec4, elems) = super::prepare_arena_copy(
                                    dev,
                                    &self.arena,
                                    src,
                                    dst,
                                    bytes,
                                    base,
                                    size,
                                    row,
                                    "mahbot-rlx-wgpu arena_copy",
                                );
                                super::encode_arena_copy_into_pass(
                                    ck, &bg, vec4, elems, row.rows, &mut pass,
                                );
                                for dst in copy.dst_rows() {
                                    host_cache.invalidate(dst as usize);
                                }
                                // A copy carries no bound lane: lowering pushed no bind group for it, so it must not advance
                                // `gpu_bi` the way a dispatched step's tail does.
                                step_i += 1;
                                pass_dispatched = true;
                                enc_steps += 1;
                                continue;
                            }
                            Step::ElementwiseRegion { params } => {
                                let len_s = scale(params.len);
                                if len_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                if params.prologue
                                    == mahbot_rlx_ir::REGION_PROLOGUE_RESIZE_NEAREST_2X_NCHW
                                {
                                    let ek = elementwise_region_spatial_kernel(&dev.device);
                                    pass.set_pipeline(&ek.pipeline);
                                    let (gx, gy, gz) = dispatch_prologue_nchw(
                                        params.out_w,
                                        params.out_h,
                                        params.out_n * params.out_c,
                                    );
                                    pass.dispatch_workgroups(gx, gy, gz);
                                } else {
                                    let ek = elementwise_region_kernel(&dev.device);
                                    pass.set_pipeline(&ek.pipeline);
                                    let (gx, gy, gz) = dispatch_dims(len_s, 64);
                                    pass.dispatch_workgroups(gx, gy, gz);
                                }
                            }
                            Step::BatchElementwiseRegion { params } => {
                                let slice_len_s = scale(params.slice_len);
                                let num_batch_s = scale(params.num_batch);
                                if slice_len_s == 0 || num_batch_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let ek = batch_elementwise_region_kernel(&dev.device);
                                pass.set_pipeline(&ek.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, _) = dispatch_dims(slice_len_s, 64);
                                pass.dispatch_workgroups(gx, gy, num_batch_s);
                            }
                            Step::Transpose { params, .. } => {
                                let total_s =
                                    if params.bucket_outermost == 1 && params.out_dim_0 > 0 {
                                        let scaled_d0 = scale(params.out_dim_0);
                                        let inner = params.out_total / params.out_dim_0;
                                        scaled_d0 * inner
                                    } else {
                                        params.out_total
                                    };
                                if total_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                if params.mode != 0 {
                                    super::note_vec4_move();
                                    let tk = transpose_vec4_kernel(&dev.device);
                                    pass.set_pipeline(&tk.pipeline);
                                    pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                    let gx = super::move_workgroups(params.inner);
                                    pass.dispatch_workgroups(gx, params.grid_y, params.grid_z);
                                } else {
                                    let tk = transpose_kernel(&dev.device);
                                    pass.set_pipeline(&tk.pipeline);
                                    pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                    let (gx, gy, gz) =
                                        dispatch_dims(total_s, super::MOVE_WORKGROUP);
                                    pass.dispatch_workgroups(gx, gy, gz);
                                }
                            }
                            Step::Narrow { params } => {
                                let total_s = scale(params.total);
                                if total_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                if params.vec4 != 0 {
                                    super::note_vec4_move();
                                    let nk = narrow_vec4_kernel(&dev.device);
                                    pass.set_pipeline(&nk.pipeline);
                                    pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                    let (gx, gy) = if params.inner == 1 {
                                        (super::move_workgroups(params.axis_out_size), 1)
                                    } else {
                                        (super::move_workgroups(params.inner), params.axis_out_size)
                                    };
                                    pass.dispatch_workgroups(gx, gy, params.outer);
                                } else {
                                    let nk = narrow_kernel(&dev.device);
                                    pass.set_pipeline(&nk.pipeline);
                                    pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                    let (gx, gy, gz) =
                                        dispatch_dims(total_s, super::MOVE_WORKGROUP);
                                    pass.dispatch_workgroups(gx, gy, gz);
                                }
                            }
                            Step::Concat { params } => {
                                let total_s = scale(params.total);
                                if total_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                if params.vec4 != 0 {
                                    super::note_vec4_move();
                                    let cck = concat_vec4_kernel(&dev.device);
                                    pass.set_pipeline(&cck.pipeline);
                                    pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                    let gx = super::move_workgroups(params.inner);
                                    pass.dispatch_workgroups(gx, params.axis_in_size, params.outer);
                                } else {
                                    let cck = concat_kernel(&dev.device);
                                    pass.set_pipeline(&cck.pipeline);
                                    pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                    let (gx, gy, gz) =
                                        dispatch_dims(total_s, super::MOVE_WORKGROUP);
                                    pass.dispatch_workgroups(gx, gy, gz);
                                }
                            }
                            Step::ConcatMany { params } => {
                                let groups = params.workgroups();
                                if groups == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let cmk = concat_many_kernel(&dev.device);
                                pass.set_pipeline(&cmk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = workgroup_grid(groups);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Gather { params } => {
                                let n_out_s = scale(params.n_out);
                                if n_out_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let gk = gather_kernel(&dev.device);
                                pass.set_pipeline(&gk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(n_out_s, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::GatherAxis { params } => {
                                let total_s =
                                    scale(params.outer) * params.num_idx * params.trailing;
                                if total_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let gk = gather_axis_kernel(&dev.device);
                                pass.set_pipeline(&gk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(total_s, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::GatherPacked { params } => {
                                let total = scale(params.n_idx) * params.blocks_per_row;
                                if total == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let gk = gather_packed_kernel(&dev.device);
                                pass.set_pipeline(&gk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(total, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Attention {
                                params, band, kv, ..
                            } => {
                                // Scale seq_q for grid dim; per-head strides come from seq_q_stride / seq_k_stride (full extent)
                                // inside the WGSL.
                                let seq_q_s = scale(params.seq_q);
                                if seq_q_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let decode = attention_decode_eligible(
                                    seq_q_s,
                                    scale(params.seq_k),
                                    params.head_dim,
                                    params.v_head_dim,
                                );
                                let band = *band;
                                // The narrow plane's own module: the fused entries read K/V at the
                                // width the graph declared, and the uniform cannot say which.
                                let kv = *kv;
                                let band_threads =
                                    band.then(|| attention_band_threads(&dev.device));
                                let ak = if band {
                                    // The dense stand-in keeps the adapter's staging width; a windowed
                                    // step replaces an f32 arrangement, so its tile stays f32.
                                    attention_band_kernel(
                                        &dev.device,
                                        params.head_dim,
                                        params.mask_kind == attention_route::BAND_MASK_KIND,
                                    )
                                } else if decode {
                                    // Both kernels are `OnceLock`-cached, so this is a load after the first step; like the
                                    // scaled-multiply decode kernels, the variant is fetched where it is used rather than in the
                                    // prelude, which would compile the shader for graphs that never dispatch attention at all.
                                    if online {
                                        attention_decode_online_kernel(&dev.device, kv)
                                    } else {
                                        attention_decode_kernel(&dev.device, kv)
                                    }
                                } else {
                                    attention_kernel(&dev.device, kv)
                                };
                                pass.set_pipeline(&ak.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let splits = attention_decode_key_splits(
                                    seq_q_s,
                                    scale(params.seq_k),
                                    params.batch * params.heads,
                                    params.head_dim,
                                    params.v_head_dim,
                                );
                                let (gx, gy, gz) = if band {
                                    (
                                        seq_q_s.div_ceil(attention_band_rows_for(
                                            params.head_dim,
                                            band_threads.expect("band step picked its width"),
                                        )),
                                        params.batch * params.heads,
                                        1,
                                    )
                                } else if decode {
                                    workgroup_grid(params.batch * params.heads * splits)
                                } else {
                                    dispatch_dims(params.batch * params.heads * seq_q_s, 64)
                                };
                                pass.dispatch_workgroups(gx, gy, gz);
                                if splits > 1 {
                                    let mk = attention_decode_merge_kernel(&dev.device);
                                    pass.set_pipeline(&mk.pipeline);
                                    pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                    let (mx, my, mz) = workgroup_grid(params.batch * params.heads);
                                    pass.dispatch_workgroups(mx, my, mz);
                                }
                                if band {
                                    note_attention_band_route();
                                } else {
                                    note_attention_route(decode);
                                }
                            }
                            Step::Rope { params } => {
                                // Multi-batch via stride-field WGSL fix: iterate `batch * scaled_seq * last_dim` items.
                                let s_active = scale(params.seq);
                                let total_s = params.batch * s_active * params.last_dim;
                                if total_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let rk = rope_kernel(&dev.device);
                                pass.set_pipeline(&rk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(total_s, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::NarrowSplit { params } => {
                                let nk = narrow_split_kernel(&dev.device);
                                pass.set_pipeline(&nk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(params.total, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::NormRope { params } => {
                                let seq_s = scale(params.seq);
                                let rows = seq_s * (params.heads_a + params.heads_b)
                                    + params.copy_len.div_ceil(64);
                                if rows == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let nrk = norm_rope_kernel(&dev.device);
                                pass.set_pipeline(&nrk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = workgroup_grid(rows);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::QuantI8 {
                                kernel, threads, ..
                            } => {
                                if *threads == 0 {
                                    gpu_bi += 1;
                                    step_i += 1;
                                    continue;
                                }
                                let k = match kernel {
                                    QuantI8Kernel::Quantize => quantize_i8_kernel(&dev.device),
                                    QuantI8Kernel::Dequantize => dequantize_i8_kernel(&dev.device),
                                };
                                pass.set_pipeline(&k.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(*threads, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::BatchNormInference { threads, .. } => {
                                if *threads == 0 {
                                    gpu_bi += 1;
                                    step_i += 1;
                                    continue;
                                }
                                let k = batch_norm_inference_kernel(&dev.device);
                                pass.set_pipeline(&k.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(*threads, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::ScaledLowp {
                                params,
                                kernel,
                                threads,
                            } => {
                                let k = match kernel {
                                    ScaledLowpKernel::MatmulDecode => {
                                        if params.m == 0 || params.n == 0 {
                                            gpu_bi += 1;
                                            step_i += 1;
                                            continue;
                                        }
                                        let k = scaled_matmul_decode_kernel(&dev.device);
                                        pass.set_pipeline(&k.pipeline);
                                        pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                        pass.dispatch_workgroups(
                                            params.n.div_ceil(16),
                                            params.m.div_ceil(16),
                                            1,
                                        );
                                        continue;
                                    }
                                    ScaledLowpKernel::QuantScale => {
                                        scaled_quant_scale_kernel(&dev.device)
                                    }
                                    ScaledLowpKernel::Quantize => {
                                        scaled_quantize_kernel(&dev.device)
                                    }
                                };
                                if *threads == 0 {
                                    gpu_bi += 1;
                                    step_i += 1;
                                    continue;
                                }
                                pass.set_pipeline(&k.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(*threads, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::IndexingNd { params, kernel, .. } => {
                                if params.n == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let k = match kernel {
                                    IndexingNdKernel::GatherNd => gather_nd_kernel(&dev.device),
                                    IndexingNdKernel::GatherElements => {
                                        gather_elements_kernel(&dev.device)
                                    }
                                    IndexingNdKernel::ScatterElements => {
                                        scatter_elements_kernel(&dev.device)
                                    }
                                    IndexingNdKernel::ScatterNd => {
                                        scatter_nd_reduce_kernel(&dev.device)
                                    }
                                    IndexingNdKernel::CopySanitize => {
                                        copy_sanitize_kernel(&dev.device)
                                    }
                                };
                                pass.set_pipeline(&k.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(params.n, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Expand { params, .. } => {
                                let total_s =
                                    if params.bucket_outermost == 1 && params.out_dim_0 > 0 {
                                        let scaled_d0 = scale(params.out_dim_0);
                                        let inner = params.out_total / params.out_dim_0;
                                        scaled_d0 * inner
                                    } else {
                                        params.out_total
                                    };
                                if total_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let ek = expand_kernel(&dev.device);
                                pass.set_pipeline(&ek.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(total_s, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Reverse { params, .. } => {
                                let total_s = if params.scale_leading == 1 && params.dim_0 > 0 {
                                    let scaled_d0 = scale(params.dim_0);
                                    let inner = params.total / params.dim_0;
                                    scaled_d0 * inner
                                } else {
                                    params.total
                                };
                                if total_s == 0 {
                                    gpu_bi += 1;
                                    step_i += 1;
                                    continue;
                                }
                                let rk = reverse_kernel(&dev.device);
                                pass.set_pipeline(&rk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(total_s, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::ResizeNearest2x { params } => {
                                let total = scale(params.planes) * 4 * params.h * params.w;
                                if total == 0 {
                                    gpu_bi += 1;
                                    step_i += 1;
                                    continue;
                                }
                                let pk = resize_nearest2x_kernel(&dev.device);
                                pass.set_pipeline(&pk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(total, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::RoundToFormat { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let pk = round_to_format_kernel(&dev.device);
                                pass.set_pipeline(&pk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(params.threads(n_s), 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::DoubleSingle { params } => {
                                if params.len == 0 {
                                    gpu_bi += 1;
                                    step_i += 1;
                                    continue;
                                }
                                let pk = crate::kernels::double_single_kernel(&dev.device);
                                pass.set_pipeline(&pk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(params.len, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Argmax { params } => {
                                let outer_s = scale(params.outer);
                                if outer_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let amk = argmax_kernel(&dev.device);
                                pass.set_pipeline(&amk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(outer_s.saturating_mul(64), 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Pool2d { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let pk = pool2d_kernel(&dev.device);
                                pass.set_pipeline(&pk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let total = n_s * params.c * params.h_out * params.w_out;
                                let (gx, gy, gz) = dispatch_dims(total, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::AxialRope2d { params } => {
                                let batch_s = scale(params.batch);
                                if batch_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let total = batch_s * params.seq * params.hidden;
                                let pk = axial_rope2d_kernel(&dev.device);
                                pass.set_pipeline(&pk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(total, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Conv2d { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let ck2 = conv2d_kernel(&dev.device);
                                pass.set_pipeline(&ck2.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                // conv2d.wgsl tiles `CONV2D_TILE` output spatial positions per thread (const must match the
                                // kernel).
                                let spatial = params.h_out * params.w_out;
                                let sp_tiles = spatial.div_ceil(CONV2D_TILE);
                                let total = n_s * params.c_out * sp_tiles;
                                let (gx, gy, gz) = dispatch_dims(total, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Conv2dTiled { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let ck = conv1d_tiled_kernel(&dev.device);
                                pass.set_pipeline(&ck.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let total = n_s * params.c_out * params.h_out;
                                let (gx, gy, gz) = dispatch_dims(total, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::FusedConvBiasAct { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let ck = fused_conv_bias_act_kernel(&dev.device);
                                pass.set_pipeline(&ck.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let spatial = params.h_out * params.w_out;
                                let sp_tiles = spatial.div_ceil(CONV2D_TILE);
                                let total = n_s * params.c_out * sp_tiles;
                                let (gx, gy, gz) = dispatch_dims(total, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Im2ColGpu { params, images } => {
                                let imk = im2col2d_kernel(&dev.device);
                                pass.set_pipeline(&imk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let total = params.k_total.saturating_mul(params.cols);
                                let (gx, gy, _) = dispatch_dims(total, 64);
                                pass.dispatch_workgroups(gx, gy, (*images).max(1));
                            }
                            Step::Pool1d { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let pk = pool1d_kernel(&dev.device);
                                pass.set_pipeline(&pk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let total = n_s * params.c * params.l_out;
                                let (gx, gy, gz) = dispatch_dims(total, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Pool3d { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let pk = pool3d_kernel(&dev.device);
                                pass.set_pipeline(&pk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let total =
                                    n_s * params.c * params.d_out * params.h_out * params.w_out;
                                let (gx, gy, gz) = dispatch_dims(total, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Conv1d { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let ck = conv1d_kernel(&dev.device);
                                pass.set_pipeline(&ck.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let total = n_s * params.c_out * params.l_out;
                                let (gx, gy, gz) = dispatch_dims(total, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Conv1dImplicit { params } => {
                                let ck = conv1d_implicit_kernel(&dev.device)
                                    .expect("conv1d_implicit admission");
                                pass.set_pipeline(&ck.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                pass.dispatch_workgroups(
                                    params.out_len.div_ceil(32),
                                    params.c_out.div_ceil(CONV_IMPLICIT_ROW_ROWS as u32),
                                    1,
                                );
                            }
                            Step::Conv3d { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let tiled = params.groups <= 1
                                    && !mahbot_rlx_ir::env::flag("RLX_WGPU_CONV3D_SCALAR");
                                let spatial = params.d_out * params.h_out * params.w_out;
                                let w1 = mahbot_rlx_ir::env::flag("RLX_WGPU_CONV3D_NO_W2");
                                let w2 = !w1 && mahbot_rlx_ir::env::flag("RLX_WGPU_CONV3D_W2");
                                let c8 = !w1
                                    && !w2
                                    && params.c_out > 4
                                    && !mahbot_rlx_ir::env::flag("RLX_WGPU_CONV3D_NO_C8");
                                let w4_total = |tile: u32| {
                                    n_s * params.c_out.div_ceil(tile)
                                        * params.d_out
                                        * params.h_out
                                        * params.w_out.div_ceil(4)
                                };
                                let k3 = params.res_max != 0
                                    || (c8
                                        && params.is_k3()
                                        && params.act != crate::unfuse::ARGMAX_ACT
                                        && params.act != crate::unfuse::TOPK_ACT
                                        && !mahbot_rlx_ir::env::flag("RLX_WGPU_CONV3D_NO_K3"));
                                let k3_total = || {
                                    params.c_out.div_ceil(8)
                                        * (n_s
                                            * params.d_out
                                            * params.h_out
                                            * params.w_out.div_ceil(4))
                                        .div_ceil(64)
                                        * 64
                                };
                                let (ck, total) = if params.half != 0 {
                                    let two = params.split != 0;
                                    let k = |e| {
                                        crate::kernels::half_kernel(
                                            &dev.device,
                                            e,
                                            two,
                                            params.half,
                                        )
                                    };
                                    if params.act == crate::unfuse::ARGMAX_ACT {
                                        (k("conv3d_argmax"), n_s * spatial)
                                    } else if params.act == crate::unfuse::TOPK_ACT {
                                        (k("conv3d_topk"), n_s * spatial)
                                    } else if k3 {
                                        (k("conv3d_k3_c8"), k3_total())
                                    } else if params.c_out > 4 {
                                        (k("conv3d_ctile_w4c8"), w4_total(8))
                                    } else {
                                        (k("conv3d_ctile_w4"), w4_total(4))
                                    }
                                } else if params.split != 0 {
                                    let k = |e| crate::kernels::two_window_kernel(&dev.device, e);
                                    if params.act == crate::unfuse::ARGMAX_ACT {
                                        (k("conv3d_argmax"), n_s * spatial)
                                    } else if params.act == crate::unfuse::TOPK_ACT {
                                        (k("conv3d_topk"), n_s * spatial)
                                    } else if w2 {
                                        (
                                            k("conv3d_ctile_w2"),
                                            n_s * params.c_out.div_ceil(4)
                                                * params.d_out
                                                * params.h_out
                                                * params.w_out.div_ceil(2),
                                        )
                                    } else if w1 {
                                        (
                                            k("conv3d_ctile"),
                                            n_s * params.c_out.div_ceil(4) * spatial,
                                        )
                                    } else if k3 {
                                        (k("conv3d_k3_c8"), k3_total())
                                    } else if c8 {
                                        (k("conv3d_ctile_w4c8"), w4_total(8))
                                    } else {
                                        (k("conv3d_ctile_w4"), w4_total(4))
                                    }
                                } else if params.act == crate::unfuse::TOPK_ACT {
                                    (
                                        crate::kernels::conv3d_topk_kernel(&dev.device),
                                        n_s * spatial,
                                    )
                                } else if params.act == crate::unfuse::ARGMAX_ACT {
                                    (
                                        crate::kernels::conv3d_argmax_kernel(&dev.device),
                                        n_s * spatial,
                                    )
                                } else if tiled && k3 {
                                    (crate::kernels::conv3d_k3_c8_kernel(&dev.device), k3_total())
                                } else if tiled && c8 {
                                    (
                                        crate::kernels::conv3d_ctile_w4c8_kernel(&dev.device),
                                        w4_total(8),
                                    )
                                } else if tiled && !w1 && !w2 {
                                    (
                                        crate::kernels::conv3d_ctile_w4_kernel(&dev.device),
                                        w4_total(4),
                                    )
                                } else if tiled && w2 {
                                    (
                                        crate::kernels::conv3d_ctile_w2_kernel(&dev.device),
                                        n_s * params.c_out.div_ceil(4)
                                            * params.d_out
                                            * params.h_out
                                            * params.w_out.div_ceil(2),
                                    )
                                } else if tiled {
                                    (
                                        conv3d_ctile_kernel(&dev.device),
                                        n_s * params.c_out.div_ceil(4) * spatial,
                                    )
                                } else {
                                    (conv3d_kernel(&dev.device), n_s * params.c_out * spatial)
                                };
                                pass.set_pipeline(&ck.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(total, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::ConvTranspose2d { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    gpu_bi += 1;
                                    step_i += 1;
                                    continue;
                                }
                                let ck = conv_transpose2d_kernel(&dev.device);
                                pass.set_pipeline(&ck.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let total =
                                    n_s * params.c_out * params.d_out * params.h_out * params.w_out;
                                let (gx, gy, gz) = dispatch_dims(total, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::ConvTranspose2dTiled { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    gpu_bi += 1;
                                    step_i += 1;
                                    continue;
                                }
                                let ck = crate::kernels::conv_transpose2d_tiled_kernel(&dev.device);
                                pass.set_pipeline(&ck.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let [gx, gy, gz] = crate::kernels::conv_transpose2d_tiled_grid(
                                    params.w_out,
                                    params.sw,
                                    params.c_out,
                                );
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::ConvTranspose3d { params } => {
                                let n_s = scale(params.n);
                                if n_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let ck = conv_transpose3d_kernel(&dev.device);
                                pass.set_pipeline(&ck.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let total =
                                    n_s * params.c_out * params.d_out * params.h_out * params.w_out;
                                let (gx, gy, gz) = dispatch_dims(total, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::ScatterAdd { params } => {
                                let sk = scatter_add_kernel(&dev.device);
                                pass.set_pipeline(&sk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                // Phase 0 zeros the FULL output (preserves accumulator semantics). Phase 1 scatters first
                                // num_updates_active updates only; serial single workgroup either way (atomic CAS unsupported in
                                // naga's MSL emitter — see scatter_add.wgsl).
                                if params.op == 0 {
                                    let (gx, gy, gz) = dispatch_dims(params.out_total, 64);
                                    pass.dispatch_workgroups(gx, gy, gz);
                                } else {
                                    pass.dispatch_workgroups(1, 1, 1);
                                }
                            }
                            Step::TopK { params } => {
                                let outer_s = scale(params.outer);
                                if outer_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let tk = topk_kernel(&dev.device);
                                pass.set_pipeline(&tk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(outer_s, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::WelchPeaksGpu { params } => {
                                let batch_s = scale(params.welch_batch);
                                if batch_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let wk = welch_peaks_gpu_kernel(&dev.device);
                                pass.set_pipeline(&wk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(batch_s, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Frames { params } => {
                                let total = scale(params.total);
                                if total == 0 {
                                    gpu_bi += 1;
                                    step_i += 1;
                                    continue;
                                }
                                let fk = frames_kernel(&dev.device);
                                pass.set_pipeline(&fk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(total, FRAMES_WORKGROUP);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::WgpuGpuKernel { name, workgroups } => {
                                let gk = crate::wgpu_gpu_custom::lookup(name).expect(
                                "WgpuGpuKernel vanished from the registry between compile and run",
                            );
                                let kernel = crate::wgpu_gpu_custom::get_or_build_pipeline(
                                    &dev.device,
                                    &*gk,
                                );
                                pass.set_pipeline(&kernel.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = *workgroups;
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::GroupedMatmul { params } => {
                                let m_s = scale(params.m);
                                if m_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let gk = grouped_matmul_kernel(&dev.device);
                                pass.set_pipeline(&gk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                pass.dispatch_workgroups(params.n.div_ceil(8), m_s.div_ceil(8), 1);
                            }
                            Step::Sample { params } => {
                                let outer_s = scale(params.outer);
                                if outer_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let sk = sample_kernel(&dev.device);
                                pass.set_pipeline(&sk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) =
                                    dispatch_dims(outer_s, crate::kernels::SAMPLE_LANES);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::SelectiveScan { params } => {
                                let ssk = selective_scan_kernel(&dev.device);
                                pass.set_pipeline(&ssk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let total = params.batch * params.hidden;
                                let (gx, gy, gz) = dispatch_dims(total, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::GatedDeltaNet {
                                params,
                                use_gpu: true,
                                ..
                            } => {
                                let gk = gated_delta_net_kernel(&dev.device);
                                pass.set_pipeline(&gk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                pass.dispatch_workgroups(params.batch * params.heads, 1, 1);
                            }
                            Step::Mamba2 { params } => {
                                let mk = mamba2_kernel(&dev.device);
                                pass.set_pipeline(&mk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let total = params.batch * params.heads * params.head_dim;
                                let (gx, gy, gz) = dispatch_dims(total, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::Gru { params } => {
                                let gk = gru_kernel(&dev.device);
                                pass.set_pipeline(&gk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                pass.dispatch_workgroups(params.batch, 1, 1);
                            }
                            Step::Rnn { params } => {
                                let rk = rnn_kernel(&dev.device);
                                pass.set_pipeline(&rk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                pass.dispatch_workgroups(params.batch, 1, 1);
                            }
                            Step::LstmGpu { params } => {
                                let lk = lstm_kernel(&dev.device);
                                pass.set_pipeline(&lk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                pass.dispatch_workgroups(params.batch, 1, 1);
                            }
                            Step::DequantMatmul { params } => {
                                let m_s = scale(params.m);
                                if m_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let dk = dequant_matmul_kernel(&dev.device);
                                pass.set_pipeline(&dk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                pass.dispatch_workgroups(params.n.div_ceil(8), m_s.div_ceil(8), 1);
                            }
                            Step::DequantMatmulMlx { params } => {
                                let m_s = scale(params.m);
                                if m_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let dk = dequant_matmul_mlx_kernel(&dev.device);
                                pass.set_pipeline(&dk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let n_row_tiles = m_s.div_ceil(8);
                                pass.dispatch_workgroups(params.n * n_row_tiles, 1, 1);
                            }
                            Step::FusedResidualLn { params } => {
                                let outer_s = scale(params.outer);
                                if outer_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let frk = fused_residual_ln_kernel(&dev.device);
                                pass.set_pipeline(&frk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(outer_s.saturating_mul(64), 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::FusedResidualLnTee { params } => {
                                let outer_s = scale(params.outer);
                                if outer_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let vec4 = params.vec4 != 0;
                                if vec4 {
                                    note_norm_vec4();
                                }
                                let lanes = if vec4 { NORM_VEC4_LANES } else { 64 };
                                let frtk = if vec4 {
                                    fused_residual_ln_tee_vec4_kernel(&dev.device)
                                } else {
                                    fused_residual_ln_tee_kernel(&dev.device)
                                };
                                pass.set_pipeline(&frtk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) =
                                    dispatch_dims(outer_s.saturating_mul(lanes), lanes);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::FusedResidualRmsNorm { params } => {
                                let outer_s = scale(params.outer);
                                if outer_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let frk = fused_residual_rms_norm_kernel(&dev.device);
                                pass.set_pipeline(&frk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(outer_s.saturating_mul(64), 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::AdaLayerNorm { params } => {
                                let outer_s = scale(params.outer);
                                if outer_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let ak = ada_layer_norm_kernel(&dev.device);
                                pass.set_pipeline(&ak.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(outer_s.saturating_mul(64), 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::GatedResidual { params } => {
                                let outer_s = scale(params.outer);
                                if outer_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let total = outer_s.saturating_mul(params.inner);
                                let gk = gated_residual_kernel(&dev.device);
                                pass.set_pipeline(&gk.pipeline);
                                pass.set_bind_group(0, &self.bind_groups[gpu_bi], &[]);
                                let (gx, gy, gz) = dispatch_dims(total, 64);
                                pass.dispatch_workgroups(gx, gy, gz);
                            }
                            Step::MatmulQkv { params, kind } => {
                                let m_s = scale(params.m);
                                if m_s == 0 {
                                    if step_owns_slot(step) {
                                        gpu_bi += 1;
                                    }
                                    step_i += 1;
                                    continue;
                                }
                                let qkv_coop_wide = matches!(kind, MatmulQkvKind::CoopF16Vk)
                                    && crate::coop_f16_vk::use_wide_matmul(
                                        params.b_off,
                                        params.n,
                                        &self.coop_f16_b_param,
                                        &self.coop_f16_vk_wide_b,
                                    );
                                pass.set_bind_group(
                                    0,
                                    coop_f16_vk_bind_group(self, step_i, gpu_bi, qkv_coop_wide),
                                    &[],
                                );
                                match kind {
                                    MatmulQkvKind::CoopF16Vk => {
                                        if qkv_coop_wide {
                                            pass.set_pipeline(
                                                &matmul_qkv_kernel(&dev.device).pipeline,
                                            );
                                            pass.dispatch_workgroups(
                                                params.n.div_ceil(32),
                                                m_s.div_ceil(32),
                                                1,
                                            );
                                        } else {
                                            let mqk = matmul_qkv_coop_f16_vk_active_kernel(
                                                &dev.device,
                                                params.n,
                                            )
                                            .expect(
                                                "coop f16 matmul_qkv kernel: admitted by qkv_kind",
                                            );
                                            pass.set_pipeline(&mqk.pipeline);
                                            pass.dispatch_workgroups(
                                                m_s.div_ceil(16),
                                                params.n.div_ceil(16),
                                                1,
                                            );
                                        }
                                    }
                                    MatmulQkvKind::CoopF32 => {
                                        let mqk = matmul_qkv_coop_f32_kernel(&dev.device)
                                            .expect("coop f32 matmul_qkv: admitted by qkv_kind");
                                        pass.set_pipeline(&mqk.pipeline);
                                        pass.dispatch_workgroups(
                                            params.n.div_ceil(32),
                                            m_s.div_ceil(32),
                                            1,
                                        );
                                    }
                                    MatmulQkvKind::F32 => {
                                        pass.set_pipeline(&matmul_qkv_kernel(&dev.device).pipeline);
                                        pass.dispatch_workgroups(
                                            params.n.div_ceil(32),
                                            m_s.div_ceil(32),
                                            1,
                                        );
                                    }
                                }
                            }
                            Step::GatherSplit { .. }
                            | Step::DequantMatmulInt8Host { .. }
                            | Step::DequantMatmulMlxHost { .. }
                            | Step::Conv2dHost { .. }
                            | Step::DequantGroupedMatmulGguf { .. }
                            | Step::DequantGroupedMatmulMlxHost { .. }
                            | Step::GatedDeltaNet { use_gpu: false, .. }
                            | Step::Lstm { .. }
                            | Step::ConvTranspose2dHost { .. }
                            | Step::ConvTranspose3dHost { .. }
                            | Step::GroupNormHost { .. }
                            | Step::LayerNorm2dHost { .. }
                            | Step::ResizeNearest2xHost { .. }
                            | Step::ReverseHost { .. }
                            | Step::ArgReduceHost { .. }
                            | Step::AxialRope2dHost { .. }
                            | Step::GruHost { .. }
                            | Step::RnnHost { .. }
                            | Step::CustomHost { .. }
                            | Step::FftHost { .. }
                            | Step::FftQHost { .. }
                            | Step::ScanHost { .. }
                            | Step::HostOp { .. }
                            | Step::CpuIndexing { .. }
                            | Step::ConcatHost { .. }
                            | Step::ConcatHostPieces { .. }
                            | Step::TransposeHost { .. }
                            | Step::NarrowHost { .. }
                            | Step::ExpandHost { .. }
                            | Step::Im2ColHost { .. }
                            | Step::RngNormalHost { .. }
                            | Step::RngUniformHost { .. }
                            | Step::WelchPeaksHost { .. }
                            | Step::LogMelHost { .. } => {}
                        }
                        if step_owns_slot(step) {
                            gpu_bi += 1;
                        }
                        if mahbot_rlx_ir::env::flag("RLX_WGPU_DBG_COUNTERS") {
                            eprintln!(
                                "[wgpu-bi] step {step_i} {} -> gpu_bi now {gpu_bi}",
                                step_name(step)
                            );
                        }
                        if crate::step_profile::active() {
                            crate::step_profile::label_last(profile_label(step));
                        }
                        step_i += 1;
                        pass_dispatched = true;
                        enc_steps += 1;
                        if one_op_per_pass {
                            break; // end the pass after this op ⇒ barrier before next
                        }
                        // Chunk boundary: submit what is encoded and carry on in a fresh encoder, so this chunk's
                        // execution overlaps the next one's encode (see `encode_chunk_steps`). The step left at the
                        // boundary must be one the *pass loop* dispatches, so that the next iteration encodes a batch
                        // rather than falling into the host route.
                        if enc_steps >= encode_chunk_steps
                            && step_i < self.schedule.len()
                            && !step_runs_on_host(&self.schedule[step_i])
                            && !step_is_tail_host(&self.schedule[step_i])
                        {
                            break;
                        }
                    }
                }
                report.note_pass_steps(pass_start, step_i, &self.schedule);
                // A joined copy: end the pass, encode the copy's work into THIS encoder, carry the batch on. The
                // mirror's entry for `dst` is invalidated here instead of after a submission — the same point in
                // the work's life, since no host step can run while an encoder is carried and the route refuses to
                // join while any deferred write is pending.
                if let Some(step) = self.schedule.get(step_i)
                    && let Some((base, size)) =
                        self.joined_copy_window(step, one_op_per_pass, &host_cache, dev)
                    && let Some(copy) = step.copy_geometry()
                {
                    self.encode_arena_copy_dispatch(
                        dev, &mut enc, copy.src, copy.dst, copy.bytes, base, size, copy.row,
                    );
                    for dst in copy.dst_rows() {
                        host_cache.invalidate(dst as usize);
                    }
                    step_i += 1;
                    pass_dispatched = true;
                    enc_steps += 1;
                    pending_enc = Some(enc);
                    continue;
                }
                let gpu_schedule_done = step_i >= self.schedule.len();
                let skip_readback = mahbot_rlx_ir::env::flag("RLX_BENCH_DISPATCH_ONLY")
                    || self.dispatch_only
                    || self
                        .pending_read_indices
                        .as_ref()
                        .is_some_and(|indices| indices.is_empty());
                let defer_tail = gpu_schedule_done && self.schedule.iter().any(step_is_tail_host);
                let mut fused_readback: Option<(
                    ReadbackLayout,
                    std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
                    Vec<usize>,
                    wgpu::Buffer,
                )> = None;
                if gpu_schedule_done && !skip_readback && !defer_tail {
                    if !self.gpu_handle_feeds.is_empty() {
                        self.propagate_gpu_handle_feeds_on_gpu(dev, &mut enc);
                    }
                    let plan = self.readback_plan();
                    let out_ids_all: Vec<_> = self.graph.outputs.clone();
                    let out_ids: Vec<_> = plan.iter().map(|&i| out_ids_all[i]).collect();
                    let layout = ReadbackLayout::for_nodes(&self.arena, &out_ids);
                    if use_tiny_readback(&layout, out_ids.len()) && plan == vec![0] {
                        if self.tiny_readback.is_none() {
                            self.tiny_readback = Some(TinyReadbackStaging::new(&dev.device));
                        }
                        let tiny = self.tiny_readback.as_ref().expect("tiny readback");
                        encode_readback_copies(
                            &mut enc,
                            &self.arena,
                            tiny.buffer(),
                            &out_ids,
                            &layout,
                        );
                        let map_rx = schedule_readback_map(&mut enc, tiny.buffer(), &layout);
                        crate::backend::note_device_submit();
                        crate::step_profile::resolve(&mut enc);
                        let sub = dev.queue.submit(std::iter::once(enc.finish()));
                        report.open(Phase::Wait, step_i, &self.schedule);
                        wait_readback_map(&dev.device, sub, &map_rx, layout.total_bytes);
                        map_rx.recv().unwrap().unwrap();
                        report.open(Phase::Readback, step_i, &self.schedule);
                        // Decode before arming: `tiny` borrows `self` immutably and the borrow must end before
                        // `arm_static_once` takes it mutably; the unmap also frees staging for a debug scan.
                        let decoded =
                            vec![decode_tiny_mapped_f32(tiny.buffer(), layout.total_bytes)];
                        self.debug_scans_after_run(dev);
                        self.arm_static_once();
                        return self.pack_readback_outputs(&plan, decoded);
                    }
                    {
                        let mut staging = self.staging();
                        ReadbackStaging::prepare(&dev.device, &mut staging, layout.total_bytes);
                        if let Some(staging) = staging.as_ref() {
                            encode_readback_copies(
                                &mut enc,
                                &self.arena,
                                staging.buffer(),
                                &out_ids,
                                &layout,
                            );
                            let map_rx = schedule_readback_map(&mut enc, staging.buffer(), &layout);
                            fused_readback = Some((layout, map_rx, plan, staging.buffer().clone()));
                        }
                    }
                }
                crate::backend::note_device_submit();
                crate::step_profile::resolve(&mut enc);
                let main_submission = dev.queue.submit(std::iter::once(enc.finish()));
                if defer_tail {
                    report.open(Phase::Wait, step_i, &self.schedule);
                    crate::backend::note_device_wait();
                    let _ = dev.device.poll(wgpu::PollType::wait_indefinitely());
                    report.open(Phase::Host, step_i, &self.schedule);
                    self.run_tail_host_audio_ops(dev);
                    if !skip_readback {
                        report.open(Phase::Readback, step_i, &self.schedule);
                        let mut rb_enc =
                            dev.device
                                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                    label: Some("mahbot-rlx-wgpu readback after tail-host"),
                                });
                        if !self.gpu_handle_feeds.is_empty() {
                            self.propagate_gpu_handle_feeds_on_gpu(dev, &mut rb_enc);
                        }
                        let plan = self.readback_plan();
                        let out_ids_all: Vec<_> = self.graph.outputs.clone();
                        let out_ids: Vec<_> = plan.iter().map(|&i| out_ids_all[i]).collect();
                        let layout = ReadbackLayout::for_nodes(&self.arena, &out_ids);
                        if use_tiny_readback(&layout, out_ids.len()) && plan == vec![0] {
                            if self.tiny_readback.is_none() {
                                self.tiny_readback = Some(TinyReadbackStaging::new(&dev.device));
                            }
                            let tiny = self.tiny_readback.as_ref().expect("tiny readback");
                            encode_readback_copies(
                                &mut rb_enc,
                                &self.arena,
                                tiny.buffer(),
                                &out_ids,
                                &layout,
                            );
                            let map_rx = schedule_readback_map(&mut rb_enc, tiny.buffer(), &layout);
                            crate::backend::note_device_submit();
                            let sub = dev.queue.submit(std::iter::once(rb_enc.finish()));
                            wait_readback_map(&dev.device, sub, &map_rx, layout.total_bytes);
                            map_rx.recv().unwrap().unwrap();
                            // Decode before arming: `tiny` borrows `self` immutably and the borrow must end
                            // before `arm_static_once` takes it mutably; the unmap frees staging for scanning.
                            let decoded =
                                vec![decode_tiny_mapped_f32(tiny.buffer(), layout.total_bytes)];
                            self.debug_scans_after_run(dev);
                            self.arm_static_once();
                            return self.pack_readback_outputs(&plan, decoded);
                        }
                        let staging_buf = {
                            let mut staging = self.staging();
                            ReadbackStaging::prepare(&dev.device, &mut staging, layout.total_bytes);
                            staging.as_ref().expect("staging").buffer().clone()
                        };
                        encode_readback_copies(
                            &mut rb_enc,
                            &self.arena,
                            &staging_buf,
                            &out_ids,
                            &layout,
                        );
                        let map_rx = schedule_readback_map(&mut rb_enc, &staging_buf, &layout);
                        crate::backend::note_device_submit();
                        let sub = dev.queue.submit(std::iter::once(rb_enc.finish()));
                        wait_readback_map(&dev.device, sub, &map_rx, layout.total_bytes);
                        map_rx.recv().unwrap().unwrap();
                        let partial = decode_mapped_readback_f32(&staging_buf, &layout);
                        self.debug_scans_after_run(dev);
                        self.arm_static_once();
                        return self.pack_readback_outputs(&plan, partial);
                    }
                }
                let need_host_sync = step_i < self.schedule.len()
                    && self.step_breaks_batch(step_i, &scale, one_op_per_pass, &host_cache, dev);
                if need_host_sync {
                    report.open(Phase::Wait, step_i, &self.schedule);
                    crate::backend::note_device_wait();
                    let _ = dev.device.poll(wgpu::PollType::wait_indefinitely());
                    // Only invalidate after real GPU work. This is also where a joined batch's write invalidates the
                    // mirror: its carried encoder is submitted by the iteration after the join, which reaches this
                    // site with `pass_dispatched` set and the next step a host step (the schedule's end leaves
                    // `need_host_sync` false, and there the final flush below drains the device).
                    if pass_dispatched {
                        clear_mirror(&mut host_cache, &self.arena, dev);
                    }
                }
                if gpu_schedule_done {
                    report.end_of_schedule(step_i, &self.schedule);
                    if skip_readback || defer_tail {
                        self.arm_static_once();
                        return self
                            .graph
                            .outputs
                            .iter()
                            .map(|&id| {
                                let n = self.graph.node(id).shape.num_elements().unwrap_or(0);
                                vec![0.0; n]
                            })
                            .collect();
                    }
                    if let Some((layout, map_rx, plan, staging)) = fused_readback {
                        report.open(Phase::Wait, step_i, &self.schedule);
                        wait_readback_map(
                            &dev.device,
                            main_submission,
                            &map_rx,
                            layout.total_bytes,
                        );
                        map_rx.recv().unwrap().unwrap();
                        report.open(Phase::Readback, step_i, &self.schedule);
                        let partial = decode_mapped_readback_f32(&staging, &layout);
                        self.debug_scans_after_run(dev);
                        self.arm_static_once();
                        return self.pack_readback_outputs(&plan, partial);
                    }
                    break;
                }
            } // !starting_on_host — GPU encode/submit/readback path

            while step_i < self.schedule.len()
                && self.static_once_done
                && self.static_once_steps.contains(&step_i)
                && step_runs_on_host(&self.schedule[step_i])
            {
                step_i += 1;
            }
            if step_i >= self.schedule.len() {
                break;
            }
            if !step_runs_on_host(&self.schedule[step_i]) {
                assert!(
                    !step_is_tail_host(&self.schedule[step_i]),
                    "mahbot-rlx-wgpu: STOPPED (hosted audio step stranded): the walk reached the hosted \
                     audio step `{}` at schedule index {step_i} with no device batch in hand, and \
                     this path cannot advance it — something took the batch away: \
                     RLX_WGPU_ENCODE_CHUNK (a boundary just short of it), \
                     RLX_WGPU_ONE_OP_PER_PASS, RLX_WGPU_SNAPSHOT, or a route the copy or packed \
                     multiply in front of it declined. Unset that switch, or precede the step with \
                     device work this route dispatches.",
                    step_name(&self.schedule[step_i]),
                );
                continue;
            }
            report.open(Phase::Host, step_i, &self.schedule);
            // Does this host step go straight at the device, bypassing the mirror? The cache-aware steps below
            // read and write through `host_cache` themselves; everything else (the `with_whole_arena` family —
            // GroupNorm, LayerNorm2d, Reverse, Gru, …) reads the device and rewrites the arena underneath it.
            // Only the first half used to happen: a `HostOp` following a hosted GroupNorm re-read its stale
            // cached input, silently, because a run of consecutive host steps never reaches a dispatch that
            // clears the mirror.
            let bypasses_host_cache = !matches!(
                &self.schedule[step_i],
                Step::HostOp { .. }
                    | Step::Conv2dHost { .. }
                    | Step::ExpandHost { .. }
                    | Step::NarrowHost { .. }
                    | Step::TransposeHost { .. }
                    | Step::ConcatHost { .. }
                    | Step::BufferCopy { .. }
            );
            if host_cache.has_deferred_writes() && bypasses_host_cache {
                deliver_deferred(&mut host_cache, &self.arena, dev);
                crate::backend::note_device_wait();
                let _ = dev.device.poll(wgpu::PollType::wait_indefinitely());
            }
            match &self.schedule[step_i] {
                // A row move never reads back: one batched device move, the same
                // `copy_buffer_to_buffer` primitive the KV row feed uses, so a window no route can
                // bind still costs one submission and no round trip. The mirror needs nothing from
                // this arm — the step bypasses the cache, so the pre-`match` flush has already
                // landed any deferred write and the shared tail clears every mirror entry.
                Step::BufferCopyRows {
                    src_byte_off,
                    dst_byte_off,
                    bytes,
                    rows,
                    src_stride,
                    dst_stride,
                } => {
                    assert!(
                        bypasses_host_cache,
                        "BufferCopyRows was made cache-aware, so the shared tail no longer clears \
                         the mirror entries its row move overwrites"
                    );
                    // Copied out so the schedule borrow ends before the staging buffer is taken.
                    let (src_byte_off, dst_byte_off) = (*src_byte_off, *dst_byte_off);
                    let (bytes, rows) = (*bytes, *rows as usize);
                    let (src_stride, dst_stride) = (u64::from(*src_stride), u64::from(*dst_stride));
                    let batch: Vec<(usize, usize, usize)> = (0..rows)
                        .map(|r| {
                            (
                                (src_byte_off + r as u64 * src_stride) as usize,
                                (dst_byte_off + r as u64 * dst_stride) as usize,
                                bytes as usize,
                            )
                        })
                        .collect();
                    let staging = self.row_staging(dev, bytes as u64).clone();
                    self.arena
                        .copy_within_device_batch(&dev.device, &dev.queue, &staging, &batch);
                }
                Step::BufferCopy {
                    src_byte_off,
                    dst_byte_off,
                    bytes,
                } => {
                    let src = *src_byte_off;
                    let dst = *dst_byte_off;
                    let nbytes = *bytes as u64;
                    let src_is_weight = crate::buffer::is_weight_off(src as usize);
                    let dst_is_weight = crate::buffer::is_weight_off(dst as usize);
                    // Weight → arena: two distinct buffers, so a plain GPU copy is legal. Deferred mirror writes keep
                    // the old path (they must land first and are flushed there).
                    if src_is_weight
                        && !dst_is_weight
                        && !host_cache.has_deferred_writes()
                        && !mahbot_rlx_ir::env::flag("RLX_WGPU_HOST_BUFFER_COPY")
                    {
                        self.arena.copy_weight_to_act(
                            &dev.device,
                            &dev.queue,
                            src as usize,
                            dst as usize,
                            nbytes as usize,
                        );
                        // The mirror is keyed by offset and an older, longer entry can span `dst`; with no deferred writes
                        // pending, dropping the read mirror is free of data loss.
                        host_cache.clear();
                        step_i += 1;
                        continue;
                    }
                    if !host_cache.has_deferred_writes()
                        && let Some(windows) =
                            buffer_copy_two_windows(&self.arena, src, dst, nbytes)
                    {
                        let mut enc =
                            dev.device
                                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                    label: Some("mahbot-rlx-wgpu two-window copy"),
                                });
                        encode_two_window_copy(
                            &self.arena,
                            dev,
                            &mut enc,
                            src,
                            dst,
                            nbytes,
                            windows,
                        );
                        crate::backend::note_device_submit();
                        dev.queue.submit(std::iter::once(enc.finish()));
                        crate::backend::note_device_wait();
                        let _ = dev.device.poll(wgpu::PollType::wait_indefinitely());
                        host_cache.invalidate(dst as usize);
                        step_i += 1;
                        continue;
                    }
                    let route = self
                        .buffer_copy_route_now(&self.schedule[step_i], &host_cache, dev)
                        .expect("this arm is a BufferCopy");
                    if route == CopyRoute::Host {
                        let n_f32 = (nbytes as usize) / 4;
                        let src_u = src as usize;
                        let dst_u = dst as usize;
                        let data = if let Some(hit) = host_cache.get_arc_covering(src_u, n_f32) {
                            hit[..n_f32].to_vec()
                        } else {
                            // Any deferred write inside the source range, not only one keyed at `src` (see `flush_range`).
                            if host_cache.has_deferred_writes() {
                                let mut a = crate::host_stage::WgpuArena {
                                    arena: &self.arena,
                                    device: &dev.device,
                                    queue: &dev.queue,
                                    size_bytes: 0,
                                };
                                host_cache.flush_range(&mut a, src_u, nbytes as usize);
                            }
                            let bytes_host = self.arena.read_bytes_range(
                                &dev.device,
                                &dev.queue,
                                src_u,
                                nbytes as usize,
                            );
                            bytemuck::cast_slice(&bytes_host).to_vec()
                        };
                        // A weight-tagged source is a *staged* copy, and stages are bump-allocated into a wrapping scratch
                        // reserve — so many params share one `dst`. The deferred host mirror is keyed by `dst`, so
                        // deferring these collapses the whole sequence to whichever copy ran last and every other weight
                        // reads stale bytes.
                        let defer =
                            !src_is_weight && !mahbot_rlx_ir::env::flag("RLX_WGPU_HOST_EAGER_H2D");
                        if !defer {
                            self.arena.write_bytes_range(
                                &dev.queue,
                                dst_u,
                                bytemuck::cast_slice(data.as_slice()),
                            );
                            crate::backend::note_device_wait();
                            let _ = dev.device.poll(wgpu::PollType::wait_indefinitely());
                        }
                        host_cache.insert(dst_u, data, defer);
                        // A deferred write must reach the device before the next step that runs there. This arm used to
                        // `continue` and leave it to the next flush, which a device consumer that is not a joined multiply
                        // never provides — so deliver it here.
                        let next = step_i + 1;
                        if host_cache.has_deferred_writes()
                            && next < self.schedule.len()
                            && !self.step_breaks_batch(
                                next,
                                &scale,
                                one_op_per_pass,
                                &host_cache,
                                dev,
                            )
                        {
                            deliver_deferred(&mut host_cache, &self.arena, dev);
                        }
                        step_i += 1;
                        continue;
                    }
                    if let CopyRoute::Device { base, size } = route {
                        debug_assert!(
                            !host_cache.has_deferred_writes(),
                            "the device copy arm reached with a deferred host write"
                        );
                        let mut enc =
                            dev.device
                                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                    label: Some("mahbot-rlx-wgpu arena_copy"),
                                });
                        self.encode_arena_copy_dispatch(
                            dev,
                            &mut enc,
                            src,
                            dst,
                            nbytes,
                            base,
                            size,
                            RowMove::SINGLE,
                        );
                        crate::backend::note_device_submit();
                        dev.queue.submit(std::iter::once(enc.finish()));
                        crate::backend::note_device_wait();
                        let _ = dev.device.poll(wgpu::PollType::wait_indefinitely());
                        host_cache.invalidate(dst as usize);
                    }
                }
                Step::GatherSplit {
                    n_out,
                    n_idx,
                    dim,
                    vocab,
                    idx_bias,
                    table_byte_off,
                    idx_byte_off,
                    out_byte_off,
                } => {
                    run_gather_split(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *n_out,
                        *n_idx,
                        *dim,
                        *vocab,
                        *idx_bias,
                        *table_byte_off as usize,
                        *idx_byte_off as usize,
                        *out_byte_off as usize,
                    );
                }
                Step::DequantMatmulGguf {
                    m,
                    k,
                    n,
                    scheme_id,
                    x_byte_off,
                    w_byte_off,
                    out_byte_off,
                } => {
                    let mm = scale(*m) as usize;
                    let kk = *k as usize;
                    let nn = *n as usize;
                    let path = crate::gguf_gpu::select_path(
                        mm,
                        kk,
                        *scheme_id,
                        *x_byte_off as usize,
                        self.dequant_slab,
                    );
                    if path == crate::gguf_gpu::DequantMatmulPath::Host {
                        crate::gguf_gpu::note_route(crate::gguf_gpu::DequantMatmulRoute::Host);
                        crate::gguf_host::run_dequant_matmul_gguf(
                            &self.arena,
                            &dev.device,
                            &dev.queue,
                            mm,
                            kk,
                            nn,
                            *scheme_id,
                            *x_byte_off as usize,
                            *w_byte_off as usize,
                            *out_byte_off as usize,
                        );
                    } else {
                        // A scratch answer names the scratch entry point, so it is not tried in the fused one: that entry
                        // point owns the route for every shape this ladder sends to it, and its `is_sharded` /
                        // `is_weight_off` short-circuits are the reason it must see them — they stand in front of the
                        // per-row loop it delegates to.
                        let ran = path != crate::gguf_gpu::DequantMatmulPath::ScratchArm
                            && crate::gguf_gpu::run_dequant_matmul_gguf_gemv_rows(
                                &self.arena,
                                &dev.device,
                                &dev.queue,
                                mm,
                                kk,
                                nn,
                                *scheme_id,
                                *x_byte_off as usize,
                                *w_byte_off as usize,
                                *out_byte_off as usize,
                                &mut report.marks(),
                                self.gemm_coop,
                            );
                        if !ran {
                            crate::gguf_gpu::run_dequant_matmul_gguf_gpu(
                                &self.arena,
                                &dev.device,
                                &dev.queue,
                                mm,
                                kk,
                                nn,
                                *scheme_id,
                                *x_byte_off as usize,
                                *w_byte_off as usize,
                                self.dequant_slab,
                                *out_byte_off as usize,
                                &mut report.marks(),
                                self.gemm_coop,
                            );
                        }
                    }
                }
                Step::DequantMatmulInt8Host {
                    m,
                    k,
                    n,
                    block_size,
                    is_asymmetric,
                    x_byte_off,
                    w_byte_off,
                    scale_byte_off,
                    zp_byte_off,
                    out_byte_off,
                } => {
                    let mm = scale(*m) as usize;
                    crate::int8_host::run_dequant_matmul_int8(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        mm,
                        *k as usize,
                        *n as usize,
                        *block_size as usize,
                        *is_asymmetric,
                        *x_byte_off as usize,
                        *w_byte_off as usize,
                        *scale_byte_off as usize,
                        *zp_byte_off as usize,
                        *out_byte_off as usize,
                    );
                }
                Step::DequantMatmulMlxHost {
                    m,
                    k,
                    n,
                    scheme,
                    x_byte_off,
                    w_byte_off,
                    scale_byte_off,
                    zp_byte_off,
                    out_byte_off,
                } => {
                    let mm = scale(*m) as usize;
                    crate::gguf_host::run_dequant_matmul_mlx(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        mm,
                        *k as usize,
                        *n as usize,
                        *scheme,
                        *x_byte_off as usize,
                        *w_byte_off as usize,
                        *scale_byte_off as usize,
                        *zp_byte_off as usize,
                        *out_byte_off as usize,
                    );
                }
                Step::Conv2dHost {
                    n,
                    c_in,
                    c_out,
                    h,
                    w,
                    h_out,
                    w_out,
                    kh,
                    kw,
                    sh,
                    sw,
                    ph,
                    pw,
                    dh,
                    dw,
                    groups,
                    in_byte_off,
                    w_byte_off,
                    out_byte_off,
                } => {
                    crate::conv_host::run_conv2d_cached(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *n as usize,
                        *c_in as usize,
                        *c_out as usize,
                        *h as usize,
                        *w as usize,
                        *h_out as usize,
                        *w_out as usize,
                        *kh as usize,
                        *kw as usize,
                        *sh as usize,
                        *sw as usize,
                        *ph as usize,
                        *pw as usize,
                        *dh as usize,
                        *dw as usize,
                        *groups as usize,
                        *in_byte_off as usize,
                        *w_byte_off as usize,
                        *out_byte_off as usize,
                        Some(&mut host_cache),
                    );
                }
                Step::DequantGroupedMatmulGguf {
                    m,
                    k,
                    n,
                    num_experts,
                    scheme_id,
                    x_byte_off,
                    w_byte_off,
                    idx_byte_off,
                    out_byte_off,
                } => {
                    if let crate::gguf_gpu::DequantSlab::At(scratch_off) = self.dequant_slab {
                        let scratch_off = scratch_off.get();
                        crate::gguf_gpu::run_dequant_grouped_matmul_gguf_gpu(
                            &self.arena,
                            &dev.device,
                            &dev.queue,
                            *m as usize,
                            *k as usize,
                            *n as usize,
                            *num_experts as usize,
                            *scheme_id,
                            *x_byte_off as usize,
                            *w_byte_off as usize,
                            *idx_byte_off as usize,
                            scratch_off,
                            *out_byte_off as usize,
                            &mut report.marks(),
                        );
                    } else {
                        crate::gguf_host::run_dequant_grouped_matmul_gguf(
                            &self.arena,
                            &dev.device,
                            &dev.queue,
                            *m as usize,
                            *k as usize,
                            *n as usize,
                            *num_experts as usize,
                            *scheme_id,
                            *x_byte_off as usize,
                            *w_byte_off as usize,
                            *idx_byte_off as usize,
                            *out_byte_off as usize,
                        );
                    }
                }
                Step::DequantGroupedMatmulMlxHost {
                    m,
                    k,
                    n,
                    num_experts,
                    scheme,
                    x_byte_off,
                    w_byte_off,
                    scale_byte_off,
                    zp_byte_off,
                    idx_byte_off,
                    out_byte_off,
                    scale_bf16,
                } => {
                    crate::gguf_host::run_dequant_grouped_matmul_mlx(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        scale(*m) as usize,
                        *k as usize,
                        *n as usize,
                        *num_experts as usize,
                        *scheme,
                        *x_byte_off as usize,
                        *w_byte_off as usize,
                        *scale_byte_off as usize,
                        *zp_byte_off as usize,
                        *idx_byte_off as usize,
                        *out_byte_off as usize,
                        *scale_bf16,
                    );
                }
                Step::GatedDeltaNet {
                    params,
                    q_byte_off,
                    k_byte_off,
                    v_byte_off,
                    g_byte_off,
                    beta_byte_off,
                    state_byte_off,
                    dst_byte_off,
                    use_gpu: false,
                } => {
                    crate::gdn_host::run_gated_delta_net(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *q_byte_off as usize,
                        *k_byte_off as usize,
                        *v_byte_off as usize,
                        *g_byte_off as usize,
                        *beta_byte_off as usize,
                        *state_byte_off as usize,
                        *dst_byte_off as usize,
                        params.batch as usize,
                        scale(params.seq) as usize,
                        params.heads as usize,
                        params.state_size as usize,
                        params.use_carry != 0,
                        params.gate_per_channel != 0,
                    );
                }
                Step::GatedDeltaNet { use_gpu: true, .. } => {
                    unreachable!("mahbot-rlx-wgpu: GPU GatedDeltaNet handled in compute pass");
                }
                Step::Lstm {
                    x_byte_off,
                    w_ih_byte_off,
                    w_hh_byte_off,
                    bias_byte_off,
                    h0_byte_off,
                    c0_byte_off,
                    dst_byte_off,
                    batch,
                    seq,
                    input_size,
                    hidden,
                    num_layers,
                    bidirectional,
                    carry,
                } => {
                    crate::lstm_host::run_lstm(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *x_byte_off as usize,
                        *w_ih_byte_off as usize,
                        *w_hh_byte_off as usize,
                        *bias_byte_off as usize,
                        *h0_byte_off as usize,
                        *c0_byte_off as usize,
                        *dst_byte_off as usize,
                        *batch as usize,
                        *seq as usize,
                        *input_size as usize,
                        *hidden as usize,
                        *num_layers as usize,
                        *bidirectional,
                        *carry,
                    );
                }
                Step::ConvTranspose2dHost {
                    src_byte_off,
                    weight_byte_off,
                    dst_byte_off,
                    n,
                    c_in,
                    h,
                    w_in,
                    c_out,
                    h_out,
                    w_out,
                    kh,
                    kw,
                    sh,
                    sw,
                    ph,
                    pw,
                    dh,
                    dw,
                    groups,
                } => {
                    crate::conv_transpose2d_host::run_conv_transpose2d(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *src_byte_off as usize,
                        *weight_byte_off as usize,
                        *dst_byte_off as usize,
                        *n as usize,
                        *c_in as usize,
                        *h as usize,
                        *w_in as usize,
                        *c_out as usize,
                        *h_out as usize,
                        *w_out as usize,
                        *kh as usize,
                        *kw as usize,
                        *sh as usize,
                        *sw as usize,
                        *ph as usize,
                        *pw as usize,
                        *dh as usize,
                        *dw as usize,
                        *groups as usize,
                    );
                }
                Step::ConvTranspose3dHost {
                    src_byte_off,
                    weight_byte_off,
                    dst_byte_off,
                    n,
                    c_in,
                    d,
                    h,
                    w_in,
                    c_out,
                    d_out,
                    h_out,
                    w_out,
                    kd,
                    kh,
                    kw,
                    sd,
                    sh,
                    sw,
                    pd,
                    ph,
                    pw,
                    dd,
                    dh,
                    dw,
                    groups,
                } => {
                    crate::conv_transpose3d_host::run_conv_transpose3d(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *src_byte_off as usize,
                        *weight_byte_off as usize,
                        *dst_byte_off as usize,
                        *n as usize,
                        *c_in as usize,
                        *d as usize,
                        *h as usize,
                        *w_in as usize,
                        *c_out as usize,
                        *d_out as usize,
                        *h_out as usize,
                        *w_out as usize,
                        *kd as usize,
                        *kh as usize,
                        *kw as usize,
                        *sd as usize,
                        *sh as usize,
                        *sw as usize,
                        *pd as usize,
                        *ph as usize,
                        *pw as usize,
                        *dd as usize,
                        *dh as usize,
                        *dw as usize,
                        *groups as usize,
                    );
                }
                Step::GroupNormHost {
                    src_byte_off,
                    gamma_byte_off,
                    beta_byte_off,
                    dst_byte_off,
                    n,
                    c,
                    h,
                    w,
                    num_groups,
                    eps,
                } => {
                    crate::vision_host::run_group_norm(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *src_byte_off as usize,
                        *gamma_byte_off as usize,
                        *beta_byte_off as usize,
                        *dst_byte_off as usize,
                        *n as usize,
                        *c as usize,
                        *h as usize,
                        *w as usize,
                        *num_groups as usize,
                        *eps,
                    );
                }
                Step::LayerNorm2dHost {
                    src_byte_off,
                    gamma_byte_off,
                    beta_byte_off,
                    dst_byte_off,
                    n,
                    c,
                    h,
                    w,
                    eps,
                } => {
                    crate::vision_host::run_layer_norm2d(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *src_byte_off as usize,
                        *gamma_byte_off as usize,
                        *beta_byte_off as usize,
                        *dst_byte_off as usize,
                        *n as usize,
                        *c as usize,
                        *h as usize,
                        *w as usize,
                        *eps,
                    );
                }
                Step::ResizeNearest2xHost {
                    src_byte_off,
                    dst_byte_off,
                    n,
                    c,
                    h,
                    w,
                } => {
                    crate::vision_host::run_resize_nearest_2x(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *src_byte_off as usize,
                        *dst_byte_off as usize,
                        *n as usize,
                        *c as usize,
                        *h as usize,
                        *w as usize,
                    );
                }
                Step::ReverseHost {
                    src_byte_off,
                    dst_byte_off,
                    dims,
                    rev_mask,
                    elem_bytes,
                } => {
                    crate::vision_host::run_reverse(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *src_byte_off as usize,
                        *dst_byte_off as usize,
                        dims,
                        rev_mask,
                        *elem_bytes as usize,
                    );
                }
                Step::ArgReduceHost {
                    src_byte_off,
                    dst_byte_off,
                    outer,
                    reduced,
                    inner,
                    is_max,
                } => {
                    crate::vision_host::run_argreduce(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *src_byte_off as usize,
                        *dst_byte_off as usize,
                        *outer as usize,
                        *reduced as usize,
                        *inner as usize,
                        *is_max,
                    );
                }
                Step::AxialRope2dHost {
                    src_byte_off,
                    dst_byte_off,
                    batch,
                    seq,
                    hidden,
                    end_x,
                    end_y,
                    head_dim,
                    num_heads,
                    theta,
                    repeat_factor,
                } => {
                    crate::vision_host::run_axial_rope2d(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *src_byte_off as usize,
                        *dst_byte_off as usize,
                        *batch as usize,
                        *seq as usize,
                        *hidden as usize,
                        *end_x as usize,
                        *end_y as usize,
                        *head_dim as usize,
                        *num_heads as usize,
                        *theta,
                        *repeat_factor as usize,
                    );
                }
                Step::GruHost {
                    x,
                    w_ih,
                    w_hh,
                    b_ih,
                    b_hh,
                    h0,
                    dst,
                    batch,
                    seq,
                    input_size,
                    hidden,
                    num_layers,
                    bidirectional,
                    carry,
                } => {
                    crate::vision_host::run_gru(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *x as usize,
                        *w_ih as usize,
                        *w_hh as usize,
                        *b_ih as usize,
                        *b_hh as usize,
                        *h0 as usize,
                        *dst as usize,
                        *batch as usize,
                        *seq as usize,
                        *input_size as usize,
                        *hidden as usize,
                        *num_layers as usize,
                        *bidirectional,
                        *carry,
                    );
                }
                Step::RnnHost {
                    x,
                    w_ih,
                    w_hh,
                    bias,
                    h0,
                    dst,
                    batch,
                    seq,
                    input_size,
                    hidden,
                    num_layers,
                    bidirectional,
                    carry,
                    relu,
                } => {
                    crate::vision_host::run_rnn(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *x as usize,
                        *w_ih as usize,
                        *w_hh as usize,
                        *bias as usize,
                        *h0 as usize,
                        *dst as usize,
                        *batch as usize,
                        *seq as usize,
                        *input_size as usize,
                        *hidden as usize,
                        *num_layers as usize,
                        *bidirectional,
                        *carry,
                        *relu,
                    );
                }
                Step::CustomHost {
                    name,
                    in_specs,
                    out_byte_off,
                    out_shape,
                    attrs,
                } => {
                    crate::custom_host::run_custom_host(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        name,
                        in_specs,
                        *out_byte_off,
                        out_shape,
                        attrs,
                    );
                }
                Step::FftHost {
                    src_byte_off,
                    dst_byte_off,
                    outer,
                    n_complex,
                    inverse,
                    norm_tag,
                    dtype_tag,
                } => {
                    crate::fft_host::run_fft1d(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *src_byte_off as usize,
                        *dst_byte_off as usize,
                        *outer as usize,
                        *n_complex as usize,
                        *inverse,
                        *norm_tag,
                        fft_dtype_from_tag(*dtype_tag),
                    );
                }
                Step::FftQHost {
                    src_byte_off,
                    dst_byte_off,
                    outer,
                    n_complex,
                    inverse,
                    norm_tag,
                    scale_tag,
                } => {
                    crate::fft_host::run_fft1d_q(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *src_byte_off as usize,
                        *dst_byte_off as usize,
                        *outer as usize,
                        *n_complex as usize,
                        *inverse,
                        *norm_tag,
                        *scale_tag,
                    );
                }
                Step::ScanHost { desc } => {
                    crate::scan_host::run_scan(&self.arena, &dev.device, &dev.queue, desc);
                }
                Step::HostOp {
                    desc,
                    param_operands,
                } => {
                    crate::scan_host::run_host_op_with_cache(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        desc,
                        param_operands,
                        Some(&mut host_cache),
                    );
                }
                Step::CpuIndexing { thunk } => {
                    crate::scan_host::run_indexing(&self.arena, &dev.device, &dev.queue, thunk);
                }
                Step::ConcatHost {
                    dst_byte_off,
                    outer,
                    inner,
                    total_axis,
                    inputs,
                    param_operands,
                } => {
                    crate::scan_host::run_concat_host_cached(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *dst_byte_off,
                        *outer,
                        *inner,
                        *total_axis,
                        inputs,
                        param_operands,
                        Some(&mut host_cache),
                    );
                }
                Step::ConcatHostPieces {
                    dst_byte_off,
                    outer,
                    inner,
                    total_axis,
                    inputs,
                    starts,
                    param_operands,
                } => {
                    crate::scan_host::run_concat_host_pieces(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *dst_byte_off,
                        *outer,
                        *inner,
                        *total_axis,
                        inputs,
                        starts,
                        param_operands,
                        /*clear=*/ false,
                    );
                }
                Step::TransposeHost {
                    in_byte_off,
                    out_byte_off,
                    in_dims,
                    out_dims,
                    in_strides,
                    param_operand,
                } => {
                    crate::scan_host::run_transpose_host_cached(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *in_byte_off,
                        *out_byte_off,
                        in_dims,
                        out_dims,
                        in_strides,
                        *param_operand,
                        Some(&mut host_cache),
                    );
                }
                Step::NarrowHost {
                    in_byte_off,
                    out_byte_off,
                    outer,
                    inner,
                    axis_in_size,
                    start,
                    axis_out_size,
                    param_operand,
                } => {
                    crate::scan_host::run_narrow_host_cached(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *in_byte_off,
                        *out_byte_off,
                        *outer,
                        *inner,
                        *axis_in_size,
                        *start,
                        *axis_out_size,
                        *param_operand,
                        Some(&mut host_cache),
                    );
                }
                Step::ExpandHost {
                    in_byte_off,
                    out_byte_off,
                    in_dims,
                    out_dims,
                    param_operand,
                } => {
                    crate::scan_host::run_expand_host_cached(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *in_byte_off,
                        *out_byte_off,
                        in_dims,
                        out_dims,
                        *param_operand,
                        Some(&mut host_cache),
                    );
                }
                Step::WelchPeaksHost { .. } | Step::LogMelHost { .. } => {
                    unreachable!("tail-host audio ops run after GPU wait")
                }
                Step::Im2ColHost {
                    x_byte_off,
                    col_byte_off,
                    n,
                    c_in,
                    h,
                    w,
                    h_out,
                    w_out,
                    kh,
                    kw,
                    sh,
                    sw,
                    ph,
                    pw,
                    dh,
                    dw_dil,
                } => {
                    crate::im2col_host::run_im2col(
                        &self.arena,
                        &dev.device,
                        &dev.queue,
                        *x_byte_off as usize,
                        *col_byte_off as usize,
                        *n,
                        *c_in,
                        *h,
                        *w,
                        *h_out,
                        *w_out,
                        *kh,
                        *kw,
                        *sh,
                        *sw,
                        *ph,
                        *pw,
                        *dh,
                        *dw_dil,
                    );
                }
                Step::RngNormalHost {
                    dst_byte_off,
                    len,
                    mean,
                    scale,
                    key,
                    op_seed,
                } => {
                    let opts = *self.rng.read().expect("rng lock");
                    match opts.backend {
                        mahbot_rlx_ir::RngBackend::Philox | mahbot_rlx_ir::RngBackend::Zero => {
                            let zero = matches!(opts.backend, mahbot_rlx_ir::RngBackend::Zero);
                            let (seed_lo, seed_hi) = if zero {
                                (0u32, 0u32)
                            } else {
                                let seed = mahbot_rlx_ir::combine_seed(opts.seed, *key);
                                ((seed & 0xFFFF_FFFF) as u32, (seed >> 32) as u32)
                            };
                            let kern = if zero {
                                crate::kernels::rng_fill_zero_kernel(&dev.device)
                            } else {
                                crate::kernels::rng_normal_philox_kernel(&dev.device)
                            };
                            wgpu_rng_dispatch(
                                &dev.device,
                                &dev.queue,
                                &self.arena,
                                &mut host_cache,
                                kern,
                                *dst_byte_off,
                                *len,
                                *mean,
                                *scale,
                                seed_lo,
                                seed_hi,
                            );
                        }
                        mahbot_rlx_ir::RngBackend::Ort | mahbot_rlx_ir::RngBackend::Bnns => {
                            crate::rng_host::run_rng_normal(
                                &self.arena,
                                &dev.device,
                                &dev.queue,
                                *dst_byte_off as usize,
                                *len as usize,
                                *mean,
                                *scale,
                                *key,
                                *op_seed,
                                opts,
                            );
                        }
                    }
                }
                Step::RngUniformHost {
                    dst_byte_off,
                    len,
                    low,
                    high,
                    key,
                    op_seed,
                } => {
                    let opts = *self.rng.read().expect("rng lock");
                    match opts.backend {
                        mahbot_rlx_ir::RngBackend::Philox | mahbot_rlx_ir::RngBackend::Zero => {
                            let zero = matches!(opts.backend, mahbot_rlx_ir::RngBackend::Zero);
                            let (seed_lo, seed_hi) = if zero {
                                (0u32, 0u32)
                            } else {
                                let seed = mahbot_rlx_ir::combine_seed(opts.seed, *key);
                                ((seed & 0xFFFF_FFFF) as u32, (seed >> 32) as u32)
                            };
                            let kern = if zero {
                                crate::kernels::rng_fill_zero_kernel(&dev.device)
                            } else {
                                crate::kernels::rng_uniform_philox_kernel(&dev.device)
                            };
                            wgpu_rng_dispatch(
                                &dev.device,
                                &dev.queue,
                                &self.arena,
                                &mut host_cache,
                                kern,
                                *dst_byte_off,
                                *len,
                                *low,
                                *high,
                                seed_lo,
                                seed_hi,
                            );
                        }
                        mahbot_rlx_ir::RngBackend::Ort | mahbot_rlx_ir::RngBackend::Bnns => {
                            crate::rng_host::run_rng_uniform(
                                &self.arena,
                                &dev.device,
                                &dev.queue,
                                *dst_byte_off as usize,
                                *len as usize,
                                *low,
                                *high,
                                *key,
                                *op_seed,
                                opts,
                            );
                        }
                    }
                }
                _ => break,
            }
            if bypasses_host_cache {
                clear_mirror(&mut host_cache, &self.arena, dev);
            }
            let submit_only = gguf_step_is_gpu_only(
                &self.schedule[step_i],
                self.active_extent,
                self.dequant_slab,
            );
            step_i += 1;
            // Host paths stage with `queue.write_buffer` (no submit). Flush deferred mirrors before the next
            // GPU compute pass so kernels see host results on discrete Vulkan/DX12.
            let next_i = self.next_live_step(step_i);
            if next_i < self.schedule.len() {
                if !self.step_breaks_batch(next_i, &scale, one_op_per_pass, &host_cache, dev) {
                    if host_cache.has_deferred_writes() {
                        deliver_deferred(&mut host_cache, &self.arena, dev);
                    }
                    crate::backend::note_device_wait();
                    if !submit_only {
                        let _ = dev.device.poll(wgpu::PollType::wait_indefinitely());
                    }
                }
            } else if host_cache.has_deferred_writes() {
                deliver_deferred(&mut host_cache, &self.arena, dev);
                crate::backend::note_device_wait();
                let _ = dev.device.poll(wgpu::PollType::wait_indefinitely());
            } else {
                crate::backend::note_device_wait();
                if !submit_only {
                    let _ = dev.device.poll(wgpu::PollType::wait_indefinitely());
                }
            }
        }

        report.end_of_schedule(step_i, &self.schedule);

        if host_cache.has_deferred_writes() {
            deliver_deferred(&mut host_cache, &self.arena, dev);
            crate::backend::note_device_wait();
            let _ = dev.device.poll(wgpu::PollType::wait_indefinitely());
        }

        self.debug_scans_after_run(dev);

        // `dispatch_only` (snapshot replay, and `RLX_BENCH_DISPATCH_ONLY`) must stop here too: a schedule
        // that ENDS on a host step — a GGUF LM head — never reaches the GPU-section early return, so
        // without this the blocking read below would run for a caller that asked for no readback.
        if mahbot_rlx_ir::env::flag("RLX_BENCH_DISPATCH_ONLY") || self.dispatch_only {
            self.arm_static_once();
            return self
                .graph
                .outputs
                .iter()
                .map(|&id| {
                    let n = self.graph.node(id).shape.num_elements().unwrap_or(0);
                    vec![0.0; n]
                })
                .collect();
        }
        self.arm_static_once();
        // A schedule that ends on a host step reads back here, not in the GPU section, so the handle feeds
        // have to be made here too. Without them a resident trainer's `p' / m' / v'` never reached the
        // next step's inputs: on NVIDIA Vulkan, where this graph's last step is host-staged, `b` never
        // moved and the Adam moments froze after step 1, while Metal (ending on a GPU step) was exact.
        if !self.gpu_handle_feeds.is_empty() {
            let mut enc = dev
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("mahbot-rlx-wgpu handle feeds after host tail"),
                });
            self.propagate_gpu_handle_feeds_on_gpu(dev, &mut enc);
            dev.queue.submit(std::iter::once(enc.finish()));
        }
        report.open(Phase::Readback, step_i, &self.schedule);
        let plan = self.readback_plan();
        let out_ids: Vec<_> = plan.iter().map(|&i| self.graph.outputs[i]).collect();
        let partial = {
            let mut staging = self.staging();
            read_f32_many_pooled(&self.arena, &dev.device, &dev.queue, &out_ids, &mut staging)
        };
        self.pack_readback_outputs(&plan, partial)
    }
}

fn deliver_deferred(
    host_cache: &mut mahbot_rlx_gpu_host::HostTensorCache,
    arena: &crate::buffer::Arena,
    dev: &crate::device::WgpuDevice,
) {
    let mut a = crate::host_stage::WgpuArena {
        arena,
        device: &dev.device,
        queue: &dev.queue,
        size_bytes: 0,
    };
    host_cache.flush_to_device(&mut a);
}

/// The route a copy `step` takes on `arena` and the current switches, or `None` for every other
/// step kind. `deferred_writes` is the mirror's own answer, so a copy with a pending host write can
/// never answer [`CopyRoute::Device`].
pub(crate) fn copy_route_for(
    step: &Step,
    arena: &crate::buffer::Arena,
    device: &wgpu::Device,
    deferred_writes: bool,
) -> Option<CopyRoute> {
    let (src, dst, nbytes) = step.copy_geometry()?.extent();
    Some(buffer_copy_route(&CopyRouteInputs {
        src,
        dst,
        nbytes,
        arena_size: arena.size as u64,
        max_binding: device.limits().max_storage_buffer_binding_size,
        shard_size: arena.shard_size as u64,
        weight_operand: crate::buffer::is_weight_off(src as usize)
            || crate::buffer::is_weight_off(dst as usize),
        deferred_writes,
        force_host: mahbot_rlx_ir::env::flag("RLX_WGPU_HOST_BUFFER_COPY"),
    }))
}

fn clear_mirror(
    host_cache: &mut mahbot_rlx_gpu_host::HostTensorCache,
    arena: &Arena,
    dev: &crate::device::WgpuDevice,
) {
    deliver_deferred(host_cache, arena, dev);
    host_cache.clear();
}

/// One-shot on-device Philox / Zero RNG fill (no host round-trip): binds a 256-byte-aligned arena
/// window plus a params uniform, dispatches `kern` (`rng_philox.wgsl`), then marks the region
/// GPU-dirty so later host reads re-fetch.
#[allow(clippy::too_many_arguments)]
fn wgpu_rng_dispatch(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    arena: &Arena,
    host_cache: &mut mahbot_rlx_gpu_host::HostTensorCache,
    kern: &crate::kernels::Kernel,
    dst_byte_off: u32,
    len: u32,
    a: f32,
    b: f32,
    seed_lo: u32,
    seed_hi: u32,
) {
    if len == 0 {
        return;
    }
    let dst = dst_byte_off as u64;
    let max_binding = device.limits().max_storage_buffer_binding_size;
    let hi = dst + (len as u64) * 4;
    let mut base = (dst / 256) * 256;
    let span = hi.saturating_sub(base).max(1);
    let mut size = span.div_ceil(256) * 256;
    size = size.max(256).min(max_binding);
    if base.saturating_add(size) > arena.size as u64 {
        base = (arena.size as u64).saturating_sub(size);
        base = (base / 256) * 256;
    }
    let p = crate::kernels::RngParams {
        n: len,
        out_off: ((dst - base) / 4) as u32,
        a,
        b,
        seed_lo,
        seed_hi,
        _p0: 0,
        _p1: 0,
    };
    let u = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mahbot-rlx-wgpu rng uniform"),
        size: std::mem::size_of::<crate::kernels::RngParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&u, 0, bytemuck::bytes_of(&p));
    let bg = bind_arena_window(device, kern, arena, base, size, &u);
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("mahbot-rlx-wgpu rng"),
    });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("mahbot-rlx-wgpu rng pass"),
            ..Default::default()
        });
        pass.set_pipeline(&kern.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        let (gx, gy, gz) = dispatch_dims(len, 64);
        pass.dispatch_workgroups(gx, gy, gz);
    }
    crate::backend::note_device_submit();
    queue.submit(std::iter::once(enc.finish()));
    crate::backend::note_device_wait();
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    host_cache.invalidate(dst as usize);
}

/// The staging buffer a device-side row move bounces through: `copy_buffer_to_buffer` cannot copy
/// within one buffer, so each row lands here and is copied back out.
fn create_row_staging(dev: &crate::device::WgpuDevice, bytes: u64) -> wgpu::Buffer {
    dev.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mahbot-rlx-wgpu row staging"),
        size: bytes,
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// A `DequantMatmulGguf` step that will take the scratch-free fused GEMV — the same condition the
/// executor uses to pick it — rather than a path that reads the arena back to the CPU. Copied by
/// `copy` with the destination its own binding ([`crate::kernels::two_window_kernel`]) —
/// `copy_buffer_to_buffer` cannot copy within one buffer, and the host path blocks (the browser
/// refuses it).
fn buffer_copy_two_windows(
    arena: &crate::buffer::Arena,
    src: u64,
    dst: u64,
    nbytes: u64,
) -> Option<((u64, u64), (u64, u64))> {
    if !arena.is_sharded()
        || nbytes == 0
        || crate::buffer::is_weight_off(src as usize)
        || crate::buffer::is_weight_off(dst as usize)
        || crate::device::coop_discrete_backend()
        || mahbot_rlx_ir::env::flag("RLX_WGPU_HOST_BUFFER_COPY")
        || mahbot_rlx_ir::env::flag("RLX_WGPU_NO_TWO_WINDOW")
    {
        return None;
    }
    let s = arena.shard_size as u64;
    let (sa, sb) = (src / s, (src + nbytes - 1) / s);
    let (da, db) = (dst / s, (dst + nbytes - 1) / s);
    if sa != sb || da != db || sa == da {
        return None;
    }
    let win = |lo: u64| {
        let base = lo / 256 * 256;
        let size = (lo + nbytes - base).div_ceil(256) * 256;
        (base, size.min((lo / s + 1) * s - base))
    };
    Some((win(src), win(dst)))
}

fn encode_two_window_copy(
    arena: &crate::buffer::Arena,
    dev: &crate::device::WgpuDevice,
    enc: &mut wgpu::CommandEncoder,
    src: u64,
    dst: u64,
    nbytes: u64,
    (w0, w1): ((u64, u64), (u64, u64)),
) {
    let elems = (nbytes / 4).max(1) as u32;
    let p = CopyParams {
        n: elems,
        in_off: ((src - w0.0) / 4) as u32,
        out_off: ((dst - w1.0) / 4) as u32,
        rows: 1,
        in_stride: 0,
        out_stride: 0,
        _p0: 0,
        _p1: 0,
    };
    let ck = crate::kernels::two_window_kernel(&dev.device, "copy");
    let u = dev.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mahbot-rlx-wgpu two-window copy uniform"),
        size: std::mem::size_of::<CopyParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    dev.queue.write_buffer(&u, 0, bytemuck::bytes_of(&p));
    let bg = super::bind_two_windows(&dev.device, ck, arena, w0, w1, &u);
    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("mahbot-rlx-wgpu two-window copy pass"),
        ..Default::default()
    });
    pass.set_pipeline(&ck.pipeline);
    pass.set_bind_group(0, &bg, &[]);
    let (gx, gy, gz) = dispatch_dims(elems, 64);
    pass.dispatch_workgroups(gx, gy, gz);
}

/// The column extent a matmul step's kernel selection reads: C's row stride and the kernel pick
/// read it; the dispatch grids read `n`, the chunk dispatched.
fn geometry_extent(n: u32, n_geometry: u32) -> u32 {
    if n_geometry == 0 { n } else { n_geometry }
}

fn weight_to_act_copy(src: u64, dst: u64) -> bool {
    crate::buffer::is_weight_off(src as usize)
        && !crate::buffer::is_weight_off(dst as usize)
        && !mahbot_rlx_ir::env::flag("RLX_WGPU_HOST_BUFFER_COPY")
}

/// GPU copy within the activation arena, or `None` when it has to stage through the host: an
/// operand in the weight buffer, a sharded arena, a span wider than one storage binding, a discrete
/// cooperative-matrix backend, or `RLX_WGPU_HOST_BUFFER_COPY`. The same decision the step's own GPU
/// path makes, minus pending host writes — which a step encoded mid-section never has.
fn buffer_copy_gpu_window(
    arena: &crate::buffer::Arena,
    src: u64,
    dst: u64,
    nbytes: u64,
    max_binding: u64,
) -> Option<(u64, u64)> {
    if crate::buffer::is_weight_off(src as usize)
        || crate::buffer::is_weight_off(dst as usize)
        || arena.is_sharded()
        || crate::device::coop_discrete_backend()
        || mahbot_rlx_ir::env::flag("RLX_WGPU_HOST_BUFFER_COPY")
    {
        return None;
    }
    let lo = src.min(dst);
    let hi = src.saturating_add(nbytes).max(dst.saturating_add(nbytes));
    if hi.saturating_sub(lo) > max_binding {
        return None;
    }
    // The window must cover [base, hi] with `base` floored to 256 B (≤ lo); sizing from `lo` instead
    // clips a copy that straddles a 256 B boundary.
    let mut base = (lo / 256) * 256;
    let span = hi.saturating_sub(base).max(1);
    let size = (span.div_ceil(256) * 256).max(256).min(max_binding);
    if base.saturating_add(size) > arena.size as u64 {
        base = ((arena.size as u64).saturating_sub(size) / 256) * 256;
    }
    Some((base, size))
}

fn gguf_step_is_gpu_only(
    step: &Step,
    active_extent: Option<(usize, usize)>,
    slab: crate::gguf_gpu::DequantSlab,
) -> bool {
    let Step::DequantMatmulGguf {
        m,
        k,
        scheme_id,
        x_byte_off,
        ..
    } = step
    else {
        return false;
    };
    let m = match active_extent {
        Some((a, u)) if u > 0 => (*m as usize * a).div_ceil(u).min(*m as usize),
        _ => *m as usize,
    };
    crate::gguf_gpu::select_path(m, *k as usize, *scheme_id, *x_byte_off as usize, slab)
        != crate::gguf_gpu::DequantMatmulPath::Host
}

fn profile_label(step: &Step) -> &'static str {
    match step {
        Step::Matmul {
            m,
            k,
            n,
            batch,
            compute_precision,
            ..
        } => {
            crate::step_profile::intern(format!("matmul {batch}x{m}x{k}x{n} {compute_precision:?}"))
        }
        Step::Attention { params, .. } => crate::step_profile::intern(format!(
            "attention q{} k{} h{} d{}",
            params.seq_q, params.seq_k, params.heads, params.head_dim
        )),
        Step::Narrow { params } => crate::step_profile::intern(format!(
            "narrow total{} o{} i{} ax{}->{}@{}",
            params.total,
            params.outer,
            params.inner,
            params.axis_in_size,
            params.axis_out_size,
            params.start
        )),
        Step::Concat { params } => crate::step_profile::intern(format!(
            "concat total{} o{} i{} ax{}->{}",
            params.total, params.outer, params.inner, params.axis_in_size, params.axis_out_size
        )),
        other => step_name(other),
    }
}
