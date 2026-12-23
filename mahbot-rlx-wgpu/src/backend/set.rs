// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::device::wgpu_device;
use std::collections::HashMap;

use super::*;

impl WgpuExecutable {
    pub fn set_rng(&mut self, rng: mahbot_rlx_ir::RngOptions) {
        *self.rng.write().expect("rng lock") = rng;
    }

    pub fn set_active_extent(&mut self, extent: Option<(usize, usize)>) {
        self.active_extent = extent;
    }

    fn invalidate_static_weight_packs(&mut self) {
        self.static_once_done = false;
    }

    pub fn set_param(&mut self, name: &str, data: &[f32]) {
        self.invalidate_static_weight_packs();
        const STASH_MAX_BYTES: usize = 16 * 1024 * 1024;
        if self.host_mirror_reads(name) && data.len() * 4 <= STASH_MAX_BYTES {
            self.stashed_params.insert(name.to_string(), data.to_vec());
        }
        if self.coop_f16_vk {
            crate::coop_f16_vk::refresh_wide_b_flag(&mut self.coop_f16_vk_wide_b, name, data);
        }
        if self.unresolved.is_some() {
            self.buffer_pending_param(name, data);
            return;
        }
        let dev = wgpu_device().expect("mahbot-rlx-wgpu: device gone");
        if let Some(&id) = self.param_offsets.get(name)
            && self.arena.has(id)
        {
            self.arena.write_f32(&dev.queue, id, data);
        }
        self.note_param_written(name, dev);
    }

    /// Mark `name` as handed over, and settle the graph's upload once every parameter it declares has
    /// been — the only signal a load leaves, since `set_param` arrives per tensor and nothing marks the
    /// last one. Keyed by node so a parameter costs no allocation.
    fn note_param_written(&mut self, name: &str, dev: &crate::device::WgpuDevice) {
        let Some(&id) = self.param_offsets.get(name) else {
            return;
        };
        if self.written_params.insert(id) && self.written_params.len() == self.param_offsets.len() {
            crate::buffer::settle_uploads(dev);
        }
    }

    fn host_mirror_reads(&self, name: &str) -> bool {
        self.coop_f16_host_activations
            .iter()
            .any(|(_, _, src)| src == name)
    }

    pub fn host_param_stash_bytes(&self) -> usize {
        self.stashed_params.values().map(|v| v.len() * 4).sum()
    }

    /// Give this executable the parameter bytes `other` holds on the device. Left alone: a name one of
    /// the two arenas cannot hold the parameter's own bytes for (the parent never bound it, another
    /// storage tightened the bound, or this clone has no slot for it); a bf16-packed weight, whose
    /// bytes are in a side buffer only its own writer fills — a hole this copy inherits from the stash,
    /// which [`Self::set_param_bf16_packed`] never fed either; and a parameter the shared weight buffer
    /// already holds for this scope.
    pub(super) fn copy_params_from(&mut self, other: &Self) {
        let Some(dev) = wgpu_device() else {
            return;
        };
        for (name, &src_id) in &other.param_offsets {
            let Some(&dst_id) = self.param_offsets.get(name) else {
                continue;
            };
            if !other.arena.has(src_id) || !self.arena.has(dst_id) {
                continue;
            }
            if other.arena.is_bf16_packed(src_id) || self.arena.is_bf16_packed(dst_id) {
                continue;
            }
            // What moves is the parameter's own storage — from its declared type and element count, not from
            // the plan's f32 slot (a packed parameter holds one byte per element where the slot counts four,
            // so a copy of the slot would run into the next one) and not from `param_storage`'s bound, which a
            // second storage reaching the same offset tightens: an f32 read of a length that bound cut below a
            // word would panic in the decode, and a shorter aligned one would copy a truncated parameter. A
            // bound either side records that cannot hold the parameter's own bytes is refused rather than cut
            // to fit.
            let (Some((src_off, src_storage)), Some((_, dst_storage))) =
                (other.param_storage(name), self.param_storage(name))
            else {
                continue;
            };
            let node = other.graph.node(src_id);
            let (Some(ne), dtype) = (node.shape.num_elements(), node.shape.dtype()) else {
                continue;
            };
            let len = crate::buffer::weight_param_bytes(dtype, ne);
            if len == 0 || len > src_storage.bytes || len > dst_storage.bytes {
                continue;
            }
            // A mirrored name defeats the pool skip: its payload must be on the host, where the pool cannot
            // put it.
            if !self.host_mirror_reads(name) && self.param_resident(name, len) {
                continue;
            }
            if dtype == mahbot_rlx_ir::DType::F32 {
                let words = {
                    let mut staging = self.staging();
                    other
                        .arena
                        .read_f32_ranges(
                            &dev.device,
                            &dev.queue,
                            &[(src_off, len, 4)],
                            &mut staging,
                        )
                        .pop()
                        .expect("one answer per range asked")
                };
                self.set_param(name, &words);
            } else {
                let bytes = other
                    .arena
                    .read_bytes_range(&dev.device, &dev.queue, src_off, len);
                self.set_param_bytes(name, &bytes);
            }
        }
        self.coop_f16_vk_wide_b
            .clone_from(&other.coop_f16_vk_wide_b);
    }

    fn buffer_pending_param(&mut self, name: &str, data: &[f32]) {
        self.pending_params.insert(name.to_string(), data.to_vec());
        self.pending_params_dirty = true;
    }

    fn buffer_pending_param_bytes(&mut self, name: &str, data: &[u8]) {
        self.pending_param_bytes
            .insert(name.to_string(), data.to_vec());
        self.pending_params_dirty = true;
    }

    pub fn set_param_bytes(&mut self, name: &str, data: &[u8]) {
        self.invalidate_static_weight_packs();
        if self.unresolved.is_some() {
            self.buffer_pending_param_bytes(name, data);
            return;
        }
        let dev = wgpu_device().expect("mahbot-rlx-wgpu: device gone");
        if let Some(&id) = self.param_offsets.get(name)
            && self.arena.has(id)
        {
            self.arena
                .write_bytes_range(&dev.queue, self.arena.offset(id), data);
        }
        self.note_param_written(name, dev);
    }

    fn param_storage(&self, name: &str) -> Option<(usize, crate::buffer::ParamStorage)> {
        if self.unresolved.is_some() {
            return None;
        }
        let &id = self.param_offsets.get(name)?;
        if !self.arena.has(id) {
            return None;
        }
        let base = self.arena.offset(id);
        Some((base, self.arena.param_storage_at(base)?))
    }

    /// Upload one piece of a raw-bytes Param, `byte_offset` bytes into its storage — what a caller that
    /// never holds the whole parameter writes it with. Both the bound and the completion test are the
    /// parameter's *storage* bytes, not the plan's f32 slot: a packed U8/I8 parameter holds one byte
    /// per element where the slot counts four, so a bound taken from the slot would admit a piece four
    /// times the parameter's length — written past its end into whatever the weight buffer placed next
    /// — and a completion test against it would never fire.
    pub fn set_param_range(&mut self, name: &str, byte_offset: usize, data: &[u8]) -> bool {
        let Some((base, storage)) = self.param_storage(name) else {
            return false;
        };
        let (Some(end), Some(at)) = (
            byte_offset.checked_add(data.len()),
            base.checked_add(byte_offset),
        ) else {
            return false;
        };
        if end > storage.bytes {
            return false;
        }
        self.invalidate_static_weight_packs();
        let dev = wgpu_device().expect("mahbot-rlx-wgpu: device gone");
        let completes = self.range_complete(base, storage.bytes, byte_offset, end);
        self.arena
            .write_bytes_recording(&dev.queue, at, data, completes.then_some(base));
        if completes {
            self.note_param_written(name, dev);
        }
        true
    }

    /// Whether `[lo, hi)` — offsets into the parameter's storage, not into the arena — closes the
    /// coverage of the parameter whose storage starts at `base` and is `bytes` long, whatever order its
    /// pieces arrived in: the union of what this executable has written for it must be `[0, bytes)`
    /// before it may be claimed. Completion is a property of the pieces rather than of which one
    /// carries the storage's last byte, so a walk that reads the pieces in file order cannot claim a
    /// parameter whose earlier piece never landed.
    fn range_complete(&mut self, base: usize, bytes: usize, lo: usize, hi: usize) -> bool {
        let ranges = self.range_coverage.entry(base).or_default();
        ranges.push((lo, hi));
        ranges.sort_unstable();
        let mut covered = 0usize;
        for &(lo, hi) in ranges.iter() {
            if lo > covered {
                return false;
            }
            covered = covered.max(hi);
        }
        if covered != bytes {
            return false;
        }
        self.range_coverage.remove(&base);
        true
    }

    /// Whether `name`'s bytes were already put there by another compile of this scope, so a caller
    /// holding a copy only to hand it over may drop it instead of uploading. `len` is the parameter's
    /// storage length in bytes, the same figure [`Self::set_param_range`] measures completion against;
    /// a length the parameter does not have answers `false`, which costs the caller the upload rather
    /// than refusing it.
    pub fn param_resident(&self, name: &str, len: usize) -> bool {
        let Some((off, storage)) = self.param_storage(name) else {
            return false;
        };
        crate::buffer::is_weight_off(off)
            && storage.bytes == len
            && self.arena.weight_write_resident(off)
    }

    pub fn set_param_bf16_packed(&mut self, name: &str, data: &[u8]) -> bool {
        self.invalidate_static_weight_packs();
        if self.unresolved.is_some() {
            return false;
        }
        let Some(&id) = self.param_offsets.get(name) else {
            return false;
        };
        if self.arena.has(id) && self.arena.is_bf16_packed(id) {
            let dev = wgpu_device().expect("mahbot-rlx-wgpu: device gone");
            self.arena.write_bf16_packed(&dev.queue, id, data);
            self.note_param_written(name, dev);
            true
        } else {
            false
        }
    }

    pub fn set_gpu_handle_feed(&mut self, handle_name: &str, output_index: usize) -> bool {
        if !self.can_bind_gpu_handle(handle_name) {
            return false;
        }
        self.gpu_handle_feeds
            .insert(handle_name.to_string(), output_index);
        true
    }

    /// Adopt `other`'s weight buffer instead of keeping our own copy: one GPU copy of the packed
    /// weights then backs both executables (decode rungs, prefill and decode). `other` must already
    /// hold its weights.
    pub fn share_weights_from(&mut self, other: &Self) -> bool {
        if self.unresolved.is_some() || other.unresolved.is_some() {
            return false;
        }
        let (dst, src) = (&self.arena, &other.arena);
        let (Some(dst_buf), Some(src_buf)) =
            (dst.weight_buffer.as_ref(), src.weight_buffer.as_ref())
        else {
            return false;
        };
        if dst.weight_shard_size != src.weight_shard_size
            || dst_buf.size() != src_buf.size()
            || dst.weight_extra_shards.len() != src.weight_extra_shards.len()
            || dst
                .weight_extra_shards
                .iter()
                .zip(&src.weight_extra_shards)
                .any(|(a, b)| a.size() != b.size())
        {
            return false;
        }
        fn parked(exe: &WgpuExecutable) -> Option<HashMap<&str, usize>> {
            let mut out = HashMap::new();
            for (name, id) in &exe.param_offsets {
                if let Some(&off) = exe.arena.weight_offsets.get(id) {
                    out.insert(name.as_str(), off);
                }
            }
            (!out.is_empty()).then_some(out)
        }
        match (parked(self), parked(other)) {
            (Some(a), Some(b)) if a == b => {}
            _ => return false,
        }
        if mahbot_rlx_ir::env::flag("RLX_WGPU_SHARD_LOG") {
            eprintln!(
                "[mahbot-rlx-wgpu] adopted a shared weight buffer ({:.1} MiB)",
                src_buf.size() as f64 / (1u64 << 20) as f64
            );
        }
        self.arena.weight_buffer = Some(src_buf.clone());
        self.arena.weight_extra_shards = src.weight_extra_shards.clone();
        self.invalidate_static_weight_packs();
        true
    }

    pub fn save_inputs(&mut self, names: &[&str]) -> bool {
        if self.unresolved.is_some() || self.arena.is_sharded() {
            return false;
        }
        let mut spans = Vec::with_capacity(names.len());
        let mut total = 0u64;
        for name in names {
            let Some(&id) = self.input_offsets.get(*name) else {
                return false;
            };
            let off = self.arena.offset(id);
            if crate::buffer::is_weight_off(off) {
                return false;
            }
            let len = (*self.arena.lens.get(&id).unwrap_or(&0) as u64).div_ceil(4) * 4;
            spans.push((off, len, total));
            total += len.div_ceil(16) * 16;
        }
        let dev = wgpu_device().expect("mahbot-rlx-wgpu: device gone");
        let reuse = matches!(&self.saved_inputs, Some((b, _)) if b.size() >= total.max(16));
        if !reuse {
            let buf = dev.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mahbot-rlx-wgpu saved inputs"),
                size: total.max(16),
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.saved_inputs = Some((buf, Vec::new()));
        }
        let (buf, saved) = self.saved_inputs.as_mut().expect("saved inputs");
        let mut enc = dev
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mahbot-rlx-wgpu save inputs"),
            });
        for &(off, len, at) in &spans {
            let (src, local) = self.arena.resolve_act(off);
            enc.copy_buffer_to_buffer(src, local as u64, buf, at, len);
        }
        dev.queue.submit(std::iter::once(enc.finish()));
        *saved = spans;
        true
    }

    pub fn restore_inputs(&mut self) -> bool {
        let Some((buf, spans)) = self.saved_inputs.as_ref() else {
            return false;
        };
        if spans.is_empty() {
            return false;
        }
        let dev = wgpu_device().expect("mahbot-rlx-wgpu: device gone");
        let mut enc = dev
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mahbot-rlx-wgpu restore inputs"),
            });
        for &(off, len, at) in spans {
            let (dst, local) = self.arena.resolve_act(off);
            enc.copy_buffer_to_buffer(buf, at, dst, local as u64, len);
        }
        dev.queue.submit(std::iter::once(enc.finish()));
        true
    }

    pub fn prepare_resident_gpu_handle(&mut self, name: &str) -> bool {
        if !self.can_bind_gpu_handle(name) {
            return false;
        }
        self.gpu_handle_resident.insert(name.to_string());
        self.gpu_handles.entry(name.to_string()).or_default();
        true
    }

    /// Write f32 rows into a handle's slot at `row`: two bytes an element in a half slot, four in an
    /// f32 one. Refused, like [`Self::write_handle_bytes`], for a handle this executable does not
    /// hold, for a slot of one byte an element — a packed plane, where an f32 lane would land on four
    /// codes — and for a range past the rows the node declares.
    pub fn write_gpu_handle_rows(
        &mut self,
        name: &str,
        row: usize,
        row_elems: usize,
        rows: &[f32],
    ) -> bool {
        let Some(&id) = self.input_offsets.get(name) else {
            return false;
        };
        if self.arena.elem_bytes(id) == 1 {
            return false;
        }
        let Some((off, _)) = row
            .checked_mul(row_elems)
            .and_then(|start| self.arena_span_range(id, start, rows.len()))
        else {
            return false;
        };
        let Some(dev) = wgpu_device() else {
            return false;
        };
        if self.arena.elem_bytes(id) == 2 {
            self.arena.write_bytes_range(
                &dev.queue,
                off,
                &crate::buffer::f32_to_half_bytes(off, rows),
            );
        } else {
            self.arena
                .write_bytes_range(&dev.queue, off, bytemuck::cast_slice(rows));
        }
        self.prepare_resident_gpu_handle(name)
    }

    /// Write raw bytes into a handle's slot at `row`: the prompt seed hands over rows it has already
    /// packed, so nothing here converts a width. `row_bytes` is the slot's own row, and the range is
    /// `row * row_bytes .. + bytes.len()` of it — refused for a handle this executable does not hold,
    /// for a slot that is not one byte an element, for a zero row or a buffer that is not whole rows,
    /// and for a range past the rows the node declares. The write is what makes the handle resident,
    /// as it is for an f32 row.
    pub fn write_handle_bytes(
        &mut self,
        name: &str,
        row: usize,
        row_bytes: usize,
        bytes: &[u8],
    ) -> bool {
        let Some(&id) = self.input_offsets.get(name) else {
            return false;
        };
        if self.arena.elem_bytes(id) != 1
            || row_bytes == 0
            || !bytes.len().is_multiple_of(row_bytes)
        {
            return false;
        }
        let Some((off, _)) = row
            .checked_mul(row_bytes)
            .and_then(|start| self.arena_span_range(id, start, bytes.len()))
        else {
            return false;
        };
        let Some(dev) = wgpu_device() else {
            return false;
        };
        self.arena.write_bytes_range(&dev.queue, off, bytes);
        self.prepare_resident_gpu_handle(name)
    }
}
