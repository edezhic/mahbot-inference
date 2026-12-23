// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use mahbot_rlx_ir::NodeId;

use super::*;

impl WgpuExecutable {
    pub(crate) fn dispatch_arena_copy_bytes(
        &self,
        dev: &crate::device::WgpuDevice,
        enc: &mut wgpu::CommandEncoder,
        src_id: NodeId,
        dst_id: NodeId,
        nbytes: usize,
    ) {
        let src = self.arena.offset(src_id) as u64;
        let dst = self.arena.offset(dst_id) as u64;
        let nbytes = nbytes
            .min(self.arena.len_of(src_id))
            .min(self.arena.len_of(dst_id)) as u64;
        // A request of zero bytes, or one the clamp above shrinks to nothing because a slot is empty: a
        // copy of zero bytes moves nothing.
        if nbytes == 0 {
            return;
        }
        let elems = (nbytes / 4) as u32;
        let (lo, hi) = copy_span(src, dst, nbytes);
        let max_binding = dev.device.limits().max_storage_buffer_binding_size;
        let Some((base, size)) = copy_window(lo, hi, self.arena.size as u64, max_binding) else {
            panic!(
                "mahbot-rlx-wgpu arena copy spans {lo}..{hi} between offsets {src} and {dst} and no \
                 storage-binding window covers it: the window would exceed this adapter's \
                 {max_binding} B binding limit, or could not reach {hi}. The copy would have to \
                 be split."
            );
        };
        if mahbot_rlx_ir::env::flag("RLX_WGPU_FEED_TRACE") {
            eprintln!(
                "[copy] src={src} dst={dst} nbytes={nbytes} elems={elems} base={base} size={size} \
                 in_off={} out_off={} src_end_rel={} dst_end_rel={} window_elems={} arena={}",
                src.saturating_sub(base) / 4,
                dst.saturating_sub(base) / 4,
                (src + nbytes).saturating_sub(base),
                (dst + nbytes).saturating_sub(base),
                size / 4,
                self.arena.size,
            );
        }
        super::encode_arena_copy(
            dev,
            &self.arena,
            enc,
            src,
            dst,
            nbytes,
            base,
            size,
            super::RowMove::SINGLE,
            "mahbot-rlx-wgpu kv_feed_copy",
        );
    }

    #[allow(dead_code)]
    pub(crate) fn dispatch_arena_copy_between_nodes(
        &self,
        dev: &crate::device::WgpuDevice,
        enc: &mut wgpu::CommandEncoder,
        src_id: NodeId,
        dst_id: NodeId,
    ) {
        let nbytes = self.arena.len_of(src_id).min(self.arena.len_of(dst_id));
        self.dispatch_arena_copy_bytes(dev, enc, src_id, dst_id, nbytes);
    }
}
