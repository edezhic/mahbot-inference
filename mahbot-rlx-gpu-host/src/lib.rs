// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host-fallback kernels for the wgpu backend: ops without a native GPU kernel run
//! as `D2H → CPU → H2D`, and the only per-backend variation is the memcpy,
//! captured by [`DeviceArena`].
//!
//! Offsets are forwarded exactly as the callers passed them: some ops address the
//! arena in **bytes** (byte-pointer CPU kernels), others in **f32 elements**
//! (typed CPU kernels).

mod conv_bwd;
mod custom;
mod gguf;
mod mlx;
mod scan;
mod vision;

pub use conv_bwd::run_conv2d_backward_input;
pub use custom::{
    dtype_bytes_to_f32, f32_slots_to_dtype, has_host_kernel, host_slot_bytes, run_custom_host_bytes,
};
pub use gguf::{gguf_scheme_id, run_dequant_matmul_gguf, scheme_from_id, upload_param_bytes};
pub use mlx::{mlx_dequant_gpu_disabled, run_dequant_matmul_mlx};
pub use scan::{HostTensorCache, run_host_op_packed_cached};
pub use vision::{run_conv_transpose2d_nchw, run_layer_norm2d_nchw};

/// Staging interface a GPU backend implements over its device arena. Offsets are
/// **byte** offsets; `dtoh`/`htod` lengths are in bytes and must be 4-byte aligned.
pub trait DeviceArena {
    fn arena_bytes(&self) -> usize;
    fn sync(&mut self);
    fn dtoh(&mut self, byte_off: usize, dst: &mut [u8]);
    fn htod(&mut self, byte_off: usize, src: &[u8]);
}

/// Mirror the entire arena to a host byte buffer, run `f` against it (using the
/// arena's original byte offsets), then copy the whole buffer back.
#[inline]
pub(crate) fn with_whole_arena<A: DeviceArena>(a: &mut A, f: impl FnOnce(&mut [u8])) {
    let n = a.arena_bytes();
    a.sync();
    let mut host = vec![0u8; n];
    a.dtoh(0, &mut host);
    f(&mut host);
    a.htod(0, &host);
}

/// Read packed bytes that may start mid-f32-word: D2H the covering words, then
/// slice out the exact byte range.
#[inline]
pub fn dtoh_packed_bytes<A: DeviceArena>(a: &mut A, byte_off: usize, len: usize) -> Vec<u8> {
    if len == 0 {
        return Vec::new();
    }
    let start_f32 = byte_off / 4;
    let end_f32 = (byte_off + len).div_ceil(4);
    let mut words = vec![0u8; (end_f32 - start_f32) * 4];
    a.dtoh(start_f32 * 4, &mut words);
    words[byte_off % 4..byte_off % 4 + len].to_vec()
}

// ── Arena span staging ──────────────────────────────────────────────────────

/// Sync, copy `[span_start, span_end)` device→host (rounded out to f32 boundaries
/// so byte-oriented spans stay 4-aligned), run `body` against the staged host
/// slice (offsets must be span-relative), copy host→device. `span_start` is
/// f32-aligned.
#[inline]
pub(crate) fn stage_span<A: DeviceArena>(
    a: &mut A,
    span_start: usize,
    span_end: usize,
    body: impl FnOnce(&mut [u8]),
) {
    if span_end <= span_start {
        return;
    }
    a.sync();
    let span_start_f32 = span_start / 4;
    let span_end_f32 = span_end.div_ceil(4);
    let mut host = vec![0u8; (span_end_f32 - span_start_f32) * 4];
    a.dtoh(span_start_f32 * 4, &mut host);
    body(&mut host);
    a.htod(span_start_f32 * 4, &host);
}

pub fn run_reverse<A: DeviceArena>(
    a: &mut A,
    src: usize,
    dst: usize,
    dims: &[u32],
    rev_mask: &[bool],
    elem_bytes: usize,
) {
    let total: usize = dims.iter().map(|&d| d as usize).product::<usize>().max(1);
    let bytes = total * elem_bytes;
    let span_start = src.min(dst);
    let span_end = (src + bytes).max(dst + bytes);
    stage_span(a, span_start, span_end, |host| unsafe {
        mahbot_rlx_cpu::thunk::execute_reverse(
            src - span_start,
            dst - span_start,
            dims,
            rev_mask,
            elem_bytes,
            host.as_mut_ptr(),
        );
    });
}

/// `Op::ArgMax`, f32-encoded indices, over the middle `reduced` axis.
pub fn run_argreduce<A: DeviceArena>(
    a: &mut A,
    src: usize,
    dst: usize,
    outer: usize,
    reduced: usize,
    inner: usize,
) {
    let in_bytes = outer * reduced * inner * 4;
    let out_bytes = outer * inner * 4;
    let span_start = src.min(dst);
    let span_end = (src + in_bytes).max(dst + out_bytes);
    stage_span(a, span_start, span_end, |host| unsafe {
        mahbot_rlx_cpu::thunk::execute_argreduce_f32(
            src - span_start,
            dst - span_start,
            outer,
            reduced,
            inner,
            host.as_mut_ptr(),
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    struct VecArena {
        data: Vec<u8>,
    }
    impl DeviceArena for VecArena {
        fn arena_bytes(&self) -> usize {
            self.data.len()
        }
        fn sync(&mut self) {}
        fn dtoh(&mut self, byte_off: usize, dst: &mut [u8]) {
            dst.copy_from_slice(&self.data[byte_off..byte_off + dst.len()]);
        }
        fn htod(&mut self, byte_off: usize, src: &[u8]) {
            self.data[byte_off..byte_off + src.len()].copy_from_slice(src);
        }
    }

    #[test]
    fn gguf_packed_upload_rmw_and_aligned() {
        let mut arena = VecArena {
            data: vec![0u8; 16],
        };
        upload_param_bytes(&mut arena, 0, &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(&arena.data[..8], &[1, 2, 3, 4, 5, 6, 7, 8]);
        // Unaligned RMW splice of 3 bytes at offset 1.
        upload_param_bytes(&mut arena, 1, &[0xAA, 0xBB, 0xCC]);
        assert_eq!(arena.data[0], 1);
        assert_eq!(&arena.data[1..4], &[0xAA, 0xBB, 0xCC]);
        assert_eq!(&arena.data[4..8], &[5, 6, 7, 8]);
    }
}
