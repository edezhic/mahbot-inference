// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host-fallback staging trait and its wgpu arena adapter.
//!
//! Offsets are forwarded exactly as the callers passed them: some ops address the
//! arena in **bytes** (byte-pointer CPU kernels), others in **f32 elements**
//! (typed CPU kernels).

use crate::buffer::Arena;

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

pub struct WgpuArena<'a> {
    pub arena: &'a Arena,
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
}

impl<'a> WgpuArena<'a> {
    pub fn new(arena: &'a Arena, device: &'a wgpu::Device, queue: &'a wgpu::Queue) -> Self {
        Self {
            arena,
            device,
            queue,
        }
    }
}

impl DeviceArena for WgpuArena<'_> {
    fn arena_bytes(&self) -> usize {
        self.arena.size
    }

    fn sync(&mut self) {}

    fn dtoh(&mut self, byte_off: usize, dst: &mut [u8]) {
        let got = self
            .arena
            .read_bytes_range(self.device, self.queue, byte_off, dst.len());
        dst.copy_from_slice(&got);
    }

    fn htod(&mut self, byte_off: usize, src: &[u8]) {
        self.arena.write_bytes_range(self.queue, byte_off, src);
    }
}

pub(crate) fn dtoh_f32(a: &mut WgpuArena<'_>, byte_off: usize, n: usize) -> Vec<f32> {
    if n == 0 {
        return Vec::new();
    }
    let mut v = vec![0f32; n];
    a.dtoh(byte_off, bytemuck::cast_slice_mut(&mut v));
    v
}
