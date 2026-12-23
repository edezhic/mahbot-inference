// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! wgpu adapter for the shared [`mahbot_rlx_gpu_host`] host-fallback staging trait.

use crate::buffer::Arena;
use mahbot_rlx_gpu_host::DeviceArena;

pub struct WgpuArena<'a> {
    pub arena: &'a Arena,
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub size_bytes: usize,
}

impl DeviceArena for WgpuArena<'_> {
    fn arena_bytes(&self) -> usize {
        self.size_bytes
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
