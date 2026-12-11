// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(target_os = "macos")]

use bytemuck::cast_slice;
use half::f16;

#[test]
fn matmul_coop16_matches_cpu_reference() {
    let dev = match mahbot_rlx_wgpu::device::wgpu_device() {
        Some(d) => d,
        None => {
            return;
        }
    };
    let feats = dev.device.features();
    if !feats.contains(wgpu::Features::SHADER_F16)
        || !feats.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
    {
        return;
    }
    let m: u32 = 64;
    let k: u32 = 32;
    let n: u32 = 64;
    let a_f32: Vec<f32> = (0..(m * k))
        .map(|i| ((i % 17) as f32) * 0.05 - 0.4)
        .collect();
    let w_f32: Vec<f32> = (0..(k * n))
        .map(|i| ((i % 13) as f32) * 0.03 - 0.2)
        .collect();
    let a_f16: Vec<f16> = a_f32.iter().map(|&v| f16::from_f32(v)).collect();
    let w_f16: Vec<f16> = w_f32.iter().map(|&v| f16::from_f32(v)).collect();
    let a_back: Vec<f32> = a_f16.iter().map(|h| h.to_f32()).collect();
    let w_back: Vec<f32> = w_f16.iter().map(|h| h.to_f32()).collect();
    let mut c_ref = vec![0.0f32; (m * n) as usize];
    for mi in 0..m as usize {
        for ni in 0..n as usize {
            let mut s = 0.0_f32;
            for ki in 0..k as usize {
                s += a_back[mi * k as usize + ki] * w_back[ki * n as usize + ni];
            }
            c_ref[mi * n as usize + ni] = s;
        }
    }
    let arena_bytes = (m * k * 4 + m * n * 4) as wgpu::BufferAddress;
    let arena = dev.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("coop test arena f32"),
        size: arena_bytes,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    dev.queue.write_buffer(&arena, 0, cast_slice(&a_f32));
    let w_bytes_slice: &[u8] =
        unsafe { std::slice::from_raw_parts(w_f16.as_ptr() as *const u8, w_f16.len() * 2) };
    let weights = dev.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("coop test weights"),
        size: w_bytes_slice.len() as wgpu::BufferAddress,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    dev.queue.write_buffer(&weights, 0, w_bytes_slice);
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct P {
        m: u32,
        k: u32,
        n: u32,
        a_off: u32,
        b_off: u32,
        c_off: u32,
        batch: u32,
        a_bs: u32,
        b_bs: u32,
        c_bs: u32,
        has_bias: u32,
        bias_off: u32,
        act_id: u32,
        _0: u32,
        _1: u32,
        _2: u32,
    }
    let p = P {
        m,
        k,
        n,
        a_off: 0,
        b_off: 0,
        c_off: m * k, // C is after A in arena
        batch: 1,
        a_bs: 0,
        b_bs: 0,
        c_bs: 0,
        has_bias: 0,
        bias_off: 0,
        act_id: 0xFFFF,
        _0: 0,
        _1: 0,
        _2: 0,
    };
    let params_buf = dev.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("coop test params"),
        size: std::mem::size_of::<P>() as wgpu::BufferAddress,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    dev.queue
        .write_buffer(&params_buf, 0, bytemuck::bytes_of(&p));
    let kernel = mahbot_rlx_wgpu::kernels::matmul_coop16_kernel(&dev.device)
        .expect("EXPERIMENTAL_COOPERATIVE_MATRIX was checked");
    let bg = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("coop test bg"),
        layout: &kernel.bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: arena.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: weights.as_entire_binding(),
            },
        ],
    });
    let mut enc = dev
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("coop test enc"),
        });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("coop test pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&kernel.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(n / 32, m / 32, 1);
    }
    let c_bytes = (m * n * 4) as wgpu::BufferAddress;
    let staging = dev.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("coop test stage"),
        size: c_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    enc.copy_buffer_to_buffer(&arena, (m * k * 4) as u64, &staging, 0, c_bytes);
    dev.queue.submit(std::iter::once(enc.finish()));
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        tx.send(r).unwrap();
    });
    let _ = dev.device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().unwrap();
    let mapped = slice.get_mapped_range().expect("buffer slice mapped");
    let c_gpu: Vec<f32> = cast_slice(&mapped).to_vec();
    drop(mapped);
    staging.unmap();
    let max_abs = c_ref
        .iter()
        .zip(&c_gpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let _max_rel = c_ref
        .iter()
        .zip(&c_gpu)
        .map(|(a, b)| {
            if a.abs() < 1e-6 {
                0.0
            } else {
                ((a - b) / a).abs()
            }
        })
        .fold(0f32, f32::max);
    assert!(
        max_abs < 5e-3,
        "coop16 matmul output drifted unreasonably far: max|Δ|={max_abs}"
    );
}
