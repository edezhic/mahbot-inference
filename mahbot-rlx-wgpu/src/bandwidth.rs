// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Streaming bandwidth probe: the machine's read and copy ceilings on this device.

use mahbot_rlx_ir::Tick;

use crate::kernels::{CopyParams, copy_vec4_kernel, stream_read_kernel};

/// Bytes one direction of the copy moves: 65 535 workgroups
/// (`max_compute_workgroups_per_dimension`'s guaranteed floor) of 64 invocations, one `vec4<f32>`
/// each.
const BYTES_PER_DIRECTION: u64 = 65_535 * 64 * 16;

const WORKGROUPS: u32 = 65_535;

const READ_WORKGROUPS: u32 = 4096;

const READ_WORDS: u32 = 4;

const PASSES_PER_ROUND: usize = 8;

const ROUNDS: usize = 5;

const WARMUP_ROUNDS: usize = 16;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StreamReadParams {
    n: u32,
    words_per_thread: u32,
    _p1: u32,
    _p2: u32,
}

pub struct StreamCeiling {
    pub gb_s: f64,
    pub min_gb_s: f64,
    pub max_gb_s: f64,
    pub read_gb_s: f64,
    pub read_min_gb_s: f64,
    pub read_max_gb_s: f64,
    pub rounds: usize,
    pub bytes_per_direction: u64,
}

/// Why a probe produced no figure. Three readings a record must keep apart: a host with no adapter
/// has nothing to measure on, a device fault means the probe ran and its work failed, and a panic
/// means the probe itself came apart — the last two must not be recorded as the first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CeilingFailure {
    NoAdapter,
    DeviceWork(String),
    /// The probe panicked. Constructed by the caller that catches it, since only the caller can see a
    /// panic.
    Panicked(String),
}

impl CeilingFailure {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::NoAdapter => "no_adapter",
            Self::DeviceWork(_) => "device_work",
            Self::Panicked(_) => "panicked",
        }
    }

    /// The detail behind a device fault or a panic;
    #[must_use]
    pub fn reason(&self) -> Option<&str> {
        match self {
            Self::NoAdapter => None,
            Self::DeviceWork(reason) | Self::Panicked(reason) => Some(reason),
        }
    }
}

impl std::fmt::Display for CeilingFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoAdapter => write!(f, "no wgpu adapter"),
            Self::DeviceWork(reason) => write!(f, "device work failed: {reason}"),
            Self::Panicked(reason) => write!(f, "probe panicked: {reason}"),
        }
    }
}

/// Measure the copy and read ceilings on the process-global device. A caller that catches the
/// probe's panic records it as `Panicked`.
pub fn stream_ceiling() -> Result<StreamCeiling, CeilingFailure> {
    let Some(dev) = crate::device::wgpu_device() else {
        return Err(CeilingFailure::NoAdapter);
    };
    // The probe's own device work is fenced in an error scope: wgpu reports a validation failure by
    // dropping the command, not by aborting, so a bad buffer or binding must not read as a missing
    // adapter, nor as a plausible rate from a dispatch that never ran. `pop` returns a future and this
    // path is synchronous, so it is driven by `pollster` the way device bring-up is; a guard dropped
    // without popping pops itself, so a panic inside `measure` cannot leave the scope on the
    // process-global device.
    let scope = dev.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let measured = measure(dev);
    if let Some(error) = pollster::block_on(scope.pop()) {
        return Err(CeilingFailure::DeviceWork(format!(
            "validation error: {error}"
        )));
    }
    measured
}

fn measure(dev: &crate::device::WgpuDevice) -> Result<StreamCeiling, CeilingFailure> {
    let copy = copy_vec4_kernel(&dev.device);
    let bind = |layout: &wgpu::BindGroupLayout, bufs: &[&wgpu::Buffer]| {
        let entries: Vec<_> = bufs
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mahbot-rlx-wgpu stream ceiling bg"),
            layout,
            entries: &entries,
        })
    };
    let uniform = |bytes: &[u8]| {
        let u = dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mahbot-rlx-wgpu stream ceiling params"),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        dev.queue.write_buffer(&u, 0, bytes);
        u
    };

    let n = (BYTES_PER_DIRECTION / 4) as u32;
    let buf = dev.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mahbot-rlx-wgpu stream ceiling"),
        size: 2 * BYTES_PER_DIRECTION,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let copy_bg: Vec<_> = (0..2u32)
        .map(|half| {
            let p = CopyParams {
                n,
                in_off: half * n,
                out_off: (1 - half) * n,
                rows: 1,
                in_stride: 0,
                out_stride: 0,
                _p0: 0,
                _p1: 0,
            };
            bind(&copy.bgl, &[&buf, &uniform(bytemuck::bytes_of(&p))])
        })
        .collect();
    let mut rates = timed_rounds(
        dev,
        &copy.pipeline,
        &copy_bg,
        WORKGROUPS,
        PASSES_PER_ROUND as u64 * 2 * BYTES_PER_DIRECTION,
    )
    .map_err(CeilingFailure::DeviceWork)?;

    let read = stream_read_kernel(&dev.device);
    let n_vec4 = (BYTES_PER_DIRECTION / 16) as u32;
    let sink = dev.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mahbot-rlx-wgpu stream read sink"),
        size: READ_WORKGROUPS as u64 * 4,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let rp = StreamReadParams {
        n: n_vec4,
        words_per_thread: READ_WORDS,
        _p1: 0,
        _p2: 0,
    };
    let read_bg = bind(&read.bgl, &[&buf, &uniform(bytemuck::bytes_of(&rp)), &sink]);
    let mut read_rates = timed_rounds(
        dev,
        &read.pipeline,
        &[read_bg],
        READ_WORKGROUPS,
        PASSES_PER_ROUND as u64 * BYTES_PER_DIRECTION,
    )
    .map_err(CeilingFailure::DeviceWork)?;

    rates.sort_by(f64::total_cmp);
    read_rates.sort_by(f64::total_cmp);
    Ok(StreamCeiling {
        gb_s: rates[ROUNDS / 2],
        min_gb_s: rates[0],
        max_gb_s: rates[ROUNDS - 1],
        read_gb_s: read_rates[ROUNDS / 2],
        read_min_gb_s: read_rates[0],
        read_max_gb_s: read_rates[ROUNDS - 1],
        rounds: ROUNDS,
        bytes_per_direction: BYTES_PER_DIRECTION,
    })
}

fn timed_rounds(
    dev: &crate::device::WgpuDevice,
    pipeline: &wgpu::ComputePipeline,
    bgs: &[wgpu::BindGroup],
    workgroups: u32,
    bytes_per_round: u64,
) -> Result<Vec<f64>, String> {
    let mut rates = Vec::with_capacity(ROUNDS);
    for r in 0..WARMUP_ROUNDS + ROUNDS {
        let t0 = Tick::now();
        if !run_pass(dev, pipeline, &bgs[r % bgs.len()], workgroups) {
            return Err(format!("round {r}: the wait poll did not complete"));
        }
        if r >= WARMUP_ROUNDS {
            let ns = Tick::now().elapsed_ns(t0);
            if ns == 0 {
                return Err(format!("round {r}: the clock read zero"));
            }
            rates.push(bytes_per_round as f64 / (ns as f64 / 1e9) / 1e9);
        }
    }
    Ok(rates)
}

fn run_pass(
    dev: &crate::device::WgpuDevice,
    pipeline: &wgpu::ComputePipeline,
    bg: &wgpu::BindGroup,
    workgroups: u32,
) -> bool {
    let mut enc = dev
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mahbot-rlx-wgpu stream ceiling"),
        });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("mahbot-rlx-wgpu stream ceiling"),
            ..Default::default()
        });
        pass.set_pipeline(pipeline);
        for _ in 0..PASSES_PER_ROUND {
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
    }
    crate::backend::note_device_submit();
    dev.queue.submit([enc.finish()]);
    crate::backend::note_device_wait();
    dev.device.poll(wgpu::PollType::wait_indefinitely()).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    const READ_WORKGROUP_SIZE: u32 = 256;

    #[test]
    fn the_read_geometry_covers_the_half_it_reads() {
        let vec4_per_direction = BYTES_PER_DIRECTION / 16;
        assert!(
            crate::kernels::STREAM_READ_WGSL.contains("@workgroup_size(256)"),
            "the shader's workgroup size must match READ_WORKGROUP_SIZE"
        );
        let threads = READ_WORKGROUPS as u64 * READ_WORKGROUP_SIZE as u64;
        assert_eq!(
            threads * READ_WORDS as u64 - vec4_per_direction,
            64,
            "64 vec4 = 1 KiB over, inside one thread's sweep"
        );
    }

    #[test]
    #[ignore = "device measurement: prints the machine's ceilings, stores nothing"]
    fn the_stream_ceiling_is_measured_on_this_device() {
        if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, crate::is_available()) {
            return;
        }
        let dev = crate::device::wgpu_device().expect("adapter present");
        let c = stream_ceiling()
            .unwrap_or_else(|failure| panic!("the probe produced no ceiling: {failure}"));
        eprintln!(
            "device={} backend={:?} gb_s={:.1} min_gb_s={:.1} max_gb_s={:.1} \
             read_gb_s={:.1} read_min_gb_s={:.1} read_max_gb_s={:.1} \
             bytes_per_direction={} passes_per_round={}",
            dev.name,
            dev.backend,
            c.gb_s,
            c.min_gb_s,
            c.max_gb_s,
            c.read_gb_s,
            c.read_min_gb_s,
            c.read_max_gb_s,
            c.bytes_per_direction,
            PASSES_PER_ROUND,
        );
        eprintln!(
            "copy per-direction share={:.1} GB/s  read={:.1} GB/s  read/share={:.2}",
            c.gb_s / 2.0,
            c.read_gb_s,
            c.read_gb_s / (c.gb_s / 2.0),
        );
        assert!(c.gb_s.is_finite() && c.gb_s > 0.0, "rate {} GB/s", c.gb_s);
        assert!(c.min_gb_s > 0.0 && c.min_gb_s <= c.gb_s && c.gb_s <= c.max_gb_s);
        assert!(
            c.read_gb_s.is_finite() && c.read_gb_s > 0.0,
            "read rate {} GB/s",
            c.read_gb_s
        );
        assert!(
            c.read_min_gb_s > 0.0
                && c.read_min_gb_s <= c.read_gb_s
                && c.read_gb_s <= c.read_max_gb_s,
            "read min/median/max {:.1}/{:.1}/{:.1}",
            c.read_min_gb_s,
            c.read_gb_s,
            c.read_max_gb_s,
        );
    }
}
