// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(dead_code)]

use mahbot_rlx_runtime::Device;
use std::cell::Cell;
use std::sync::{Mutex, MutexGuard};

static GPU_TEST_MUTEX: Mutex<()> = Mutex::new(());

thread_local! {
    static GPU_GUARD_DEPTH: Cell<usize> = const { Cell::new(0) };
}

fn needs_serializing(device: Device) -> bool {
    matches!(device, Device::Gpu)
}

pub struct GpuTestGuard {
    #[allow(dead_code)]
    lock: Option<MutexGuard<'static, ()>>,
    counted: bool,
}

impl GpuTestGuard {
    pub fn acquire(device: Device) -> Option<Self> {
        if !needs_serializing(device) {
            return None;
        }
        let depth = GPU_GUARD_DEPTH.with(|d| {
            let n = d.get();
            d.set(n + 1);
            n
        });
        if depth > 0 {
            return Some(Self {
                lock: None,
                counted: true,
            });
        }
        Some(Self {
            lock: Some(GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner())),
            counted: true,
        })
    }
}

pub fn serialize_gpu() -> Option<GpuTestGuard> {
    GpuTestGuard::acquire(Device::Gpu)
}

impl Drop for GpuTestGuard {
    fn drop(&mut self) {
        if self.counted {
            GPU_GUARD_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        }
    }
}

pub fn skip_unless_available(device: Device, label: &str) -> bool {
    mahbot_rlx_ir::env::skip_unless_device(
        label,
        mahbot_rlx_runtime::feature_compiled(device),
        mahbot_rlx_runtime::is_available(device),
    )
}

pub fn skip_unless(device: Device) -> bool {
    skip_unless_available(device, &format!("{device:?}"))
}
