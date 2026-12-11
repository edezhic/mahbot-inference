// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use mahbot_rlx_wgpu::coop_probe::{CoopKernel, verified};

fn dev() -> Option<&'static mahbot_rlx_wgpu::device::WgpuDevice> {
    mahbot_rlx_wgpu::device::wgpu_device()
}

#[test]
fn every_buildable_coop_kernel_passes_its_self_check() {
    let Some(d) = dev() else {
        return;
    };
    if !d
        .device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
    {
        return;
    }
    let reachable: &[CoopKernel] = if d.backend == wgpu::Backend::Metal {
        &[
            CoopKernel::F32Metal,
            CoopKernel::Coop16,
            CoopKernel::F16F32Acc,
            CoopKernel::Conv1dImplicit,
        ]
    } else {
        &[
            CoopKernel::F32Portable,
            CoopKernel::Coop16,
            CoopKernel::F16Vk {
                widen: false,
                f32acc: false,
            },
            CoopKernel::F16Vk {
                widen: true,
                f32acc: false,
            },
            CoopKernel::F16Vk {
                widen: false,
                f32acc: true,
            },
            CoopKernel::F16Vk {
                widen: true,
                f32acc: true,
            },
            CoopKernel::F16Vk32,
        ]
    };
    for &which in reachable {
        if !mahbot_rlx_wgpu::coop_probe::buildable(&d.device, which) {
            continue;
        }
        let ok = verified(&d.device, &d.queue, which);
        assert!(
            ok,
            "{which:?} does not compute a·b on this device — the product's models reach it \
             on this backend, so shipping it means wrong numbers"
        );
    }
}

#[test]
fn the_probe_can_fail() {
    let Some(d) = dev() else {
        return;
    };
    if !d
        .device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
    {
        return;
    }
    let broken = mahbot_rlx_wgpu::kernels::MATMUL_COOP_F32_WGSL
        .replace("coopLoadT<", "coopLoad<")
        .replace("coopStoreT(", "coopStore(");
    assert_ne!(
        broken,
        mahbot_rlx_wgpu::kernels::MATMUL_COOP_F32_WGSL,
        "the shipped kernel no longer uses the T forms; update this test"
    );
    let ok = mahbot_rlx_wgpu::coop_probe::probe_source(
        &d.device,
        &d.queue,
        CoopKernel::F32Metal,
        &broken,
        "matmul_coop_f32",
    );
    assert_eq!(
        ok,
        Some(false),
        "the probe accepted a kernel that computes b·a — it would not have \
         caught the original bug"
    );
}

#[test]
fn the_conv_probe_can_fail() {
    let Some(d) = dev() else {
        return;
    };
    if !mahbot_rlx_wgpu::kernels::conv1d_implicit_supported(&d.device) {
        return;
    }
    let shipped = mahbot_rlx_wgpu::kernels::CONV1D_IMPLICIT_WGSL;
    let broken = shipped.replace(
        "coopLoadT<coop_mat8x8<f32, B>>",
        "coopLoad<coop_mat8x8<f32, B>>",
    );
    assert_ne!(
        broken, shipped,
        "the shipped kernel no longer loads B through `coopLoadT`; update this test"
    );
    let ok = mahbot_rlx_wgpu::coop_probe::probe_source(
        &d.device,
        &d.queue,
        CoopKernel::Conv1dImplicit,
        &broken,
        "conv1d_implicit",
    );
    assert_eq!(
        ok,
        Some(false),
        "the conv probe accepted a kernel whose B tile is read untransposed — it \
         would certify the operand order without measuring it"
    );
}
