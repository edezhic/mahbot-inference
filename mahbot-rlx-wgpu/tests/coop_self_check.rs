// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The cooperative-matrix self-check (`src/coop_probe.rs`) must (a) pass for
//! every coop kernel this adapter can actually build, and (b) be capable of
//! failing — a probe that always says yes protects nothing.

use mahbot_rlx_wgpu::coop_probe::{CoopKernel, verified};

fn dev() -> Option<&'static mahbot_rlx_wgpu::device::WgpuDevice> {
    mahbot_rlx_wgpu::device::wgpu_device()
}

#[test]
fn every_buildable_coop_kernel_passes_its_self_check() {
    let Some(d) = dev() else {
        eprintln!("no wgpu adapter, skipping");
        return;
    };
    if !d
        .device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
    {
        eprintln!("adapter has no cooperative-matrix support, skipping");
        return;
    }
    // The whole `F16Vk` family needs the opt-in `RLX_WGPU_COOP_F16_VK_ENABLE=1`,
    // which this test does not set, so a default run checks the f32 path and
    // `Coop16`. The kernels written against the other backend's convention are
    // not listed at all: `coopLoad`/`coopLoadT` do not mean the same thing on
    // Metal and Vulkan (naga's one `row_major` bool becomes Metal's
    // `transpose_matrix` but SPIR-V's `RowMajorKHR`/`ColumnMajorKHR`).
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
    let mut checked = 0;
    for &which in reachable {
        if !mahbot_rlx_wgpu::coop_probe::buildable(&d.device, which) {
            continue;
        }
        checked += 1;
        let ok = verified(&d.device, &d.queue, which);
        eprintln!("{which:?}: {}", if ok { "PASS" } else { "FAIL" });
        assert!(
            ok,
            "{which:?} does not compute a·b on this device — the product's models reach it \
             on this backend, so shipping it means wrong numbers"
        );
    }
    eprintln!("checked {checked} coop kernel(s)");
}

#[test]
fn the_probe_can_fail() {
    let Some(d) = dev() else {
        eprintln!("no wgpu adapter, skipping");
        return;
    };
    if !d
        .device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
    {
        eprintln!("adapter has no cooperative-matrix support, skipping");
        return;
    }
    // Same probe, run against a shader that is the shipped `matmul_coop_f32`
    // with every `coopLoadT`/`coopStoreT` put back to the non-T form — i.e. the
    // bug as it shipped. If this passes, the probe is not measuring anything.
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
    eprintln!("non-T (as-shipped-broken) kernel probe result: {ok:?}");
    assert_eq!(
        ok,
        Some(false),
        "the probe accepted a kernel that computes b·a — it would not have \
         caught the original bug"
    );
}

/// The conv's probe reads its second operand out of workgroup memory, which is the
/// one form no matmul probe's operands take — so it gets the same treatment: the
/// shipped kernel with that single load's `T` removed must be refused, or the probe
/// is certifying a load form it does not measure.
#[test]
fn the_conv_probe_can_fail() {
    let Some(d) = dev() else {
        eprintln!("no wgpu adapter, skipping");
        return;
    };
    if !mahbot_rlx_wgpu::kernels::conv1d_implicit_supported(&d.device) {
        eprintln!("no Metal cooperative-matrix path, skipping");
        return;
    }
    // The B tile's load, and only it: `A` is `coopLoadT` from the arena and stays
    // as shipped, so a refusal here is about the threadgroup load.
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
    eprintln!("transposed-B-tile conv probe result: {ok:?}");
    assert_eq!(
        ok,
        Some(false),
        "the conv probe accepted a kernel whose B tile is read untransposed — it \
         would certify the operand order without measuring it"
    );
}
