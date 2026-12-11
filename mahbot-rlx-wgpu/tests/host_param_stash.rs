// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The host copy of a parameter exists only for the reader that needs it.
use mahbot_rlx_ir::quant::QuantScheme;
use mahbot_rlx_ir::{DType, Graph, GraphExt, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;
use mahbot_rlx_wgpu::buffer::set_param_sharing_scope;
use std::sync::Mutex;

mod common;

static STASH_TEST_MUTEX: Mutex<()> = Mutex::new(());

struct StashTestGuard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);
impl StashTestGuard {
    fn new() -> Self {
        Self(STASH_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

const M: usize = 64;
const K: usize = 64;
const N: usize = 64;

fn values(n: usize, scale: f32, step: f32) -> Vec<f32> {
    (0..n).map(|i| scale * (i as f32 * step).sin()).collect()
}

fn plain_matmul() -> (Graph, Vec<f32>) {
    let mut g = Graph::new("stash_plain_matmul");
    let a = g.input("a", Shape::new(&[M, K], DType::F32));
    let w = g.param("w", Shape::new(&[K, N], DType::F32));
    let c = g.matmul(a, w, Shape::new(&[M, N], DType::F32));
    g.set_outputs(vec![c]);
    (g, values(K * N, 0.02, 0.017))
}

#[test]
fn a_stash_exists_only_for_its_reader() {
    let _guard = StashTestGuard::new();
    if common::no_device() {
        return;
    }
    let (g, wv) = plain_matmul();
    let mut exe = WgpuExecutable::compile(g);
    exe.set_param("w", &wv);
    assert_eq!(
        exe.host_param_stash_bytes(),
        0,
        "a parameter no host-activation mirror reads is kept on the host anyway"
    );
}

#[test]
fn a_clone_carries_the_parameters_off_the_device() {
    let _guard = StashTestGuard::new();
    if common::no_device() {
        return;
    }
    let (g, wv) = plain_matmul();
    let av = values(M * K, 0.3, 0.3);
    let mut exe = WgpuExecutable::compile(g);
    exe.set_param("w", &wv);
    let want = exe.run(&[("a", av.as_slice())]).remove(0);
    let mut clone = exe.clone_for_cache();
    let got = clone.run(&[("a", av.as_slice())]).remove(0);
    assert_eq!(got.len(), want.len());
    let moved = got
        .iter()
        .zip(&want)
        .fold(0f32, |m, (g, w)| m.max((g - w).abs()));
    assert_eq!(
        moved, 0.0,
        "a clone computed with parameters its parent's storage holds but it did not take"
    );
}

const PK: usize = 256;
const PN: usize = 2;
const PACKED_BYTES: usize = (PK / 32) * 34 * PN;

fn packed_graph() -> Graph {
    let mut g = Graph::new("stash_packed_clone");
    let x = g.param("x", Shape::new(&[1, PK], DType::F32));
    let w = g.param("w", Shape::new(&[PACKED_BYTES], DType::U8));
    let y = g.add_node(
        mahbot_rlx_ir::op::Op::DequantMatMul {
            scheme: QuantScheme::GgufQ8_0,
        },
        vec![x, w],
        Shape::new(&[1, PN], DType::F32),
    );
    g.set_outputs(vec![y]);
    g
}

#[test]
fn a_clone_carries_a_packed_parameter() {
    let _guard = StashTestGuard::new();
    if common::no_device() {
        return;
    }
    mahbot_rlx_ir::env::set("RLX_WGPU_ALL_PARAMS_WEIGHT", "1");
    set_param_sharing_scope("host-param-stash/packed");
    let bytes = common::packed_gguf_bytes(mahbot_rlx_gguf::GgmlType::Q8_0, PK, PN);
    assert_eq!(
        bytes.len(),
        PACKED_BYTES,
        "the fixture is the parameter's size"
    );
    let mut exe = WgpuExecutable::compile(packed_graph());
    exe.set_param("x", &values(PK, 0.3, 0.017));
    exe.set_param_bytes("w", &bytes);
    let want = exe.run(&[]);
    let mut shared = exe.clone_for_cache();
    assert_eq!(
        shared.run(&[]),
        want,
        "a clone that shares the pool answered with something else"
    );
    set_param_sharing_scope("host-param-stash/packed-clone");
    let mut clone = exe.clone_for_cache();
    assert_eq!(
        clone.run(&[]),
        want,
        "a clone computed with a packed parameter it did not take"
    );
    set_param_sharing_scope("");
    mahbot_rlx_ir::env::unset("RLX_WGPU_ALL_PARAMS_WEIGHT");
}

#[test]
fn the_mirror_keeps_its_parameter() {
    let _guard = StashTestGuard::new();
    if common::no_device() {
        return;
    }
    let dev = mahbot_rlx_wgpu::device::wgpu_device().expect("mahbot-rlx-wgpu reports an adapter");
    mahbot_rlx_ir::env::set("RLX_WGPU_COOP_F16_VK_ENABLE", "1");
    let ready = mahbot_rlx_wgpu::device::coop_discrete_backend()
        && !mahbot_rlx_ir::env::flag("RLX_WGPU_NO_COOP_F16_VK")
        && mahbot_rlx_wgpu::device::coop_f16_16x16_supported()
        && mahbot_rlx_wgpu::kernels::matmul_coop_f16_vulkan_kernel(&dev.device).is_some();
    if !ready {
        mahbot_rlx_ir::env::unset("RLX_WGPU_COOP_F16_VK_ENABLE");
        return;
    }
    let mut g = Graph::new("stash_mirrored_activation");
    let x = g.input("x", Shape::new(&[M, N], DType::F32));
    let w = g.param("w", Shape::new(&[M, K], DType::F32));
    let b = g.param("b", Shape::new(&[K, N], DType::F32));
    let act = g.relu(w);
    let c = g.matmul(act, b, Shape::new(&[M, N], DType::F32));
    let out = g.add(c, x);
    g.set_outputs(vec![out]);
    let (wv, bv) = (values(M * K, 0.1, 0.017), values(K * N, 0.02, 0.011));
    let xv = values(M * N, 0.01, 0.005);
    let mut exe = WgpuExecutable::compile(g);
    exe.set_param("w", &wv);
    exe.set_param("b", &bv);
    assert!(
        exe.host_param_stash_bytes() >= wv.len() * 4,
        "the mirror's own parameter is not in the stash it reads"
    );
    let out = exe.run(&[("x", xv.as_slice())]).remove(0);
    assert!(
        out.iter().all(|v| v.is_finite()),
        "the mirrored activation produced a non-finite answer"
    );
    let mut clone = exe.clone_for_cache();
    assert!(
        clone.host_param_stash_bytes() >= wv.len() * 4,
        "a clone kept the mirror and not the parameter it reads"
    );
    let cloned = clone.run(&[("x", xv.as_slice())]).remove(0);
    assert_eq!(
        cloned, out,
        "a clone answered with a parameter its mirror did not have"
    );
    mahbot_rlx_ir::env::unset("RLX_WGPU_COOP_F16_VK_ENABLE");
}
