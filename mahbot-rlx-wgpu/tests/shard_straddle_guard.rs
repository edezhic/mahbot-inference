// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! **An op whose operands land in different arena stripes must not return zeros.**

mod common;
use mahbot_rlx_ir::{DType, Graph, GraphExt, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

const F: DType = DType::F32;
const SHARD_MIB: usize = 4;

#[test]
fn operands_in_different_stripes_do_not_silently_read_as_zero() {
    if common::no_device() {
        return;
    }
    mahbot_rlx_ir::env::set("RLX_WGPU_SHARD_CAP_MIB", SHARD_MIB.to_string());
    mahbot_rlx_ir::env::set("RLX_WGPU_SHARD_GPU", "1");
    mahbot_rlx_ir::env::set("RLX_WGPU_ALLOW_SHARD", "1");
    const N: usize = 3 * 1024 * 1024 / 4; // f32 elements ≈ 3 MiB
    let mut g = Graph::new("straddle");
    let a = g.input("a", Shape::new(&[N], F));
    let b = g.param("b", Shape::new(&[N], F));
    let c = g.param("c", Shape::new(&[N], F));
    let ab = g.add(a, b);
    let abc = g.add(ab, c);
    let out = g.mul(abc, ab);
    g.set_outputs(vec![out]);
    let mut exe = WgpuExecutable::compile(g);
    exe.set_param("b", &vec![2.0f32; N]);
    exe.set_param("c", &vec![3.0f32; N]);
    let av = vec![1.0f32; N];
    let got = exe.run(&[("a", &av)])[0].clone();
    let want = 18.0f32;
    let bad = got.iter().filter(|v| (**v - want).abs() > 1e-3).count();
    let zeros = got.iter().filter(|v| **v == 0.0).count();
    assert_eq!(
        bad,
        0,
        "{bad} of {} outputs are wrong ({zeros} exactly zero) — operands landed \
         in different arena stripes and the unbound one read as zero. Expected \
         {want} everywhere, got e.g. {:?}",
        got.len(),
        &got[..got.len().min(4)]
    );
}
