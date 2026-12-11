// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;
use mahbot_rlx_ir::{DType, Graph, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

const SHARD_MIB: usize = 4;
const STAGE_MIB: usize = 1;
const C_IN: usize = 8;
const C_OUT: usize = 8;
const K: usize = 8192;
const W_IN: usize = 8;
const WEIGHT_NODE: &str = "NodeId(1)";
const WEIGHT_BYTES: usize = C_IN * C_OUT * K * 4;

#[test]
fn a_parked_operand_past_the_staging_reserve_is_refused_by_name_and_without_a_host_route() {
    if common::no_device() {
        return;
    }
    mahbot_rlx_ir::env::set("RLX_WGPU_SHARD_CAP_MIB", SHARD_MIB.to_string());
    mahbot_rlx_ir::env::set("RLX_WGPU_SHARD_STAGE_MIB", STAGE_MIB.to_string());
    mahbot_rlx_ir::env::set("RLX_WGPU_QUIET_SHARD", "1");
    mahbot_rlx_ir::env::set("RLX_WGPU_ALLOW_SHARD", "1");
    mahbot_rlx_ir::env::set("RLX_WGPU_SHARD_GPU", "1");
    mahbot_rlx_ir::env::set("RLX_WGPU_ALL_PARAMS_WEIGHT", "1");
    let mut g = Graph::new("conv_transpose2d_stage_refusal");
    let x = g.input("x", Shape::new(&[1, C_IN, 1, W_IN], DType::F32));
    let w = g.param("w", Shape::new(&[C_IN, C_OUT, 1, K], DType::F32));
    let y = g.conv_transpose2d(x, w, [1, K], [1, 1], [0, 0], [1, 1], [0, 0], 1);
    g.set_outputs(vec![y]);
    let caught =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| WgpuExecutable::compile(g)));
    let Err(payload) = caught else {
        panic!("an operand past the staging reserve was accepted instead of refused");
    };
    let msg = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    assert!(
        msg.contains("mahbot-rlx-wgpu: REFUSED (Op::ConvTranspose2d operand too large to stage)"),
        "the refusal must carry this op's own guard template rather than the shared \
         staging helper's; got: {msg}"
    );
    assert!(
        msg.contains(WEIGHT_NODE) && msg.contains(&WEIGHT_BYTES.to_string()),
        "the refusal must be about the parked weight this op could not stage; got: {msg}"
    );
    assert!(
        msg.contains(&(STAGE_MIB * 1024 * 1024).to_string()),
        "the refusal must name the cap it exceeds; got: {msg}"
    );
    assert!(
        msg.contains("RLX_WGPU_ALL_PARAMS_WEIGHT")
            && msg.contains("RLX_WGPU_SHARD_STAGE_MIB")
            && msg.contains("the host route cannot take a parked operand either"),
        "the refusal must name the escapes this operand really has; got: {msg}"
    );
    assert!(
        !msg.contains("RLX_WGPU_CONV_HOST") && !msg.contains("RLX_WGPU_FORCE_HOST"),
        "the refusal must not offer the host route for an operand that route refuses too; \
         got: {msg}"
    );
}
