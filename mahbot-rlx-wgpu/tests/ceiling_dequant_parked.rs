// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;
use mahbot_rlx_ir::{DType, Graph, NodeId, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

const F: DType = DType::F32;
const M: usize = 2;
const K: usize = 4;
const N: usize = 4;
const BLOCK: u32 = 2;

fn int4_graph(
    name: &str,
    wq_dt: DType,
    sc_dt: DType,
    zp_dt: DType,
) -> (Graph, NodeId, NodeId, NodeId) {
    use mahbot_rlx_ir::QuantScheme;
    let n_blocks = K.div_ceil(BLOCK as usize);
    let mut g = Graph::new(name);
    let x = g.input("x", Shape::new(&[M, K], F));
    let wq = g.param("wq", Shape::new(&[K, N], wq_dt));
    let sc = g.param("sc", Shape::new(&[n_blocks, N], sc_dt));
    let zp = g.param("zp", Shape::new(&[n_blocks, N], zp_dt));
    let y = g.dequant_matmul(
        x,
        wq,
        sc,
        zp,
        QuantScheme::Int4Block { block_size: BLOCK },
        Shape::new(&[M, N], F),
    );
    g.set_outputs(vec![y]);
    (g, wq, sc, zp)
}

fn refused(graph: Graph, why: &str) -> String {
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        WgpuExecutable::compile(graph)
    }));
    let Err(payload) = caught else {
        panic!("{why}: the operand was staged instead of refused");
    };
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default()
}

fn assert_parked_raw(msg: &str, why: &str, dtype: &str, id: NodeId) {
    assert!(
        msg.contains("mahbot-rlx-wgpu: REFUSED (operand not stageable as f32)"),
        "{why}: the refusal must carry a stable marker a caller can distinguish from a \
         process death; got {msg}"
    );
    assert!(
        msg.contains(dtype) && msg.contains("parked in the weight buffer"),
        "{why}: the refusal must name the operand's encoding and where it lives; got {msg}"
    );
    assert!(
        msg.contains("the upload stores it raw"),
        "{why}: the refusal must state why this parameter cannot be staged; got {msg}"
    );
    assert!(
        msg.contains(&format!("{id:?}")),
        "{why}: the refusal must name the operand's own node; got {msg}"
    );
}

fn compiles(graph: Graph, why: &str) {
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        WgpuExecutable::compile(graph)
    }));
    if let Err(payload) = caught {
        let msg = payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default();
        panic!("{why}: compile panicked unexpectedly — {msg}");
    }
}

#[test]
fn a_parked_quantized_operand_is_refused_by_the_walk_in_input_order() {
    if common::no_device() {
        return;
    }
    mahbot_rlx_ir::env::set("RLX_WGPU_ALL_PARAMS_WEIGHT", "1");
    let (g, wq, _, _) = int4_graph("dq-parked-weight", DType::I8, F, F);
    let msg = refused(g, "a parked Int4 weight");
    assert_parked_raw(&msg, "a parked Int4 weight", "I8", wq);
    let (g, _, sc, _) = int4_graph("dq-parked-scale", F, DType::BF16, F);
    let msg = refused(g, "a parked BF16 scale");
    assert_parked_raw(&msg, "a parked BF16 scale", "BF16", sc);
    let (g, _, _, zp) = int4_graph("dq-parked-zp", F, F, DType::BF16);
    let msg = refused(g, "a parked BF16 zero-point");
    assert_parked_raw(&msg, "a parked BF16 zero-point", "BF16", zp);
    mahbot_rlx_ir::env::set("RLX_WGPU_ALL_PARAMS_WEIGHT", "0");
    let (g, _, _, _) = int4_graph("dq-control", DType::I8, F, F);
    compiles(g, "the Int4 fixture with nothing parked");
}
