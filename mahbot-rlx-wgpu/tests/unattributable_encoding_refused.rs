// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The unattributable-encoding refusal, reached end to end.

mod common;
use mahbot_rlx_ir::{DType, Graph, GraphExt, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

const N: usize = 63;

const B_SHAPE: [usize; 2] = [7, 9];

fn two_parameters_under_one_offset(name: &str) -> Graph {
    let mut g = Graph::new(name);
    let a = g.param("a", Shape::new(&[N], DType::F64));
    let v = g.narrow_(a, 0, 32, 1);
    let b = g.param("b", Shape::new(&B_SHAPE, DType::F32));
    let y = g.narrow_(b, 1, 2, 4);
    g.set_outputs(vec![v, y]);
    g
}

#[test]
fn a_read_bounded_by_two_parameters_storages_is_refused() {
    if common::no_device() {
        return;
    }
    mahbot_rlx_ir::env::set("RLX_WGPU_ALL_PARAMS_WEIGHT", "1");
    mahbot_rlx_ir::env::set("RLX_WGPU_FORCE_HOST", "1");
    let mut exe = WgpuExecutable::compile(two_parameters_under_one_offset("two-params-one-offset"));
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| exe.run(&[])));
    let Err(payload) = caught else {
        panic!("a read the record cannot attribute was staged instead of refused");
    };
    let msg = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    assert!(
        msg.contains("mahbot-rlx-wgpu: REFUSED (operand not stageable as f32)")
            && msg.contains("Two parameters' storages share this offset")
            && msg.contains("not attributable"),
        "the structural host step must refuse with the unattributable-encoding message; got {msg}"
    );
    assert!(
        msg.contains("Narrow") && msg.contains("parked in the weight buffer"),
        "the refusal must name the step and where the operand lives; got {msg}"
    );
}
