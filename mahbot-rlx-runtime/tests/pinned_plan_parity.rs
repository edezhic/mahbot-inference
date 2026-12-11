// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
#![cfg(feature = "cpu")]
//! The pin switch is process-wide, so this target holds one test.
use mahbot_rlx_ir::{DType, Graph, GraphExt, Shape};
use mahbot_rlx_runtime::{Device, Session};

const F: DType = DType::F32;

#[test]
fn gather_slot_reuse_matches_the_pinned_plan_bit_for_bit() {
    let build = || {
        let mut g = Graph::new("gather_reuse");
        let table = g.param("table", Shape::new(&[32, 16], F));
        let idx = g.input("idx", Shape::new(&[24], F));
        let rows = g.gather_(table, idx, 0);
        let mut h = rows;
        for i in 0..12 {
            let a = g.mul(h, h);
            let b = g.add(a, rows);
            let c = g.mul(b, h);
            h = g.sub(c, a);
            if i == 6 {
                let again = g.gather_(table, idx, 0);
                h = g.add(h, again);
            }
        }
        g.set_outputs(vec![h]);
        g
    };
    let run = || {
        let mut c = Session::new(Device::Cpu).compile(build());
        let table: Vec<f32> = (0..32 * 16)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 400.0)
            .collect();
        let idx: Vec<f32> = (0..24).map(|i| ((i * 7) % 32) as f32).collect();
        c.set_param("table", &table);
        c.run(&[("idx", &idx)])[0].clone()
    };
    mahbot_rlx_ir::env::remove("RLX_PIN_OUTPUT_ANCESTORS");
    let reused = run();
    mahbot_rlx_ir::env::set("RLX_PIN_OUTPUT_ANCESTORS", "1");
    let pinned = run();
    mahbot_rlx_ir::env::remove("RLX_PIN_OUTPUT_ANCESTORS");
    assert_eq!(reused.len(), 24 * 16);
    assert!(reused.iter().all(|v| v.is_finite()));
    assert_eq!(
        reused.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        pinned.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "slot reuse changed the result of a gather-driven graph on CPU"
    );
}
