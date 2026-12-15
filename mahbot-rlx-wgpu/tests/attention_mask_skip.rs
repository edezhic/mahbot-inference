// RLX — versatile ML compiler & runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The decode entry's masked-key stand-down: a binary key-padding mask (kind 2)
mod common;

use common::{ATTENTION_BAR, data, max_abs_diff};
use mahbot_rlx_ir::op::MaskKind;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};

const HEADS: usize = 8;
const HEAD_DIM: usize = 64;
const KEYS: usize = 200;
const WRITTEN: usize = 61;

fn one_row() -> (Graph, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (h, d) = (HEADS, HEAD_DIM);
    let mut g = Graph::new("attn_mask_skip");
    let q = g.input("q", Shape::new(&[1, 1, h, d], DType::F32));
    let k = g.input("k", Shape::new(&[1, KEYS, h, d], DType::F32));
    let v = g.input("v", Shape::new(&[1, KEYS, h, d], DType::F32));
    let mask = g.input("mask", Shape::new(&[1, KEYS], DType::F32));
    let y = g.add_node(
        Op::Attention {
            num_heads: h,
            head_dim: d,
            v_head_dim: None,
            mask_kind: MaskKind::Custom,
            score_scale: None,
            attn_logit_softcap: None,
            kv_pack: None,
        },
        vec![q, k, v, mask],
        Shape::new(&[1, 1, h, d], DType::F32),
    );
    g.set_outputs(vec![y]);
    let q = data(h * d, 0.011, false);
    let k = data(KEYS * h * d, 0.013, true);
    let v = data(KEYS * h * d, 0.017, false);
    let mask = (0..KEYS)
        .map(|i| if i < WRITTEN { 1.0 } else { 0.0 })
        .collect();
    (g, q, k, v, mask)
}

const SHIPPED: [(&str, &str); 2] = [
    ("RLX_WGPU_NO_ATTN_MASK_SKIP", "0"),
    ("RLX_WGPU_ATTN_DENSE_ONE_ROW", "0"),
];

const READ_ALL: [(&str, &str); 2] = [
    ("RLX_WGPU_NO_ATTN_MASK_SKIP", "1"),
    ("RLX_WGPU_ATTN_DENSE_ONE_ROW", "0"),
];

fn run(g: Graph, inputs: &[(&str, &[f32])]) -> Vec<f32> {
    let mut c = Session::new(Device::Gpu).compile(g);
    c.run(inputs).remove(0)
}

#[test]
fn the_mask_skip_switch_reaches_the_step_and_moves_no_value() {
    if common::no_gpu_device() {
        return;
    }
    let (g, q, k, v, mask) = one_row();
    let inputs: Vec<(&str, &[f32])> = vec![("q", &q), ("k", &k), ("v", &v), ("mask", &mask)];
    let cpu = Session::new(Device::Cpu)
        .compile(g.clone())
        .run(&inputs)
        .remove(0);
    let words = |overrides: [(&str, &str); 2]| {
        let _guard = mahbot_rlx_ir::env::RuntimeOverrides::install(overrides);
        common::legalised_executable(&g).test_attention_skip_masked()
    };
    let shipped = words(SHIPPED);
    let restored = words(READ_ALL);
    assert!(
        !shipped.is_empty() && !restored.is_empty(),
        "no attention step in the compiled form: shipped {shipped:?}, stand-down {restored:?}"
    );
    assert!(
        shipped.iter().all(|w| *w == 1) && restored.iter().all(|w| *w == 0),
        "the mask-skip switch did not reach the compiled step: shipped {shipped:?}, \
         stand-down {restored:?}"
    );
    let skipped = {
        let _shipped = mahbot_rlx_ir::env::RuntimeOverrides::install(SHIPPED);
        run(g.clone(), &inputs)
    };
    let read_all = {
        let _read_all = mahbot_rlx_ir::env::RuntimeOverrides::install(READ_ALL);
        run(g.clone(), &inputs)
    };
    for (arm, out) in [("skipped", &skipped), ("read_all", &read_all)] {
        let d = max_abs_diff(out, &cpu);
        assert!(
            d < ATTENTION_BAR,
            "{arm}: max_abs {d} against the CPU reference"
        );
    }
    assert_eq!(
        skipped, read_all,
        "skipping a masked key moved a value the frame computes"
    );
}
