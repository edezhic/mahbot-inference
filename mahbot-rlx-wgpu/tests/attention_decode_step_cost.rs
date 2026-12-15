// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
mod common;

use common::{data, max_abs_diff, route_lock};
use mahbot_rlx_ir::op::MaskKind;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{CompiledGraph, Device, Session};

const NH: usize = 16;
const NKV: usize = 8;
const HD: usize = 128;
const LAYERS: usize = 28;
const ONLINE: &str = "RLX_WGPU_ATTN_DECODE_ONLINE";

const EXTENTS: [(usize, &str); 11] = [
    (64, "below the split floor"),
    (96, "below the split floor"),
    (138, "talker bucket"),
    (152, "just below the floor"),
    (160, "at the split floor"),
    (176, "over the split floor"),
    (192, "over the split floor"),
    (193, "recognition rung"),
    (363, "clip plane"),
    (512, "long context"),
    (2438, "digest shape"),
];

fn chain(lk: usize, layers: usize) -> Graph {
    let f = DType::F32;
    let mut g = Graph::new("attn_step");
    let mut q = g.input("q", Shape::new(&[1, 1, NH, HD], f));
    let k = g.input("k", Shape::new(&[1, lk, NKV, HD], f));
    let v = g.input("v", Shape::new(&[1, lk, NKV, HD], f));
    let m = g.input("m", Shape::new(&[1, lk], f));
    for _ in 0..layers {
        q = g.add_node(
            Op::Attention {
                num_heads: NH,
                head_dim: HD,
                v_head_dim: None,
                mask_kind: MaskKind::Custom,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            vec![q, k, v, m],
            Shape::new(&[1, 1, NH, HD], f),
        );
    }
    g.set_outputs(vec![q]);
    g
}

struct Operands {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    m: Vec<f32>,
}

impl Operands {
    fn new(lk: usize) -> Self {
        Self {
            q: data(NH * HD, 0.011, false),
            k: data(lk * NKV * HD, 0.013, true),
            v: data(lk * NKV * HD, 0.017, false),
            m: vec![1.0; lk],
        }
    }
    fn inputs(&self) -> Vec<(&str, &[f32])> {
        vec![
            ("q", &self.q),
            ("k", &self.k),
            ("v", &self.v),
            ("m", &self.m),
        ]
    }
}

fn run_form(graph: &mut CompiledGraph, form: &str, inputs: &[(&str, &[f32])]) -> Vec<f32> {
    let _form = mahbot_rlx_ir::env::RuntimeOverrides::install([(ONLINE, form)]);
    graph.run(inputs).remove(0)
}

#[test]
fn the_two_bodies_agree() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    let mut digests = Vec::new();
    for (lk, _) in EXTENTS {
        let operands = Operands::new(lk);
        let inputs = operands.inputs();
        let mut graph = Session::new(Device::Gpu).compile(chain(lk, LAYERS));
        let a = run_form(&mut graph, "0", &inputs);
        let b = run_form(&mut graph, "1", &inputs);
        let d = max_abs_diff(&a, &b);
        let (da, db) = (digest(&a), digest(&b));
        assert!(
            d < 1e-6,
            "decode bodies disagree at lk={lk}: max_abs {d:.3e}"
        );
        digests.push((lk, da, db));
    }
    let (_, da, db) = digests[digests.len() - 1];
    assert_ne!(
        da,
        db,
        "the two decode bodies produced the same bits at {}: the arm switch did not take",
        EXTENTS[EXTENTS.len() - 1].0
    );
}

fn digest(values: &[f32]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for v in values {
        for b in v.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    h
}
