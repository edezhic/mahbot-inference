// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The decode-shaped attention kernel's output bits, pinned.
mod common;

use common::{data, max_abs_diff, route_lock};
use mahbot_rlx_ir::op::MaskKind;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{CompiledGraph, Device, Session};
use mahbot_rlx_wgpu::kernels::{
    AttentionRoutes, attention_route_counts, reset_attention_route_counts,
};
const SEQ_K: usize = 2438;
const HEADS: usize = 16;
const KV_HEADS: usize = 8;
const HEAD_DIM: usize = 128;

const PINNED_DIGEST: u64 = 0x269f_bcb4_fb37_5b10;
const PINNED_ADAPTER: &str = "Apple M3 Pro";

fn digest(values: &[f32]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for v in values {
        for b in v.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    h
}

const ONLINE: &str = "RLX_WGPU_ATTN_DECODE_ONLINE";

const MASKED_SEQ_K: usize = 193;
const KEPT: usize = 133;

fn masked_step() -> Graph {
    let f = DType::F32;
    let mut g = Graph::new("attn_decode_masked");
    let q = g.input("q", Shape::new(&[1, 1, HEADS, HEAD_DIM], f));
    let k = g.input("k", Shape::new(&[1, MASKED_SEQ_K, KV_HEADS, HEAD_DIM], f));
    let v = g.input("v", Shape::new(&[1, MASKED_SEQ_K, KV_HEADS, HEAD_DIM], f));
    let m = g.input("m", Shape::new(&[1, MASKED_SEQ_K], f));
    let y = g.add_node(
        Op::Attention {
            num_heads: HEADS,
            head_dim: HEAD_DIM,
            v_head_dim: None,
            mask_kind: MaskKind::Custom,
            score_scale: None,
            attn_logit_softcap: None,
            kv_pack: None,
        },
        vec![q, k, v, m],
        Shape::new(&[1, 1, HEADS, HEAD_DIM], f),
    );
    g.set_outputs(vec![y]);
    g
}

#[test]
fn a_masked_key_contributes_nothing_whatever_its_value() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    let g = masked_step();
    let qd = data(HEADS * HEAD_DIM, 0.011, false);
    let kd = data(MASKED_SEQ_K * KV_HEADS * HEAD_DIM, 0.013, true);
    let vd = data(MASKED_SEQ_K * KV_HEADS * HEAD_DIM, 0.017, false);
    let mut mask = vec![1.0f32; MASKED_SEQ_K];
    mask[KEPT..].fill(0.0);
    let open = vec![1.0f32; MASKED_SEQ_K];
    let mut wild = vd.clone();
    wild[KEPT * KV_HEADS * HEAD_DIM..].fill(f32::NAN);
    let mut graph = Session::new(Device::Gpu).compile(g);
    let run = |cg: &mut CompiledGraph, v: &[f32], m: &[f32], form: &str| {
        let _form = mahbot_rlx_ir::env::RuntimeOverrides::install([(ONLINE, form)]);
        cg.run(&[("q", &qd), ("k", &kd), ("v", v), ("m", m)])
            .remove(0)
    };
    reset_attention_route_counts();
    let a = run(&mut graph, &vd, &mask, "0");
    let b = run(&mut graph, &vd, &mask, "1");
    let routes = attention_route_counts();
    assert_eq!(
        (routes.decode, routes.serial),
        (2, 0),
        "the masked step must take the decode kernel in both bodies; the case below \
         is worthless otherwise"
    );
    let d = max_abs_diff(&a, &b);
    assert!(
        d < 1e-6,
        "the decode bodies disagree on a masked step: max_abs {d:.3e}"
    );
    let all = run(&mut graph, &vd, &open, "0");
    let kept_out = max_abs_diff(&all, &a);
    assert!(
        kept_out > 1e-2,
        "masking {MASKED_SEQ_K} keys to {KEPT} moved the answer by {kept_out:.3e}: the \
         mask did not take, and the non-finite V below would prove nothing"
    );
    let a_wild = run(&mut graph, &wild, &mask, "0");
    let b_wild = run(&mut graph, &wild, &mask, "1");
    for (name, got, reference) in [("weighted", &a_wild, &a), ("one-pass", &b_wild, &b)] {
        assert!(
            got.iter().all(|x| x.is_finite()),
            "the {name} body carried a dropped key's non-finite V into the output"
        );
        assert_eq!(
            digest(got),
            digest(reference),
            "the {name} body's answer moved when the dropped keys' V did"
        );
    }
}

#[test]
fn the_decode_kernel_leaves_every_output_bit_where_it_was() {
    if common::no_gpu_device() {
        return;
    }
    let _guard = route_lock();
    let f = DType::F32;
    let mut g = Graph::new("attn_decode_digest");
    let q = g.input("q", Shape::new(&[1, 1, HEADS, HEAD_DIM], f));
    let k = g.input("k", Shape::new(&[1, SEQ_K, KV_HEADS, HEAD_DIM], f));
    let v = g.input("v", Shape::new(&[1, SEQ_K, KV_HEADS, HEAD_DIM], f));
    let y = g.add_node(
        Op::Attention {
            num_heads: HEADS,
            head_dim: HEAD_DIM,
            v_head_dim: None,
            mask_kind: MaskKind::Causal,
            score_scale: None,
            attn_logit_softcap: None,
            kv_pack: None,
        },
        vec![q, k, v],
        Shape::new(&[1, 1, HEADS, HEAD_DIM], f),
    );
    g.set_outputs(vec![y]);
    let qd = data(HEADS * HEAD_DIM, 0.011, false);
    let kd = data(SEQ_K * KV_HEADS * HEAD_DIM, 0.013, true);
    let vd = data(SEQ_K * KV_HEADS * HEAD_DIM, 0.017, false);
    let inputs: Vec<(&str, &[f32])> = vec![("q", &qd), ("k", &kd), ("v", &vd)];
    reset_attention_route_counts();
    let gpu = Session::new(Device::Gpu)
        .compile(g.clone())
        .run(&inputs)
        .remove(0);
    let routes = attention_route_counts();
    assert_eq!(
        routes,
        AttentionRoutes {
            decode: 1,
            decomposed: 0,
            serial: 0,
            band: 0,
        },
        "the decode shape must take the decode kernel; the digest below is worthless otherwise"
    );
    let cpu = Session::new(Device::Cpu).compile(g).run(&inputs).remove(0);
    let bar = max_abs_diff(&gpu, &cpu);
    let got = digest(&gpu);
    let adapter = mahbot_rlx_wgpu::device::adapter_name().unwrap_or_else(|| "wgpu".into());
    assert!(bar < 1e-6, "decode shape vs CPU: max_abs {bar}");
    if adapter == PINNED_ADAPTER {
        assert_eq!(
            got, PINNED_DIGEST,
            "the decode kernel moved an output bit on {adapter}"
        );
    }
}
