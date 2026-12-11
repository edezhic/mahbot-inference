// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use mahbot_rlx_flow::MapWeights;
use mahbot_rlx_flow::prelude::*;
use mahbot_rlx_ir::op::MaskKind;
use mahbot_rlx_ir::{DType, Graph, OpKind, RopeStyle, Shape};
use mahbot_rlx_runtime::{CompileOptions, Device, compile_graph_stages, registered_devices};

const D: usize = 64;
const HEADS: usize = 4;
const KV: usize = 2;
const HD: usize = 16;
const FFN: usize = 128;
const SEQ: usize = 8;

type Counts = BTreeMap<String, usize>;

fn counts(g: &Graph) -> Counts {
    let mut m = Counts::new();
    for n in g.nodes() {
        *m.entry(format!("{:?}", n.op.kind())).or_default() += 1;
    }
    m
}

fn count(c: &Counts, k: OpKind) -> usize {
    c.get(&format!("{k:?}")).copied().unwrap_or(0)
}

fn weights(prefix: &str, entries: &[(&str, &[usize])]) -> MapWeights {
    let mut w = MapWeights::default();
    for (k, shape) in entries {
        let n = shape.iter().product();
        w.insert(format!("{prefix}.{k}"), vec![0.01; n], shape.to_vec());
    }
    w
}

fn llama_layer() -> Graph {
    let mut w = weights(
        "model.layers.0",
        &[
            ("input_layernorm.weight", &[D]),
            ("post_attention_layernorm.weight", &[D]),
            ("self_attn.q_proj.weight", &[HEADS * HD, D]),
            ("self_attn.k_proj.weight", &[KV * HD, D]),
            ("self_attn.v_proj.weight", &[KV * HD, D]),
            ("self_attn.o_proj.weight", &[D, HEADS * HD]),
            ("mlp.gate_proj.weight", &[FFN, D]),
            ("mlp.up_proj.weight", &[FFN, D]),
            ("mlp.down_proj.weight", &[D, FFN]),
        ],
    );
    let spec = LlamaDecoderSpec {
        num_heads: HEADS,
        head_dim: HD,
        n_rot: HD,
        num_kv_heads: KV,
        eps: 1e-6,
        mask: MaskKind::Causal,
        hidden_shape: Shape::new(&[1, SEQ, D], DType::F32),
        rope_style: RopeStyle::NeoX,
    };
    let inv: Vec<f64> = (0..HD / 2)
        .map(|i| 1.0 / 10_000f64.powf(2.0 * i as f64 / HD as f64))
        .collect();
    ModelFlow::new("llama")
        .input("x", Shape::new(&[1, SEQ, D], DType::F32))
        .rope_tables(RopeTablesStage::from_inv_freq(SEQ, &inv))
        .zero_beta(D)
        .raw_stage(llama_prefill_layer_composed(0, spec))
        .build(&mut w)
        .expect("llama flow build")
        .into_graph()
        .expect("llama graph")
}

fn bert_layer() -> Graph {
    let prefix = "encoder.layer.0";
    let mut entries: Vec<(String, Vec<usize>)> = Vec::new();
    for t in ["query", "key", "value"] {
        entries.push((format!("attention.self.{t}.weight"), vec![D, D]));
        entries.push((format!("attention.self.{t}.bias"), vec![D]));
    }
    for (k, shape) in [
        ("attention.output.dense.weight", vec![D, D]),
        ("attention.output.dense.bias", vec![D]),
        ("attention.output.LayerNorm.weight", vec![D]),
        ("attention.output.LayerNorm.bias", vec![D]),
        ("intermediate.dense.weight", vec![FFN, D]),
        ("intermediate.dense.bias", vec![FFN]),
        ("output.dense.weight", vec![D, FFN]),
        ("output.dense.bias", vec![D]),
        ("output.LayerNorm.weight", vec![D]),
        ("output.LayerNorm.bias", vec![D]),
    ] {
        entries.push((k.to_string(), shape));
    }
    let refs: Vec<(&str, &[usize])> = entries
        .iter()
        .map(|(k, s)| (k.as_str(), s.as_slice()))
        .collect();
    let mut w = weights(prefix, &refs);
    let spec = BertEncoderLayerSpec::hf(prefix, BertQkvStyle::Bert, D, HEADS, 1e-12);
    ModelFlow::new("bert")
        .input("x", Shape::new(&[1, SEQ, D], DType::F32))
        .input("attention_mask", Shape::new(&[1, SEQ], DType::F32))
        .bert_encoder_layer(spec)
        .build(&mut w)
        .expect("bert flow build")
        .into_graph()
        .expect("bert graph")
}

struct Case {
    name: &'static str,
    build: fn() -> Graph,
    pattern: &'static [(OpKind, usize)],
    fused: &'static [(OpKind, usize)],
}

const CASES: &[Case] = &[
    Case {
        name: "llama_prefill_layer",
        build: llama_layer,
        pattern: &[
            (OpKind::MatMul, 7),
            (OpKind::Activation, 1),
            (OpKind::RmsNorm, 2),
            (OpKind::Attention, 1),
        ],
        fused: &[
            (OpKind::MatMul, 4),
            (OpKind::Concat, 2),
            (OpKind::FusedSwiGLU, 1),
            (OpKind::Activation, 0),
        ],
    },
    Case {
        name: "bert_encoder_layer",
        build: bert_layer,
        pattern: &[
            (OpKind::MatMul, 4),
            (OpKind::LayerNorm, 2),
            (OpKind::Attention, 1),
            (OpKind::Activation, 1),
        ],
        fused: &[
            (OpKind::FusedAttentionBlock, 1),
            (OpKind::FusedMatMulBiasAct, 2),
            (OpKind::FusedResidualLN, 2),
            (OpKind::MatMul, 0),
            (OpKind::LayerNorm, 0),
            (OpKind::Attention, 0),
        ],
    },
];

fn compiled(device: Device, g: &Graph, options: &CompileOptions) -> Counts {
    let r = compile_graph_stages(device, g.clone(), options);
    counts(r.lir.mir.as_graph())
}

#[test]
fn block_fusions_fire_on_every_device() {
    let devices = registered_devices();
    assert!(!devices.is_empty(), "no backend registered");
    let mut failures = Vec::new();
    for case in CASES {
        let g = (case.build)();
        let before = counts(&g);
        for &(k, n) in case.pattern {
            assert_eq!(
                count(&before, k),
                n,
                "{}: the block no longer emits {n}× {k:?} — the fusion checks would \
                 pass vacuously; update the case. Unfused: {before:?}",
                case.name
            );
        }
        for &device in &devices {
            let after = compiled(device, &g, &CompileOptions::default());
            for &(k, n) in case.fused {
                if count(&after, k) != n {
                    failures.push(format!(
                        "{} on {device:?}: expected {n}× {k:?}, got {}. Fused: {after:?}",
                        case.name,
                        count(&after, k)
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn fused_ops_come_from_fusion_not_the_block() {
    let mut off = CompileOptions::default();
    off.fusion_opts.skip_fusion = true;
    for case in CASES {
        let g = (case.build)();
        for device in registered_devices() {
            let after = compiled(device, &g, &off);
            for &(k, _) in case.fused {
                if !format!("{k:?}").starts_with("Fused") {
                    continue;
                }
                assert_eq!(
                    count(&after, k),
                    0,
                    "{} on {device:?}: {k:?} present with fusion off, so the fusion \
                     check proves nothing about the passes",
                    case.name
                );
            }
        }
    }
}
