// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "cpu")]

use mahbot_rlx_ir::op::{Activation, BinaryOp, ChainStep, Op, RegionPrologue, TransformStep};
use mahbot_rlx_ir::{DType, Graph, GraphExt, OpKind, Shape};
use mahbot_rlx_runtime::device_ext::available_devices;
use mahbot_rlx_runtime::{CompileError, Device, IoError, Session};

mod common;

fn mlp() -> Graph {
    let mut g = Graph::new("mlp");
    let x = g.input("tokens", Shape::new(&[2, 4], DType::F32));
    let w = g.param("w", Shape::new(&[4, 3], DType::F32));
    let h = g.mm(x, w);
    let y = g.relu(h);
    g.set_outputs(vec![y]);
    g
}

const X: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

#[test]
fn mistakes_are_named_on_every_device() {
    let _gpu = common::serialize_gpu();
    for dev in available_devices() {
        let mut c = Session::new(dev).try_compile(mlp()).expect("compile");
        assert_eq!(c.inputs()[0].name, "tokens");
        assert_eq!(c.params()[0].shape, Some(vec![4, 3]));

        let e = c.try_run(&[("token", &X)]).unwrap_err();
        assert_eq!(
            e,
            IoError::UnknownInput {
                name: "token".into(),
                closest: vec!["tokens".into()]
            },
            "{dev:?}"
        );
        let e = c.try_run(&[("tokens", &X[..5])]).unwrap_err();
        assert!(
            matches!(
                e,
                IoError::WrongLength {
                    got: 5,
                    want: 8,
                    ..
                }
            ),
            "{dev:?}: {e}"
        );

        assert!(c.check_bindings(&["tokens"]).is_err(), "w is not set yet");
        c.set_param("w", &[0.5; 12]);
        assert!(c.check_bindings(&["tokens"]).is_ok());
        let y = c.try_run(&[("tokens", &X)]).unwrap();
        assert!((y[0][0] - 5.0).abs() < 1e-5, "{dev:?}: {:?}", y[0]);

        let short = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            c.set_param("w", &[0.5; 5]);
        }));
        assert!(
            short.is_err(),
            "{dev:?}: a 5-value upload to a [4, 3] param must panic"
        );
    }
}

fn bad_graph() -> Graph {
    let mut g = Graph::new("bad");
    let x = g.input("x", Shape::new(&[2, 3], DType::F32));
    let w = g.param("w", Shape::new(&[4, 5], DType::F32));
    let y = g.add_node(Op::MatMul, vec![x, w], Shape::new(&[2, 5], DType::F32));
    g.set_outputs(vec![y]);
    g
}

#[test]
fn invalid_graph_is_an_error_not_a_panic() {
    let e = Session::new(Device::Cpu)
        .try_compile(bad_graph())
        .err()
        .unwrap();
    assert!(matches!(e, CompileError::Invalid(_)), "{e}");
}

#[test]
fn invalid_input_is_not_blamed_on_a_pass() {
    if !cfg!(debug_assertions) {
        return;
    }
    let mut g = Graph::new("bad");
    let x = g.input("x", Shape::new(&[2, 3], DType::F32));
    let w = g.param("w", Shape::new(&[4, 5], DType::F32));
    let y = g.add_node(Op::MatMul, vec![x, w], Shape::new(&[2, 5], DType::F32));
    let z = g.relu(y);
    g.set_outputs(vec![z]);
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = std::panic::catch_unwind(|| Session::new(Device::Cpu).compile(g));
    std::panic::set_hook(prev);
    let msg = match r {
        Ok(_) => panic!("an invalid graph compiled"),
        Err(p) => p.downcast_ref::<String>().cloned().unwrap_or_default(),
    };
    assert!(
        msg.contains("the input graph (already invalid before any pass"),
        "{msg}"
    );
}

#[test]
fn param_passed_to_run_is_uploaded() {
    let mut c = Session::new(Device::Cpu)
        .try_compile(mlp())
        .expect("compile");
    let a = c.run(&[("tokens", &X), ("w", &[1.0; 12])]);
    let b = c.run(&[("tokens", &X), ("w", &[2.0; 12])]);
    assert_eq!(a[0][0], 10.0);
    assert_eq!(b[0][0], 20.0, "the second weights were ignored");
    let e = c.try_run(&[("tokens", &X), ("w", &[1.0; 5])]).unwrap_err();
    assert!(
        matches!(e, IoError::WrongLength { kind: "param", .. }),
        "{e}"
    );
}

#[test]
fn outputs_are_found_by_name_on_every_device() {
    let _gpu = common::serialize_gpu();
    let mut g = Graph::new("two");
    let x = g.input("tokens", Shape::new(&[2, 4], DType::F32));
    let w = g.param("w", Shape::new(&[4, 3], DType::F32));
    let h = g.mm(x, w);
    let y = g.relu(h);
    g.set_named_outputs([("probs", y), ("hidden", h)]);
    let w_data: Vec<f32> = (0..12).map(|i| i as f32 * 0.25 - 1.5).collect();
    for dev in available_devices() {
        let mut c = Session::new(dev).try_compile(g.clone()).expect("compile");
        let outs = c.outputs();
        assert_eq!(outs[1].name, "hidden", "{dev:?}");
        assert_eq!(outs[0].shape, Some(vec![2, 3]));
        c.set_param("w", &w_data);
        let r = c.run(&[("tokens", &X)]);
        let hidden = &r[c.output_index("hidden").unwrap()];
        let probs = &r[c.output_index("probs").unwrap()];
        assert!(hidden.iter().any(|v| *v < 0.0), "{dev:?}: {hidden:?}");
        for (p, h) in probs.iter().zip(hidden) {
            assert!(
                (p - h.max(0.0)).abs() < 1e-4,
                "{dev:?}: {probs:?} vs {hidden:?}"
            );
        }
        assert_eq!(
            c.output_index("hiden").unwrap_err().to_string(),
            "rlx: the graph has no output named `hiden` (did you mean `hidden`?)"
        );
    }
}

#[test]
fn typed_params_widen_at_the_host_boundary() {
    use half::{bf16, f16};
    let _gpu = common::serialize_gpu();
    for (dt, bytes, xs, want) in [
        (
            DType::F16,
            [1.0f32, 2.0, 3.0, 4.0]
                .iter()
                .flat_map(|v| f16::from_f32(*v).to_le_bytes())
                .collect::<Vec<u8>>(),
            vec![10.0f32, 20.0, 30.0, 40.0],
            vec![11.0f32, 22.0, 33.0, 44.0],
        ),
        (
            DType::BF16,
            [1.5f32, 2.5, 3.5, 4.5]
                .iter()
                .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
                .collect::<Vec<u8>>(),
            vec![0.5f32; 4],
            vec![2.0f32, 3.0, 4.0, 5.0],
        ),
    ] {
        let mut g = Graph::new("typed_io_param_add");
        let x = g.input("x", Shape::new(&[4], DType::F32));
        let b = g.param("b", Shape::new(&[4], DType::F32));
        let s = g.binary(BinaryOp::Add, x, b, Shape::new(&[4], DType::F32));
        g.set_outputs(vec![s]);
        let mut c = Session::new(Device::Cpu).compile(g);
        c.set_param_typed("b", &bytes, dt);
        assert_eq!(c.run(&[("x", &xs)]), vec![want]);
    }
}

#[test]
fn run_typed_narrows_an_f16_output() {
    use half::f16;
    let _gpu = common::serialize_gpu();
    let mut g = Graph::new("typed_io_narrow_f16");
    let x = g.input("x", Shape::new(&[6], DType::F32));
    let r = g.add_node(
        Op::Activation(Activation::Relu),
        vec![x],
        Shape::new(&[6], DType::F32),
    );
    let c = g.add_node(
        Op::Cast { to: DType::F16 },
        vec![r],
        Shape::new(&[6], DType::F16),
    );
    g.set_outputs(vec![c]);
    let mut compiled = Session::new(Device::Cpu).compile(g);
    let xs: Vec<f32> = vec![-1.0, 0.0, 0.5, 1.0, 2.5, -2.0];
    let xs_bytes: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
    let outs = compiled.run_typed(&[("x", &xs_bytes, DType::F32)]);
    let (bytes, dt) = &outs[0];
    assert_eq!(*dt, DType::F16, "graph output is F16");
    assert_eq!(bytes.len(), 12, "6 elems * 2 bytes per F16");
    let got: Vec<f16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f16::from_le_bytes([b[0], b[1]]))
        .collect();
    let want: Vec<f16> = xs.iter().map(|v| f16::from_f32(v.max(0.0))).collect();
    assert_eq!(got, want);
}

fn representative(kind: OpKind) -> Op {
    match kind {
        OpKind::FusedConvBiasAct => Op::FusedConvBiasAct {
            kernel_size: vec![3, 3],
            stride: vec![1, 1],
            padding: vec![1, 1],
            dilation: vec![1, 1],
            groups: 1,
            activation: Some(Activation::Relu),
            has_residual: false,
        },
        OpKind::FusedTransformerLayer => Op::FusedTransformerLayer {
            num_heads: 2,
            head_dim: 8,
            intermediate_size: 32,
            eps1: 1e-5,
            eps2: 1e-5,
            activation: Activation::Silu,
            has_bias: false,
        },
        OpKind::TransformRegion => Op::TransformRegion {
            steps: Vec::<TransformStep>::new(),
            num_inputs: 1,
        },
        OpKind::BatchElementwiseRegion => Op::BatchElementwiseRegion {
            chain: Vec::<ChainStep>::new(),
            num_batch_inputs: 1,
            scalar_input_mask: 0,
            input_modulus: [0; 16],
            prologue: RegionPrologue::default(),
            prologue_input: 0,
        },
        other => {
            panic!("mahbot_rlx_cpu::NO_THUNK_ARM grew {other:?} with no representative Op here")
        }
    }
}

#[test]
fn cpu_expands_every_kind_it_cannot_thunk() {
    for &kind in mahbot_rlx_cpu::NO_THUNK_ARM {
        let mut g = Graph::new("nop_risk");
        let x = g.input("x", Shape::new(&[1, 4], DType::F32));
        let n = g.add_node(
            representative(kind),
            vec![x],
            Shape::new(&[1, 4], DType::F32),
        );
        g.set_outputs(vec![n]);
        let out = std::panic::catch_unwind(move || mahbot_rlx_cpu::prepare_graph_for_thunks(g));
        let Ok(out) = out else {
            continue;
        };
        assert!(
            !out.nodes().iter().any(|n| n.op.kind() == kind),
            "mahbot-rlx-cpu lists {kind:?} in NO_THUNK_ARM but prepare_graph_for_thunks leaves it \
             in the graph — it will compile to Thunk::Nop and return zeros"
        );
    }
}

type Router = (&'static str, &'static [OpKind], fn(&Op) -> bool);

#[allow(clippy::vec_init_then_push)]
fn routers() -> Vec<Router> {
    #[allow(unused_mut)]
    let mut out: Vec<Router> = Vec::new();
    #[cfg(feature = "gpu")]
    out.push((
        "wgpu",
        mahbot_rlx_wgpu::supported_ops::SUPPORTED_OPS,
        mahbot_rlx_wgpu::supported_ops::routes_to_cpu_host,
    ));
    out
}

#[test]
fn no_backend_both_claims_and_host_routes_a_cpu_nop_op() {
    let routers = routers();
    assert!(
        !routers.is_empty(),
        "no backend router compiled in — run this with the `gpu` feature"
    );
    for (name, claims, routes) in routers {
        for &kind in mahbot_rlx_cpu::NO_THUNK_ARM {
            let op = representative(kind);
            assert!(
                !(claims.contains(&kind) && routes(&op)),
                "{name} claims {kind:?} and routes it to the CPU host fallback, which has no \
                 thunk arm for it: that returns a buffer of zeros with no error"
            );
        }
    }
}
