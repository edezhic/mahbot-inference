// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "cpu")]

#[cfg(feature = "gpu")]
use mahbot_rlx_ir::ScatterNdReduction;
use mahbot_rlx_ir::infer::GraphExt;
use mahbot_rlx_ir::op::Op;
use mahbot_rlx_ir::{DType, Graph, PadMode, Shape};
use mahbot_rlx_runtime::{Device, Session};

mod common;

#[cfg(feature = "gpu")]
fn iota(n: usize) -> Vec<f32> {
    (0..n).map(|i| i as f32 + 1.0).collect()
}

fn run_graph(device: Device, g: Graph, inputs: &[(&str, &[f32])]) -> Vec<f32> {
    Session::new(device).compile(g).run(inputs).pop().unwrap()
}

#[cfg(feature = "gpu")]
fn both(what: &str, build: impl Fn() -> (Graph, Vec<(&'static str, Vec<f32>)>)) {
    let run = |device: Device| {
        let (g, inputs) = build();
        let borrowed: Vec<(&str, &[f32])> =
            inputs.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        Session::new(device)
            .compile(g)
            .run(&borrowed)
            .pop()
            .unwrap()
    };
    let cpu = run(Device::Cpu);
    let gpu = run(Device::Gpu);
    assert_eq!(
        gpu, cpu,
        "{what}: wgpu != cpu\n  gpu={gpu:?}\n  cpu={cpu:?}"
    );
}

#[test]
#[cfg(feature = "gpu")]
fn native_indexing_kernels_match_cpu() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless_available(Device::Gpu, "wgpu") {
        return;
    }

    both("gather_nd slice", || {
        let mut g = Graph::new("gnd_slice");
        let data = g.input("data", Shape::new(&[2, 2, 2], DType::F32));
        let idx = g.input("indices", Shape::new(&[2, 1], DType::F32));
        let y = g.gather_nd(data, idx, 0, Shape::new(&[2, 2, 2], DType::F32));
        g.set_outputs(vec![y]);
        (g, vec![("data", iota(8)), ("indices", vec![1.0, 0.0])])
    });

    both("gather_nd scalar", || {
        let mut g = Graph::new("gnd_scalar");
        let data = g.input("data", Shape::new(&[3, 4], DType::F32));
        let idx = g.input("indices", Shape::new(&[3, 2], DType::F32));
        let y = g.gather_nd(data, idx, 0, Shape::new(&[3], DType::F32));
        g.set_outputs(vec![y]);
        (
            g,
            vec![
                ("data", iota(12)),
                ("indices", vec![0.0, 3.0, 2.0, 1.0, 1.0, 0.0]),
            ],
        )
    });

    both("gather_nd batch_dims=1", || {
        let mut g = Graph::new("gnd_bd");
        let data = g.input("data", Shape::new(&[2, 3, 4], DType::F32));
        let idx = g.input("indices", Shape::new(&[2, 1, 1], DType::F32));
        let y = g.gather_nd(data, idx, 1, Shape::new(&[2, 1, 4], DType::F32));
        g.set_outputs(vec![y]);
        (g, vec![("data", iota(24)), ("indices", vec![2.0, 0.0])])
    });

    both("gather_nd wrap/clamp", || {
        let mut g = Graph::new("gnd_wrap");
        let data = g.input("data", Shape::new(&[4, 3], DType::F32));
        let idx = g.input("indices", Shape::new(&[3, 1], DType::F32));
        let y = g.gather_nd(data, idx, 0, Shape::new(&[3, 3], DType::F32));
        g.set_outputs(vec![y]);
        (
            g,
            vec![("data", iota(12)), ("indices", vec![-1.0, 99.0, -4.0])],
        )
    });

    for (name, dims, idx_dims, axis, indices) in [
        (
            "gather_elements axis=1",
            &[2usize, 4][..],
            &[2usize, 4][..],
            1i32,
            vec![0.0, 2.0, 1.0, 3.0, 1.0, 0.0, 3.0, 2.0],
        ),
        (
            "gather_elements axis=0",
            &[3, 3],
            &[3, 3],
            0,
            vec![1.0, 2.0, 0.0, 2.0, 0.0, 1.0, 0.0, 1.0, 2.0],
        ),
        (
            "gather_elements rank3 axis=2",
            &[2, 3, 4],
            &[2, 3, 2],
            2,
            vec![0.0, 3.0, 1.0, 2.0, 3.0, 0.0, 2.0, 2.0, 1.0, 3.0, 0.0, 1.0],
        ),
        (
            "gather_elements [4,5] <- idx [2,3]",
            &[4, 5],
            &[2, 3],
            1,
            vec![0.0, 4.0, 2.0, 1.0, 3.0, 0.0],
        ),
        (
            "gather_elements wrap/clamp",
            &[3, 4],
            &[3, 4],
            1,
            vec![
                -1.0, 7.0, 0.0, -4.0, 2.0, -2.0, 9.0, 1.0, 0.0, 3.0, -3.0, 2.0,
            ],
        ),
    ] {
        both(name, || {
            let mut g = Graph::new("gel");
            let data = g.input("data", Shape::new(dims, DType::F32));
            let idx = g.input("indices", Shape::new(idx_dims, DType::F32));
            let y = g.gather_elements(data, idx, axis);
            g.set_outputs(vec![y]);
            (
                g,
                vec![
                    ("data", iota(dims.iter().product())),
                    ("indices", indices.clone()),
                ],
            )
        });
    }

    for (name, axis, indices) in [
        (
            "scatter_elements axis=1",
            1i32,
            vec![0.0, 2.0, 1.0, 1.0, 0.0, 2.0, 2.0, 1.0, 0.0],
        ),
        (
            "scatter_elements axis=0",
            0,
            vec![2.0, 0.0, 1.0, 0.0, 1.0, 2.0, 1.0, 2.0, 0.0],
        ),
    ] {
        both(name, || {
            let mut g = Graph::new("sel");
            let data = g.input("data", Shape::new(&[3, 3], DType::F32));
            let idx = g.input("indices", Shape::new(&[3, 3], DType::F32));
            let upd = g.input("updates", Shape::new(&[3, 3], DType::F32));
            let y = g.scatter_elements(data, idx, upd, axis, ScatterNdReduction::None);
            g.set_outputs(vec![y]);
            (
                g,
                vec![
                    ("data", iota(9)),
                    ("indices", indices.clone()),
                    ("updates", (0..9).map(|i| -(i as f32) - 1.0).collect()),
                ],
            )
        });
    }

    both("scatter_elements [4,5] <- idx [2,3]", || {
        let mut g = Graph::new("sel_small");
        let data = g.input("data", Shape::new(&[4, 5], DType::F32));
        let idx = g.input("indices", Shape::new(&[2, 3], DType::F32));
        let upd = g.input("updates", Shape::new(&[2, 3], DType::F32));
        let y = g.scatter_elements(data, idx, upd, 1, ScatterNdReduction::None);
        g.set_outputs(vec![y]);
        (
            g,
            vec![
                ("data", iota(20)),
                ("indices", vec![0.0, 4.0, 2.0, 1.0, 3.0, 0.0]),
                ("updates", (0..6).map(|i| -(i as f32) - 1.0).collect()),
            ],
        )
    });

    both("scatter_nd row slices", || {
        let mut g = Graph::new("snd_row");
        let data = g.input("data", Shape::new(&[4, 3], DType::F32));
        let idx = g.input("indices", Shape::new(&[2, 1], DType::F32));
        let upd = g.input("updates", Shape::new(&[2, 3], DType::F32));
        let y = g.scatter_nd(data, idx, upd, ScatterNdReduction::None);
        g.set_outputs(vec![y]);
        (
            g,
            vec![
                ("data", iota(12)),
                ("indices", vec![0.0, 3.0]),
                ("updates", (0..6).map(|i| -(i as f32) - 1.0).collect()),
            ],
        )
    });

    both("scatter_nd scalars", || {
        let mut g = Graph::new("snd_scalar");
        let data = g.input("data", Shape::new(&[2, 2, 2], DType::F32));
        let idx = g.input("indices", Shape::new(&[2, 3], DType::F32));
        let upd = g.input("updates", Shape::new(&[2], DType::F32));
        let y = g.scatter_nd(data, idx, upd, ScatterNdReduction::None);
        g.set_outputs(vec![y]);
        (
            g,
            vec![
                ("data", iota(8)),
                ("indices", vec![0.0, 1.0, 1.0, 1.0, 0.0, 0.0]),
                ("updates", vec![-1.0, -2.0]),
            ],
        )
    });

    both("scatter_nd k=5", || {
        let mut g = Graph::new("snd_k5");
        let data = g.input("data", Shape::new(&[2, 2, 2, 2, 2], DType::F32));
        let idx = g.input("indices", Shape::new(&[2, 5], DType::F32));
        let upd = g.input("updates", Shape::new(&[2], DType::F32));
        let y = g.scatter_nd(data, idx, upd, ScatterNdReduction::None);
        g.set_outputs(vec![y]);
        (
            g,
            vec![
                ("data", iota(32)),
                (
                    "indices",
                    vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                ),
                ("updates", vec![-1.0, -2.0]),
            ],
        )
    });

    both("scatter_nd wrap/clamp", || {
        let mut g = Graph::new("snd_wrap");
        let data = g.input("data", Shape::new(&[4, 3], DType::F32));
        let idx = g.input("indices", Shape::new(&[2, 1], DType::F32));
        let upd = g.input("updates", Shape::new(&[2, 3], DType::F32));
        let y = g.scatter_nd(data, idx, upd, ScatterNdReduction::None);
        g.set_outputs(vec![y]);
        (
            g,
            vec![
                ("data", iota(12)),
                ("indices", vec![-4.0, 9.0]),
                ("updates", (0..6).map(|i| -(i as f32) - 1.0).collect()),
            ],
        )
    });

    for (name, reduction, idx, updates) in [
        (
            "scatter_nd add (host route)",
            ScatterNdReduction::Add,
            vec![0.0, 1.0, 1.0],
            (0..9).map(|i| -(i as f32) - 1.0).collect::<Vec<f32>>(),
        ),
        (
            "scatter_nd mul (host route)",
            ScatterNdReduction::Mul,
            vec![0.0, 2.0],
            vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        ),
    ] {
        both(name, || {
            let mut g = Graph::new("snd_acc");
            let data = g.input("data", Shape::new(&[4, 3], DType::F32));
            let idx_in = g.input("indices", Shape::new(&[idx.len(), 1], DType::F32));
            let upd = g.input("updates", Shape::new(&[idx.len(), 3], DType::F32));
            let y = g.scatter_nd(data, idx_in, upd, reduction);
            g.set_outputs(vec![y]);
            (
                g,
                vec![
                    ("data", iota(12)),
                    ("indices", idx.clone()),
                    ("updates", updates.clone()),
                ],
            )
        });
    }
}

fn pad_run(
    device: Device,
    dims: &[usize],
    pads: Vec<[usize; 2]>,
    mode: PadMode,
    x: &[f32],
) -> Vec<f32> {
    let mut g = Graph::new("pad");
    let inp = g.input("x", Shape::new(dims, DType::F32));
    let y = g.pad_(inp, pads, mode);
    g.set_outputs(vec![y]);
    run_graph(device, g, &[("x", x)])
}

#[cfg(feature = "gpu")]
fn all_pad_modes() -> [PadMode; 4] {
    [
        PadMode::Constant(9.0),
        PadMode::Reflect,
        PadMode::Replicate,
        PadMode::Circular,
    ]
}

#[test]
fn pad_matches_numpy_and_the_sequential_reference() {
    let _gpu = common::serialize_gpu();
    let x = [1.0, 2.0, 3.0, 4.0];
    let cases: &[(PadMode, [f32; 8])] = &[
        (PadMode::Constant(0.0), [0., 0., 1., 2., 3., 4., 0., 0.]),
        (PadMode::Reflect, [3., 2., 1., 2., 3., 4., 3., 2.]),
        (PadMode::Replicate, [1., 1., 1., 2., 3., 4., 4., 4.]),
        (PadMode::Circular, [3., 4., 1., 2., 3., 4., 1., 2.]),
    ];
    for (mode, want) in cases {
        let got = pad_run(Device::Cpu, &[4], vec![[2, 2]], *mode, &x);
        assert_eq!(got.as_slice(), want.as_slice(), "1-D {mode:?}");
    }

    let got = pad_run(
        Device::Cpu,
        &[3],
        vec![[1, 2]],
        PadMode::Constant(-1.0),
        &[5.0, 6.0, 7.0],
    );
    assert_eq!(got, vec![-1.0, 5.0, 6.0, 7.0, -1.0, -1.0]);

    let dims = [2usize, 3];
    let x: Vec<f32> = (1..=6).map(|i| i as f32).collect();
    let pads = vec![[0, 0], [1, 1]];
    let got = pad_run(Device::Cpu, &dims, pads, PadMode::Replicate, &x);
    assert_eq!(got, vec![1., 1., 2., 3., 3., 4., 4., 5., 6., 6.]);
}

#[test]
#[cfg(feature = "gpu")]
fn pad_wgpu_matches_cpu() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless_available(Device::Gpu, "wgpu") {
        return;
    }
    for (dims, pads) in [
        (vec![5usize], vec![[2usize, 2]]),
        (vec![2, 3, 4], vec![[1, 1], [1, 2], [0, 3]]),
        (vec![3, 3], vec![[2, 1], [1, 2]]),
        (vec![4, 1, 3], vec![[1, 2], [0, 0], [2, 1]]),
    ] {
        let n: usize = dims.iter().product();
        let x: Vec<f32> = (0..n).map(|i| (i % 7) as f32 * 0.5 - 1.0).collect();
        for mode in all_pad_modes() {
            assert_eq!(
                pad_run(Device::Gpu, &dims, pads.clone(), mode, &x),
                pad_run(Device::Cpu, &dims, pads.clone(), mode, &x),
                "wgpu pad {mode:?} dims={dims:?} pads={pads:?}"
            );
        }
    }
}

#[test]
fn a_channel_vector_broadcasts_to_every_position() {
    let f = DType::F32;
    for (c, target) in [
        (16, [32, 16, 1, 257]),
        (40, [32, 40, 1, 232]),
        (8, [32, 8, 8, 257]),
        (3, [1, 3, 1, 1]),
        (5, [2, 5, 4, 1]),
        (16, [1, 16, 1, 65]),
    ] {
        let mut g = Graph::new("expand_channel");
        let b = g.input("b", Shape::new(&[c], f));
        let b4 = g.reshape(b, vec![1, c as i64, 1, 1], Shape::new(&[1, c, 1, 1], f));
        let out = g.add_node(
            Op::Expand {
                target_shape: target.iter().map(|&d| d as i64).collect(),
            },
            vec![b4],
            Shape::new(&target, f),
        );
        g.set_outputs(vec![out]);
        let bias: Vec<f32> = (0..c).map(|i| i as f32 * 0.25 - 1.0).collect();
        let got = Session::new(Device::Cpu)
            .compile(g)
            .run(&[("b", &bias)])
            .remove(0);
        let [n, _, h, w] = target;
        assert_eq!(got.len(), n * c * h * w);
        for (k, v) in got.iter().enumerate() {
            let ch = (k / (h * w)) % c;
            assert_eq!(
                v.to_bits(),
                (ch as f32 * 0.25 - 1.0).to_bits(),
                "target {target:?} at {k}"
            );
        }
    }
}
