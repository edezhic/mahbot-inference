// RLX - versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared FKL-style benchmark / test graphs.

use mahbot_rlx_ir::op::{Activation, ChainOperand, ChainStep};
use mahbot_rlx_ir::{DType, Graph, Op, Shape};

pub fn nchw(n: usize, c: usize, h: usize, w: usize) -> Shape {
    Shape::new(&[n, c, h, w], DType::F32)
}

pub fn batch_narrow_activation_regions_graph(
    name: &str,
    act: Activation,
    batch_n: usize,
    c: usize,
    h: usize,
    w: usize,
) -> Graph {
    let mut g = Graph::new(name);
    let batch = g.input("batch", nchw(batch_n, c, h, w));
    let chain = vec![ChainStep::Activation(act, ChainOperand::Input(0))];
    let mut slices = Vec::with_capacity(batch_n);
    for i in 0..batch_n {
        let sl = g.add_node(
            Op::Narrow {
                axis: 0,
                start: i,
                len: 1,
            },
            vec![batch],
            nchw(1, c, h, w),
        );
        slices.push(g.add_node(
            Op::ElementwiseRegion {
                chain: chain.clone(),
                num_inputs: 1,
                scalar_input_mask: 0,
                input_modulus: [0; 16],
            },
            vec![sl],
            nchw(1, c, h, w),
        ));
    }
    let out = g.add_node(Op::Concat { axis: 0 }, slices, nchw(batch_n, c, h, w));
    g.set_outputs(vec![out]);
    g
}

pub fn batch_narrow_activation_primitive_graph(
    name: &str,
    act: Activation,
    batch_n: usize,
    c: usize,
    h: usize,
    w: usize,
) -> Graph {
    let mut g = Graph::new(name);
    let batch = g.input("batch", nchw(batch_n, c, h, w));
    let mut slices = Vec::with_capacity(batch_n);
    for i in 0..batch_n {
        let sl = g.add_node(
            Op::Narrow {
                axis: 0,
                start: i,
                len: 1,
            },
            vec![batch],
            nchw(1, c, h, w),
        );
        slices.push(g.add_node(Op::Activation(act), vec![sl], nchw(1, c, h, w)));
    }
    let out = g.add_node(Op::Concat { axis: 0 }, slices, nchw(batch_n, c, h, w));
    g.set_outputs(vec![out]);
    g
}
