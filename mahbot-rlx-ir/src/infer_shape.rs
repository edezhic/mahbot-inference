// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Re-derive output shapes from inputs — the verifier uses it to catch a wrong `Node::shape`.

use crate::op::*;
use crate::shape;
use crate::shape::Dim;
use crate::{DType, Graph, Node, Shape};

trait SinkErr {
    fn sink(self, out: &mut Option<String>) -> Option<Shape>;
}

impl SinkErr for Result<Shape, String> {
    fn sink(self, out: &mut Option<String>) -> Option<Shape> {
        match self {
            Ok(shape) => Some(shape),
            Err(message) => {
                out.get_or_insert(message);
                None
            }
        }
    }
}

pub fn infer_output_shape(graph: &Graph, node: &Node) -> Option<Shape> {
    infer_output_shape_reporting(graph, node).0
}

pub fn infer_output_shape_reporting(graph: &Graph, node: &Node) -> (Option<Shape>, Option<String>) {
    let mut rejected = None;
    let shape = infer_output_shape_inner(graph, node, &mut rejected);
    (shape, rejected)
}

fn infer_output_shape_inner(
    graph: &Graph,
    node: &Node,
    rejected: &mut Option<String>,
) -> Option<Shape> {
    let in_shape = |i: usize| graph.shape(node.inputs[i]);
    match &node.op {
        Op::Input { .. } | Op::Param { .. } | Op::Constant { .. } => None,
        Op::MatMul => shape::matmul_shape(in_shape(0), in_shape(1)).sink(rejected),
        Op::Binary(_) => shape::binary_shape(in_shape(0), in_shape(1)).sink(rejected),
        Op::Activation(_) => Some(shape::unary_shape(in_shape(0))),
        Op::Cast { to } => Some(shape::cast_shape(in_shape(0), *to)),
        Op::Reduce { axes, keep_dim, .. } => {
            shape::reduce_shape(in_shape(0), axes, *keep_dim).sink(rejected)
        }
        Op::ArgMax { axis, keep_dim } => {
            shape::reduce_shape(in_shape(0), &[*axis], *keep_dim).sink(rejected)
        }
        Op::Softmax { .. } => Some(shape::softmax_shape(in_shape(0))),
        Op::Reshape { new_shape } => shape::reshape_shape(in_shape(0), new_shape).sink(rejected),
        Op::Transpose { perm } => shape::transpose_shape(in_shape(0), perm).sink(rejected),
        Op::Narrow { axis, len, .. } => {
            shape::narrow_shape(in_shape(0), *axis, *len).sink(rejected)
        }
        Op::Concat { axis } => {
            let inputs: Vec<&Shape> = node.inputs.iter().map(|&id| graph.shape(id)).collect();
            shape::concat_shape(&inputs, *axis).sink(rejected)
        }
        Op::KvAppend { axis, pos } => {
            shape::kv_append_shape(in_shape(0), in_shape(1), *axis, *pos).sink(rejected)
        }
        Op::KvPack { pack } => {
            if pack.block == 0 {
                return None;
            }
            let row = in_shape(0);
            // The packed row keeps the row's outer dims: a dynamic one has no static shape to state.
            let mut dims: Vec<usize> = Vec::with_capacity(row.rank());
            for i in 0..row.rank().saturating_sub(1) {
                let dim = row.dim(i);
                if !dim.is_static() {
                    return None;
                }
                dims.push(dim.unwrap_static());
            }
            dims.push(pack.row_bytes());
            Some(Shape::new(&dims, DType::U8))
        }
        Op::Gather { axis } => shape::gather_shape(in_shape(0), in_shape(1), *axis).sink(rejected),
        Op::Reverse { .. } => Some(shape::unary_shape(in_shape(0))),
        Op::Pad { pads, .. } => shape::pad_shape(in_shape(0), pads).sink(rejected),
        Op::Clamp { .. } => Some(shape::unary_shape(in_shape(0))),
        Op::Expand { target_shape } => {
            shape::expand_shape(in_shape(0), target_shape).sink(rejected)
        }
        Op::LayerNorm { .. } | Op::LayerNorm2d { .. } => Some(shape::unary_shape(in_shape(0))),
        Op::RmsNorm { .. } => {
            let in_s = in_shape(0);
            let out = &node.shape;
            // `FuseRmsNormReshape` keeps the 3-D (or higher) input but
            // assigns a leading-flattened `[∏leading, H]` output shape.
            if out.rank() == 2 && in_s.rank() > 2 {
                if let Some(flat) = shape::leading_flatten_fused_shape(in_s) {
                    if flat == *out {
                        return Some(out.clone());
                    }
                }
            }
            Some(shape::unary_shape(in_s))
        }
        Op::Attention {
            num_heads,
            head_dim,
            v_head_dim,
            ..
        } => Some(shape::attention_shape_vdim(
            in_shape(0),
            *num_heads,
            *head_dim,
            v_head_dim.unwrap_or(*head_dim),
        )),
        Op::Rope { .. } => Some(shape::unary_shape(in_shape(0))),
        Op::FusedMatMulBiasAct { .. } => {
            shape::matmul_shape(in_shape(0), in_shape(1)).sink(rejected)
        }
        Op::FusedConvBiasAct { .. } => None,
        Op::FusedSwiGLU { .. } => None,
        Op::FusedResidualLN { .. } | Op::FusedResidualRmsNorm { .. } => {
            Some(shape::unary_shape(in_shape(0)))
        }
        Op::GatedResidual => {
            let x = in_shape(0);
            let y = in_shape(1);
            let gate = in_shape(2);
            if y.dims() != x.dims() {
                return None;
            }
            let b_gate = shape::broadcast(gate, x).sink(rejected)?;
            if b_gate.dims() != x.dims() {
                return None;
            }
            Some(shape::unary_shape(x))
        }
        Op::DequantMatMul { scheme } if scheme.is_gguf() => {
            if in_shape(1).rank() < 2 {
                return None;
            }
            shape::dequant_matmul_shape(in_shape(0), in_shape(1)).sink(rejected)
        }
        Op::DequantMatMul { .. } => {
            if in_shape(1).rank() < 2 {
                return None;
            }
            shape::matmul_shape(in_shape(0), in_shape(1)).sink(rejected)
        }
        Op::ScaledMatMul { .. } => {
            let lhs = in_shape(0);
            let rhs = in_shape(1);
            if lhs.rank() < 2 || rhs.rank() < 2 {
                None
            } else {
                let m = lhs.dims()[lhs.rank() - 2];
                let n = rhs.dims()[rhs.rank() - 2];
                Some(Shape::from_dims(&[m, n], DType::F32))
            }
        }
        Op::ScaledQuantize { .. } => Some(shape::unary_shape(in_shape(0)).with_dtype(DType::U8)),
        Op::ScaledQuantScale {
            scale_layout,
            format,
        } => {
            let _ = format;
            let sd = scale_layout.scale_dtype();
            match scale_layout {
                crate::ScaleLayout::PerTensor => Some(Shape::new(&[1], sd)),
                crate::ScaleLayout::BlockMxE8M0 { block }
                | crate::ScaleLayout::Nvfp4 { group: block } => {
                    let x = in_shape(0);
                    let dims = x.dims();
                    match dims.last() {
                        Some(Dim::Static(k)) => {
                            let mut out: Vec<usize> = dims[..dims.len() - 1]
                                .iter()
                                .map(|d| d.unwrap_static())
                                .collect();
                            out.push((*k).div_ceil(*block as usize));
                            Some(Shape::new(&out, sd))
                        }
                        // Dynamic K: builder must supply the shape explicitly.
                        _ => None,
                    }
                }
            }
        }
        Op::ElementwiseRegion { chain, .. } => {
            let mut in_s = in_shape(0).clone();
            for i in 1..node.inputs.len() {
                if let Ok(b) = shape::binary_shape(&in_s, in_shape(i)) {
                    in_s = b;
                }
            }
            // Output dtype = dtype of the chain's final step, NOT input 0's.
            if let Some(dt) = chain_output_dtype(chain, &|i| in_shape(i).dtype()) {
                in_s = in_s.with_dtype(dt);
            }
            Some(in_s)
        }
        Op::BatchElementwiseRegion {
            num_batch_inputs, ..
        } => {
            let n = *num_batch_inputs as usize;
            let mut out_s = in_shape(0).clone();
            if out_s.rank() >= 1 && n > 1 {
                let mut batch_dim = 0usize;
                for i in 0..n.min(node.inputs.len()) {
                    batch_dim += in_shape(i).dim(0).unwrap_static();
                }
                if batch_dim > 0 {
                    out_s = out_s.with_dim(0, shape::Dim::Static(batch_dim));
                }
            }
            Some(out_s)
        }
        Op::Custom { .. } | Op::Conv { .. } | Op::ConvTranspose2d { .. } => None,
        _ => None,
    }
}

/// Output dtype of a fused elementwise `chain` — the final step's dtype.
fn chain_output_dtype(
    chain: &[ChainStep],
    input_dtype: &dyn Fn(usize) -> crate::DType,
) -> Option<crate::DType> {
    let operand = |o: &ChainOperand, step_dt: &[crate::DType]| -> crate::DType {
        match o {
            ChainOperand::Input(i) => input_dtype(*i as usize),
            ChainOperand::Step(j) => step_dt[*j as usize],
        }
    };
    let mut step_dt: Vec<crate::DType> = Vec::with_capacity(chain.len());
    for step in chain {
        let dt = match step {
            ChainStep::Cast(d, _) => *d,
            ChainStep::Activation(_, o) => operand(o, &step_dt),
            ChainStep::Binary(_, l, _) => operand(l, &step_dt),
        };
        step_dt.push(dt);
    }
    step_dt.last().copied()
}
