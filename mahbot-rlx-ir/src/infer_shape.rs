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
        Op::GroupedMatMul => shape::grouped_matmul_shape(in_shape(0), in_shape(1)).sink(rejected),
        Op::LogMel => crate::audio::log_mel_output_shape(in_shape(0), in_shape(1)).sink(rejected),
        Op::WelchPeaks { k, n_segments } => {
            crate::audio::welch_peaks_output_shape(in_shape(0), *k, *n_segments).sink(rejected)
        }

        Op::Binary(_) => shape::binary_shape(in_shape(0), in_shape(1)).sink(rejected),
        Op::Compare(_) => shape::compare_shape(in_shape(0), in_shape(1)).sink(rejected),
        Op::Where => {
            let branches = shape::binary_shape(in_shape(1), in_shape(2)).sink(rejected)?;
            shape::binary_shape(in_shape(0), &branches)
                .sink(rejected)
                .map(|s| s.with_dtype(branches.dtype()))
        }
        Op::Fma => {
            let ab = shape::binary_shape(in_shape(0), in_shape(1)).sink(rejected)?;
            shape::binary_shape(&ab, in_shape(2)).sink(rejected)
        }

        Op::Activation(_) | Op::Conjugate => Some(shape::unary_shape(in_shape(0))),
        Op::ComplexNormSq => Some(Shape::from_dims(in_shape(0).dims(), DType::F32)),
        Op::Cast { to } => Some(shape::cast_shape(in_shape(0), *to)),

        Op::RngNormal { .. } | Op::RngUniform { .. } => {
            if node.inputs.is_empty() {
                Some(node.shape.clone())
            } else {
                Some(shape::unary_shape(in_shape(0)))
            }
        }

        Op::Reduce { axes, keep_dim, .. } => {
            shape::reduce_shape(in_shape(0), axes, *keep_dim).sink(rejected)
        }
        Op::Histogram { bins, .. } => Some(Shape::new(&[*bins], DType::F32)),
        Op::ArgMax { axis, keep_dim } | Op::ArgMin { axis, keep_dim } => {
            shape::reduce_shape(in_shape(0), &[*axis], *keep_dim).sink(rejected)
        }
        Op::Softmax { .. } => Some(shape::softmax_shape(in_shape(0))),
        Op::Cumsum { .. } | Op::CumProd { .. } | Op::CumMax { .. } => {
            Some(shape::unary_shape(in_shape(0)))
        }

        Op::Reshape { new_shape } => shape::reshape_shape(in_shape(0), new_shape).sink(rejected),
        Op::Transpose { perm } => shape::transpose_shape(in_shape(0), perm).sink(rejected),
        Op::Narrow { axis, len, .. } => {
            shape::narrow_shape(in_shape(0), *axis, *len).sink(rejected)
        }
        Op::Concat { axis } => {
            let inputs: Vec<&Shape> = node.inputs.iter().map(|&id| graph.shape(id)).collect();
            shape::concat_shape(&inputs, *axis).sink(rejected)
        }
        Op::DynamicUpdateSlice { axis } => {
            shape::dynamic_update_slice_shape(in_shape(0), in_shape(1), *axis).sink(rejected)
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
        // ScatterND / ScatterElements output matches `data` (input 0).
        Op::ScatterNd { .. } | Op::ScatterElements { .. } => Some(shape::unary_shape(in_shape(0))),
        // GatherElements output matches `indices` (input 1).
        Op::GatherElements { .. } => Some(in_shape(1).clone()),
        // GatherND: indices[:-1] + data[batch+k:] — fall back to declared shape.
        Op::GatherNd { .. } => Some(node.shape.clone()),
        // Reverse flips element order along axes; shape is unchanged.
        Op::Reverse { .. } => Some(shape::unary_shape(in_shape(0))),
        Op::Pad { pads, .. } => shape::pad_shape(in_shape(0), pads).sink(rejected),
        Op::Slice { axis, len, .. } => shape::slice_shape(in_shape(0), *axis, *len).sink(rejected),
        // Roll is a permutation of elements — shape is preserved exactly.
        Op::Roll { .. } => Some(shape::unary_shape(in_shape(0))),
        Op::Clamp { .. } | Op::Trilu { .. } => Some(shape::unary_shape(in_shape(0))),
        Op::Tile { reps } => shape::tile_shape(in_shape(0), reps).sink(rejected),
        Op::Expand { target_shape } => {
            shape::expand_shape(in_shape(0), target_shape).sink(rejected)
        }

        Op::LayerNorm { .. } | Op::LayerNorm2d { .. } | Op::GroupNorm { .. } => {
            Some(shape::unary_shape(in_shape(0)))
        }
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
        Op::ResizeNearest2x => {
            let in_s = in_shape(0);
            if in_s.rank() == 4 {
                Some(Shape::new(
                    &[
                        in_s.dim(0).unwrap_static(),
                        in_s.dim(1).unwrap_static(),
                        in_s.dim(2).unwrap_static() * 2,
                        in_s.dim(3).unwrap_static() * 2,
                    ],
                    in_s.dtype(),
                ))
            } else {
                None
            }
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
        Op::AxialRope2d { .. } => Some(shape::unary_shape(in_shape(0))),

        Op::Im2Col {
            kernel_size,
            stride,
            padding,
            dilation,
        } => {
            let ks = [kernel_size[0], kernel_size.get(1).copied().unwrap_or(1)];
            let st = [stride[0], stride.get(1).copied().unwrap_or(1)];
            let pad = [padding[0], padding.get(1).copied().unwrap_or(0)];
            let dil = [dilation[0], dilation.get(1).copied().unwrap_or(1)];
            shape::im2col_output_shape(in_shape(0), ks, st, pad, dil).sink(rejected)
        }

        Op::FusedMatMulBiasAct { .. } => {
            shape::matmul_shape(in_shape(0), in_shape(1)).sink(rejected)
        }
        Op::FusedMatMulResidual => shape::matmul_shape(in_shape(0), in_shape(1)).sink(rejected),
        // Like `Op::Conv`, the output shape is set explicitly by the fusion pass
        // (from the pre-fusion conv/activation output); nothing to infer here.
        Op::FusedConvBiasAct { .. } => None,
        Op::FusedSwiGLU { .. } => None,
        Op::FusedResidualLN { .. } | Op::FusedResidualRmsNorm { .. } => {
            Some(shape::unary_shape(in_shape(0)))
        }

        // DiT adaLN-Zero: out shape == x; scale/shift must broadcast to x
        // (typically `[B,1,D]` over `[B,S,D]`) with matching last feature dim.
        Op::AdaLayerNorm { .. } => {
            let x = in_shape(0);
            let scale = in_shape(1);
            let shift = in_shape(2);
            let b_scale = shape::broadcast(scale, x).sink(rejected)?;
            let b_shift = shape::broadcast(shift, x).sink(rejected)?;
            if b_scale.dims() != x.dims() || b_shift.dims() != x.dims() {
                return None;
            }
            Some(shape::unary_shape(x))
        }
        // DiT gated residual: out == x; y same shape as x; gate broadcasts to x.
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

        // `w [k, n]` for the Int8 / NVFP4 `DequantMatMul` schemes — see
        // each op's input contract.
        Op::DequantMatMul { .. } => {
            if in_shape(1).rank() < 2 {
                return None;
            }
            shape::matmul_shape(in_shape(0), in_shape(1)).sink(rejected)
        }

        // Native low-precision GEMM, TN layout: lhs [m,k], rhs [n,k] (K-last),
        // out = [m,n] f32 (f32 is the accumulation type — operands are U8 codes).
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

        // Quantize keeps the logical shape, switches dtype to packed U8 codes.
        Op::ScaledQuantize { .. } => Some(shape::unary_shape(in_shape(0)).with_dtype(DType::U8)),

        // Scale tensor: one value (per-tensor), or one per block along the
        // last (K) axis (block / NVFP4). Dtype follows the layout.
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

        Op::DotGeneral { .. }
        | Op::If { .. }
        | Op::While { .. }
        | Op::SelectiveScan { .. }
        | Op::GatedDeltaNet { .. }
        | Op::Mamba2 { .. }
        | Op::FusedAttentionBlock { .. }
        | Op::FusedTransformerLayer { .. } => Some(shape::unary_shape(in_shape(0))),
        // x `[batch, seq, input]` → y `[batch, seq, hidden]` (preserve
        // batch/seq, static or dynamic; only the feature axis changes).
        Op::Lstm {
            hidden_size,
            bidirectional,
            ..
        }
        | Op::Gru {
            hidden_size,
            bidirectional,
            ..
        }
        | Op::Rnn {
            hidden_size,
            bidirectional,
            ..
        } => {
            let d = if *bidirectional { 2 } else { 1 };
            Some(
                in_shape(0)
                    .clone()
                    .with_dim(2, Dim::Static(d * *hidden_size)),
            )
        }
        Op::Scan {
            length,
            save_trajectory,
            ..
        } => {
            let carry = in_shape(0);
            if *save_trajectory {
                let mut dims = vec![Dim::Static(*length as usize)];
                for i in 0..carry.rank() {
                    dims.push(carry.dim(i));
                }
                Some(Shape::from_dims(&dims, carry.dtype()))
            } else {
                Some(shape::unary_shape(carry))
            }
        }
        Op::ElementwiseRegion {
            prologue, chain, ..
        } => {
            let mut in_s = in_shape(0).clone();
            for i in 1..node.inputs.len() {
                if let Ok(b) = shape::binary_shape(&in_s, in_shape(i)) {
                    in_s = b;
                }
            }
            if *prologue == RegionPrologue::ResizeNearest2x && in_s.rank() == 4 {
                in_s = Shape::new(
                    &[
                        in_s.dim(0).unwrap_static(),
                        in_s.dim(1).unwrap_static(),
                        in_s.dim(2).unwrap_static() * 2,
                        in_s.dim(3).unwrap_static() * 2,
                    ],
                    in_s.dtype(),
                );
            }
            // Output dtype = dtype of the chain's final step, NOT input 0's.
            if let Some(dt) = chain_output_dtype(chain, &|i| in_shape(i).dtype()) {
                in_s = in_s.with_dtype(dt);
            }
            Some(in_s)
        }
        Op::BatchElementwiseRegion {
            prologue,
            num_batch_inputs,
            ..
        } => {
            let n = *num_batch_inputs as usize;
            let mut out_s = in_shape(0).clone();
            if *prologue == RegionPrologue::ResizeNearest2x && out_s.rank() == 4 {
                out_s = Shape::new(
                    &[
                        out_s.dim(0).unwrap_static(),
                        out_s.dim(1).unwrap_static(),
                        out_s.dim(2).unwrap_static() * 2,
                        out_s.dim(3).unwrap_static() * 2,
                    ],
                    out_s.dtype(),
                );
            }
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
        Op::TransformRegion { steps, .. } => {
            let mut in_s = in_shape(0).clone();
            for step in steps {
                if !matches!(step, TransformStep::ResizeNearest2x(_)) {
                    return None;
                }
                if in_s.rank() != 4 {
                    return None;
                }
                in_s = Shape::new(
                    &[
                        in_s.dim(0).unwrap_static(),
                        in_s.dim(1).unwrap_static(),
                        in_s.dim(2).unwrap_static() * 2,
                        in_s.dim(3).unwrap_static() * 2,
                    ],
                    in_s.dtype(),
                );
            }
            Some(in_s)
        }
        Op::Conv3d {
            stride,
            padding,
            dilation,
            groups,
        } => {
            let w = in_shape(1);
            if w.rank() != 5 {
                return None;
            }
            let ks = [
                w.dim(2).unwrap_static(),
                w.dim(3).unwrap_static(),
                w.dim(4).unwrap_static(),
            ];
            shape::conv3d_output_shape(in_shape(0), w, ks, *stride, *padding, *dilation, *groups)
                .sink(rejected)
        }
        Op::ConvTranspose3d {
            stride,
            padding,
            dilation,
            output_padding,
            groups,
        } => {
            let w = in_shape(1);
            if w.rank() != 5 {
                return None;
            }
            let ks = [
                w.dim(2).unwrap_static(),
                w.dim(3).unwrap_static(),
                w.dim(4).unwrap_static(),
            ];
            shape::conv_transpose3d_output_shape(
                in_shape(0),
                w,
                ks,
                *stride,
                *padding,
                *dilation,
                *output_padding,
                *groups,
            )
            .sink(rejected)
        }

        Op::Custom { .. }
        | Op::CustomFn { .. }
        | Op::Conv { .. }
        | Op::ConvTranspose2d { .. }
        | Op::Pool { .. }
        | Op::Fft { .. }
        | Op::FftQ { .. }
        | Op::FftButterflyStage { .. } => None,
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
            ChainStep::Compare(..) => crate::DType::Bool,
            ChainStep::Cast(d, _) => *d,
            ChainStep::Activation(_, o) => operand(o, &step_dt),
            ChainStep::Binary(_, l, _) => operand(l, &step_dt),
            ChainStep::Where(_, t, _) => operand(t, &step_dt),
        };
        step_dt.push(dt);
    }
    step_dt.last().copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Graph, Op};

    #[test]
    fn scan_save_trajectory_infers_length_by_carry() {
        let mut g = Graph::new("scan_traj");
        let init = g.input("init", Shape::new(&[80], DType::F32));
        let body = Graph::new("body");
        let scan = g.add_node(
            Op::Scan {
                body: Box::new(body),
                length: 70,
                save_trajectory: true,
                num_bcast: 0,
                num_xs: 0,
            },
            vec![init],
            Shape::new(&[70, 80], DType::F32),
        );
        let node = g.node(scan).clone();
        let inferred = infer_output_shape(&g, &node).expect("scan infer");
        assert_eq!(inferred.dims(), node.shape.dims());
    }

    #[test]
    fn scan_without_trajectory_infers_carry_only() {
        let mut g = Graph::new("scan_carry");
        let init = g.input("init", Shape::new(&[80], DType::F32));
        let body = Graph::new("body");
        let scan = g.add_node(
            Op::Scan {
                body: Box::new(body),
                length: 70,
                save_trajectory: false,
                num_bcast: 0,
                num_xs: 0,
            },
            vec![init],
            Shape::new(&[80], DType::F32),
        );
        let node = g.node(scan).clone();
        let inferred = infer_output_shape(&g, &node).expect("scan infer");
        assert_eq!(inferred.dims(), node.shape.dims());
    }
}
