// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `fused` — extracted from the `unfuse` module for navigability (see `mod.rs`).

use mahbot_rlx_ir::shape::Shape as IrShape;
use mahbot_rlx_ir::{Dim, Graph, NodeId, Op};

use super::*;

pub(super) fn unfuse_fused_mat_mul_bias_act(
    node: &mahbot_rlx_ir::Node,
    new_inputs: Vec<NodeId>,
    out: &mut Graph,
) -> NodeId {
    let Op::FusedMatMulBiasAct { activation } = &node.op else {
        unreachable!()
    };
    {
        let in_x = new_inputs[0];
        let in_w = new_inputs[1];
        let in_b = new_inputs[2];
        let y_shape = node.shape.clone();
        let y0 = out.matmul(in_x, in_w, y_shape.clone());
        let bias_b = out.add_node(
            Op::Expand {
                target_shape: y_shape
                    .dims()
                    .iter()
                    .map(|d| match d {
                        Dim::Static(n) => *n as i64,
                        _ => -1,
                    })
                    .collect(),
            },
            vec![in_b],
            y_shape.clone(),
        );
        let y1 = out.binary(BinaryOp::Add, y0, bias_b, y_shape.clone());
        if let Some(act) = activation {
            out.activation(*act, y1, y_shape)
        } else {
            y1
        }
    }
}

pub(super) fn unfuse_fused_conv_bias_act(
    node: &mahbot_rlx_ir::Node,
    new_inputs: Vec<NodeId>,
    out: &mut Graph,
) -> NodeId {
    let Op::FusedConvBiasAct {
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
        activation,
        has_residual,
    } = &node.op
    else {
        unreachable!()
    };
    {
        let in_x = new_inputs[0];
        let in_w = new_inputs[1];
        let in_b = new_inputs[2];
        let y_shape = node.shape.clone(); // [N, C_out, H_out, W_out]
        let dtype = y_shape.dtype();

        let spatial = kernel_size.len();
        let y0 = out.conv2d(
            in_x,
            in_w,
            [kernel_size[0], kernel_size[1]],
            [stride[0], stride[1]],
            [padding[0], padding[1]],
            [dilation[0], dilation[1]],
            *groups,
        );

        let c_out = match y_shape.dim(1) {
            Dim::Static(n) => n,
            _ => panic!("FusedConvBiasAct unfuse: dynamic channel dim"),
        };
        let mut b_dims = vec![Dim::Static(1), Dim::Static(c_out)];
        b_dims.extend(std::iter::repeat_n(Dim::Static(1), spatial));
        let b4_shape = IrShape::from_dims(&b_dims, dtype);
        let mut b_i64 = vec![1i64, c_out as i64];
        b_i64.extend(std::iter::repeat_n(1i64, spatial));
        let b4 = out.reshape(in_b, b_i64, b4_shape);

        let be = out.add_node(
            Op::Expand {
                target_shape: y_shape
                    .dims()
                    .iter()
                    .map(|d| match d {
                        Dim::Static(n) => *n as i64,
                        _ => -1,
                    })
                    .collect(),
            },
            vec![b4],
            y_shape.clone(),
        );
        let y1 = out.binary(BinaryOp::Add, y0, be, y_shape.clone());
        let y1r = if *has_residual {
            let in_res = new_inputs
                .get(3)
                .copied()
                .expect("FusedConvBiasAct has_residual but missing residual input");
            out.binary(BinaryOp::Add, y1, in_res, y_shape.clone())
        } else {
            y1
        };
        if let Some(act) = activation {
            out.activation(*act, y1r, y_shape)
        } else {
            y1r
        }
    }
}

pub(super) fn unfuse_fused_residual_l_n(
    node: &mahbot_rlx_ir::Node,
    new_inputs: Vec<NodeId>,
    out: &mut Graph,
) -> NodeId {
    let Op::FusedResidualLN { has_bias, eps } = &node.op else {
        unreachable!()
    };
    {
        let in_x = new_inputs[0];
        let in_res = new_inputs[1];
        let (in_bias, in_gamma, in_beta) = if *has_bias {
            (Some(new_inputs[2]), new_inputs[3], new_inputs[4])
        } else {
            (None, new_inputs[2], new_inputs[3])
        };
        let y_shape = node.shape.clone();
        let r0 = out.binary(BinaryOp::Add, in_x, in_res, y_shape.clone());
        let r1 = if let Some(b) = in_bias {
            let bias_b = out.add_node(
                Op::Expand {
                    target_shape: y_shape
                        .dims()
                        .iter()
                        .map(|d| match d {
                            Dim::Static(n) => *n as i64,
                            _ => -1,
                        })
                        .collect(),
                },
                vec![b],
                y_shape.clone(),
            );
            out.binary(BinaryOp::Add, r0, bias_b, y_shape.clone())
        } else {
            r0
        };
        out.layer_norm(r1, in_gamma, in_beta, -1, *eps, y_shape)
    }
}

pub(super) fn unfuse_fused_residual_rms_norm(
    node: &mahbot_rlx_ir::Node,
    new_inputs: Vec<NodeId>,
    out: &mut Graph,
) -> NodeId {
    let Op::FusedResidualRmsNorm { has_bias, eps } = &node.op else {
        unreachable!()
    };
    {
        let in_x = new_inputs[0];
        let in_res = new_inputs[1];
        let (in_bias, in_gamma, in_beta) = if *has_bias {
            (Some(new_inputs[2]), new_inputs[3], new_inputs[4])
        } else {
            (None, new_inputs[2], new_inputs[3])
        };
        let y_shape = node.shape.clone();
        let r0 = out.binary(BinaryOp::Add, in_x, in_res, y_shape.clone());
        let r1 = if let Some(b) = in_bias {
            let bias_b = out.add_node(
                Op::Expand {
                    target_shape: y_shape
                        .dims()
                        .iter()
                        .map(|d| match d {
                            Dim::Static(n) => *n as i64,
                            _ => -1,
                        })
                        .collect(),
                },
                vec![b],
                y_shape.clone(),
            );
            out.binary(BinaryOp::Add, r0, bias_b, y_shape.clone())
        } else {
            r0
        };
        use mahbot_rlx_ir::infer::GraphExt;
        out.rms_norm(r1, in_gamma, in_beta, *eps)
    }
}

pub(super) fn unfuse_fused_swi_g_l_u(
    node: &mahbot_rlx_ir::Node,
    new_inputs: Vec<NodeId>,
    out: &mut Graph,
) -> NodeId {
    let Op::FusedSwiGLU {
        cast_to,
        gate_first,
    } = &node.op
    else {
        unreachable!()
    };
    {
        let in_packed = new_inputs[0];
        let in_shape = out.node(in_packed).shape.clone();
        let dtype = in_shape.dtype();
        let rank = in_shape.rank();
        let last = rank - 1;
        let total = match in_shape.dim(last) {
            Dim::Static(n) => n,
            _ => panic!("FusedSwiGLU unfuse: dynamic last dim"),
        };
        let half = total / 2;
        let mut half_dims: Vec<Dim> = in_shape.dims().to_vec();
        half_dims[last] = Dim::Static(half);
        let half_shape = IrShape::from_dims(&half_dims, dtype);

        let (up_start, gate_start) = if *gate_first { (half, 0) } else { (0, half) };
        let up = out.add_node(
            Op::Narrow {
                axis: last,
                start: up_start,
                len: half,
            },
            vec![in_packed],
            half_shape.clone(),
        );
        let gate = out.add_node(
            Op::Narrow {
                axis: last,
                start: gate_start,
                len: half,
            },
            vec![in_packed],
            half_shape.clone(),
        );
        let gate_silu = out.activation(Activation::Silu, gate, half_shape.clone());
        let prod = out.binary(BinaryOp::Mul, gate_silu, up, half_shape.clone());
        if let Some(target) = cast_to {
            let cast_shape = IrShape::from_dims(&half_dims, *target);
            out.add_node(Op::Cast { to: *target }, vec![prod], cast_shape)
        } else {
            prod
        }
    }
}
