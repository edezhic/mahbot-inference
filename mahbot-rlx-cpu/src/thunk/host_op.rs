// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared one-op host-fallback plumbing for ops executed on the host.

use mahbot_rlx_ir::{Graph, NodeId, Op, Shape};

#[derive(Clone, Debug)]
pub struct HostOpDesc {
    pub op: Op,
    pub out_byte_off: usize,
    pub out_shape: Shape,
    /// `(byte_offset, declared_shape)` per operand, in graph-input order.
    pub inputs: Vec<(usize, Shape)>,
}

/// Build a [`HostOpDesc`] from a graph node.
pub fn host_op_desc_from_node(
    graph: &Graph,
    node: &mahbot_rlx_ir::Node,
    mut byte_off: impl FnMut(NodeId) -> usize,
) -> HostOpDesc {
    HostOpDesc {
        op: node.op.clone(),
        out_byte_off: byte_off(node.id),
        out_shape: node.shape.clone(),
        inputs: node
            .inputs
            .iter()
            .map(|&id| (byte_off(id), graph.node(id).shape.clone()))
            .collect(),
    }
}

/// Build a [`HostOpDesc`] from `(graph, node, |nid| byte_offset)`.
#[macro_export]
macro_rules! rlx_host_op_desc {
    ($graph:expr, $node:expr, $byte_off:expr) => {
        $crate::thunk::host_op_desc_from_node(&$graph, $node, $byte_off)
    };
}

/// Evaluate a single op via a one-op CPU graph + thunk executor.
pub fn eval_single_op_f32(
    op: &Op,
    out_shape: &mahbot_rlx_ir::Shape,
    inputs: &[(mahbot_rlx_ir::Shape, &[f32])],
) -> Vec<f32> {
    let n = out_shape
        .num_elements()
        .unwrap_or(0)
        .max(out_shape.size_bytes().unwrap_or(0).div_ceil(4));
    // Fast path: Kitten discrete wgpu packs ~1000 Binary/Activation HostOps per infer.
    if let Some(y) = eval_elementwise_fast(op, out_shape, n, inputs) {
        return y;
    }
    // wgpu (and HostOp packed staging) store every tensor as f32-uniform, including Bool masks as 0.0/1.0.
    fn host_shape(sh: &mahbot_rlx_ir::Shape) -> mahbot_rlx_ir::Shape {
        match sh.dtype() {
            mahbot_rlx_ir::DType::C64 | mahbot_rlx_ir::DType::C128 | mahbot_rlx_ir::DType::F64 => {
                sh.clone()
            }
            _ => sh.clone().with_dtype(mahbot_rlx_ir::DType::F32),
        }
    }
    let mut g = Graph::new("host_eval_single_op");
    let ids: Vec<NodeId> = inputs
        .iter()
        .enumerate()
        .map(|(i, (sh, _))| {
            let sh_use = host_shape(sh);
            g.append_node(
                Op::Input {
                    name: format!("in{i}"),
                },
                vec![],
                sh_use,
                None,
            )
        })
        .collect();
    let out_use = host_shape(out_shape);
    let out = g.append_node(op.clone(), ids.clone(), out_use.clone(), None);
    g.set_outputs(vec![out]);
    let plan = mahbot_rlx_compile::memory::plan_memory_aligned(&g, 16);
    let mut arena = crate::arena::Arena::from_plan(plan);
    for (i, (_, vals)) in inputs.iter().enumerate() {
        let slot = arena.slice_mut(ids[i]);
        let n = slot.len().min(vals.len());
        slot[..n].copy_from_slice(&vals[..n]);
    }
    let schedule = crate::thunk::compile_thunks(&g, &arena);
    crate::thunk::execute_thunks(&schedule, arena.raw_buf_mut());
    let n = out_use
        .size_bytes()
        .unwrap_or(0)
        .div_ceil(4)
        .max(out_use.num_elements().unwrap_or(0));
    arena.slice_mut(out)[..n].to_vec()
}

/// How element `i` of an `n`-element output reads an operand of `src_len` values declared as `src`:
/// index `(i / rep) % len`.
fn operand_index(
    out: &mahbot_rlx_ir::Shape,
    src: &mahbot_rlx_ir::Shape,
    src_len: usize,
    n: usize,
) -> Option<(usize, usize)> {
    if src_len == n {
        return Some((1, n));
    }
    if src_len <= 1 {
        return Some((1, 1));
    }
    if !out.is_static() || !src.is_static() {
        return None;
    }
    let (rep, len) = mahbot_rlx_unfuse::simple_broadcast(out, src)?;
    (len as usize == src_len).then_some((rep as usize, len as usize))
}

fn eval_elementwise_fast(
    op: &Op,
    out_shape: &mahbot_rlx_ir::Shape,
    n: usize,
    inputs: &[(mahbot_rlx_ir::Shape, &[f32])],
) -> Option<Vec<f32>> {
    use crate::thunk::{apply_activation_inplace, region_binary_scalar};
    use rayon::prelude::*;
    if n == 0 {
        return Some(Vec::new());
    }
    match op {
        Op::Binary(bop) if inputs.len() == 2 => {
            let a = inputs[0].1;
            let b = inputs[1].1;
            let a_n = a.len().max(1);
            let b_n = b.len().max(1);
            let mut y = vec![0f32; n];
            if n < 4096 {
                if a_n == n && b_n == n {
                    for i in 0..n {
                        y[i] = region_binary_scalar(*bop, a[i], b[i]);
                    }
                } else if a_n == 1 && b_n == n {
                    let av = a[0];
                    for i in 0..n {
                        y[i] = region_binary_scalar(*bop, av, b[i]);
                    }
                } else if a_n == n && b_n == 1 {
                    let bv = b[0];
                    for i in 0..n {
                        y[i] = region_binary_scalar(*bop, a[i], bv);
                    }
                } else {
                    let (ar, al) = operand_index(out_shape, &inputs[0].0, a_n, n)?;
                    let (br, bl) = operand_index(out_shape, &inputs[1].0, b_n, n)?;
                    for i in 0..n {
                        y[i] = region_binary_scalar(*bop, a[(i / ar) % al], b[(i / br) % bl]);
                    }
                }
            } else if a_n == n && b_n == n {
                y.par_iter_mut().enumerate().for_each(|(i, out)| {
                    *out = region_binary_scalar(*bop, a[i], b[i]);
                });
            } else if a_n == 1 && b_n == n {
                let av = a[0];
                y.par_iter_mut().enumerate().for_each(|(i, out)| {
                    *out = region_binary_scalar(*bop, av, b[i]);
                });
            } else if a_n == n && b_n == 1 {
                let bv = b[0];
                y.par_iter_mut().enumerate().for_each(|(i, out)| {
                    *out = region_binary_scalar(*bop, a[i], bv);
                });
            } else {
                let (ar, al) = operand_index(out_shape, &inputs[0].0, a_n, n)?;
                let (br, bl) = operand_index(out_shape, &inputs[1].0, b_n, n)?;
                y.par_iter_mut().enumerate().for_each(|(i, out)| {
                    *out = region_binary_scalar(*bop, a[(i / ar) % al], b[(i / br) % bl]);
                });
            }
            Some(y)
        }
        Op::Activation(act) if inputs.len() == 1 => {
            let src = inputs[0].1;
            let mut y = if src.len() >= n {
                src[..n].to_vec()
            } else if src.len() == 1 {
                vec![src[0]; n]
            } else {
                (0..n).map(|i| src[i % src.len().max(1)]).collect()
            };
            apply_activation_inplace(&mut y, *act);
            Some(y)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::eval_single_op_f32;
    use mahbot_rlx_ir::op::BinaryOp;
    use mahbot_rlx_ir::{DType, Op, Shape};

    fn read(out: &[usize], src: &[usize], vals: &[f32], i: usize) -> f32 {
        let pad = out.len() - src.len();
        let (mut rem, mut idx, mut stride) = (i, 0, 1);
        for ax in (0..out.len()).rev() {
            let c = rem % out[ax];
            rem /= out[ax];
            if ax >= pad && src[ax - pad] != 1 {
                idx += c * stride;
                stride *= src[ax - pad];
            }
        }
        vals[idx]
    }

    fn vals(n: usize, seed: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 + 1.0) * seed).sin() * 2.0)
            .collect()
    }

    fn eval(op: Op, out: &[usize], ins: &[(&[usize], &[f32])]) -> Vec<f32> {
        let shapes: Vec<Shape> = ins.iter().map(|(d, _)| Shape::new(d, DType::F32)).collect();
        let refs: Vec<(Shape, &[f32])> = shapes
            .iter()
            .cloned()
            .zip(ins.iter().map(|(_, v)| *v))
            .collect();
        eval_single_op_f32(&op, &Shape::new(out, DType::F32), &refs)
    }

    fn assert_bits(what: &str, got: &[f32], want: impl Fn(usize) -> f32) {
        for (i, g) in got.iter().enumerate() {
            assert_eq!(
                g.to_bits(),
                want(i).to_bits(),
                "{what}: element {i}: {g} vs {}",
                want(i)
            );
        }
    }

    #[test]
    fn host_binary_broadcasts_by_shape_not_by_modulus() {
        for (out, src) in [
            (vec![2, 3, 4], vec![1, 3, 1]),
            (vec![2, 3, 4], vec![3, 1]),
            (vec![2, 3, 4], vec![3, 4]),
            (vec![2, 3, 4], vec![1]),
            (vec![2, 3, 4], vec![2, 1, 4]),
            (vec![4, 8, 3, 50], vec![1, 8, 1, 1]),
            (vec![4, 8, 3, 50], vec![4, 8, 1, 1]),
        ] {
            let n: usize = out.iter().product();
            let x = vals(n, 0.37);
            let b = vals(src.iter().product(), 1.3);
            for (swap, op) in [(false, BinaryOp::Sub), (true, BinaryOp::Div)] {
                let got = if swap {
                    eval(Op::Binary(op), &out, &[(&src, &b), (&out, &x)])
                } else {
                    eval(Op::Binary(op), &out, &[(&out, &x), (&src, &b)])
                };
                assert_bits(&format!("{op:?} {out:?} with {src:?}"), &got, |i| {
                    let (xv, bv) = (x[i], read(&out, &src, &b, i));
                    if swap { bv / xv } else { xv - bv }
                });
            }
        }
    }
}
