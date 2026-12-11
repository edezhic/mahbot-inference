// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Control-flow lowering passes: `Op::If` → `Where` + inlined
//! branches; `Op::While` → bounded unroll of body replicas.

use crate::pass::Pass;
use mahbot_rlx_ir::OpKind;
use mahbot_rlx_ir::op::BinaryOp;
use mahbot_rlx_ir::shape::Dim;
use mahbot_rlx_ir::{DType, Graph, NodeId, Op, Shape};
use std::collections::HashMap;

pub struct LowerControlFlow;

impl Pass for LowerControlFlow {
    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::If, OpKind::While]
    }

    fn name(&self) -> &str {
        "LowerControlFlow"
    }
    fn run(&self, graph: Graph) -> Graph {
        let g = inline_if(graph);
        unroll_while(g)
    }
}

/// [`LowerControlFlow`] for a backend that runs `Op::While` itself (as a
/// loop at run time: the CPU's `Thunk::While`, the GPU backends' one-op host
/// fallback): `Op::If` → primitives, `Op::While` kept, unbounded or not.
pub struct LowerIf;

impl Pass for LowerIf {
    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::If]
    }

    fn name(&self) -> &str {
        "LowerIf"
    }
    fn run(&self, graph: Graph) -> Graph {
        inline_if(graph)
    }
}

/// Pass form: unroll `Op::Scan` into inlined body replicas. Used to lower Scan
/// for backends without a native scan kernel (HLO/codegen targets); backends
/// that list `Scan` in their supported set keep the op and host-fallback it.
pub struct LowerScan;

impl Pass for LowerScan {
    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::Scan]
    }

    fn name(&self) -> &str {
        "LowerScan"
    }
    fn run(&self, graph: Graph) -> Graph {
        unroll_scan(graph)
    }
}

/// Selectively unroll short `Op::Scan` nodes so GPU backends can run the body
/// as ordinary device ops. A Scan is unrolled when `length <= max_length` (and
/// `max_length > 0`).
///
/// Longer Scans are left intact for host-fallback. `max_length == 0` is a
/// no-op; `max_length == u32::MAX` unrolls every eligible Scan (same as
/// [`unroll_scan`]).
pub fn maybe_unroll_scans(g: Graph, max_length: u32) -> Graph {
    if max_length == 0 {
        return g;
    }
    let needs = g.nodes().iter().any(|n| match &n.op {
        Op::Scan { length, .. } => *length <= max_length,
        _ => false,
    });
    if !needs {
        return g;
    }
    maybe_unroll_scans_inner(g, max_length)
}

pub fn maybe_unroll_scans_budget(g: Graph, max_body_replicas: usize) -> Graph {
    if max_body_replicas == 0 {
        return g;
    }
    let needs = g.nodes().iter().any(|n| match &n.op {
        Op::Scan { body, length, .. } => {
            (*length as usize).saturating_mul(body.nodes().len()) <= max_body_replicas
        }
        _ => false,
    });
    if !needs {
        return g;
    }
    let mut out = Graph::new(g.name.clone());
    let mut id_map: std::collections::HashMap<NodeId, NodeId> = std::collections::HashMap::new();
    let nodes: Vec<mahbot_rlx_ir::Node> = g.nodes().to_vec();
    for node in &nodes {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = match &node.op {
            Op::Scan {
                body,
                length,
                save_trajectory,
                num_bcast,
                num_xs,
            } if (*length as usize).saturating_mul(body.nodes().len()) <= max_body_replicas => {
                unroll_one_scan(
                    &mut out,
                    body,
                    *length as usize,
                    *save_trajectory,
                    *num_bcast as usize,
                    *num_xs as usize,
                    &new_inputs,
                    &node.shape,
                )
            }
            _ => out.add_node(node.op.clone(), new_inputs, node.shape.clone()),
        };
        id_map.insert(node.id, new_id);
    }
    let new_outputs: Vec<NodeId> = g.outputs.iter().map(|i| id_map[i]).collect();
    out.set_outputs(new_outputs);
    out
}

fn maybe_unroll_scans_inner(g: Graph, max_length: u32) -> Graph {
    let mut out = Graph::new(g.name.clone());
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    let nodes: Vec<mahbot_rlx_ir::Node> = g.nodes().to_vec();

    for node in &nodes {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = match &node.op {
            Op::Scan {
                body,
                length,
                save_trajectory,
                num_bcast,
                num_xs,
            } if *length <= max_length => unroll_one_scan(
                &mut out,
                body,
                *length as usize,
                *save_trajectory,
                *num_bcast as usize,
                *num_xs as usize,
                &new_inputs,
                &node.shape,
            ),
            _ => out.add_node(node.op.clone(), new_inputs, node.shape.clone()),
        };
        id_map.insert(node.id, new_id);
    }
    let new_outputs: Vec<NodeId> = g.outputs.iter().map(|i| id_map[i]).collect();
    out.set_outputs(new_outputs);
    out
}

#[allow(clippy::too_many_arguments)]
fn unroll_one_scan(
    out: &mut Graph,
    body: &Graph,
    length: usize,
    save_trajectory: bool,
    nb: usize,
    nx: usize,
    new_inputs: &[NodeId],
    out_shape: &Shape,
) -> NodeId {
    debug_assert!(length >= 1, "unroll_scan: length must be ≥1");
    let init = new_inputs[0];
    let bcasts: Vec<NodeId> = new_inputs[1..1 + nb].to_vec();
    let xs: Vec<NodeId> = new_inputs[1 + nb..1 + nb + nx].to_vec();
    let carry_shape = out.node(init).shape.clone();

    let mut carry = init;
    let mut rows: Vec<NodeId> = Vec::with_capacity(length);
    for t in 0..length {
        let mut xs_t: Vec<NodeId> = Vec::with_capacity(nx);
        for &x in &xs {
            let xsh = out.node(x).shape.clone();
            let ps_usize: Vec<usize> = xsh
                .dims()
                .iter()
                .skip(1)
                .map(|d| d.unwrap_static())
                .collect();
            let ps_i64: Vec<i64> = ps_usize.iter().map(|&d| d as i64).collect();
            let mut nar_dims = vec![1usize];
            nar_dims.extend(ps_usize.iter().copied());
            let narrowed = out.add_node(
                Op::Narrow {
                    axis: 0,
                    start: t,
                    len: 1,
                },
                vec![x],
                Shape::new(&nar_dims, xsh.dtype()),
            );
            let reshaped = out.add_node(
                Op::Reshape { new_shape: ps_i64 },
                vec![narrowed],
                Shape::new(&ps_usize, xsh.dtype()),
            );
            xs_t.push(reshaped);
        }
        let mut captures = vec![carry];
        captures.extend(bcasts.iter().copied());
        captures.extend(xs_t);
        let outs = inline_subgraph_into_outputs(body, &captures, out);
        carry = outs[0];
        if save_trajectory {
            rows.push(carry);
        }
    }

    if save_trajectory {
        let cdims: Vec<usize> = carry_shape
            .dims()
            .iter()
            .map(|d| d.unwrap_static())
            .collect();
        let mut rdims = vec![1usize];
        rdims.extend(cdims.iter().copied());
        let ri64: Vec<i64> = rdims.iter().map(|&d| d as i64).collect();
        let reshaped_rows: Vec<NodeId> = rows
            .iter()
            .map(|&r| {
                out.add_node(
                    Op::Reshape {
                        new_shape: ri64.clone(),
                    },
                    vec![r],
                    Shape::new(&rdims, carry_shape.dtype()),
                )
            })
            .collect();
        out.add_node(Op::Concat { axis: 0 }, reshaped_rows, out_shape.clone())
    } else {
        carry
    }
}

pub fn unroll_scan(g: Graph) -> Graph {
    let mut out = Graph::new(g.name.clone());
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    let nodes: Vec<mahbot_rlx_ir::Node> = g.nodes().to_vec();

    for node in &nodes {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = match &node.op {
            Op::Scan {
                body,
                length,
                save_trajectory,
                num_bcast,
                num_xs,
                ..
            } => unroll_one_scan(
                &mut out,
                body,
                *length as usize,
                *save_trajectory,
                *num_bcast as usize,
                *num_xs as usize,
                &new_inputs,
                &node.shape,
            ),
            _ => out.add_node(node.op.clone(), new_inputs, node.shape.clone()),
        };
        id_map.insert(node.id, new_id);
    }
    let new_outputs: Vec<NodeId> = g.outputs.iter().map(|i| id_map[i]).collect();
    out.set_outputs(new_outputs);
    out
}

pub fn inline_if(g: Graph) -> Graph {
    let mut out = Graph::new(g.name.clone());
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    let nodes: Vec<mahbot_rlx_ir::Node> = g.nodes().to_vec();

    for node in &nodes {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = match &node.op {
            Op::If {
                then_branch,
                else_branch,
            } => {
                let captures: Vec<NodeId> = new_inputs[1..].to_vec();
                let then_out = inline_subgraph_into(then_branch, &captures, &mut out);
                let else_out = inline_subgraph_into(else_branch, &captures, &mut out);
                // The Where kernel requires the predicate to share the
                // output's element count (no broadcast inside the kernel).
                // Expand a smaller predicate up to the output shape so the
                // rewritten graph runs out of the box.
                let predicate = expand_to_shape(new_inputs[0], &node.shape, &mut out);
                out.add_node(
                    Op::Where,
                    vec![predicate, then_out, else_out],
                    node.shape.clone(),
                )
            }
            _ => out.add_node(node.op.clone(), new_inputs, node.shape.clone()),
        };
        id_map.insert(node.id, new_id);
    }
    let new_outputs: Vec<NodeId> = g.outputs.iter().map(|i| id_map[i]).collect();
    out.set_outputs(new_outputs);
    out
}

pub fn unroll_while(g: Graph) -> Graph {
    let mut out = Graph::new(g.name.clone());
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    let nodes: Vec<mahbot_rlx_ir::Node> = g.nodes().to_vec();
    let scalar_f32 = Shape::new(&[1], DType::F32);

    for node in &nodes {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = match &node.op {
            Op::While {
                cond,
                body,
                max_iterations: Some(n),
                ..
            } => {
                if new_inputs.is_empty() {
                    panic!(
                        "Op::While unroll: at least one \
                            loop-carried input required"
                    );
                }
                let one = out.add_node(
                    Op::Constant {
                        data: 1.0_f32.to_le_bytes().to_vec(),
                    },
                    vec![],
                    scalar_f32.clone(),
                );
                let mut active = one;
                let mut carried = new_inputs;
                for _ in 0..*n {
                    let cond_out = inline_subgraph_into(cond, &carried, &mut out);
                    let cond_f = cond_to_f32_mask(cond_out, &mut out);
                    let cond_shape = out.node(cond_f).shape.clone();
                    let active_lhs = expand_to_shape(active, &cond_shape, &mut out);
                    active = out.binary(BinaryOp::Mul, active_lhs, cond_f, cond_shape);

                    let body_outs = inline_subgraph_into_outputs(body, &carried, &mut out);
                    assert_eq!(
                        body_outs.len(),
                        carried.len(),
                        "Op::While: body output count must match loop-carried arity"
                    );
                    let mut next = Vec::with_capacity(carried.len());
                    for (body_out, &prev) in body_outs.iter().zip(carried.iter()) {
                        let shape = out.node(prev).shape.clone();
                        let mask = expand_to_shape(active, &shape, &mut out);
                        // A loop carry must keep its declared dtype. If the body
                        // produced a different dtype (e.g. an f32 result for an
                        // i64 alignment/duration carry), cast it back so the
                        // `Where` branches agree and the merged carry stays i64 —
                        // otherwise inference derives the carry dtype from the
                        // wrong branch and downstream i64 consumers (duration_mask,
                        // ConcatFromSequence) get an f32.
                        let body_shape = out.node(*body_out).shape.clone();
                        let body_in = if body_shape.dtype() != shape.dtype() {
                            out.add_node(
                                Op::Cast { to: shape.dtype() },
                                vec![*body_out],
                                body_shape.with_dtype(shape.dtype()),
                            )
                        } else {
                            *body_out
                        };
                        let merged = out.add_node(Op::Where, vec![mask, body_in, prev], shape);
                        next.push(merged);
                    }
                    carried = next;
                }
                carried[0]
            }
            Op::While {
                max_iterations: None,
                ..
            } => {
                panic!(
                    "LowerControlFlow: Op::While requires \
                        max_iterations = Some(N) for unrolling. \
                        Set a bounded max_iterations on the \
                        forward graph."
                );
            }
            _ => out.add_node(node.op.clone(), new_inputs, node.shape.clone()),
        };
        id_map.insert(node.id, new_id);
    }
    let new_outputs: Vec<NodeId> = g.outputs.iter().map(|i| id_map[i]).collect();
    out.set_outputs(new_outputs);
    out
}

/// Cast a cond-subgraph output to an f32 loop mask. Bool uses the
/// Bool→I32→F32 chain because CPU `Cast` Bool→F32 is a raw byte copy.
fn cond_to_f32_mask(cond_out: NodeId, out: &mut Graph) -> NodeId {
    let cond_shape = out.node(cond_out).shape.clone();
    match cond_shape.dtype() {
        DType::F32 => cond_out,
        DType::Bool => {
            let f32_shape = cond_shape.clone().with_dtype(DType::F32);
            let i32_shape = cond_shape.with_dtype(DType::I32);
            let as_i32 = out.add_node(Op::Cast { to: DType::I32 }, vec![cond_out], i32_shape);
            out.add_node(Op::Cast { to: DType::F32 }, vec![as_i32], f32_shape)
        }
        _ => out.add_node(
            Op::Cast { to: DType::F32 },
            vec![cond_out],
            cond_shape.with_dtype(DType::F32),
        ),
    }
}

fn expand_to_shape(src: NodeId, target: &mahbot_rlx_ir::Shape, out: &mut Graph) -> NodeId {
    let src_shape = out.node(src).shape.clone();
    let src_n = src_shape
        .dims()
        .iter()
        .filter_map(|d| match d {
            Dim::Static(n) => Some(*n),
            _ => None,
        })
        .product::<usize>();
    let tgt_n = target
        .dims()
        .iter()
        .filter_map(|d| match d {
            Dim::Static(n) => Some(*n),
            _ => None,
        })
        .product::<usize>();
    if src_shape.dims() == target.dims() {
        return src;
    }
    let target_dims_i64: Vec<i64> = target
        .dims()
        .iter()
        .map(|d| match d {
            Dim::Static(n) => *n as i64,
            _ => -1,
        })
        .collect();
    // Op::Expand requires equal rank (broadcast via 1-dim only).
    // If src has a smaller rank, left-pad with 1s via a Reshape first.
    let src_rank = src_shape.rank();
    let tgt_rank = target.dims().len();
    let to_expand = if src_rank < tgt_rank {
        let mut padded_dims: Vec<Dim> = std::iter::repeat_n(Dim::Static(1), tgt_rank - src_rank)
            .chain(src_shape.dims().iter().copied())
            .collect();
        let _ = src_n;
        let _ = tgt_n;
        let dtype = src_shape.dtype();
        let pad_dims_i64: Vec<i64> = padded_dims
            .iter()
            .map(|d| match d {
                Dim::Static(n) => *n as i64,
                _ => -1,
            })
            .collect();
        let pad_shape = mahbot_rlx_ir::Shape::from_dims(&padded_dims, dtype);
        padded_dims.clear();
        out.reshape(src, pad_dims_i64, pad_shape)
    } else {
        src
    };
    out.add_node(
        Op::Expand {
            target_shape: target_dims_i64,
        },
        vec![to_expand],
        target.clone(),
    )
}

pub fn inline_subgraph_into_outputs(
    sub: &Graph,
    captures: &[NodeId],
    out: &mut Graph,
) -> Vec<NodeId> {
    let mut sub_to_parent: HashMap<NodeId, NodeId> = HashMap::new();
    let mut input_idx = 0usize;
    for sub_node in sub.nodes() {
        let new_id = match &sub_node.op {
            Op::Input { .. } => {
                let parent_id = captures[input_idx];
                input_idx += 1;
                parent_id
            }
            _ => {
                let new_inputs: Vec<NodeId> =
                    sub_node.inputs.iter().map(|i| sub_to_parent[i]).collect();
                out.add_node(sub_node.op.clone(), new_inputs, sub_node.shape.clone())
            }
        };
        sub_to_parent.insert(sub_node.id, new_id);
    }
    assert_eq!(
        input_idx,
        captures.len(),
        "Op::While/If sub-graph: {} Op::Input nodes but {} captures",
        input_idx,
        captures.len()
    );
    sub.outputs.iter().map(|o| sub_to_parent[o]).collect()
}

pub fn inline_subgraph_into(sub: &Graph, captures: &[NodeId], out: &mut Graph) -> NodeId {
    inline_subgraph_into_outputs(sub, captures, out)[0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::op::BinaryOp;
    use mahbot_rlx_ir::{DType, Shape};

    #[test]
    fn unroll_while_squares_on_cpu_thunks() {
        let s = Shape::new(&[2], DType::F32);
        let mut body_g = Graph::new("body");
        let bi = body_g.input("c", s.clone());
        let bo = body_g.binary(BinaryOp::Mul, bi, bi, s.clone());
        body_g.set_outputs(vec![bo]);
        let mut cond_g = Graph::new("cond");
        let ci = cond_g.input("c", s.clone());
        cond_g.set_outputs(vec![ci]);

        let mut g = Graph::new("while_test");
        let x = g.input("x", s.clone());
        let y = g.add_node(
            Op::While {
                cond: Box::new(cond_g),
                body: Box::new(body_g),
                max_iterations: Some(3),
            },
            vec![x],
            s.clone(),
        );
        g.set_outputs(vec![y]);

        let lowered = unroll_while(g);
        assert!(
            !lowered
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::While { .. }))
        );

        let x_id = lowered
            .nodes()
            .iter()
            .find(|n| matches!(&n.op, Op::Input { name, .. } if name == "x"))
            .expect("lowered graph missing input x")
            .id;
        let plan = mahbot_rlx_compile::memory::plan_memory(&lowered);
        let mut arena = mahbot_rlx_cpu::arena::Arena::from_plan(plan);
        let sched = mahbot_rlx_cpu::thunk::compile_thunks(&lowered, &arena);
        for node in lowered.nodes() {
            if let Op::Constant { data } = &node.op
                && arena.has_buffer(node.id)
                && !data.is_empty()
            {
                let buf = arena.slice_mut(node.id);
                let n_floats = data.len() / 4;
                let n = buf.len().min(n_floats);
                for i in 0..n {
                    let bytes = [
                        data[i * 4],
                        data[i * 4 + 1],
                        data[i * 4 + 2],
                        data[i * 4 + 3],
                    ];
                    buf[i] = f32::from_le_bytes(bytes);
                }
            }
        }
        let x_off = arena.byte_offset(x_id);
        let out_id = lowered.outputs[0];
        let out_off = arena.byte_offset(out_id);
        let buf = arena.raw_buf_mut();
        unsafe {
            let px = buf.as_mut_ptr().add(x_off) as *mut f32;
            *px.add(0) = 2.0;
            *px.add(1) = 3.0;
        }
        mahbot_rlx_cpu::thunk::execute_thunks(&sched, arena.raw_buf_mut());
        let got: Vec<f32> = unsafe {
            let p = arena.raw_buf().as_ptr().add(out_off) as *const f32;
            vec![*p.add(0), *p.add(1)]
        };
        let want = [256.0_f32, 6561.0_f32];
        for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "unrolled while[{i}]: got {a} want {b}"
            );
        }
    }
}
