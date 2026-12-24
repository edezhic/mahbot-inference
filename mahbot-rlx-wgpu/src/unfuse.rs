// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! IR-level "unfusion" pass for the wgpu backend.

use std::collections::{HashMap, HashSet};

use mahbot_rlx_ir::{Graph, NodeId, Op};
use mahbot_rlx_unfuse::DecomposePolicy;

/// wgpu's decompose policy: pass rank-3 Q/K/V/ mask straight to the stride-driven Attention
/// kernel and keep binary broadcasts unmaterialised.
pub(crate) struct WgpuPolicy {
    swiglu_native: bool,
}

impl DecomposePolicy for WgpuPolicy {
    fn attention_accepts_rank3(&self) -> bool {
        true
    }

    /// `binary_main.wgsl` reads each operand through `(i / rep) % len`, so a scalar or per-channel
    /// operand does not need materialising. Without this every broadcast became a full-size `Expand`:
    /// on a 192^3 SynthStrip, 52 of them, 5.57 GiB of a 7.05 GiB arena, which pushed the arena past the
    /// 4 GiB binding limit into striping — and striped arenas are refused.
    fn binary_broadcast_native(&self) -> bool {
        true
    }

    fn swiglu_native(&self) -> bool {
        self.swiglu_native
    }
}

pub fn unfuse(graph: Graph) -> Graph {
    unfuse_with(graph)
}

pub fn unfuse_with(graph: Graph) -> Graph {
    let policy = WgpuPolicy {
        swiglu_native: !mahbot_rlx_ir::env::flag("RLX_WGPU_NO_FUSED_SWIGLU"),
    };
    let g = expand_unsupported_fusions(graph);
    mahbot_rlx_unfuse::unfuse(g, &policy)
}

/// Peel the broadcast copy `LegalizeBroadcast` materialises in front of an `Op::Binary` operand
/// that the elementwise kernel reads itself. What the peel refuses to touch is
/// [`binary_broadcast_expand_elisions`]'s business; a pattern no single contiguous run describes
/// keeps its copy, because the lowering reads an operand it cannot describe *densely* — its `bcast`
/// closure falls back to `(1, 0)` and `binary_main.wgsl` indexes flat then — so peeling one would
/// read the source's own bytes where the output shape's are wanted.
pub fn elide_binary_broadcast_expands(graph: Graph) -> Graph {
    let peeled: HashMap<NodeId, NodeId> = binary_broadcast_expand_elisions(&graph)
        .into_iter()
        .collect();
    if peeled.is_empty() {
        return graph;
    }
    let mut out = Graph::new(graph.name.clone());
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    for node in graph.nodes() {
        let inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = match peeled.get(&node.id) {
            Some(&src) => id_map[&src],
            None => out.add_node(node.op.clone(), inputs, node.shape.clone()),
        };
        id_map.insert(node.id, new_id);
    }
    out.set_outputs(graph.outputs.iter().map(|i| id_map[i]).collect());
    out
}

pub fn binary_broadcast_expand_elisions(graph: &Graph) -> Vec<(NodeId, NodeId)> {
    let outputs: HashSet<NodeId> = graph.outputs.iter().copied().collect();
    let mut readable_by_all: HashMap<NodeId, bool> = HashMap::new();
    for node in graph.nodes() {
        for &input in &node.inputs {
            let src = match &graph.node(input).op {
                Op::Expand { .. } if graph.node(input).inputs.len() == 1 => {
                    graph.node(input).inputs[0]
                }
                _ => input,
            };
            let src_shape = &graph.node(src).shape;
            let ok = matches!(&node.op, Op::Binary(_))
                && node.shape.dtype().size_bytes() <= 4
                && node.shape.num_elements() != src_shape.num_elements()
                // Both shapes have to be static before `simple_broadcast` is asked: it demands them, and a dynamic
                // dim would otherwise reach it by making the count test above `None != Some(..)`.
                && node.shape.is_static()
                && src_shape.is_static()
                && mahbot_rlx_unfuse::simple_broadcast(&node.shape, src_shape).is_some()
                // A parameter's storage is only read as lanes when its dtype says so: the typed upload stores
                // `U8`/`I8`/`BF16` raw, so peeling would hand the step the model's packed bytes. Keeping the copy
                // keeps whatever refusal that operand already hit at the expand's own arm.
                && (!crate::buffer::is_parameter_storage(graph, src)
                    || crate::buffer::unstageable_by_dtype(src_shape.dtype()).is_none());
            readable_by_all
                .entry(input)
                .and_modify(|all| *all &= ok)
                .or_insert(ok);
        }
    }
    graph
        .nodes()
        .iter()
        .filter(|n| {
            matches!(&n.op, Op::Expand { .. })
                && n.inputs.len() == 1
                && !outputs.contains(&n.id)
                && readable_by_all.get(&n.id).copied().unwrap_or(true)
        })
        .map(|n| (n.id, n.inputs[0]))
        .collect()
}

fn expand_unsupported_fusions(g: Graph) -> Graph {
    if !mahbot_rlx_ir::env::flag("RLX_WGPU_NO_FUSED_RESIDUAL_RMS") {
        return g;
    }
    let unsupported = |n: &mahbot_rlx_ir::Node| matches!(&n.op, Op::FusedResidualRmsNorm { .. });
    if !g.nodes().iter().any(unsupported) {
        return g;
    }
    let mut out = Graph::new(g.name.clone());
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    for node in g.nodes() {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = if unsupported(node) {
            mahbot_rlx_fusion::inline_unfused_op(&mut out, &node.op, &new_inputs, &node.shape)
        } else {
            out.add_node(node.op.clone(), new_inputs, node.shape.clone())
        };
        id_map.insert(node.id, new_id);
    }
    out.set_outputs(g.outputs.iter().map(|i| id_map[i]).collect());
    out
}

pub fn collapse_reshapes(graph: Graph) -> Graph {
    mahbot_rlx_unfuse::collapse_reshapes(graph)
}

pub fn expand_unimplemented_regions(graph: Graph) -> Graph {
    expand_unimplemented_regions_with(
        mahbot_rlx_ir::region_encode::WGSL_REGION_KERNEL_ACTIVATION_SUBS,
        graph,
    )
}

fn expand_unimplemented_regions_with(subs: &'static [u32], graph: Graph) -> Graph {
    use mahbot_rlx_fusion::Pass as _;

    fn chain_of(op: &mahbot_rlx_ir::Op) -> Option<&[mahbot_rlx_ir::op::ChainStep]> {
        match op {
            mahbot_rlx_ir::Op::ElementwiseRegion { chain, .. }
            | mahbot_rlx_ir::Op::BatchElementwiseRegion { chain, .. } => Some(chain.as_slice()),
            _ => None,
        }
    }
    // A graph carrying no region the kernel cannot run has nothing to expand, and must come back
    // untouched rather than rebuilt — this is an unconditional step of every compile on this backend.
    let unimplemented = |op: &mahbot_rlx_ir::Op| {
        chain_of(op).is_some_and(|chain| {
            !mahbot_rlx_ir::region_encode::activation_subs_cover_chain(subs, chain)
        })
    };
    if !graph.nodes().iter().any(|n| unimplemented(&n.op)) {
        return graph;
    }
    let graph = if graph.nodes().iter().any(|n| {
        matches!(&n.op, mahbot_rlx_ir::Op::BatchElementwiseRegion { .. }) && unimplemented(&n.op)
    }) {
        mahbot_rlx_fusion::DecomposeFusionRegions.run(graph)
    } else {
        graph
    };
    mahbot_rlx_fusion::UnfuseElementwiseRegions {
        expand_unimplemented: Some(subs),
    }
    .run(graph)
}

/// Read a broadcast `Binary` operand from the tensor an `Expand` was fed, instead of from the
/// full-size copy the `Expand` materialises — the name `crate::buffer`'s operand-fit walk and the
/// lowering call this pass by. The selection and its refusals are
/// [`binary_broadcast_expand_elisions`]'s, and each application strictly reduces the `Expand`
/// count, so this terminates.
pub fn fold_expand_into_binary(mut graph: Graph) -> Graph {
    while !binary_broadcast_expand_elisions(&graph).is_empty() {
        graph = elide_binary_broadcast_expands(graph);
    }
    graph
}

/// `Op::Custom` name of a batched matmul whose operands are read through strided views of their
/// base tensors (see [`fold_strided_bmm`]).
pub const STRIDED_BMM: &str = "rlx_wgpu.strided_bmm";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StridedBmm {
    pub batch: u32,
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub b2: u32,
    pub a: [u32; 5],
    pub b: [u32; 5],
    pub c: [u32; 5],
}

impl StridedBmm {
    fn encode(&self) -> Vec<u8> {
        [self.batch, self.m, self.k, self.n, self.b2]
            .iter()
            .chain(&self.a)
            .chain(&self.b)
            .chain(&self.c)
            .flat_map(|v| v.to_le_bytes())
            .collect()
    }

    pub fn decode(attrs: &[u8]) -> Self {
        let (words, rest) = attrs.as_chunks::<4>();
        assert!(rest.is_empty() && words.len() == 20, "strided_bmm attrs");
        let w: Vec<u32> = words.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let five = |i: usize| [w[i], w[i + 1], w[i + 2], w[i + 3], w[i + 4]];
        Self {
            batch: w[0],
            m: w[1],
            k: w[2],
            n: w[3],
            b2: w[4],
            a: five(5),
            b: five(10),
            c: five(15),
        }
    }
}

/// `[z, m, n]` output of a folded matmul consumed ONLY by `Reshape [z/b2, b2, m, n] →
/// Transpose(perm) → Reshape(any)` (single-use, and none but the last a graph output): the C
/// strides that write it straight into that final layout, and the final Reshape's id.
fn output_fold(
    graph: &Graph,
    consumers: &HashMap<NodeId, Vec<NodeId>>,
    outputs: &std::collections::HashSet<NodeId>,
    mm: NodeId,
    b2: usize,
) -> Option<(NodeId, [u32; 5])> {
    let only = |id: NodeId| -> Option<NodeId> {
        match consumers.get(&id).map(|c| c.as_slice()) {
            Some([c]) if !outputs.contains(&id) => Some(*c),
            _ => None,
        }
    };
    let od = graph.node(mm).shape.try_static_dims()?;
    let r1 = only(mm)?;
    let d4 = graph.node(r1).shape.try_static_dims()?;
    if !matches!(graph.node(r1).op, Op::Reshape { .. })
        || d4.len() != 4
        || d4[1] != b2
        || d4[0] * d4[1] != od[0]
        || d4[2] != od[1]
        || d4[3] != od[2]
    {
        return None;
    }
    let t = only(r1)?;
    let Op::Transpose { perm } = &graph.node(t).op else {
        return None;
    };
    let r2 = only(t)?;
    if !matches!(graph.node(r2).op, Op::Reshape { .. }) {
        return None;
    }
    // Transposed tensor is contiguous: Y4[j] = X4[perm[j]], so X axis a has the stride of the Y axis j
    // with perm[j] == a.
    let y4: Vec<usize> = perm.iter().map(|&p| d4[p]).collect();
    let mut sy = [1usize; 4];
    for j in (0..3).rev() {
        sy[j] = sy[j + 1] * y4[j + 1];
    }
    let mut sx = [0usize; 4];
    for (j, &p) in perm.iter().enumerate() {
        sx[p] = sy[j];
    }
    let f = |x: usize| u32::try_from(x).ok();
    Some((r2, [0, f(sx[0])?, f(sx[1])?, f(sx[2])?, f(sx[3])?]))
}

/// A tensor seen as a strided window of `base`: element `idx` is at `off + Σ idx[i]·strides[i]`
/// within `base` (f32 elements).
#[derive(Debug, Clone)]
struct View {
    base: NodeId,
    off: usize,
    dims: Vec<usize>,
    strides: Vec<usize>,
}

fn contiguous(base: NodeId, dims: Vec<usize>) -> View {
    let mut strides = vec![1usize; dims.len()];
    for i in (0..dims.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * dims[i + 1];
    }
    View {
        base,
        off: 0,
        dims,
        strides,
    }
}

fn resolve_view(graph: &Graph, id: NodeId) -> Option<View> {
    let node = graph.node(id);
    let dims = node.shape.try_static_dims()?;
    if node.shape.dtype() != mahbot_rlx_ir::DType::F32 {
        return None;
    }
    let parent = |g: &Graph| resolve_view(g, node.inputs[0]);
    Some(match &node.op {
        Op::Narrow { axis, start, len } => {
            let mut v = parent(graph)?;
            v.off += start * v.strides[*axis];
            v.dims[*axis] = *len;
            v
        }
        Op::Transpose { perm } => {
            let v = parent(graph)?;
            View {
                base: v.base,
                off: v.off,
                dims: perm.iter().map(|&p| v.dims[p]).collect(),
                strides: perm.iter().map(|&p| v.strides[p]).collect(),
            }
        }
        Op::Reshape { .. } => {
            let v = parent(graph)?;
            let mut strides = Vec::with_capacity(dims.len());
            let mut j = 0usize;
            for (pd, ps) in v.dims.iter().zip(&v.strides) {
                let start = j;
                let mut prod = 1usize;
                while j < dims.len() && prod < *pd {
                    prod *= dims[j];
                    j += 1;
                }
                if prod != *pd {
                    return None;
                }
                // Strides inside the run, innermost = the parent stride.
                let mut s = *ps;
                let mut run: Vec<usize> = Vec::new();
                for &d in dims[start..j].iter().rev() {
                    run.push(s);
                    s *= d;
                }
                run.reverse();
                strides.extend(run);
            }
            while j < dims.len() && dims[j] == 1 {
                strides.push(1);
                j += 1;
            }
            if j != dims.len() {
                return None;
            }
            View {
                base: v.base,
                off: v.off,
                dims,
                strides,
            }
        }
        _ => contiguous(id, dims),
    })
}

/// One matmul operand `[z, r, c]` as `(base, [off, s0, s1, sr, sc])` for a batch split `z = z1·b2 +
/// z2`. `None` when the strides don't fit u32.
fn operand(graph: &Graph, id: NodeId, z: usize, b2: usize) -> Option<(NodeId, [u32; 5])> {
    let node = graph.node(id);
    let v4 = match &node.op {
        Op::Reshape { .. } => resolve_view(graph, node.inputs[0]).filter(|v| v.dims.len() == 4),
        _ => None,
    };
    let (base, off, s0, s1, sr, sc) = match v4 {
        Some(v) if v.dims[0] * v.dims[1] == z && v.dims[1] == b2 => (
            v.base,
            v.off,
            v.strides[0],
            v.strides[1],
            v.strides[2],
            v.strides[3],
        ),
        _ => {
            let v = resolve_view(graph, id)?;
            if v.dims.len() != 3 || v.dims[0] != z {
                return None;
            }
            (
                v.base,
                v.off,
                v.strides[0] * b2,
                v.strides[0],
                v.strides[1],
                v.strides[2],
            )
        }
    };
    let f = |x: usize| u32::try_from(x).ok();
    Some((base, [f(off)?, f(s0)?, f(s1)?, f(sr)?, f(sc)?]))
}

fn inner_batch(graph: &Graph, id: NodeId) -> Option<usize> {
    let node = graph.node(id);
    match &node.op {
        Op::Reshape { .. } => resolve_view(graph, node.inputs[0])
            .filter(|v| v.dims.len() == 4)
            .map(|v| v.dims[1]),
        _ => None,
    }
}

/// Rewrite a batched f32 `MatMul` whose operands are copies of a strided window of another tensor —
/// multi-head attention's `narrow → reshape → transpose → reshape` heads — into a [`STRIDED_BMM`]
/// custom node that reads the base tensors directly. The base tensors become the node's inputs, so
/// the memory planner keeps them alive until the matmul (reading through the elided copies' parent
/// would otherwise race the planner's slot reuse).
pub fn fold_strided_bmm(graph: Graph) -> Graph {
    let mut folded: HashMap<NodeId, (Vec<NodeId>, Op)> = HashMap::new();
    let mut out_fold: HashMap<NodeId, NodeId> = HashMap::new();
    let mut consumers: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for n in graph.nodes() {
        for &i in &n.inputs {
            consumers.entry(i).or_default().push(n.id);
        }
    }
    let outputs: std::collections::HashSet<NodeId> = graph.outputs.iter().copied().collect();
    for node in graph.nodes() {
        if !matches!(node.op, Op::MatMul) || node.inputs.len() != 2 {
            continue;
        }
        if node.shape.dtype() != mahbot_rlx_ir::DType::F32 {
            continue;
        }
        let (a, b) = (node.inputs[0], node.inputs[1]);
        let (Some(od), Some(ad), Some(bd)) = (
            node.shape.try_static_dims(),
            graph.node(a).shape.try_static_dims(),
            graph.node(b).shape.try_static_dims(),
        ) else {
            continue;
        };
        if od.len() != 3 || ad.len() != 3 || bd.len() != 3 || ad[0] != od[0] || bd[0] != od[0] {
            continue;
        }
        let z = od[0];
        let b2 = match (inner_batch(&graph, a), inner_batch(&graph, b)) {
            (Some(x), Some(y)) if x != y => continue,
            (Some(x), _) | (None, Some(x)) => x,
            (None, None) => 1,
        };
        if b2 == 0 || z % b2 != 0 {
            continue;
        }
        let (Some((ab, av)), Some((bb, bv))) =
            (operand(&graph, a, z, b2), operand(&graph, b, z, b2))
        else {
            continue;
        };
        if ab == a && bb == b {
            continue; // nothing to elide
        }
        let (m, n) = (od[1], od[2]);
        let contiguous_c = [0, (b2 * m * n) as u32, (m * n) as u32, n as u32, 1];
        let (c, out_as) = match output_fold(&graph, &consumers, &outputs, node.id, b2) {
            Some((r2, c)) => (c, Some(r2)),
            None => (contiguous_c, None),
        };
        let attrs = StridedBmm {
            batch: z as u32,
            m: m as u32,
            k: ad[2] as u32,
            n: n as u32,
            b2: b2 as u32,
            a: av,
            b: bv,
            c,
        }
        .encode();
        folded.insert(
            node.id,
            (
                vec![ab, bb],
                Op::Custom {
                    name: STRIDED_BMM.to_string(),
                    num_inputs: 2,
                    attrs,
                },
            ),
        );
        if let Some(r2) = out_as {
            out_fold.insert(node.id, r2);
        }
    }
    if folded.is_empty() {
        return graph;
    }
    let inputs_of = |n: &mahbot_rlx_ir::Node| {
        folded
            .get(&n.id)
            .map(|f| f.0.clone())
            .unwrap_or_else(|| n.inputs.clone())
    };
    let mut uses: HashMap<NodeId, usize> = HashMap::new();
    for n in graph.nodes() {
        for i in inputs_of(n) {
            *uses.entry(i).or_default() += 1;
        }
    }
    for &o in &graph.outputs {
        *uses.entry(o).or_default() += 1;
    }
    let mut dead: std::collections::HashSet<NodeId> = Default::default();
    for n in graph.nodes().iter().rev() {
        let copy_op = matches!(
            n.op,
            Op::Narrow { .. } | Op::Transpose { .. } | Op::Reshape { .. }
        );
        if copy_op && uses.get(&n.id).copied().unwrap_or(0) == 0 {
            dead.insert(n.id);
            for i in &n.inputs {
                if let Some(u) = uses.get_mut(i) {
                    *u -= 1;
                }
            }
        }
    }
    for (&mm, &r2) in &out_fold {
        let r1 = consumers[&mm][0];
        let t = consumers[&r1][0];
        dead.extend([r1, t, r2]);
    }
    let mut out = Graph::new(graph.name.clone());
    let mut map: HashMap<NodeId, NodeId> = HashMap::new();
    for n in graph.nodes() {
        if dead.contains(&n.id) {
            continue;
        }
        let ins: Vec<NodeId> = inputs_of(n).iter().map(|i| map[i]).collect();
        let op = folded
            .get(&n.id)
            .map(|f| f.1.clone())
            .unwrap_or_else(|| n.op.clone());
        let shape = match out_fold.get(&n.id) {
            Some(&r2) => graph.node(r2).shape.clone(),
            None => n.shape.clone(),
        };
        let id = out.add_node(op, ins, shape);
        map.insert(n.id, id);
        if let Some(&r2) = out_fold.get(&n.id) {
            map.insert(r2, id);
        }
    }
    out.set_outputs(graph.outputs.iter().map(|o| map[o]).collect());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::op::{Activation, BinaryOp, ChainOperand, ChainStep};
    use mahbot_rlx_ir::{DType, OpKind, Shape};

    fn nchw(n: usize, c: usize, h: usize, w: usize) -> Shape {
        Shape::new(&[n, c, h, w], DType::F32)
    }

    fn chain_of(a: Activation) -> Vec<ChainStep> {
        vec![ChainStep::Activation(a, ChainOperand::Input(0))]
    }

    fn region(chain: Vec<ChainStep>) -> Op {
        Op::ElementwiseRegion {
            chain,
            num_inputs: 1,
            scalar_input_mask: 0,
            input_modulus: [0; 16],
        }
    }

    fn region_input_graph(a: Activation) -> Graph {
        let mut g = Graph::new("t");
        let x = g.input("x", nchw(1, 3, 8, 8));
        let out = g.add_node(region(chain_of(a)), vec![x], nchw(1, 3, 8, 8));
        g.set_outputs(vec![out]);
        g
    }

    fn count(g: &Graph, pred: impl Fn(&Op) -> bool) -> usize {
        g.nodes().iter().filter(|n| pred(&n.op)).count()
    }

    fn kernel_lacking(a: Activation) -> &'static [u32] {
        let sub = mahbot_rlx_ir::region_encode::activation_sub(a);
        let subs: Vec<u32> = mahbot_rlx_ir::region_encode::WGSL_REGION_KERNEL_ACTIVATION_SUBS
            .iter()
            .copied()
            .filter(|s| *s != sub)
            .collect();
        Box::leak(subs.into_boxed_slice())
    }

    fn has_region(g: &Graph) -> bool {
        g.nodes().iter().any(|n| {
            matches!(
                n.op,
                Op::ElementwiseRegion { .. } | Op::BatchElementwiseRegion { .. }
            )
        })
    }

    #[test]
    fn a_plain_region_on_a_code_the_kernel_lacks_is_expanded() {
        let out = expand_unimplemented_regions_with(
            kernel_lacking(Activation::Recip),
            region_input_graph(Activation::Recip),
        );

        assert!(!has_region(&out));
        assert_eq!(
            count(&out, |op| matches!(op, Op::Activation(Activation::Recip))),
            1
        );
    }

    #[test]
    fn a_region_on_a_code_the_kernel_honours_is_left_alone() {
        let out = expand_unimplemented_regions(region_input_graph(Activation::Relu));

        assert_eq!(
            count(&out, |op| matches!(op, Op::ElementwiseRegion { .. })),
            1
        );
        assert_eq!(count(&out, |op| matches!(op, Op::Activation(_))), 0);
    }

    #[test]
    fn a_batch_region_on_a_code_the_kernel_lacks_is_decomposed() {
        let mut g = Graph::new("t");
        let batch = g.input("batch", nchw(2, 3, 8, 8));
        let mut slices = Vec::new();
        for i in 0..2 {
            slices.push(g.add_node(
                Op::Narrow {
                    axis: 0,
                    start: i,
                    len: 1,
                },
                vec![batch],
                nchw(1, 3, 8, 8),
            ));
        }
        let batch_region = g.add_node(
            Op::BatchElementwiseRegion {
                chain: chain_of(Activation::Recip),
                num_batch_inputs: 2,
                scalar_input_mask: 0,
                input_modulus: [0; 16],
            },
            slices,
            nchw(2, 3, 8, 8),
        );
        g.set_outputs(vec![batch_region]);

        let out = expand_unimplemented_regions_with(kernel_lacking(Activation::Recip), g);

        assert!(!has_region(&out));
        assert_eq!(count(&out, |op| matches!(op, Op::Concat { axis: 0 })), 1);
        assert_eq!(
            count(&out, |op| matches!(op, Op::Activation(Activation::Recip))),
            2
        );
    }

    #[test]
    fn a_graph_with_no_region_is_returned_unchanged() {
        let mut g = Graph::new("t");
        let x = g.input("x", nchw(1, 3, 8, 8));
        let add = g.add_node(Op::Binary(BinaryOp::Add), vec![x, x], nchw(1, 3, 8, 8));
        let out = g.add_node(
            Op::Activation(Activation::Relu),
            vec![add],
            nchw(1, 3, 8, 8),
        );
        g.set_outputs(vec![out]);
        let before: Vec<OpKind> = g.nodes().iter().map(|n| n.op.kind()).collect();

        let out = expand_unimplemented_regions(g);

        let after: Vec<OpKind> = out.nodes().iter().map(|n| n.op.kind()).collect();
        assert_eq!(after, before);
        assert_eq!(out.nodes().len(), before.len());
    }

    fn expand(g: &mut Graph, x: NodeId, dims: &[usize]) -> NodeId {
        g.add_node(
            Op::Expand {
                target_shape: dims.iter().map(|&d| d as i64).collect(),
            },
            vec![x],
            Shape::new(dims, DType::F32),
        )
    }

    fn expands(g: &Graph) -> usize {
        g.nodes()
            .iter()
            .filter(|n| matches!(n.op, Op::Expand { .. }))
            .count()
    }

    #[test]
    fn simple_broadcast_expands_are_folded_and_dropped() {
        let f = DType::F32;
        let full = [4, 8, 3, 5];
        let mut g = Graph::new("fold");
        let x = g.input("x", Shape::new(&full, f));
        let gamma = g.input("gamma", Shape::new(&[1, 8, 1, 1], f));
        let r = g.input("r", Shape::new(&[4, 8, 1, 1], f));
        let m = g.input("m", Shape::new(&[4, 1, 3, 5], f));
        let ge = expand(&mut g, gamma, &full);
        let y = g.binary(BinaryOp::Mul, x, ge, Shape::new(&full, f));
        let r1 = expand(&mut g, r, &[4, 8, 1, 1]);
        let r2 = expand(&mut g, r1, &full);
        let y = g.binary(BinaryOp::Add, r2, y, Shape::new(&full, f));
        let me = expand(&mut g, m, &full);
        let y = g.binary(BinaryOp::Sub, y, me, Shape::new(&full, f));
        g.set_outputs(vec![y]);
        assert_eq!(expands(&g), 4);
        let folded = fold_expand_into_binary(g);
        assert_eq!(
            expands(&folded),
            1,
            "only the [4,1,3,5] broadcast stays expanded:\n{folded}"
        );
    }
}
