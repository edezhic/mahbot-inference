// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! IR-level "unfusion" pass for the wgpu backend.

use std::collections::{HashMap, HashSet};

use mahbot_rlx_ir::{Graph, NodeId, Op, Shape};
use mahbot_rlx_unfuse::DecomposePolicy;

/// wgpu's decompose policy: fold biased matmuls into `FusedMatMulBiasAct`, fold residual+norm pairs
/// into `FusedResidualLN`, and pass rank-3 Q/K/V/ mask straight to the stride-driven Attention
/// kernel.
pub(crate) struct WgpuPolicy {
    swiglu_native: bool,
}

impl DecomposePolicy for WgpuPolicy {
    fn while_native(&self) -> bool {
        true
    }

    fn fold_matmul_bias_act(&self) -> bool {
        !mahbot_rlx_ir::env::flag("RLX_WGPU_NO_FOLD_MMBA")
    }

    fn fold_residual_ln(&self) -> bool {
        !mahbot_rlx_ir::env::flag("RLX_WGPU_NO_FOLD_RESLN")
    }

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
    unfuse_with(graph, true)
}

pub fn unfuse_with(graph: Graph, folds: bool) -> Graph {
    let policy = WgpuPolicy {
        swiglu_native: !mahbot_rlx_ir::env::flag("RLX_WGPU_NO_FUSED_SWIGLU"),
    };
    let g = if folds {
        fold_conv_max(fold_conv_argmax(fold_norm_activation(
            fold_conv_activation(graph),
        )))
    } else {
        graph
    };
    let g = fold_conv_bias_into_conv3d(expand_unsupported_fusions(g, folds));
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

pub fn half_activations() -> bool {
    mahbot_rlx_ir::env::flag("RLX_WGPU_HALF_ACTIVATIONS")
        && ![
            "RLX_WGPU_CONV3D_NO_C8",
            "RLX_WGPU_CONV3D_W2",
            "RLX_WGPU_CONV3D_NO_W2",
            "RLX_WGPU_CONV3D_SCALAR",
        ]
        .iter()
        .any(|k| mahbot_rlx_ir::env::flag(k))
}

/// Store a conv or norm activation as f16, two to an arena word, when every reader is a kernel that
/// loads halves: a conv3d (`conv3d_ctile*`, `conv3d_argmax`) reading it as its input, a group norm,
/// or a `Reshape` that is itself packed. A norm's input and output are packed together or not at
/// all: an in-place norm (input and output one slot) must read what it writes.
pub fn pack_half_activations(g: Graph) -> Graph {
    use std::collections::HashSet;
    let mut readers: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for n in g.nodes() {
        for &i in &n.inputs {
            readers.entry(i).or_default().push(n.id);
        }
    }
    let f32_static = |n: &mahbot_rlx_ir::Node| {
        n.shape.dtype() == mahbot_rlx_ir::DType::F32 && n.shape.num_elements().is_some()
    };
    let conv_producer = |n: &mahbot_rlx_ir::Node| {
        let Some((_, _, _, groups, act, _)) = conv3d_geometry(&n.op) else {
            return false;
        };
        n.shape.rank() == 5
            && groups <= 1
            && act != ARGMAX_ACT
            && n.shape.dim(1).unwrap_static() > 4
            && n.shape.dim(4).unwrap_static().is_multiple_of(2)
    };
    let norm = |n: &mahbot_rlx_ir::Node| {
        group_norm_act(&n.op).is_some() && {
            let d = n.shape.dims();
            n.shape.rank() == 4 && (d[2].unwrap_static() * d[3].unwrap_static()).is_multiple_of(2)
        }
    };
    let reshape = |n: &mahbot_rlx_ir::Node| matches!(n.op, Op::Reshape { .. });
    let mut packed: HashSet<NodeId> = g
        .nodes()
        .iter()
        .filter(|n| f32_static(n) && !g.outputs.contains(&n.id))
        .filter(|n| conv_producer(n) || norm(n) || reshape(n))
        .map(|n| n.id)
        .collect();
    loop {
        let before = packed.len();
        let snapshot: Vec<NodeId> = packed.iter().copied().collect();
        for id in snapshot {
            let n = g.node(id);
            let reads_ok = readers.get(&id).is_some_and(|rs| {
                rs.iter().all(|&r| {
                    let rn = g.node(r);
                    let as_input = rn.inputs.first() == Some(&id) && !rn.inputs[1..].contains(&id);
                    as_input
                        && ((conv3d_geometry(&rn.op).is_some_and(|c| c.3 <= 1)
                            && rn.shape.rank() >= 4)
                            || packed.contains(&r)
                            || (group_norm_act(&rn.op).is_some() && packed.contains(&r)))
                })
            });
            let input_ok = if reshape(n) || norm(n) {
                packed.contains(&n.inputs[0])
            } else {
                true
            };
            if !reads_ok || !input_ok {
                packed.remove(&id);
            }
        }
        for n in g.nodes() {
            if group_norm_act(&n.op).is_some() && !packed.contains(&n.id) {
                packed.remove(&n.inputs[0]);
            }
        }
        if packed.len() == before {
            break;
        }
    }
    if packed.is_empty() {
        return g;
    }
    let mut out = Graph::new(g.name.clone());
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    for node in g.nodes() {
        let ins: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let shape = if packed.contains(&node.id) {
            node.shape.clone().with_dtype(mahbot_rlx_ir::DType::F16)
        } else {
            node.shape.clone()
        };
        id_map.insert(node.id, out.add_node(node.op.clone(), ins, shape));
    }
    out.set_outputs(g.outputs.iter().map(|i| id_map[i]).collect());
    out
}

thread_local! {
    static HALF_PACKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn set_half_packed(on: bool) {
    HALF_PACKED.with(|h| h.set(on));
}

pub fn half_packed() -> bool {
    HALF_PACKED.with(|h| h.get())
}

pub fn is_half(node: &mahbot_rlx_ir::Node) -> bool {
    half_packed() && node.shape.dtype() == mahbot_rlx_ir::DType::F16
}

/// Pack f32 activations to half width when `RLX_WGPU_HALF_ACTIVATIONS` asks for it. A graph that
/// already declares F16 or BF16 is left as it is — this pass rewrites a whole f32 graph and has no
/// rule for a mixed one — so the switch does not apply to a graph whose own planes are half, such as
/// the generation step graph.
pub fn maybe_pack_half(g: Graph) -> Graph {
    set_half_packed(false);
    if mahbot_rlx_ir::env::flag("RLX_WGPU_STRIPE_VERBOSE") {
        eprintln!("[mahbot-rlx-wgpu] half activations: {}", half_activations());
    }
    if !half_activations()
        || g.nodes().iter().any(|n| {
            matches!(
                n.shape.dtype(),
                mahbot_rlx_ir::DType::F16 | mahbot_rlx_ir::DType::BF16
            )
        })
    {
        return g;
    }
    let g = pack_half_activations(g);
    let n = g
        .nodes()
        .iter()
        .filter(|n| n.shape.dtype() == mahbot_rlx_ir::DType::F16)
        .count();
    if mahbot_rlx_ir::env::flag("RLX_WGPU_STRIPE_VERBOSE") {
        eprintln!("[mahbot-rlx-wgpu] half-packed {n} activations");
    }
    set_half_packed(n > 0);
    g
}

pub fn is_folded(node: &mahbot_rlx_ir::Node) -> bool {
    match &node.op {
        Op::FusedConvBiasAct {
            activation: Some(_),
            ..
        } => node.shape.rank() == 5,
        Op::Custom { name, .. } => {
            name == CONV3D_LEAKY
                || name == GROUP_NORM_ACT
                || name == CONV3D_ARGMAX
                || name == CONV3D_TOPK
                || name == CONV3D_K3
        }
        _ => false,
    }
}

/// `Op::Custom` name of a rank-5 `FusedConvBiasAct` (same inputs, same output) whose store applies
/// LeakyReLU, `max(v, α·v)`; see `fold_conv_activation`. Attrs: stride, padding, dilation (3 each),
/// groups, α bits.
pub const CONV3D_LEAKY: &str = "rlx_wgpu.conv3d_leaky";

#[allow(clippy::type_complexity)]
pub fn conv3d_geometry(op: &Op) -> Option<([usize; 3], [usize; 3], [usize; 3], usize, u32, f32)> {
    let a3 = |v: &[usize]| [v[0], v[1], v[2]];
    match op {
        Op::Conv3d {
            stride,
            padding,
            dilation,
            groups,
        } => Some((*stride, *padding, *dilation, *groups, 0, 0.0)),
        Op::FusedConvBiasAct {
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            activation,
            has_residual: false,
        } if kernel_size.len() == 3 => Some((
            a3(stride),
            a3(padding),
            a3(dilation),
            *groups,
            activation.map_or(0, |a| a.opcode_relu_first() + 1),
            0.0,
        )),
        Op::Custom { name, attrs, .. } if name == CONV3D_K3 => {
            let w: Vec<u32> = attrs
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            let u = |i: usize| w[i] as usize;
            Some((
                [u(0), u(1), u(2)],
                [u(3), u(4), u(5)],
                [u(6), u(7), u(8)],
                u(9),
                w[10],
                f32::from_bits(w[11]),
            ))
        }
        Op::Custom { name, attrs, .. }
            if name == CONV3D_LEAKY || name == CONV3D_ARGMAX || name == CONV3D_TOPK =>
        {
            let w: Vec<u32> = attrs
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            let u = |i: usize| w[i] as usize;
            Some((
                [u(0), u(1), u(2)],
                [u(3), u(4), u(5)],
                [u(6), u(7), u(8)],
                u(9),
                if name == CONV3D_ARGMAX {
                    ARGMAX_ACT
                } else if name == CONV3D_TOPK {
                    TOPK_ACT
                } else {
                    LEAKY_ACT
                },
                w.get(10).map_or(0.0, |&b| f32::from_bits(b)),
            ))
        }
        _ => None,
    }
}

pub const LEAKY_ACT: u32 = 0xFFFF;

pub const ARGMAX_ACT: u32 = 0xFFFE;

pub const CONV3D_ARGMAX: &str = "rlx_wgpu.conv3d_argmax";

pub const TOPK_ACT: u32 = 0xFFFC;

/// `Op::Custom` name of a 1×1×1, stride-1, unpadded, ungrouped conv whose store keeps, per voxel,
/// only its `k` largest output channels — a classifier read by a vote over several networks, whose
/// full scores (FastSurfer's 79 classes, a slice batch at a time) are the largest tensor and the
/// largest read-back. Inputs as a biased conv (`x`, `w`, `b`); attrs: stride, padding, dilation (3
/// each), groups, `k` as f32 bits.
pub const CONV3D_TOPK: &str = "rlx_wgpu.conv3d_topk";

/// `Op::Custom` name of a 2-D 3×3 conv (`conv3d_k3_c8`'s shape) with the element-wise `max` on its
/// output folded in: flag bit 1, its output the elementwise `max` with a fourth input of its shape,
/// taken in the store (`Conv3dParams::res_max`; see `fold_conv_max`). The folded tensor is never written or read.
pub const CONV3D_K3: &str = "rlx_wgpu.conv3d_k3";

fn conv3d_k3_word(op: &Op, k: usize) -> Option<u32> {
    match op {
        Op::Custom { name, attrs, .. } if name == CONV3D_K3 => Some(u32::from_le_bytes(
            attrs[4 * k..4 * k + 4].try_into().unwrap(),
        )),
        _ => None,
    }
}

pub fn conv3d_max_residual(op: &Op) -> bool {
    conv3d_k3_word(op, 12).is_some_and(|f| f & 2 != 0)
}

fn k3_folds_off(own: &str) -> bool {
    [
        own,
        "RLX_WGPU_CONV3D_NO_K3",
        "RLX_WGPU_CONV3D_NO_C8",
        "RLX_WGPU_CONV3D_W2",
        "RLX_WGPU_CONV3D_NO_W2",
        "RLX_WGPU_CONV3D_SCALAR",
    ]
    .iter()
    .any(|k| mahbot_rlx_ir::env::flag(k))
}

/// A biased rank-5 conv `conv3d_k3_c8` runs: kernel `[1, 3, 3]`, stride 1, padding `[0, 1, 1]`, no
/// dilation, ungrouped, past four output channels — a `FusedConvBiasAct`, a [`CONV3D_LEAKY`] or a
/// [`CONV3D_K3`].
fn k3_conv(g: &Graph, n: &mahbot_rlx_ir::Node) -> bool {
    let kind = matches!(
        n.op,
        Op::FusedConvBiasAct {
            has_residual: false,
            ..
        }
    ) || matches!(&n.op, Op::Custom { name, .. } if name == CONV3D_LEAKY || name == CONV3D_K3);
    let Some((s, pad, d, groups, ..)) = conv3d_geometry(&n.op) else {
        return false;
    };
    if !kind || n.inputs.len() < 3 || n.shape.rank() != 5 {
        return false;
    }
    let w = g.node(n.inputs[1]).shape.dims();
    w.len() == 5
        && (2..5).all(|i| w[i].is_static())
        && (
            w[2].unwrap_static(),
            w[3].unwrap_static(),
            w[4].unwrap_static(),
        ) == (1, 3, 3)
        && s == [1, 1, 1]
        && pad == [0, 1, 1]
        && d == [1, 1, 1]
        && groups <= 1
        && n.shape.dim(1).unwrap_static() > 4
}

fn as_k3(node: &mahbot_rlx_ir::Node, add_flags: u32, n_in: usize) -> Op {
    let (s, p, d, groups, act, alpha) = conv3d_geometry(&node.op).unwrap();
    let flags = conv3d_k3_word(&node.op, 12).unwrap_or(0) | add_flags;
    Op::Custom {
        name: CONV3D_K3.to_string(),
        num_inputs: n_in as u32,
        attrs: s
            .iter()
            .chain(&p)
            .chain(&d)
            .map(|&v| v as u32)
            .chain([groups as u32, act, alpha.to_bits(), flags])
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    }
}

fn fold_conv_max(g: Graph) -> Graph {
    use mahbot_rlx_ir::op::BinaryOp;
    if k3_folds_off("RLX_WGPU_NO_FOLD_CONV_MAX") {
        return g;
    }
    let mut readers: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for n in g.nodes() {
        for &i in &n.inputs {
            readers.entry(i).or_default().push(n.id);
        }
    }
    let mut folds: HashMap<NodeId, (NodeId, NodeId)> = HashMap::new();
    let mut convs: std::collections::HashSet<NodeId> = Default::default();
    for n in g.nodes() {
        let no_act = conv3d_geometry(&n.op).is_some_and(|c| c.4 == 0);
        if !k3_conv(&g, n)
            || !no_act
            || n.inputs.len() != 3
            || conv3d_max_residual(&n.op)
            || g.outputs.contains(&n.id)
            || n.shape.dtype() != mahbot_rlx_ir::DType::F32
        {
            continue;
        }
        let [m] = readers.get(&n.id).map_or(&[][..], |v| v.as_slice()) else {
            continue;
        };
        let mn = g.node(*m);
        if !matches!(mn.op, Op::Binary(BinaryOp::Max)) || mn.shape != n.shape {
            continue;
        }
        let r = if mn.inputs[0] == n.id {
            mn.inputs[1]
        } else {
            mn.inputs[0]
        };
        if r == n.id || g.node(r).shape != n.shape {
            continue;
        }
        folds.insert(*m, (n.id, r));
        convs.insert(n.id);
    }
    if folds.is_empty() {
        return g;
    }
    let mut out = Graph::new(g.name.clone());
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    for node in g.nodes() {
        if convs.contains(&node.id) {
            continue;
        }
        let (op, ins) = match folds.get(&node.id) {
            Some(&(c, r)) => {
                let cn = g.node(c);
                let mut ins: Vec<NodeId> = cn.inputs.iter().map(|i| id_map[i]).collect();
                ins.push(id_map[&r]);
                (as_k3(cn, 2, 4), ins)
            }
            None => (
                node.op.clone(),
                node.inputs.iter().map(|i| id_map[i]).collect(),
            ),
        };
        let shape = node.shape.clone();
        let nid = out.add_node(op, ins, shape);
        id_map.insert(node.id, nid);
        if let Some(&(c, _)) = folds.get(&node.id) {
            id_map.insert(c, nid);
        }
    }
    out.set_outputs(g.outputs.iter().map(|i| id_map[i]).collect());
    out
}

fn scalar_constant(g: &Graph, id: NodeId) -> Option<f32> {
    match &g.node(id).op {
        Op::Constant { data } if data.len() == 4 => {
            Some(f32::from_le_bytes(data[..4].try_into().unwrap()))
        }
        _ => None,
    }
}

fn fold_conv_activation(g: Graph) -> Graph {
    if mahbot_rlx_ir::env::flag("RLX_WGPU_NO_FOLD_CONV_ACT") {
        return g;
    }
    let mut readers: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for n in g.nodes() {
        for &i in &n.inputs {
            readers.entry(i).or_default().push(n.id);
        }
    }
    let readers_of = |id: NodeId| readers.get(&id).map_or(&[][..], |v| v.as_slice());
    let foldable = |id: NodeId| {
        let n = g.node(id);
        matches!(
            n.op,
            Op::FusedConvBiasAct {
                activation: None,
                has_residual: false,
                ..
            }
        ) && n.shape.rank() == 5
            && n.inputs.len() == 3
            && !g.outputs.contains(&id)
    };
    enum Fold {
        Act(mahbot_rlx_ir::op::Activation),
        Leaky(f32),
    }
    let mut folds: HashMap<NodeId, Fold> = HashMap::new();
    let mut gone: HashMap<NodeId, NodeId> = HashMap::new();
    for n in g.nodes() {
        if !foldable(n.id) {
            continue;
        }
        match readers_of(n.id) {
            [r] => {
                let r = g.node(*r);
                if let Op::Activation(a) = r.op
                    && r.shape == n.shape
                {
                    folds.insert(n.id, Fold::Act(a));
                    gone.insert(r.id, n.id);
                }
            }
            [a, b] => {
                use mahbot_rlx_ir::op::BinaryOp;
                let is = |id: NodeId, op: BinaryOp| {
                    matches!(g.node(id).op, Op::Binary(o) if o == op) && g.node(id).shape == n.shape
                };
                let (mul, max) = if is(*a, BinaryOp::Mul) {
                    (*a, *b)
                } else {
                    (*b, *a)
                };
                if !(is(mul, BinaryOp::Mul) && is(max, BinaryOp::Max)) {
                    continue;
                }
                let mi = &g.node(mul).inputs;
                let alpha = if mi[0] == n.id {
                    scalar_constant(&g, mi[1])
                } else {
                    scalar_constant(&g, mi[0])
                };
                let xi = &g.node(max).inputs;
                let pairs = (xi[0] == n.id && xi[1] == mul) || (xi[1] == n.id && xi[0] == mul);
                if let Some(alpha) = alpha
                    && pairs
                    && readers_of(mul) == [max]
                    && !g.outputs.contains(&mul)
                {
                    folds.insert(n.id, Fold::Leaky(alpha));
                    gone.insert(mul, n.id);
                    gone.insert(max, n.id);
                }
            }
            _ => {}
        }
    }
    if folds.is_empty() {
        return g;
    }
    let mut out = Graph::new(g.name.clone());
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    for node in g.nodes() {
        if let Some(conv) = gone.get(&node.id) {
            id_map.insert(node.id, id_map[conv]);
            continue;
        }
        let ins: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let op = match (folds.get(&node.id), &node.op) {
            (Some(Fold::Act(a)), Op::FusedConvBiasAct { .. }) => {
                let mut op = node.op.clone();
                if let Op::FusedConvBiasAct { activation, .. } = &mut op {
                    *activation = Some(*a);
                }
                op
            }
            (Some(Fold::Leaky(alpha)), op) => {
                let (s, p, d, groups, ..) = conv3d_geometry(op).unwrap();
                Op::Custom {
                    name: CONV3D_LEAKY.to_string(),
                    num_inputs: 3,
                    attrs: s
                        .iter()
                        .chain(&p)
                        .chain(&d)
                        .map(|&v| v as u32)
                        .chain([groups as u32, alpha.to_bits()])
                        .flat_map(|v| v.to_le_bytes())
                        .collect(),
                }
            }
            _ => node.op.clone(),
        };
        let nid = out.add_node(op, ins, node.shape.clone());
        id_map.insert(node.id, nid);
    }
    out.set_outputs(g.outputs.iter().map(|i| id_map[i]).collect());
    out
}

/// Fold an `ArgMax` over the channels of a 1×1×1 conv3d (stride 1, no padding, ungrouped, no
/// activation; a rank-5 `FusedConvBiasAct` or a `Conv3d`) that is the conv's only reader into a
/// [`CONV3D_ARGMAX`]: one pass computes each voxel's logits and keeps the index of the largest. A
/// segmentation net's class logits are never stored — for a 104-class brainchop model, a tensor of
/// 104 channels over the volume, most of its arena, written and read back once.
fn fold_conv_argmax(g: Graph) -> Graph {
    if mahbot_rlx_ir::env::flag("RLX_WGPU_NO_FOLD_CONV_ARGMAX") {
        return g;
    }
    let mut readers: HashMap<NodeId, usize> = HashMap::new();
    for n in g.nodes() {
        for &i in &n.inputs {
            *readers.entry(i).or_default() += 1;
        }
    }
    let pointwise = |id: NodeId| {
        let n = g.node(id);
        let w = &g.node(*n.inputs.get(1)?).shape;
        let plain = match &n.op {
            Op::Conv3d { .. } => n.inputs.len() == 2,
            Op::FusedConvBiasAct {
                activation: None,
                has_residual: false,
                ..
            } => n.inputs.len() == 3,
            _ => false,
        };
        let (s, p, _, groups, ..) = conv3d_geometry(&n.op)?;
        (plain
            && n.shape.rank() == 5
            && w.rank() == 5
            && (2..5).all(|a| w.dim(a).is_static() && w.dim(a).unwrap_static() == 1)
            && s == [1; 3]
            && p == [0; 3]
            && groups <= 1
            && readers.get(&id) == Some(&1)
            && !g.outputs.contains(&id))
        .then_some(())
    };
    let folds: HashMap<NodeId, NodeId> = g
        .nodes()
        .iter()
        .filter(|n| {
            matches!(n.op, Op::ArgMax { axis: 1, .. })
                && n.shape.rank() == 4
                && pointwise(n.inputs[0]).is_some()
        })
        .map(|n| (n.id, n.inputs[0]))
        .collect();
    if folds.is_empty() {
        return g;
    }
    let convs: std::collections::HashSet<NodeId> = folds.values().copied().collect();
    let mut out = Graph::new(g.name.clone());
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    for node in g.nodes() {
        if convs.contains(&node.id) {
            continue;
        }
        let nid = match folds.get(&node.id) {
            Some(&conv) => {
                let c = g.node(conv);
                let (s, p, d, groups, ..) = conv3d_geometry(&c.op).unwrap();
                let ins: Vec<NodeId> = c.inputs.iter().map(|i| id_map[i]).collect();
                out.add_node(
                    Op::Custom {
                        name: CONV3D_ARGMAX.to_string(),
                        num_inputs: ins.len() as u32,
                        attrs: s
                            .iter()
                            .chain(&p)
                            .chain(&d)
                            .map(|&v| v as u32)
                            .chain([groups.max(1) as u32])
                            .flat_map(|v| v.to_le_bytes())
                            .collect(),
                    },
                    ins,
                    node.shape.clone(),
                )
            }
            None => {
                let ins: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
                out.add_node(node.op.clone(), ins, node.shape.clone())
            }
        };
        id_map.insert(node.id, nid);
    }
    out.set_outputs(g.outputs.iter().map(|i| id_map[i]).collect());
    out
}

pub const GROUP_NORM_ACT: &str = "rlx_wgpu.group_norm_act";

pub fn group_norm_act(op: &Op) -> Option<(usize, f32, Option<mahbot_rlx_ir::op::Activation>)> {
    match op {
        Op::GroupNorm { num_groups, eps } => Some((*num_groups, *eps, None)),
        Op::Custom { name, attrs, .. } if name == GROUP_NORM_ACT => {
            let w = |i: usize| u32::from_le_bytes(attrs[4 * i..4 * i + 4].try_into().unwrap());
            let act = mahbot_rlx_ir::op::Activation::ALL
                .into_iter()
                .find(|a| a.opcode_relu_first() == w(2))
                .expect("mahbot-rlx-wgpu: GROUP_NORM_ACT carries a known activation");
            Some((w(0) as usize, f32::from_bits(w(1)), Some(act)))
        }
        _ => None,
    }
}

fn fold_norm_activation(g: Graph) -> Graph {
    if mahbot_rlx_ir::env::flag("RLX_WGPU_NO_FOLD_NORM_ACT") {
        return g;
    }
    let mut readers: HashMap<NodeId, usize> = HashMap::new();
    for n in g.nodes() {
        for &i in &n.inputs {
            *readers.entry(i).or_default() += 1;
        }
    }
    let sole = |id: NodeId| readers.get(&id) == Some(&1) && !g.outputs.contains(&id);
    let mut folds: HashMap<NodeId, (mahbot_rlx_ir::op::Activation, NodeId)> = HashMap::new();
    for n in g.nodes() {
        let Op::Activation(a) = n.op else { continue };
        let x = n.inputs[0];
        let (norm, stand_in) = match g.node(x).op {
            Op::Reshape { .. } => (g.node(x).inputs[0], x),
            _ => (x, x),
        };
        let Op::GroupNorm { .. } = g.node(norm).op else {
            continue;
        };
        if sole(x)
            && (norm == x || sole(norm))
            && n.shape.num_elements() == g.node(norm).shape.num_elements()
        {
            folds.insert(norm, (a, stand_in));
        }
    }
    if folds.is_empty() {
        return g;
    }
    let skip: HashMap<NodeId, NodeId> = g
        .nodes()
        .iter()
        .filter_map(|n| match n.op {
            Op::Activation(_) => {
                let x = n.inputs[0];
                let norm = match g.node(x).op {
                    Op::Reshape { .. } => g.node(x).inputs[0],
                    _ => x,
                };
                folds.get(&norm).filter(|f| f.1 == x).map(|_| (n.id, x))
            }
            _ => None,
        })
        .collect();
    let mut out = Graph::new(g.name.clone());
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    for node in g.nodes() {
        if let Some(&x) = skip.get(&node.id) {
            id_map.insert(node.id, id_map[&x]);
            continue;
        }
        let ins: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let op = match (&node.op, folds.get(&node.id)) {
            (Op::GroupNorm { num_groups, eps }, Some(&(a, _))) => Op::Custom {
                name: GROUP_NORM_ACT.to_string(),
                num_inputs: 3,
                attrs: [*num_groups as u32, eps.to_bits(), a.opcode_relu_first()]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            },
            _ => node.op.clone(),
        };
        let nid = out.add_node(op, ins, node.shape.clone());
        id_map.insert(node.id, nid);
    }
    out.set_outputs(g.outputs.iter().map(|i| id_map[i]).collect());
    out
}

/// Rewrite a 3-D [`Op::FusedConvBiasAct`] into an [`Op::Conv3d`] that keeps the bias as a third
/// input.
fn fold_conv_bias_into_conv3d(g: Graph) -> Graph {
    let is_target = |n: &mahbot_rlx_ir::Node| {
        matches!(
            &n.op,
            Op::FusedConvBiasAct {
                activation: None,
                has_residual: false,
                ..
            }
        ) && n.shape.rank() == 5
            && n.inputs.len() == 3
    };
    if !g.nodes().iter().any(is_target) {
        return g;
    }
    let mut out = Graph::new(g.name.clone());
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    for node in g.nodes() {
        let ins: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let op = if is_target(node) {
            let Op::FusedConvBiasAct {
                stride,
                padding,
                dilation,
                groups,
                ..
            } = &node.op
            else {
                unreachable!()
            };
            let a3 = |v: &Vec<usize>| [v[0], v[1], v[2]];
            Op::Conv3d {
                stride: a3(stride),
                padding: a3(padding),
                dilation: a3(dilation),
                groups: *groups,
            }
        } else {
            node.op.clone()
        };
        let nid = out.add_node(op, ins, node.shape.clone());
        id_map.insert(node.id, nid);
    }
    out.set_outputs(g.outputs.iter().map(|i| id_map[i]).collect());
    out
}

fn expand_unsupported_fusions(g: Graph, folds: bool) -> Graph {
    let residual_rms_stand_down = mahbot_rlx_ir::env::flag("RLX_WGPU_NO_FUSED_RESIDUAL_RMS");
    let unsupported = |n: &mahbot_rlx_ir::Node| -> bool {
        match &n.op {
            Op::FusedConvBiasAct {
                activation: None,
                has_residual: false,
                ..
            } => n.shape.rank() != 5 || n.inputs.len() != 3,
            Op::FusedConvBiasAct {
                has_residual: false,
                ..
            } if n.shape.rank() == 5 => !folds || n.inputs.len() != 3,
            Op::FusedConvBiasAct { .. } => n.shape.rank() != 4,
            Op::FusedResidualRmsNorm { .. } => residual_rms_stand_down,
            _ => false,
        }
    };
    if !g.nodes().iter().any(unsupported) {
        return g;
    }
    let mut out = Graph::new(g.name.clone());
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    for node in g.nodes() {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = if unsupported(node) {
            inline_unfused(&mut out, &node.op, &new_inputs, &node.shape)
        } else {
            out.add_node(node.op.clone(), new_inputs, node.shape.clone())
        };
        id_map.insert(node.id, new_id);
    }
    out.set_outputs(g.outputs.iter().map(|i| id_map[i]).collect());
    out
}

fn inline_unfused(out: &mut Graph, op: &Op, inputs: &[NodeId], shape: &Shape) -> NodeId {
    let mut mini = Graph::new("wgpu_unfuse_fcba");
    let mut mini_ins = Vec::with_capacity(inputs.len());
    for (i, &src) in inputs.iter().enumerate() {
        let sh = out.node(src).shape.clone();
        mini_ins.push(mini.append_node(
            Op::Input {
                name: format!("in{i}"),
            },
            vec![],
            sh,
            None,
        ));
    }
    let out_id = mini.append_node(op.clone(), mini_ins, shape.clone(), None);
    mini.set_outputs(vec![out_id]);
    let expanded = mahbot_rlx_fusion::unfuse_fused_ops(mini);
    let mut map: HashMap<NodeId, NodeId> = HashMap::new();
    for n in expanded.nodes() {
        if let Op::Input { name } = &n.op
            && let Some(rest) = name.strip_prefix("in")
            && let Ok(i) = rest.parse::<usize>()
        {
            map.insert(n.id, inputs[i]);
            continue;
        }
        let mapped: Vec<NodeId> = n.inputs.iter().map(|id| map[id]).collect();
        let nid = out.add_node(n.op.clone(), mapped, n.shape.clone());
        map.insert(n.id, nid);
    }
    map[&expanded.outputs[0]]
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
        unfuse_prologue: false,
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
    let od = static_dims(&graph.node(mm).shape)?;
    let r1 = only(mm)?;
    let d4 = static_dims(&graph.node(r1).shape)?;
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

fn static_dims(s: &Shape) -> Option<Vec<usize>> {
    s.dims()
        .iter()
        .map(|d| d.is_static().then(|| d.unwrap_static()))
        .collect()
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
    let dims = static_dims(&node.shape)?;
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
            static_dims(&node.shape),
            static_dims(&graph.node(a).shape),
            static_dims(&graph.node(b).shape),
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
    use mahbot_rlx_ir::op::{Activation, BinaryOp, ChainOperand, ChainStep, RegionPrologue};
    use mahbot_rlx_ir::{DType, OpKind};

    fn nchw(n: usize, c: usize, h: usize, w: usize) -> Shape {
        Shape::new(&[n, c, h, w], DType::F32)
    }

    fn chain_of(a: Activation) -> Vec<ChainStep> {
        vec![ChainStep::Activation(a, ChainOperand::Input(0))]
    }

    fn region(chain: Vec<ChainStep>, prologue: RegionPrologue) -> Op {
        Op::ElementwiseRegion {
            chain,
            num_inputs: 1,
            scalar_input_mask: 0,
            input_modulus: [0; 16],
            prologue,
            prologue_input: 0,
        }
    }

    fn region_input_graph(a: Activation, prologue: RegionPrologue) -> Graph {
        let mut g = Graph::new("t");
        let x = g.input("x", nchw(1, 3, 8, 8));
        let out_shape = match prologue {
            RegionPrologue::None => nchw(1, 3, 8, 8),
            RegionPrologue::ResizeNearest2x => nchw(1, 3, 16, 16),
        };
        let out = g.add_node(region(chain_of(a), prologue), vec![x], out_shape);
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
                Op::ElementwiseRegion { .. }
                    | Op::BatchElementwiseRegion { .. }
                    | Op::TransformRegion { .. }
            )
        })
    }

    #[test]
    fn a_plain_region_on_a_code_the_kernel_lacks_is_expanded() {
        let out = expand_unimplemented_regions_with(
            kernel_lacking(Activation::Recip),
            region_input_graph(Activation::Recip, RegionPrologue::None),
        );

        assert!(!has_region(&out));
        assert_eq!(
            count(&out, |op| matches!(op, Op::Activation(Activation::Recip))),
            1
        );
    }

    #[test]
    fn a_prologue_region_on_a_code_the_kernel_lacks_is_expanded_and_keeps_its_resize() {
        let out = expand_unimplemented_regions_with(
            kernel_lacking(Activation::Round),
            region_input_graph(Activation::Round, RegionPrologue::ResizeNearest2x),
        );

        assert!(!has_region(&out));
        assert_eq!(count(&out, |op| matches!(op, Op::ResizeNearest2x)), 1);
        assert_eq!(
            count(&out, |op| matches!(op, Op::Activation(Activation::Round))),
            1
        );
    }

    #[test]
    fn a_prologue_region_on_a_code_the_kernel_honours_is_left_alone() {
        let out = expand_unimplemented_regions(region_input_graph(
            Activation::Relu,
            RegionPrologue::ResizeNearest2x,
        ));

        assert_eq!(
            count(&out, |op| matches!(
                op,
                Op::ElementwiseRegion {
                    prologue: RegionPrologue::ResizeNearest2x,
                    ..
                }
            )),
            1
        );
        assert_eq!(count(&out, |op| matches!(op, Op::Activation(_))), 0);
        assert_eq!(count(&out, |op| matches!(op, Op::ResizeNearest2x)), 0);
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
                prologue: RegionPrologue::None,
                prologue_input: 0,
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
    fn a_prologue_region_resizes_the_input_its_prologue_input_names() {
        let mut g = Graph::new("t");
        let a = g.input("a", nchw(1, 3, 8, 8));
        let b = g.input("b", nchw(1, 3, 8, 8));
        let out = g.add_node(
            Op::ElementwiseRegion {
                chain: vec![ChainStep::Activation(
                    Activation::Round,
                    ChainOperand::Input(1),
                )],
                num_inputs: 2,
                scalar_input_mask: 0,
                input_modulus: [0; 16],
                prologue: RegionPrologue::ResizeNearest2x,
                prologue_input: 1,
            },
            vec![a, b],
            nchw(1, 3, 16, 16),
        );
        g.set_outputs(vec![out]);

        let out = expand_unimplemented_regions_with(kernel_lacking(Activation::Round), g);

        let resize = out
            .nodes()
            .iter()
            .find(|n| matches!(n.op, Op::ResizeNearest2x))
            .expect("the prologue's resize is materialised");
        let b_id = out
            .nodes()
            .iter()
            .find(|n| matches!(&n.op, Op::Input { name } if name == "b"))
            .expect("the region's second input survives");
        assert_eq!(
            resize.inputs,
            vec![b_id.id],
            "the resize reads the input `prologue_input` names, not input 0"
        );
        let act = out
            .nodes()
            .iter()
            .find(|n| matches!(n.op, Op::Activation(Activation::Round)))
            .expect("the activation is materialised");
        assert_eq!(act.inputs, vec![resize.id]);
        assert_eq!(count(&out, |op| matches!(op, Op::Activation(_))), 1);
    }

    #[test]
    #[should_panic(expected = "prologue_input 3 names no input")]
    fn a_prologue_operand_that_names_no_input_is_refused() {
        let mut g = Graph::new("t");
        let x = g.input("x", nchw(1, 3, 8, 8));
        let out = g.add_node(
            Op::ElementwiseRegion {
                chain: chain_of(Activation::Recip),
                num_inputs: 1,
                scalar_input_mask: 0,
                input_modulus: [0; 16],
                prologue: RegionPrologue::ResizeNearest2x,
                prologue_input: 3,
            },
            vec![x],
            nchw(1, 3, 16, 16),
        );
        g.set_outputs(vec![out]);

        let _ = expand_unimplemented_regions_with(kernel_lacking(Activation::Recip), g);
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
