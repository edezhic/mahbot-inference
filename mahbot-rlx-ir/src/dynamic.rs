// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Dynamic / symbolic dimensions — compile once, specialize at runtime.

use std::collections::BTreeSet;
use std::collections::HashMap;

use crate::shape::{Dim, DimBinding, Shape};
use crate::{DType, Graph, Op};

/// Well-known dynamic dimension symbols. Reuse the same id across shapes
/// so `[?0, ?1, H]` and `[?0, ?1, 4]` share batch/seq bindings.
pub mod sym {
    pub const BATCH: u32 = 0;
    pub const SEQ: u32 = 1;
    /// Cached prefix length for decode KV (past_k / past_v axis 1).
    pub const PAST_SEQ: u32 = 3;
    /// Product of leading axes (e.g. `batch * seq` flatten).
    pub const ROWS: u32 = 2;
}

/// Allocate named dynamic symbols for model builders.
#[derive(Debug, Clone, Default)]
pub struct DimEnv {
    next: u32,
    names: HashMap<String, u32>,
}

impl DimEnv {
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the symbol id for `name`, allocating on first use.
    pub fn sym(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.names.get(name) {
            return id;
        }
        let id = self.next;
        self.next += 1;
        self.names.insert(name.into(), id);
        id
    }

    pub fn name(&self, symbol: u32) -> Option<&str> {
        self.names
            .iter()
            .find_map(|(n, &s)| (s == symbol).then_some(n.as_str()))
    }
}

impl Shape {
    /// `[batch, seq, hidden]` with symbolic leading axes.
    pub fn batch_seq(batch: u32, seq: u32, hidden: usize, dtype: DType) -> Self {
        Self::from_dims(
            &[Dim::Dynamic(batch), Dim::Dynamic(seq), Dim::Static(hidden)],
            dtype,
        )
    }

    /// `[batch, seq]` matrix.
    pub fn batch_seq_2d(batch: u32, seq: u32, dtype: DType) -> Self {
        Self::from_dims(&[Dim::Dynamic(batch), Dim::Dynamic(seq)], dtype)
    }

    /// `[batch, seq, heads, head_dim]` attention layout.
    pub fn batch_seq_heads(
        batch: u32,
        seq: u32,
        heads: usize,
        head_dim: usize,
        dtype: DType,
    ) -> Self {
        Self::from_dims(
            &[
                Dim::Dynamic(batch),
                Dim::Dynamic(seq),
                Dim::Static(heads),
                Dim::Static(head_dim),
            ],
            dtype,
        )
    }
}

impl DimBinding {
    pub fn from_pairs(pairs: &[(u32, usize)]) -> Self {
        let mut b = Self::new();
        for &(sym, size) in pairs {
            b.set(sym, size);
        }
        b
    }

    pub fn batch_seq(batch: usize, seq: usize) -> Self {
        let mut b = Self::from_pairs(&[(sym::BATCH, batch), (sym::SEQ, seq)]);
        if batch > 1 {
            b.set(sym::ROWS, batch * seq);
        }
        b
    }

    pub fn batch_past_seq(batch: usize, past_seq: usize) -> Self {
        Self::from_pairs(&[(sym::BATCH, batch), (sym::PAST_SEQ, past_seq)])
    }
}

/// True if any node shape references a dynamic dimension.
pub fn has_dynamic_dims(graph: &Graph) -> bool {
    graph
        .nodes()
        .iter()
        .any(|n| n.shape.dims().iter().any(|d| matches!(d, Dim::Dynamic(_))))
}

/// Collect all dynamic symbols referenced anywhere in the graph.
pub fn collect_dynamic_symbols(graph: &Graph) -> Vec<u32> {
    let mut syms = BTreeSet::new();
    for node in graph.nodes() {
        for s in node.shape.dynamic_symbols() {
            syms.insert(s);
        }
    }
    syms.into_iter().collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymAttr {
    pub node: crate::NodeId,
    pub path: Vec<String>,
    pub sym: u32,
    /// The attribute is the size times this, plus `offset` (−1: a start
    /// that falls as the size grows, `1000 − seq`).
    pub scale: i64,
    pub offset: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SymDef {
    pub sym: u32,
    pub of: u32,
    /// A second base the size is the product with (`h*w`), if any.
    pub times: Option<u32>,
    pub scale: i64,
    /// `of`'s coefficient besides the product (a square's linear term).
    pub linear: i64,
    /// Added before the division by `div` (1: no division).
    pub inner: i64,
    pub div: i64,
    /// Another symbol, added after the division times `plus_scale`.
    pub plus: Option<u32>,
    pub plus_scale: i64,
    pub offset: i64,
}

impl SymDef {
    /// Its size when `of` is `size` (and `times`, if any, `other`); `None`
    /// below zero.
    pub fn size(&self, size: usize) -> Option<usize> {
        self.size_with(size, 1, 0)
    }

    /// Its size when `of` is `size`, `times` (if any) `other` and `plus`
    /// (if any) `plus`.
    fn size_with(&self, size: usize, other: usize, plus: usize) -> Option<usize> {
        let n = i128::from(self.scale) * size as i128 * other as i128
            + i128::from(self.linear) * size as i128
            + i128::from(self.inner);
        usize::try_from(
            n.div_euclid(i128::from(self.div.max(1)))
                + i128::from(self.plus_scale) * plus as i128
                + i128::from(self.offset),
        )
        .ok()
    }

    /// Its size where `size` gives each base's, if it gives them all.
    fn size_of(&self, size: impl Fn(u32) -> Option<usize>) -> Option<usize> {
        let other = self.times.map_or(Some(1), &size)?;
        let plus = self.plus.map_or(Some(0), &size)?;
        self.size_with(size(self.of)?, other, plus)
    }

    /// The base's size when this is `size` and the other base's (if any)
    /// `other`: `None` unless it divides out whole.
    fn base(&self, size: usize, other: usize) -> Option<usize> {
        if self.div != 1 || self.plus.is_some() {
            return None;
        }
        let per = i128::from(self.scale) * other as i128 + i128::from(self.linear);
        let rest = size as i128 - i128::from(self.offset);
        (per > 0 && rest >= 0 && rest % per == 0)
            .then(|| usize::try_from(rest / per).ok())
            .flatten()
    }
}

/// `bindings` with each derived symbol of `graph` whose bases it binds, and
/// each base a bound derived symbol determines, until nothing changes.
fn with_derived(graph: &Graph, bindings: &DimBinding) -> DimBinding {
    let mut b = bindings.clone();
    loop {
        let mut changed = false;
        for d in graph.sym_defs() {
            if b.get(d.sym).is_none()
                && let Some(n) = d.size_of(|s| b.get(s))
            {
                b.set(d.sym, n);
                changed = true;
                continue;
            }
            if d.plus.is_some() {
                continue;
            }
            let other = d.times.map(|t| b.get(t));
            match (b.get(d.sym), b.get(d.of), other) {
                (Some(n), None, None) => {
                    if let Some(v) = d.base(n, 1) {
                        b.set(d.of, v);
                        changed = true;
                    }
                }
                (Some(n), None, Some(Some(w))) => {
                    if let Some(v) = d.base(n, w) {
                        b.set(d.of, v);
                        changed = true;
                    }
                }
                (Some(n), Some(v), Some(None)) => {
                    if let (Some(t), Some(w)) = (d.times, d.base(n, v)) {
                        b.set(t, w);
                        changed = true;
                    }
                }
                _ => {}
            }
        }
        if !changed {
            return b;
        }
    }
}

pub fn bind_graph(graph: &Graph, bindings: &DimBinding) -> Graph {
    let bindings = &with_derived(graph, bindings);
    let mut out = Graph::new(&graph.name);
    for node in graph.nodes() {
        let bound = node.shape.bind(bindings);
        out.push_ext(
            node.op.clone(),
            node.inputs.clone(),
            bound,
            node.name.clone(),
            node.origin.clone(),
        );
    }
    out.set_outputs(graph.outputs.clone());
    out.set_sym_attrs(graph.sym_attrs().to_vec());
    out.set_vars(graph.vars().to_vec());
    out.set_sym_defs(
        graph
            .sym_defs()
            .iter()
            .filter(|d| bindings.get(d.sym).is_none())
            .copied()
            .collect(),
    );
    out
}

pub fn specialize(graph: &Graph, bindings: &DimBinding) -> Graph {
    let bindings = &with_derived(graph, bindings);
    let mut g = bind_graph(graph, bindings);
    apply_sym_attrs(&mut g, bindings);
    sync_reshape_ops(&mut g);
    sync_expand_ops(&mut g);
    sync_graph_shapes(&mut g);
    g
}

/// Write the symbolic attributes `bindings` gives a size; the rest stay.
fn apply_sym_attrs(g: &mut Graph, bindings: &DimBinding) {
    let mut left = Vec::new();
    for a in g.sym_attrs().to_vec() {
        let Some(size) = bindings.get(a.sym) else {
            left.push(a);
            continue;
        };
        #[cfg(feature = "serialize")]
        {
            let op = &g.node(a.node).op;
            match crate::value::set_op_int(
                op,
                &a.path,
                size as i128 * i128::from(a.scale) + i128::from(a.offset),
            ) {
                Ok(op) => g.node_mut(a.node).op = op,
                Err(e) => panic!("mahbot-rlx-ir: symbolic attribute of {}: {e}", a.node),
            }
        }
        #[cfg(not(feature = "serialize"))]
        panic!(
            "mahbot-rlx-ir: {} has a symbolic attribute ({}); writing it needs the `serialize` feature \
             (size {size})",
            a.node,
            a.path.join(".")
        );
    }
    g.set_sym_attrs(left);
}

/// After [`bind_graph`], sync `Op::Reshape { new_shape }` with bound node shapes.
pub fn sync_reshape_ops(graph: &mut Graph) {
    use crate::Op;
    for node in graph.nodes_mut() {
        if let Op::Reshape { new_shape } = &mut node.op {
            if node.shape.is_static() {
                *new_shape = node
                    .shape
                    .dims()
                    .iter()
                    .map(|d| d.unwrap_static() as i64)
                    .collect();
            }
        }
    }
}

pub fn sync_graph_shapes(graph: &mut Graph) {
    // Extents that actually address memory — unit axes carry no elements, so
    // they cannot be the difference between a correct and an overrunning kernel.
    fn extents(s: &Shape) -> Vec<usize> {
        s.dims()
            .iter()
            .map(|d| d.unwrap_static())
            .filter(|&v| v != 1)
            .collect()
    }
    let nodes = graph.nodes().to_vec();
    for node in &nodes {
        if let Some(shape) = crate::infer_shape::infer_output_shape(graph, node) {
            if node.shape.is_static()
                && shape.is_static()
                && extents(&node.shape) != extents(&shape)
            {
                panic!(
                    "mahbot-rlx-ir: node {:?} ({:?}) output shape mismatch: declares {} but its \
                     operands give {}. These disagree and both are static, so this is a \
                     malformed graph, not a shape that needs refining — the arena is sized \
                     from the declaration while kernels read their extents from the operands, \
                     so letting it through under- or over-writes the output slot",
                    node.id, node.op, node.shape, shape
                );
            }
            graph.node_mut(node.id).shape = shape;
        }
    }
}

/// Recompute `Op::Concat` output shapes from bound inputs (fixes mixed static+dynamic axes).
pub fn sync_concat_shapes(graph: &mut Graph) {
    use crate::Op;
    let nodes = graph.nodes().to_vec();
    let mut corrected: BTreeSet<crate::NodeId> = BTreeSet::new();
    for node in &nodes {
        let Op::Concat { axis } = &node.op else {
            continue;
        };
        let shapes: Vec<Shape> = node
            .inputs
            .iter()
            .map(|&id| graph.node(id).shape.clone())
            .collect();
        let refs: Vec<&Shape> = shapes.iter().collect();
        if let Ok(out) = crate::shape::concat_shape(&refs, *axis) {
            if graph.node(node.id).shape != out {
                corrected.insert(node.id);
            }
            graph.node_mut(node.id).shape = out;
        }
    }
    if corrected.is_empty() {
        return;
    }
    for node in &nodes {
        if !node.inputs.iter().any(|id| corrected.contains(id)) {
            continue;
        }
        if let Some(shape) = crate::infer_shape::infer_output_shape(graph, node) {
            if graph.node(node.id).shape != shape {
                corrected.insert(node.id);
            }
            graph.node_mut(node.id).shape = shape;
        } else {
            // Shape not inferable here; treat it as still-suspect so consumers
            // downstream of it are re-inferred too rather than silently kept.
            corrected.insert(node.id);
        }
    }
}

/// Clamp `Op::Narrow` start indices after bind (template may bake in max_seq placeholders).
pub fn sync_narrow_ops(graph: &mut Graph) {
    use crate::Op;
    let nodes = graph.nodes().to_vec();
    for node in &nodes {
        let Op::Narrow { axis, start, len } = &node.op else {
            continue;
        };
        let in_shape = graph.node(node.inputs[0]).shape.clone();
        if *axis >= in_shape.rank() || !in_shape.is_static() {
            continue;
        }
        let ax_len = in_shape.dims()[*axis].unwrap_static();
        if *start + *len > ax_len {
            graph.node_mut(node.id).op = Op::Narrow {
                axis: *axis,
                start: ax_len.saturating_sub(*len),
                len: *len,
            };
        }
    }
}

/// After [`bind_graph`], sync `Op::Expand { target_shape }` with bound output shapes.
pub fn sync_expand_ops(graph: &mut Graph) {
    use crate::Op;
    let nodes = graph.nodes().to_vec();
    for node in &nodes {
        let Op::Expand { .. } = &node.op else {
            continue;
        };
        if !node.shape.is_static() {
            continue;
        }
        let target: Vec<i64> = node
            .shape
            .dims()
            .iter()
            .map(|d| d.unwrap_static() as i64)
            .collect();
        graph.node_mut(node.id).op = Op::Expand {
            target_shape: target,
        };
    }
}

pub fn infer_bindings_from_inputs(
    graph: &Graph,
    inputs: &[(&str, usize)],
) -> Result<DimBinding, String> {
    let by_name: HashMap<&str, usize> = inputs.iter().copied().collect();
    let mut binding = DimBinding::new();
    for node in graph.nodes() {
        let Op::Input { name } = &node.op else {
            continue;
        };
        let Some(&n_elems) = by_name.get(name.as_str()) else {
            continue;
        };
        let mut static_prod: usize = 1;
        let mut dynamic_sym: Option<u32> = None;
        for d in node.shape.dims() {
            match d {
                Dim::Static(n) => static_prod *= *n,
                Dim::Dynamic(sym) => {
                    if dynamic_sym.is_some() {
                        return Err(format!(
                            "Input '{name}' has multiple dynamic dims; \
                             pass an explicit DimBinding"
                        ));
                    }
                    dynamic_sym = Some(*sym);
                }
            }
        }
        let Some(sym) = dynamic_sym else {
            continue;
        };
        if static_prod == 0 {
            return Err(format!("Input '{name}': static dim product is zero"));
        }
        if n_elems % static_prod != 0 {
            return Err(format!(
                "Input '{name}': len {n_elems} not divisible by static product {static_prod}"
            ));
        }
        let size = n_elems / static_prod;
        if let Some(prev) = binding.get(sym) {
            if prev != size {
                return Err(format!(
                    "symbol {sym} bound to {prev} and {size} from different inputs"
                ));
            }
        } else {
            binding.set(sym, size);
        }
    }
    complete_im2col_row_bindings(graph, &mut binding);
    Ok(binding)
}

/// When `sym::BATCH` is bound on NCHW inputs feeding `Op::Im2Col`, derive
/// `sym::ROWS = batch · H_out · W_out` for im2col/matmul reshape consumers.
pub fn complete_im2col_row_bindings(graph: &Graph, binding: &mut DimBinding) {
    let Some(batch) = binding.get(sym::BATCH) else {
        return;
    };
    if binding.get(sym::ROWS).is_some() {
        return;
    }
    for node in graph.nodes() {
        let Op::Im2Col {
            kernel_size,
            stride,
            padding,
            dilation,
        } = &node.op
        else {
            continue;
        };
        let x_shape = &graph.node(node.inputs[0]).shape;
        if x_shape.rank() != 4 {
            continue;
        }
        if !x_shape.dim(2).is_static() || !x_shape.dim(3).is_static() {
            continue;
        }
        let h = x_shape.dim(2).unwrap_static();
        let w = x_shape.dim(3).unwrap_static();
        let kh = kernel_size.first().copied().unwrap_or(1);
        let kw = kernel_size.get(1).copied().unwrap_or(1);
        let sh = stride.first().copied().unwrap_or(1);
        let sw = stride.get(1).copied().unwrap_or(1);
        let ph = padding.first().copied().unwrap_or(0);
        let pw = padding.get(1).copied().unwrap_or(0);
        let dh = dilation.first().copied().unwrap_or(1);
        let dw = dilation.get(1).copied().unwrap_or(1);
        let h_out = crate::shape::conv2d_spatial_output(h, kh, sh, ph, dh);
        let w_out = crate::shape::conv2d_spatial_output(w, kw, sw, pw, dw);
        binding.set(sym::ROWS, batch * h_out * w_out);
        return;
    }
}

/// Infer bindings from f32 slice lengths (convenience for tests/runtime).
pub fn infer_bindings_from_f32_inputs(
    graph: &Graph,
    inputs: &[(&str, &[f32])],
) -> Result<DimBinding, String> {
    infer_bindings_from_inputs(
        graph,
        &inputs
            .iter()
            .map(|(n, d)| (*n, d.len()))
            .collect::<Vec<_>>(),
    )
}

pub fn same_binding(a: &DimBinding, b: &DimBinding) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().all(|(sym, size)| b.get(sym) == Some(size))
}
