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

    /// The same definition, whatever its own symbol's number.
    fn same(&self, other: &SymDef) -> bool {
        SymDef { sym: 0, ..*self } == SymDef { sym: 0, ..*other }
    }

    /// `of`'s size (and `times`'s) as `scale`, `linear` and `offset` give it.
    fn line(of: u32, times: Option<u32>, scale: i64, linear: i64, offset: i64) -> Self {
        SymDef {
            sym: 0,
            of,
            times,
            scale,
            linear,
            inner: 0,
            div: 1,
            plus: None,
            plus_scale: 0,
            offset,
        }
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

pub fn generalize(a: &Graph, b: &Graph, sizes: &[(u32, usize, usize)]) -> Result<Graph, String> {
    generalize_with(a, b, sizes, None)
}

pub fn generalize_with(
    a: &Graph,
    b: &Graph,
    sizes: &[(u32, usize, usize)],
    max_offset: Option<i64>,
) -> Result<Graph, String> {
    generalize_from(a, b, &[], sizes, max_offset)
}

pub fn generalize_checked(
    a: &Graph,
    b: &Graph,
    c: &Graph,
    sizes: &[(u32, usize, usize, usize)],
    max_offset: Option<i64>,
) -> Result<Graph, String> {
    let sizes: Vec<(u32, Vec<usize>)> = sizes
        .iter()
        .map(|&(s, x, y, z)| (s, vec![x, y, z]))
        .collect();
    generalize_many(&[a, b, c], &sizes, max_offset)
}

pub fn generalize_many(
    graphs: &[&Graph],
    sizes: &[(u32, Vec<usize>)],
    max_offset: Option<i64>,
) -> Result<Graph, String> {
    if graphs.len() < 3 || sizes.iter().any(|(_, v)| v.len() != graphs.len()) {
        return Err(
            "generalize_many takes three graphs or more, and each symbol's size in each".into(),
        );
    }
    for (i, (sa, va)) in sizes.iter().enumerate() {
        for (sb, vb) in &sizes[i + 1..] {
            let d = |v: &[usize]| {
                v.iter()
                    .map(|x| *x as i128 - v[0] as i128)
                    .collect::<Vec<_>>()
            };
            let (da, db) = (d(va), d(vb));
            let proportional =
                (1..da.len()).all(|j| (1..db.len()).all(|k| da[j] * db[k] == da[k] * db[j]));
            if proportional {
                return Err(format!(
                    "symbols {sa} and {sb} step in proportion across the sizes ({va:?} and \
                     {vb:?}): choose sizes that do not"
                ));
            }
        }
    }
    for g in &graphs[2..] {
        if g.len() != graphs[0].len() {
            return Err(format!(
                "the graphs differ in size ({} vs {} nodes): the builder's structure depends on \
                 the size",
                graphs[0].len(),
                g.len()
            ));
        }
    }
    let two: Vec<(u32, usize, usize)> = sizes.iter().map(|(s, v)| (*s, v[0], v[1])).collect();
    let extras: Vec<(&Graph, Vec<(u32, usize)>)> = (2..graphs.len())
        .map(|k| (graphs[k], sizes.iter().map(|(s, v)| (*s, v[k])).collect()))
        .collect();
    generalize_from(graphs[0], graphs[1], &extras, &two, max_offset)
}

fn generalize_from(
    a: &Graph,
    b: &Graph,
    extras: &[(&Graph, Vec<(u32, usize)>)],
    sizes: &[(u32, usize, usize)],
    max_offset: Option<i64>,
) -> Result<Graph, String> {
    if a.len() != b.len() {
        return Err(format!(
            "the two graphs differ in size ({} vs {} nodes): the builder's structure depends on \
             the size",
            a.len(),
            b.len()
        ));
    }
    if a.outputs != b.outputs {
        return Err("the two graphs have different outputs".into());
    }
    let mut out = Graph::new(&a.name);
    let mut sym_attrs = Vec::new();
    // Derived symbols take numbers past every symbol either graph uses.
    let mut defs: Vec<SymDef> = Vec::new();
    let mut next_sym = a
        .nodes()
        .iter()
        .chain(b.nodes())
        .flat_map(|n| n.shape.dims().iter())
        .filter_map(|d| match d {
            Dim::Dynamic(s) => Some(*s + 1),
            Dim::Static(_) => None,
        })
        .chain(sizes.iter().map(|(s, _, _)| s + 1))
        .max()
        .unwrap_or(0);
    for (na, nb) in a.nodes().iter().zip(b.nodes()) {
        let what = || format!("node {} ({})", na.id, na.op);
        if na.inputs != nb.inputs {
            return Err(format!("{}: different inputs in the two graphs", what()));
        }
        let (sa, sb) = (&na.shape, &nb.shape);
        if sa.dtype() != sb.dtype() || sa.rank() != sb.rank() {
            return Err(format!("{}: {sa} in one graph, {sb} in the other", what()));
        }
        let mut dims = Vec::with_capacity(sa.rank());
        // This dim at each further size (all of them, or none).
        let at_c = |i: usize| -> Option<Vec<usize>> {
            if extras.is_empty() {
                return None;
            }
            extras
                .iter()
                .map(
                    |(c, _)| match c.nodes()[na.id.0 as usize].shape.dims().get(i) {
                        Some(Dim::Static(z)) => Some(*z),
                        _ => None,
                    },
                )
                .collect()
        };
        let size_in = |k: usize, sym: u32| extras[k].1.iter().find(|t| t.0 == sym).map(|t| t.1);
        let fits_c = |i: usize, d: &SymDef| match at_c(i) {
            None => true,
            Some(zs) => zs
                .iter()
                .enumerate()
                .all(|(k, z)| d.size_of(|s| size_in(k, s)) == Some(*z)),
        };
        for (i, (da, db)) in sa.dims().iter().zip(sb.dims()).enumerate() {
            dims.push(match (da, db) {
                // The same at two sizes and at the third: fixed. (A
                // quotient can be the same at two: `⌈37/16⌉ = ⌈46/16⌉`.)
                (x, y)
                    if x == y
                        && at_c(i).is_none_or(|zs| zs.iter().all(|z| *x == Dim::Static(*z))) =>
                {
                    *x
                }
                (Dim::Static(x), Dim::Static(y)) => {
                    let direct = sizes.iter().find(|(sym, s_a, s_b)| {
                        s_a == x && s_b == y && fits_c(i, &SymDef::line(*sym, None, 1, 0, 0))
                    });
                    let fit = derived(*x, *y, sizes, max_offset)
                        .into_iter()
                        .find(|f| fits_c(i, f))
                        .or_else(|| {
                            // Through a third size, a quotient: an STFT's
                            // frames, a strided conv's.
                            let zs = at_c(i)?;
                            divided(*x, *y, &zs, sizes, &size_in)
                        });
                    match (direct, fit) {
                        (Some((sym, _, _)), _) => Dim::Dynamic(*sym),
                        (None, Some(f)) => {
                            let def = match defs.iter().find(|d| d.same(&f)) {
                                Some(d) => *d,
                                None => {
                                    let d = SymDef { sym: next_sym, ..f };
                                    next_sym += 1;
                                    defs.push(d);
                                    d
                                }
                            };
                            Dim::Dynamic(def.sym)
                        }
                        (None, None) => {
                            return Err(format!(
                                "{}: dim {i} is {x} at one size and {y} at the other, which is no \
                                 symbol's size ({sa} vs {sb})",
                                what()
                            ));
                        }
                    }
                }
                _ => return Err(format!("{}: dim {i} differs ({sa} vs {sb})", what())),
            });
        }
        let shape = Shape::from_dims(&dims, sa.dtype());
        let attrs_follow_shape = matches!(
            (&na.op, &nb.op),
            (Op::Reshape { .. }, Op::Reshape { .. }) | (Op::Expand { .. }, Op::Expand { .. })
        );
        // The op at every size: the two, then the further ones.
        let mut ops = vec![&na.op, &nb.op];
        ops.extend(extras.iter().map(|(c, _)| &c.nodes()[na.id.0 as usize].op));
        if ops[1..].iter().any(|op| *op != &na.op) {
            let base = |sym: u32, k: usize| match k {
                0 | 1 => sizes.iter().find(|t| t.0 == sym).map(|t| [t.1, t.2][k]),
                k => size_in(k - 2, sym),
            };
            let bases: Vec<(u32, Vec<usize>)> = sizes
                .iter()
                .filter_map(|&(sym, _, _)| {
                    Some((
                        sym,
                        (0..ops.len())
                            .map(|k| base(sym, k))
                            .collect::<Option<_>>()?,
                    ))
                })
                .collect();
            let found = attr_symbols(na.id, &ops, &bases).or_else(|e| {
                let more: Vec<(u32, Vec<usize>)> = bases
                    .iter()
                    .cloned()
                    .chain(defs.iter().filter_map(|d| {
                        let at: Option<Vec<usize>> =
                            (0..ops.len()).map(|k| d.size_of(|s| base(s, k))).collect();
                        Some((d.sym, at?))
                    }))
                    .collect();
                if more.len() == bases.len() {
                    return Err(e);
                }
                attr_symbols(na.id, &ops, &more)
            });
            match found {
                Ok(attrs) => sym_attrs.extend(attrs),
                Err(_) if attrs_follow_shape => {}
                Err(e) => {
                    let other = ops[1..]
                        .iter()
                        .find(|op| **op != &na.op)
                        .expect("one differs");
                    return Err(format!(
                        "{}: the op differs between the sizes ({} vs {other}): {e}",
                        what(),
                        na.op,
                    ));
                }
            }
        }
        out.push_ext(
            na.op.clone(),
            na.inputs.clone(),
            shape,
            na.name.clone(),
            na.origin.clone(),
        );
    }
    out.set_outputs(a.outputs.clone());
    out.set_sym_attrs(sym_attrs);
    out.set_sym_defs(defs);
    Ok(out)
}

fn derived(
    x: usize,
    y: usize,
    sizes: &[(u32, usize, usize)],
    max_offset: Option<i64>,
) -> Vec<SymDef> {
    let limit = |scale: i128| max_offset.map_or(scale, |m| scale.max(i128::from(m)));
    let fit = |sa: usize, sb: usize| -> Option<(i64, i64)> {
        let (dx, ds) = (y as i128 - x as i128, sb as i128 - sa as i128);
        if ds == 0 || dx % ds != 0 {
            return None;
        }
        let scale = dx / ds;
        let offset = x as i128 - scale * sa as i128;
        (scale >= 1 && offset.abs() <= limit(scale))
            .then(|| Some((i64::try_from(scale).ok()?, i64::try_from(offset).ok()?)))
            .flatten()
    };
    // `scale·s² + linear·s + offset` through the two sizes of `s`, for
    // each scale up to what the change allows: (scale, linear, offset).
    let squares = |sa: usize, sb: usize| -> Vec<(i64, i64, i64)> {
        let (sa, sb) = (sa as i128, sb as i128);
        let (dx, ds, d2) = (y as i128 - x as i128, sb - sa, sb * sb - sa * sa);
        if ds == 0 {
            return Vec::new();
        }
        (1..=(dx / d2 + 2).clamp(1, 1 << 12))
            .filter_map(|scale| {
                let rest = dx - scale * d2;
                if rest % ds != 0 {
                    return None;
                }
                let linear = rest / ds;
                let offset = x as i128 - scale * sa * sa - linear * sa;
                (offset.abs() <= limit(scale) && linear.abs() <= limit(scale))
                    .then(|| {
                        Some((
                            i64::try_from(scale).ok()?,
                            i64::try_from(linear).ok()?,
                            i64::try_from(offset).ok()?,
                        ))
                    })
                    .flatten()
            })
            .collect()
    };
    let lines = sizes
        .iter()
        .filter_map(|&(sym, sa, sb)| fit(sa, sb).map(|(s, o)| (sym, None, s, 0, o)));
    let products = sizes.iter().enumerate().flat_map(|(i, &(p, pa, pb))| {
        sizes[i + 1..].iter().filter_map(move |&(q, qa, qb)| {
            (p != q)
                .then(|| fit(pa * qa, pb * qb).map(|(s, o)| (p, Some(q), s, 0, o)))
                .flatten()
        })
    });
    let squares = sizes.iter().flat_map(|&(p, pa, pb)| {
        squares(pa, pb)
            .into_iter()
            .map(move |(s, l, o)| (p, Some(p), s, l, o))
    });
    let mut fits: Vec<_> = lines.chain(products).chain(squares).collect();
    fits.sort_by_key(|(_, _, _, l, o)| l.unsigned_abs() + o.unsigned_abs());
    fits.into_iter()
        .map(|(of, times, scale, linear, offset)| SymDef::line(of, times, scale, linear, offset))
        .collect()
}

fn divided(
    x: usize,
    y: usize,
    zs: &[usize],
    sizes: &[(u32, usize, usize)],
    size_in: &dyn Fn(usize, u32) -> Option<usize>,
) -> Option<SymDef> {
    // Each symbol's size at every point: the two, then the further ones.
    let syms: Vec<(u32, Vec<i128>)> = sizes
        .iter()
        .filter_map(|&(sym, sa, sb)| {
            let mut n = vec![sa as i128, sb as i128];
            for k in 0..zs.len() {
                n.push(size_in(k, sym)? as i128);
            }
            Some((sym, n))
        })
        .collect();
    let mut v = vec![x as i128, y as i128];
    v.extend(zs.iter().map(|z| *z as i128));
    let pts = v.len();
    // Another symbol `m` times plus, or minus, or none.
    let pluses = |m: i128| {
        let mut p: Vec<Option<(u32, &[i128], i128)>> = vec![None];
        for (q, n) in &syms {
            p.push(Some((*q, n.as_slice(), m)));
            p.push(Some((*q, n.as_slice(), -m)));
        }
        p
    };
    let fits = |plus: &Option<(u32, &[i128], i128)>, m: i128| {
        let mut all = Vec::new();
        for div in 1..=4096i128 {
            for (sym, n) in &syms {
                for sign in [m, -m] {
                    if (div == 1 && plus.is_none()) || plus.is_some_and(|(q, ..)| q == *sym) {
                        continue; // a line is `derived`'s
                    }
                    // What is left once the other symbol is taken off.
                    let rest: Vec<i128> = (0..pts)
                        .map(|i| v[i] - plus.map_or(0, |(_, m, b)| b * m[i]))
                        .collect();
                    // Each step's growth is its size's over `div`, give or take one.
                    let close = (1..pts).all(|i| {
                        let (dn, dv) = (sign * (n[i] - n[0]), rest[i] - rest[0]);
                        (dv * div - dn).abs() <= div
                    });
                    if !close || (div > 1 && n.iter().all(|k| k % div == n[0] % div)) {
                        continue;
                    }
                    all.extend((0..div).filter_map(|inner| {
                        let off = |i: usize| rest[i] - (sign * n[i] + inner).div_euclid(div);
                        let o = off(0);
                        (1..pts).all(|i| off(i) == o).then(|| SymDef {
                            inner: inner as i64,
                            div: div as i64,
                            plus: plus.map(|(q, ..)| q),
                            plus_scale: plus.map_or(0, |(_, _, b)| b as i64),
                            ..SymDef::line(*sym, None, sign as i64, 0, o as i64)
                        })
                    }));
                }
            }
        }
        all.into_iter().min_by_key(|d| {
            (
                d.offset.unsigned_abs(),
                !(d.div as u64).is_power_of_two(),
                d.div,
                d.inner.unsigned_abs(),
            )
        })
    };
    let at = |m: i128, b: i128| {
        fits(&None, m).or_else(|| {
            pluses(b)[1..]
                .iter()
                .filter_map(|p| fits(p, m))
                .min_by_key(|d| (d.offset.unsigned_abs(), d.div))
        })
    };
    at(1, 1)
        .or_else(|| at(2, 2))
        .or_else(|| at(2, 1))
        .or_else(|| at(1, 2))
}

#[cfg(feature = "serialize")]
fn attr_symbols(
    node: crate::NodeId,
    ops: &[&Op],
    sizes: &[(u32, Vec<usize>)],
) -> Result<Vec<SymAttr>, String> {
    // Every attribute that differs anywhere, with its value at each size.
    let mut paths: Vec<(Vec<String>, Vec<i128>)> = Vec::new();
    for (k, op) in ops.iter().enumerate().skip(1) {
        let diffs = crate::value::op_int_diffs(ops[0], op)
            .ok_or("it differs in more than integer attributes, so it is not symbolic")?;
        for (path, x, y) in diffs {
            let i = match paths.iter().position(|(p, _)| *p == path) {
                Some(i) => i,
                None => {
                    paths.push((path, vec![x; ops.len()]));
                    paths.len() - 1
                }
            };
            paths[i].1[k] = y;
        }
    }
    paths
        .into_iter()
        .map(|(path, v)| {
            let fits = |sym_v: &[usize], scale: i128| {
                let off = v[0] - scale * sym_v[0] as i128;
                (1..v.len())
                    .all(|k| v[k] - scale * sym_v[k] as i128 == off)
                    .then_some(off)
            };
            let offsets = sizes
                .iter()
                .filter_map(|(sym, sv)| fits(sv, 1).map(|off| (*sym, 1, off)));
            // Else a whole multiple of a size (`2·seq`, `1000 − seq`).
            let lines = sizes.iter().filter_map(|(sym, sv)| {
                let k = (1..v.len()).find(|&k| sv[k] != sv[0])?;
                let (dv, ds) = (v[k] - v[0], sv[k] as i128 - sv[0] as i128);
                (dv != 0 && dv % ds == 0).then(|| {
                    let scale = dv / ds;
                    fits(sv, scale).map(|off| (*sym, scale, off))
                })?
            });
            let (sym, scale, off) = offsets
                .min_by_key(|(_, _, off)| off.unsigned_abs())
                .or_else(|| lines.min_by_key(|(_, s, off)| (s.unsigned_abs(), off.unsigned_abs())))
                .ok_or_else(|| {
                    format!(
                        "attribute {} is {v:?} at the sizes, which is no symbol's size times a \
                         whole number plus a constant",
                        path.join(".")
                    )
                })?;
            Ok(SymAttr {
                node,
                path,
                sym,
                scale: scale as i64,
                offset: off as i64,
            })
        })
        .collect()
}

#[cfg(not(feature = "serialize"))]
fn attr_symbols(
    _node: crate::NodeId,
    _ops: &[&Op],
    _sizes: &[(u32, Vec<usize>)],
) -> Result<Vec<SymAttr>, String> {
    Err("its attributes depend on the size; finding which needs the `serialize` feature".into())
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

#[cfg(test)]
mod tests {
    use super::*;

    fn affine_at(seq: usize) -> Graph {
        let f = |d: &[usize]| Shape::new(d, DType::F32);
        let mut g = Graph::new("affine");
        let x = g.input("x", f(&[1, seq, 4]));
        let w = g.param("w", f(&[4, 3]));
        let flat = g.reshape(x, vec![seq as i64, 4], f(&[seq, 4]));
        let y = g.matmul(flat, w, f(&[seq, 3]));
        let y = g.reshape(y, vec![1, seq as i64, 3], f(&[1, seq, 3]));
        let wide = g.add_node(
            Op::Expand {
                target_shape: vec![2, seq as i64, 3],
            },
            vec![y],
            f(&[2, seq, 3]),
        );
        g.set_outputs(vec![wide]);
        g
    }

    #[test]
    fn two_sizes_generalize_to_one_graph_that_specializes_to_any() {
        let g = generalize(&affine_at(37), &affine_at(53), &[(0, 37, 53)]).unwrap();
        assert!(g.has_dynamic_dims());
        assert_eq!(g.node(g.outputs[0]).shape.dims()[1], Dim::Dynamic(0));
        let mut b = DimBinding::new();
        b.set(0, 10);
        assert_eq!(
            format!("{}", specialize(&g, &b)),
            format!("{}", affine_at(10))
        );
    }

    #[test]
    fn a_dim_of_a_symbol_twice_and_another_is_derived() {
        let at = |s: usize, p: usize, l: usize| {
            let mut g = Graph::new("flow");
            let tok = g.input("token", Shape::new(&[s - p], DType::F32));
            let prompt = g.input("prompt", Shape::new(&[p], DType::F32));
            let feat = g.input("feat", Shape::new(&[l], DType::F32));
            let rel = g.input("rel", Shape::new(&[2 * s - 1], DType::F32));
            let pad = g.input("pad", Shape::new(&[2 * s - l], DType::F32));
            g.set_outputs(vec![tok, prompt, feat, rel, pad]);
            g
        };
        let builds = [(9, 4, 8), (17, 9, 19), (11, 5, 9), (18, 7, 15)];
        let graphs: Vec<Graph> = builds.iter().map(|&(s, p, l)| at(s, p, l)).collect();
        let refs: Vec<&Graph> = graphs.iter().collect();
        let sizes = [
            (0, builds.iter().map(|b| b.0).collect()),
            (1, builds.iter().map(|b| b.1).collect()),
            (2, builds.iter().map(|b| b.2).collect()),
        ];
        let g = generalize_many(&refs, &sizes, Some(1 << 16)).unwrap();
        let mut b = DimBinding::new();
        b.set(0, 63);
        b.set(1, 23);
        b.set(2, 47);
        assert_eq!(
            format!("{}", specialize(&g, &b)),
            format!("{}", at(63, 23, 47))
        );
    }

    #[test]
    fn a_size_dependent_attribute_or_dim_is_named_not_guessed() {
        let table_at = |seq: usize| {
            let mut g = Graph::new("table");
            let c = g.add_node(
                Op::Constant {
                    data: vec![0u8; seq * 4],
                },
                vec![],
                Shape::new(&[seq], DType::F32),
            );
            g.set_outputs(vec![c]);
            g
        };
        let e = generalize(&table_at(37), &table_at(53), &[(0, 37, 53)]).unwrap_err();
        assert!(e.contains("node %0") && e.contains("op differs"), "{e}");
        let g = generalize(&affine_at(37), &affine_at(53), &[(0, 36, 52)]).unwrap();
        assert_eq!(
            g.sym_defs(),
            [SymDef {
                sym: 1,
                of: 0,
                times: None,
                scale: 1,
                linear: 0,
                inner: 0,
                div: 1,
                plus: None,
                plus_scale: 0,
                offset: 1
            }]
        );
        let mut b = DimBinding::new();
        b.set(0, 9);
        assert_eq!(
            format!("{}", specialize(&g, &b)),
            format!("{}", affine_at(10))
        );
    }
}
