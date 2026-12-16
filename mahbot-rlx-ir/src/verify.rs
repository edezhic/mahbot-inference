// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Graph verification — catches IR bugs early.

use crate::capability::OpCaps;
use crate::graph::{Graph, Node, NodeId};
use crate::infer_shape;
use crate::op::Op;

/// Error found during graph verification.
#[derive(Debug)]
pub struct VerifyError {
    pub node: Option<NodeId>,
    pub message: String,
}

impl core::fmt::Display for VerifyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self.node {
            Some(id) => write!(f, "at {id}: {}", self.message),
            None => write!(f, "{}", self.message),
        }
    }
}

/// Verify structural integrity of a graph. Returns all errors found.
pub fn verify(graph: &Graph) -> Vec<VerifyError> {
    let mut errors = Vec::new();
    let num_nodes = graph.len();

    for node in graph.nodes() {
        // Check that all input references are valid and precede this node (DAG property).
        for &input in &node.inputs {
            if input.0 as usize >= num_nodes {
                errors.push(VerifyError {
                    node: Some(node.id),
                    message: format!(
                        "input {input} references non-existent node (graph has {num_nodes} nodes)"
                    ),
                });
            } else if input.0 >= node.id.0 {
                errors.push(VerifyError {
                    node: Some(node.id),
                    message: format!(
                        "input {input} is not before {}: graph is not a DAG",
                        node.id
                    ),
                });
            }
        }

        let arity = node.op.arity();
        if !arity.is_unconstrained() && !arity.accepts(node.inputs.len()) {
            errors.push(VerifyError {
                node: Some(node.id),
                message: format!(
                    "{} expects {} inputs, got {}",
                    node.op,
                    arity,
                    node.inputs.len()
                ),
            });
        }

        // Op-local invariants, reported at the node that violates them.
        errors.extend(verify_op(graph, node));

        for (i, body) in node.op.subgraphs().iter().enumerate() {
            for err in verify_all(body) {
                errors.push(VerifyError {
                    node: Some(node.id),
                    message: format!("in {:?} body #{i}: {err}", node.op.kind()),
                });
            }
        }
    }

    // Check outputs reference valid nodes.
    for &out in &graph.outputs {
        if out.0 as usize >= num_nodes {
            errors.push(VerifyError {
                node: None,
                message: format!("output {out} references non-existent node"),
            });
        }
    }

    errors.extend(verify_unique_leaf_names(graph));

    errors
}

pub fn verify_unique_leaf_names(graph: &Graph) -> Vec<VerifyError> {
    let mut errors = Vec::new();
    let mut seen: std::collections::HashMap<&str, NodeId> = std::collections::HashMap::new();
    for node in graph.nodes() {
        let (kind, name) = match &node.op {
            Op::Param { name } => ("Param", name),
            Op::Input { name } => ("Input", name),
            _ => continue,
        };
        match seen.get(name.as_str()) {
            Some(&first) => errors.push(VerifyError {
                node: Some(node.id),
                message: format!(
                    "duplicate {kind} name {name:?}: also declared at {first}. \
                     Binding is by name and reaches only one node, so this one \
                     would silently read zeros"
                ),
            }),
            None => {
                seen.insert(name.as_str(), node.id);
            }
        }
    }
    errors
}

/// Op-local invariants for one node.
pub fn verify_op(graph: &Graph, node: &Node) -> Vec<VerifyError> {
    let mut errors = Vec::new();
    let mut err = |message: String| {
        errors.push(VerifyError {
            node: Some(node.id),
            message,
        })
    };

    // Generic, driven by the capability table so a newly-classified op is
    // covered without editing this function.
    if node.op.is_leaf() && !node.inputs.is_empty() {
        err(format!(
            "{} is a graph leaf but has {} operand(s)",
            node.op,
            node.inputs.len()
        ));
    }
    if node.op.kind().has(OpCaps::NESTED_BODY) {
        for (i, body) in node.op.subgraphs().iter().enumerate() {
            if body.outputs.is_empty() {
                err(format!("{} body #{i} declares no outputs", node.op));
            }
        }
    }

    // Ops whose attributes and body signature must agree. These are the
    // configurations that are cheap to state and expensive to debug later.
    match &node.op {
        Op::Scan {
            body,
            num_bcast,
            num_xs,
            ..
        } => {
            let expected_outer = 1 + *num_bcast as usize + *num_xs as usize;
            if node.inputs.len() != expected_outer {
                err(format!(
                    "Scan takes 1 carry + {num_bcast} broadcast + {num_xs} per-step inputs \
                     = {expected_outer}, got {}",
                    node.inputs.len()
                ));
            }
            let body_inputs = body
                .nodes()
                .iter()
                .filter(|n| matches!(n.op, Op::Input { .. }))
                .count();
            if body_inputs != expected_outer {
                err(format!(
                    "Scan body must declare {expected_outer} Op::Inputs \
                     (carry + {num_bcast} broadcast + {num_xs} per-step), got {body_inputs}"
                ));
            }
            if body.outputs.len() != 1 {
                err(format!(
                    "Scan body must produce exactly one output (the next carry), got {}",
                    body.outputs.len()
                ));
            }
        }
        Op::If {
            then_branch,
            else_branch,
        } => {
            if then_branch.outputs.len() != else_branch.outputs.len() {
                err(format!(
                    "If branches disagree on output count: then={} else={}",
                    then_branch.outputs.len(),
                    else_branch.outputs.len()
                ));
            }
            if node.inputs.is_empty() {
                err("If takes a predicate as its first operand, got none".to_string());
            }
        }
        Op::While { cond, body, .. } => {
            if cond.outputs.len() != 1 {
                err(format!(
                    "While cond must produce exactly one Bool output, got {}",
                    cond.outputs.len()
                ));
            }
            if body.outputs.len() != node.inputs.len() {
                err(format!(
                    "While body must produce one value per loop-carried input \
                     ({} expected), got {}",
                    node.inputs.len(),
                    body.outputs.len()
                ));
            }
        }
        Op::CustomFn {
            fwd_body,
            num_inputs,
            ..
        } => {
            if node.inputs.len() != *num_inputs as usize {
                err(format!(
                    "CustomFn declares num_inputs={num_inputs} but has {} operand(s)",
                    node.inputs.len()
                ));
            }
            if fwd_body.outputs.len() != 1 {
                err(format!(
                    "CustomFn fwd_body must produce exactly one output, got {}",
                    fwd_body.outputs.len()
                ));
            }
        }
        Op::ElementwiseRegion { .. } | Op::BatchElementwiseRegion { .. } => {
            for reason in crate::region_encode::region_modulus_refusals(graph, node) {
                err(reason);
            }
        }
        Op::Rope {
            head_dim, n_rot, ..
        } => {
            if *head_dim == 0 {
                err("Rope head_dim must be non-zero".to_string());
            } else {
                if n_rot > head_dim {
                    err(format!(
                        "Rope n_rot ({n_rot}) exceeds head_dim ({head_dim}): \
                         only the first n_rot lanes of each head rotate"
                    ));
                }
                if head_dim % 2 != 0 {
                    err(format!("Rope head_dim ({head_dim}) must be even"));
                }
                if n_rot % 2 != 0 {
                    err(format!("Rope n_rot ({n_rot}) must be even"));
                }
                if let Some(&x) = node.inputs.first()
                    && let Some(last) = static_last_dim(graph, x)
                    && last % head_dim != 0
                {
                    err(format!(
                        "Rope input last dim ({last}) is not a multiple of head_dim ({head_dim})"
                    ));
                }
            }
        }
        Op::LayerNorm { .. } | Op::RmsNorm { .. } if node.inputs.len() == 3 => {
            let x = node.inputs[0];
            if let Some(feat) = static_last_dim(graph, x) {
                for (label, operand) in [("gamma", node.inputs[1]), ("beta", node.inputs[2])] {
                    let Some(rank) = static_rank(graph, operand) else {
                        continue;
                    };
                    if rank != 1 {
                        match static_num_elements(graph, operand) {
                            Some(n) if n == feat => {}
                            Some(n) => err(format!(
                                "{} {label} must be rank-1 [C] (or collapse to it): got rank {rank} \
                                 with {n} elements, expected {feat}",
                                node.op
                            )),
                            None => {}
                        }
                        continue;
                    }
                    if let Some(width) = static_last_dim(graph, operand)
                        && width != feat
                    {
                        err(format!(
                            "{} {label} width ({width}) does not match the normalised axis ({feat})",
                            node.op
                        ));
                    }
                }
            }
        }
        Op::Attention {
            num_heads,
            head_dim,
            v_head_dim,
            kv_pack,
            ..
        } if !node.inputs.is_empty() => {
            if *num_heads == 0 || *head_dim == 0 {
                err("Attention num_heads and head_dim must be non-zero".to_string());
            } else if let Some(last) = static_last_dim(graph, node.inputs[0])
                && last != num_heads * head_dim
                && last != *head_dim
            {
                err(format!(
                    "Attention Q last dim ({last}) matches neither the packed layout \
                     (num_heads * head_dim = {}) nor the per-head layout (head_dim = {head_dim})",
                    num_heads * head_dim
                ));
            }
            if let Some(pack) = kv_pack {
                // The value plane is packed in the key's head width, so an asymmetric head is not
                // something a packed pair can hold.
                if let Some(vd) = v_head_dim
                    && *vd != *head_dim
                {
                    err(format!(
                        "Attention packs its planes in {head_dim}-wide heads and cannot hold a \
                         {vd}-wide value"
                    ));
                }
                // A block straddles a head if it does not divide the head width, and a plane's row
                // is whole blocks of whole heads: both key and value are one form.
                if let Some(message) = pack.geometry_error() {
                    err(format!("Attention {message}"));
                } else if pack.head_dim != *head_dim {
                    err(format!(
                        "Attention packs its planes in {}-element blocks of {}-wide heads, and its \
                         own head width is {head_dim}",
                        pack.block, pack.head_dim
                    ));
                } else if !(*num_heads).is_multiple_of(pack.kv_heads) {
                    err(format!(
                        "Attention has {num_heads} query heads, which do not group the pack's {} \
                         KV heads",
                        pack.kv_heads
                    ));
                }
                // A packed step is row-major: the query's rank-4 layout is read as the backends read
                // it — its extents, and where they are coincident what the graph declares — and a
                // heads-first query is a layout the packed byte strides cannot state.
                let q_id = node.inputs[0];
                if (q_id.0 as usize) < graph.len() && graph.shape(q_id).rank() == 4 {
                    match crate::rank4_layout(graph, q_id, *num_heads, *head_dim) {
                        Ok(crate::Rank4Layout::RowsFirst) => {}
                        Ok(crate::Rank4Layout::HeadsFirst) => err(
                            "Attention reads a packed plane with a heads-first query, and a packed \
                             step is row-major"
                                .to_string(),
                        ),
                        Err(crate::Rank4Undecided::Undeclared) => err(
                            "Attention reads a packed plane with coincident query extents and no \
                             declared layout to read them in"
                                .to_string(),
                        ),
                        Err(crate::Rank4Undecided::NonStatic) => err(
                            "Attention reads a packed plane whose query layout reads a dim that is \
                             not static"
                                .to_string(),
                        ),
                    }
                }
            }
            // A pack means codes and codes mean a pack: a route that read one plane as the other
            // would walk four times its slot. Inputs 1 and 2 are the planes; an arity or dangling
            // input is reported elsewhere and must not be indexed here.
            let pack_geometry_ok = kv_pack.is_some_and(|pack| pack.geometry_error().is_none());
            if node.inputs.len() >= 3 {
                for &side in &node.inputs[1..3] {
                    if (side.0 as usize) >= graph.len() {
                        continue;
                    }
                    let shape = graph.shape(side);
                    let codes = shape.dtype() == crate::DType::U8;
                    if codes != kv_pack.is_some() {
                        err(format!(
                            "Attention reads a {:?} plane with {} pack",
                            shape.dtype(),
                            if codes { "no" } else { "a" }
                        ));
                    }
                    if let Some(pack) = kv_pack
                        && pack_geometry_ok
                    {
                        // A packed plane is `[batch, rows, row bytes]`: the row-major stride the
                        // packed reads state rests on that rank and on a static last dim.
                        if shape.rank() != 3 {
                            err(format!(
                                "Attention reads a rank-{} packed plane, and a packed plane states \
                                 [batch, rows, {}]",
                                shape.rank(),
                                pack.row_bytes()
                            ));
                        } else {
                            match shape.dims().last() {
                                Some(d)
                                    if d.is_static() && d.unwrap_static() == pack.row_bytes() => {}
                                Some(d) if d.is_static() => err(format!(
                                    "Attention reads a {}-element packed row whose bytes are {}",
                                    d.unwrap_static(),
                                    pack.row_bytes()
                                )),
                                _ => err(
                                    "Attention reads a packed plane whose last dim is not static"
                                        .to_string(),
                                ),
                            }
                        }
                    }
                }
            }
        }
        Op::KvPack { pack } if node.inputs.len() == 1 => {
            if let Some(message) = pack.geometry_error() {
                err(format!("KvPack {message}"));
            } else {
                let row = node.inputs[0];
                if let Some(dtype) = static_dtype(graph, row)
                    && dtype != crate::DType::F32
                {
                    err(format!(
                        "KvPack packs a {dtype:?} row; the pack reads f32 elements"
                    ));
                }
                if let Some(last) = static_last_dim(graph, row)
                    && last != pack.head_dim * pack.kv_heads
                {
                    err(format!(
                        "KvPack packs a {last}-element row, which is not {} heads of {}",
                        pack.kv_heads, pack.head_dim
                    ));
                }
                let out = graph.shape(node.id);
                let input = graph.shape(row);
                if out.dtype() != crate::DType::U8 {
                    err(format!(
                        "KvPack writes {out}; a packed row is {} bytes of u8 codes and f16 scales",
                        pack.row_bytes()
                    ));
                } else if input.rank() != out.rank() {
                    err(format!(
                        "KvPack input rank {} does not match output rank {} — the pack keeps every \
                         leading dimension and changes only the row width",
                        input.rank(),
                        out.rank()
                    ));
                } else {
                    let rank = out.rank();
                    for axis in 0..rank.saturating_sub(1) {
                        let (a, b) = (input.dim(axis), out.dim(axis));
                        if a.is_static() && b.is_static() && a.unwrap_static() != b.unwrap_static()
                        {
                            err(format!(
                                "KvPack leading dim {axis} is {} in the input and {} in the output",
                                a.unwrap_static(),
                                b.unwrap_static()
                            ));
                            break;
                        }
                    }
                    let row_width = pack.head_dim * pack.kv_heads;
                    let rows = static_num_elements(graph, row)
                        .filter(|n| n.is_multiple_of(row_width))
                        .map(|n| n / row_width);
                    let out_last = static_last_dim(graph, node.id);
                    if let Some(last) = out_last
                        && last != pack.row_bytes()
                    {
                        err(format!(
                            "KvPack writes a {last}-byte row; a packed row is {} bytes",
                            pack.row_bytes()
                        ));
                    }
                    if let Some(rows) = rows
                        && static_num_elements(graph, node.id) != Some(rows * pack.row_bytes())
                    {
                        err(format!(
                            "KvPack packs {rows} rows of {row_width} elements into {} bytes, but \
                             the output holds {:?} elements",
                            rows * pack.row_bytes(),
                            static_num_elements(graph, node.id)
                        ));
                    }
                }
            }
        }
        Op::KvUnpack { pack } if node.inputs.len() == 1 => {
            if let Some(message) = pack.geometry_error() {
                err(format!("KvUnpack {message}"));
            } else {
                let src = node.inputs[0];
                let in_shape = graph.shape(src);
                let out = graph.shape(node.id);
                if in_shape.dtype() != crate::DType::U8 {
                    err(format!(
                        "KvUnpack reads {}; a packed plane is u8 codes and f16 scales",
                        in_shape
                    ));
                } else if out.dtype() != crate::DType::F32 {
                    err(format!("KvUnpack writes {out}; the unpacked rows are f32"));
                } else if in_shape.rank() != out.rank() {
                    err(format!(
                        "KvUnpack input rank {} does not match output rank {} — it keeps every \
                         leading dimension and changes only the row width",
                        in_shape.rank(),
                        out.rank()
                    ));
                } else {
                    let rank = out.rank();
                    for axis in 0..rank.saturating_sub(1) {
                        let (a, b) = (in_shape.dim(axis), out.dim(axis));
                        if a.is_static() && b.is_static() && a.unwrap_static() != b.unwrap_static()
                        {
                            err(format!(
                                "KvUnpack leading dim {axis} is {} in the input and {} in the output",
                                a.unwrap_static(),
                                b.unwrap_static()
                            ));
                            break;
                        }
                    }
                    if let Some(last) = static_last_dim(graph, src)
                        && last != pack.row_bytes()
                    {
                        err(format!(
                            "KvUnpack reads a {last}-byte packed row; the pack states {} bytes",
                            pack.row_bytes()
                        ));
                    }
                    let row_elems = pack.head_dim * pack.kv_heads;
                    if let Some(last) = static_last_dim(graph, node.id)
                        && last != row_elems
                    {
                        err(format!(
                            "KvUnpack writes a {last}-element row; the pack states {row_elems} \
                             elements"
                        ));
                    }
                    let rows = static_num_elements(graph, src)
                        .filter(|n| n.is_multiple_of(pack.row_bytes()))
                        .map(|n| n / pack.row_bytes());
                    if let Some(rows) = rows
                        && static_num_elements(graph, node.id) != Some(rows * row_elems)
                    {
                        err(format!(
                            "KvUnpack unpacks {rows} rows into {} values, but the output holds {:?} \
                             elements",
                            rows * row_elems,
                            static_num_elements(graph, node.id)
                        ));
                    }
                }
            }
        }
        Op::DynamicUpdateSlice { axis } if node.inputs.len() == 3 => {
            let (operand, update, start) = (node.inputs[0], node.inputs[1], node.inputs[2]);
            if [operand, update, start]
                .iter()
                .all(|i| (i.0 as usize) < graph.len())
            {
                if let Err(message) = crate::shape::dynamic_update_slice_shape(
                    graph.shape(operand),
                    graph.shape(update),
                    *axis,
                ) {
                    err(message);
                }
                if graph.shape(start).num_elements() != Some(1) {
                    err(format!(
                        "dynamic_update_slice: start is {}, not one element",
                        graph.shape(start)
                    ));
                }
            }
        }
        Op::KvAppend { axis, pos } if node.inputs.len() == 2 => {
            let (cache, row) = (node.inputs[0], node.inputs[1]);
            if (cache.0 as usize) < graph.len() && (row.0 as usize) < graph.len() {
                if let Err(message) =
                    crate::shape::kv_append_shape(graph.shape(cache), graph.shape(row), *axis, *pos)
                {
                    err(message);
                }
            }
        }
        Op::Expand { target_shape } if node.inputs.len() == 1 => {
            let x = node.inputs[0];
            if (x.0 as usize) < graph.len()
                && let Err(message) = crate::shape::expand_shape(graph.shape(x), target_shape)
            {
                err(format!(
                    "Expand to {target_shape:?} is not a broadcast of {}: {message} \
                     (only axes of extent 1 may be expanded)",
                    graph.shape(x)
                ));
            }
        }
        // Registered custom ops state their own invariants.
        Op::Custom { name, .. } => {
            if let Some(ext) = crate::lookup_op(name) {
                if node
                    .inputs
                    .iter()
                    .all(|i| (i.0 as usize) < graph.len() && i.0 < node.id.0)
                {
                    let shapes: Vec<&crate::Shape> =
                        node.inputs.iter().map(|&i| graph.shape(i)).collect();
                    for message in ext.verify(node, &shapes) {
                        err(format!("{name}: {message}"));
                    }
                }
            }
        }
        _ => {}
    }

    errors
}

fn static_rank(graph: &Graph, id: NodeId) -> Option<usize> {
    ((id.0 as usize) < graph.len()).then(|| graph.shape(id).rank())
}

fn static_dtype(graph: &Graph, id: NodeId) -> Option<crate::DType> {
    ((id.0 as usize) < graph.len()).then(|| graph.shape(id).dtype())
}

fn static_num_elements(graph: &Graph, id: NodeId) -> Option<usize> {
    if (id.0 as usize) >= graph.len() {
        return None;
    }
    let shape = graph.shape(id);
    let mut prod = 1usize;
    for i in 0..shape.rank() {
        match shape.dim(i) {
            crate::shape::Dim::Static(n) => prod *= n,
            crate::shape::Dim::Dynamic(_) => return None,
        }
    }
    Some(prod)
}

/// Last dimension of `id`'s shape when it is statically known.
fn static_last_dim(graph: &Graph, id: NodeId) -> Option<usize> {
    if (id.0 as usize) >= graph.len() {
        return None;
    }
    let shape = graph.shape(id);
    let rank = shape.rank();
    if rank == 0 {
        return None;
    }
    match shape.dim(rank - 1) {
        crate::shape::Dim::Static(n) => Some(n),
        crate::shape::Dim::Dynamic(_) => None,
    }
}

/// True when `declared` and `inferred` describe the same logical tensor.
fn shapes_compatible(declared: &crate::Shape, inferred: &crate::Shape) -> bool {
    if declared == inferred {
        return true;
    }
    if declared.dtype() != inferred.dtype() {
        return false;
    }
    // Scalar conventions: rank-0 `[]` and rank-1 `[1]` both mean one element.
    matches!(
        (declared.num_elements(), inferred.num_elements()),
        (Some(1), Some(1))
    )
}

/// Re-derive output shapes from inputs and diff against declared shapes.
pub fn verify_shapes(graph: &Graph) -> Vec<VerifyError> {
    let mut errors = Vec::new();
    for node in graph.nodes() {
        let (inferred, rejected) = infer_shape::infer_output_shape_reporting(graph, node);
        if let Some(message) = rejected {
            errors.push(VerifyError {
                node: Some(node.id),
                message: format!("{:?}: {message}", node.op.kind()),
            });
            continue;
        }
        let Some(expected) = inferred else {
            continue;
        };
        if !shapes_compatible(&node.shape, &expected) {
            errors.push(VerifyError {
                node: Some(node.id),
                message: format!(
                    "shape mismatch: declared {}, inferred {expected}",
                    node.shape
                ),
            });
        }
    }
    errors
}

pub fn verify_all(graph: &Graph) -> Vec<VerifyError> {
    let errors = verify(graph);
    if !errors.is_empty() {
        return errors;
    }
    verify_shapes(graph)
}

/// Panic when verification fails. **Debug builds only** — in release
/// this macro expands to nothing and is not compiled.
#[macro_export]
macro_rules! debug_assert_valid {
    ($graph:expr, $stage:expr) => {{
        #[cfg(debug_assertions)]
        {
            let __errors = $crate::verify::verify_all($graph);
            if !__errors.is_empty() {
                let __msg = __errors
                    .iter()
                    .map(|e| e.to_string())
                    .collect::<Vec<_>>()
                    .join("\n  ");
                panic!("IR verifier failed at `{}`:\n  {}", $stage, __msg);
            }
        }
    }};
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;

    fn f32s(dims: &[usize]) -> Shape {
        Shape::new(dims, DType::F32)
    }

    #[test]
    fn shape_mismatch_is_caught() {
        let mut g = Graph::new("bad");
        let x = g.input("x", f32s(&[4, 8]));
        let w = g.param("w", f32s(&[8, 16]));
        let mm = g.matmul(x, w, f32s(&[99, 99]));
        g.set_outputs(vec![mm]);
        let errs = verify_shapes(&g);
        assert_eq!(errs.len(), 1);
        assert!(errs[0].message.contains("shape mismatch"));
    }

    fn scan_graph(num_xs: u32, body_inputs: u32, outer_inputs: usize) -> Graph {
        let shape = f32s(&[4]);
        let mut body = Graph::new("body");
        let mut last = body.input("carry", shape.clone());
        for i in 1..body_inputs {
            last = body.input(format!("x{i}"), shape.clone());
        }
        body.set_outputs(vec![last]);
        let mut g = Graph::new("outer");
        let inputs: Vec<_> = (0..outer_inputs)
            .map(|i| g.input(format!("in{i}"), shape.clone()))
            .collect();
        let s = g.add_node(
            Op::Scan {
                body: Box::new(body),
                length: 8,
                save_trajectory: false,
                num_bcast: 0,
                num_xs,
            },
            inputs,
            shape,
        );
        g.set_outputs(vec![s]);
        g
    }

    #[test]
    fn scan_body_and_arity_mismatches_are_caught_at_the_scan_node() {
        assert!(verify(&scan_graph(1, 2, 2)).is_empty());
        let errs = verify(&scan_graph(1, 1, 2));
        assert_eq!(errs.len(), 1, "{errs:?}");
        assert!(
            errs[0]
                .message
                .contains("Scan body must declare 2 Op::Inputs"),
            "{errs:?}"
        );
        assert!(errs[0].node.is_some(), "must localize to the Scan node");
        assert!(
            verify(&scan_graph(2, 3, 2))
                .iter()
                .any(|e| e.message.contains("Scan takes 1 carry + 0 broadcast + 2")),
            "{:?}",
            verify(&scan_graph(2, 3, 2))
        );
    }

    /// The pack's geometry: a block that straddles a head, and a row that is not whole heads, are
    /// both refused — the product's 32-element block divides the head width 128, a 256 would not.
    #[test]
    fn a_pack_whose_block_does_not_divide_its_head_is_caught() {
        let pack = |block, head_dim, kv_heads| crate::op::KvPack {
            block,
            head_dim,
            kv_heads,
        };
        let pack_of = |pack, row: usize, out: usize| {
            let mut g = Graph::new("pack");
            let row = g.input("row", f32s(&[1, 1, row]));
            let packed = g.kv_pack(row, pack, Shape::new(&[1, 1, out], DType::U8));
            g.set_outputs(vec![packed]);
            verify(&g)
        };
        assert!(pack_of(pack(32, 128, 4), 512, 4 * 136).is_empty());
        let errs = pack_of(pack(256, 128, 1), 128, 130);
        assert_eq!(errs.len(), 1, "{errs:?}");
        assert!(
            errs[0].message.contains("do not divide the head width"),
            "{errs:?}"
        );
        let errs = pack_of(pack(30, 120, 1), 120, 124);
        assert!(
            errs.iter()
                .any(|e| e.message.contains("whole four-code words")),
            "{errs:?}"
        );
        let errs = pack_of(pack(32, 128, 4), 384, 4 * 136);
        assert!(
            errs.iter()
                .any(|e| e.message.contains("not 4 heads of 128")),
            "{errs:?}"
        );
    }

    #[test]
    fn a_pack_with_an_odd_block_count_per_head_is_caught() {
        let pack = crate::op::KvPack {
            block: 32,
            head_dim: 96,
            kv_heads: 1,
        };
        let mut g = Graph::new("pack");
        let row = g.input("row", f32s(&[1, 1, 96]));
        let packed = g.kv_pack(row, pack, Shape::new(&[1, 1, pack.row_bytes()], DType::U8));
        g.set_outputs(vec![packed]);
        let errs = verify(&g);
        assert!(
            errs.iter().any(|e| e.message.contains("odd count")),
            "{errs:?}"
        );

        let mut a = Graph::new("attn");
        let q = a.input("q", f32s(&[1, 4, 192]));
        let k = a.input("k", Shape::new(&[1, 4, pack.row_bytes()], DType::U8));
        let v = a.input("v", Shape::new(&[1, 4, pack.row_bytes()], DType::U8));
        let m = a.input("m", f32s(&[4]));
        let out = a.attention_packed(q, k, v, m, 2, 96, pack, f32s(&[1, 4, 192]));
        a.set_outputs(vec![out]);
        let errs = verify(&a);
        assert!(
            errs.iter().any(|e| e.message.contains("odd count")),
            "{errs:?}"
        );
    }

    /// A plane of codes and a plane of words are never interchangeable: a route that read one as
    /// the other would walk four times the slot, so verify refuses either half of the mismatch.
    #[test]
    fn a_packed_plane_and_its_pack_are_refused_apart() {
        let pack = crate::op::KvPack {
            block: 32,
            head_dim: 64,
            kv_heads: 2,
        };
        let build = |dtype: DType, packed: bool| {
            let row = if packed { pack.row_bytes() } else { 128 };
            let mut g = Graph::new("attn");
            let q = g.input("q", f32s(&[1, 4, 128]));
            let k = g.input("k", Shape::new(&[1, 4, row], dtype));
            let v = g.input("v", Shape::new(&[1, 4, row], dtype));
            let m = g.input("m", f32s(&[4]));
            let out = if packed {
                g.attention_packed(q, k, v, m, 2, 64, pack, f32s(&[1, 4, 128]))
            } else {
                g.attention(q, k, v, m, 2, 64, f32s(&[1, 4, 128]))
            };
            g.set_outputs(vec![out]);
            verify(&g)
        };
        for (dtype, packed) in [(DType::U8, true), (DType::F32, false), (DType::F16, false)] {
            let errs = build(dtype, packed);
            assert!(errs.is_empty(), "{dtype:?} packed={packed}: {errs:?}");
        }
        for (dtype, packed) in [(DType::U8, false), (DType::F32, true)] {
            assert!(
                !build(dtype, packed).is_empty(),
                "{dtype:?} packed={packed} must be refused"
            );
        }
    }

    #[test]
    fn a_packed_attention_with_a_zero_block_is_refused_not_divided() {
        let pack = crate::op::KvPack {
            block: 0,
            head_dim: 64,
            kv_heads: 2,
        };
        let mut g = Graph::new("attn");
        let q = g.input("q", f32s(&[1, 4, 128]));
        let k = g.input("k", Shape::new(&[1, 4, 128], DType::U8));
        let v = g.input("v", Shape::new(&[1, 4, 128], DType::U8));
        let m = g.input("m", f32s(&[4]));
        let out = g.attention_packed(q, k, v, m, 2, 64, pack, f32s(&[1, 4, 128]));
        g.set_outputs(vec![out]);
        let errs = verify(&g);
        assert!(
            errs.iter().any(|e| e.message.contains("0-element blocks")),
            "{errs:?}"
        );
    }

    #[test]
    fn a_packed_attention_checks_its_planes_and_heads() {
        // A pack with no KV head would divide by it in `plan_attention`.
        let pack = crate::op::KvPack {
            block: 32,
            head_dim: 64,
            kv_heads: 0,
        };
        let build = |pack: crate::op::KvPack, row: usize| {
            let mut g = Graph::new("attn");
            let q = g.input("q", f32s(&[1, 4, 128]));
            let k = g.input("k", Shape::new(&[1, 4, row], DType::U8));
            let v = g.input("v", Shape::new(&[1, 4, row], DType::U8));
            let m = g.input("m", f32s(&[4]));
            let out = g.attention_packed(q, k, v, m, 2, 64, pack, f32s(&[1, 4, 128]));
            g.set_outputs(vec![out]);
            verify(&g)
        };
        let errs = build(pack, pack.row_bytes());
        assert!(
            errs.iter().any(|e| e.message.contains("non-zero")),
            "{errs:?}"
        );
        let pack = crate::op::KvPack {
            block: 32,
            head_dim: 64,
            kv_heads: 2,
        };
        let errs = build(pack, 128);
        assert!(
            errs.iter()
                .any(|e| e.message.contains("packed row whose bytes")),
            "{errs:?}"
        );
        // The query heads must group the pack's KV heads: a grouping every backend refuses.
        let mut g = Graph::new("attn");
        let q = g.input("q", f32s(&[1, 4, 192]));
        let k = g.input("k", Shape::new(&[1, 4, pack.row_bytes()], DType::U8));
        let v = g.input("v", Shape::new(&[1, 4, pack.row_bytes()], DType::U8));
        let m = g.input("m", f32s(&[4]));
        let out = g.attention_packed(q, k, v, m, 3, 64, pack, f32s(&[1, 4, 192]));
        g.set_outputs(vec![out]);
        let errs = verify(&g);
        assert!(
            errs.iter().any(|e| e.message.contains("do not group")),
            "{errs:?}"
        );
        // A packed step is row-major; a heads-first query is not a layout it can state.
        let mut g = Graph::new("attn");
        let q = g.input("q", f32s(&[1, 2, 4, 64]));
        let k = g.input("k", Shape::new(&[1, 4, pack.row_bytes()], DType::U8));
        let v = g.input("v", Shape::new(&[1, 4, pack.row_bytes()], DType::U8));
        let m = g.input("m", f32s(&[4]));
        let out = g.attention_packed(q, k, v, m, 2, 64, pack, f32s(&[1, 2, 4, 64]));
        g.set_outputs(vec![out]);
        let errs = verify(&g);
        assert!(
            errs.iter().any(|e| e.message.contains("heads-first")),
            "{errs:?}"
        );
        // The coincident extent is read the way the graph declares it: a rows-first shared step
        // whose row count equals the head count is not refused.
        let mut g = Graph::new("attn");
        let src = g.input("src", f32s(&[1, 2, 128]));
        let q = g.add_node(
            crate::op::Op::Reshape {
                new_shape: vec![1, 2, 2, 64],
            },
            vec![src],
            f32s(&[1, 2, 2, 64]),
        );
        let k = g.input("k", Shape::new(&[1, 2, pack.row_bytes()], DType::U8));
        let v = g.input("v", Shape::new(&[1, 2, pack.row_bytes()], DType::U8));
        let m = g.input("m", f32s(&[4]));
        let out = g.attention_packed(q, k, v, m, 2, 64, pack, f32s(&[1, 2, 2, 64]));
        g.set_outputs(vec![out]);
        let errs = verify(&g);
        assert!(
            !errs
                .iter()
                .any(|e| e.message.contains("heads-first") || e.message.contains("coincident")),
            "{errs:?}"
        );
        // A producer the graph does not hold declares no layout and must be refused, not indexed.
        let mut g = Graph::new("attn");
        let q = g.add_node(
            crate::op::Op::Reshape {
                new_shape: vec![1, 2, 2, 64],
            },
            vec![NodeId(99)],
            f32s(&[1, 2, 2, 64]),
        );
        let k = g.input("k", Shape::new(&[1, 2, pack.row_bytes()], DType::U8));
        let v = g.input("v", Shape::new(&[1, 2, pack.row_bytes()], DType::U8));
        let m = g.input("m", f32s(&[4]));
        let out = g.attention_packed(q, k, v, m, 2, 64, pack, f32s(&[1, 2, 2, 64]));
        g.set_outputs(vec![out]);
        assert!(!verify(&g).is_empty());
    }

    #[test]
    fn a_pack_checks_its_row_and_plane_types() {
        let pack = crate::op::KvPack {
            block: 32,
            head_dim: 64,
            kv_heads: 2,
        };
        let build = |row_dtype: DType, out_dtype: DType, out: usize| {
            let mut g = Graph::new("pack");
            let row = g.input("row", Shape::new(&[1, 1, 128], row_dtype));
            let packed = g.kv_pack(row, pack, Shape::new(&[1, 1, out], out_dtype));
            g.set_outputs(vec![packed]);
            verify(&g)
        };
        assert!(build(DType::F32, DType::U8, pack.row_bytes()).is_empty());
        let errs = build(DType::F16, DType::U8, pack.row_bytes());
        assert!(
            errs.iter().any(|e| e.message.contains("f32 elements")),
            "{errs:?}"
        );
        let errs = build(DType::F32, DType::F32, pack.row_bytes());
        assert!(
            errs.iter().any(|e| e.message.contains("packed row is")),
            "{errs:?}"
        );
        let errs = build(DType::F32, DType::U8, pack.row_bytes() - 2);
        assert!(
            errs.iter().any(|e| e.message.contains("packed row is")),
            "{errs:?}"
        );
    }

    #[test]
    fn a_malformed_attention_is_refused_without_panicking() {
        let mut short = Graph::new("short");
        let q = short.input("q", f32s(&[1, 4, 128]));
        let k = short.input("k", f32s(&[1, 4, 128]));
        let a = short.add_node(
            crate::ops::attention::attention_kind_op(
                2,
                64,
                None,
                crate::op::MaskKind::Custom,
                None,
                None,
            ),
            vec![q, k],
            f32s(&[1, 4, 128]),
        );
        short.set_outputs(vec![a]);
        assert!(!verify(&short).is_empty());

        let mut lone = Graph::new("lone");
        let q = lone.input("q", f32s(&[1, 4, 128]));
        let a = lone.add_node(
            crate::ops::attention::attention_kind_op(
                2,
                64,
                None,
                crate::op::MaskKind::Causal,
                None,
                None,
            ),
            vec![q],
            f32s(&[1, 4, 128]),
        );
        lone.set_outputs(vec![a]);
        assert!(!verify(&lone).is_empty());

        let mut dangling = Graph::new("dangling");
        let q = dangling.input("q", f32s(&[1, 4, 128]));
        let a = dangling.add_node(
            crate::ops::attention::attention_kind_op(
                2,
                64,
                None,
                crate::op::MaskKind::Causal,
                None,
                None,
            ),
            vec![q, NodeId(99), NodeId(98)],
            f32s(&[1, 4, 128]),
        );
        dangling.set_outputs(vec![a]);
        assert!(!verify(&dangling).is_empty());
    }

    #[test]
    fn a_zero_block_pack_has_no_inferred_shape_rather_than_dividing() {
        let pack = crate::op::KvPack {
            block: 0,
            head_dim: 64,
            kv_heads: 2,
        };
        let mut g = Graph::new("pack");
        let row = g.input("row", f32s(&[1, 1, 128]));
        let packed = g.kv_pack(row, pack, Shape::new(&[1, 1, 128], DType::U8));
        g.set_outputs(vec![packed]);
        assert!(
            crate::infer_shape::infer_output_shape(&g, g.node(packed)).is_none(),
            "a zero-block pack has no derivable row"
        );
        assert!(verify(&g).iter().any(|e| e.message.contains("0-element")));
    }

    #[test]
    fn a_pack_over_a_dynamic_outer_dim_has_no_inferred_shape() {
        let pack = crate::op::KvPack {
            block: 32,
            head_dim: 64,
            kv_heads: 2,
        };
        let mut g = Graph::new("pack");
        let row = g.input(
            "row",
            Shape::from_dims(
                &[
                    crate::shape::Dim::Dynamic(0),
                    crate::shape::Dim::Static(1),
                    crate::shape::Dim::Static(128),
                ],
                DType::F32,
            ),
        );
        let packed = g.kv_pack(row, pack, Shape::new(&[1, 1, pack.row_bytes()], DType::U8));
        g.set_outputs(vec![packed]);
        assert!(
            crate::infer_shape::infer_output_shape(&g, g.node(packed)).is_none(),
            "a dynamic outer dim has no static packed shape"
        );
    }

    fn rng_node(operands: usize) -> Graph {
        let shape = f32s(&[4]);
        let mut g = Graph::new("rng");
        let ins: Vec<_> = (0..operands)
            .map(|i| g.input(format!("i{i}"), shape.clone()))
            .collect();
        let r = g.add_node(
            Op::RngNormal {
                mean: 0.0,
                scale: 1.0,
                key: 0,
                op_seed: None,
            },
            ins,
            shape,
        );
        g.set_outputs(vec![r]);
        g
    }

    fn if_node(pred: bool, captures: usize) -> Graph {
        let shape = f32s(&[4]);
        let branch = || {
            let mut b = Graph::new("br");
            let c = b.input("c0", shape.clone());
            b.set_outputs(vec![c]);
            Box::new(b)
        };
        let mut g = Graph::new("if");
        let mut ins = Vec::new();
        if pred {
            ins.push(g.input("pred", f32s(&[1])));
        }
        for i in 0..captures {
            ins.push(g.input(format!("x{i}"), shape.clone()));
        }
        let n = g.add_node(
            Op::If {
                then_branch: branch(),
                else_branch: branch(),
            },
            ins,
            shape,
        );
        g.set_outputs(vec![n]);
        g
    }

    fn arity_errors(g: &Graph) -> String {
        verify(g)
            .into_iter()
            .map(|e| e.message)
            .collect::<Vec<_>>()
            .join(" | ")
    }

    #[test]
    fn arity_is_checked_per_op() {
        let shape = f32s(&[4]);
        let mut leaf = Graph::new("bad_leaf");
        let x = leaf.input("x", shape.clone());
        let bogus = leaf.add_node(Op::Input { name: "y".into() }, vec![x], shape.clone());
        leaf.set_outputs(vec![bogus]);
        assert!(
            arity_errors(&leaf).contains("graph leaf but has 1 operand"),
            "{}",
            arity_errors(&leaf)
        );

        let mut empty = Graph::new("empty_concat");
        let c = empty.add_node(Op::Concat { axis: 0 }, vec![], shape.clone());
        empty.set_outputs(vec![c]);
        assert!(
            arity_errors(&empty).contains("expects at least 1 inputs, got 0"),
            "{}",
            arity_errors(&empty)
        );

        let mut concat = Graph::new("concat");
        let a = concat.input("a", shape.clone());
        let b = concat.input("b", shape.clone());
        let c = concat.add_node(Op::Concat { axis: 0 }, vec![a, b], f32s(&[8]));
        concat.set_outputs(vec![c]);
        assert!(
            !arity_errors(&concat).contains("expects"),
            "{}",
            arity_errors(&concat)
        );

        for n in [0usize, 1] {
            assert!(
                !arity_errors(&rng_node(n)).contains("expects"),
                "{n} operand(s) should verify: {}",
                arity_errors(&rng_node(n))
            );
        }
        assert!(
            arity_errors(&rng_node(2)).contains("expects 0 to 1 inputs, got 2"),
            "{}",
            arity_errors(&rng_node(2))
        );
        assert!(
            !arity_errors(&if_node(true, 1)).contains("expects"),
            "{}",
            arity_errors(&if_node(true, 1))
        );
        assert!(
            arity_errors(&if_node(false, 0)).contains("expects at least 1 inputs, got 0"),
            "{}",
            arity_errors(&if_node(false, 0))
        );
    }

    #[test]
    fn rope_refuses_a_rotation_past_head_dim_and_a_width_that_is_not_a_multiple() {
        let rope = |width: usize, n_rot: usize| {
            let mut g = Graph::new("rope");
            let x = g.input("x", f32s(&[2, 8, width]));
            let cos = g.input("cos", f32s(&[8, 32]));
            let sin = g.input("sin", f32s(&[8, 32]));
            let r = g.add_node(
                Op::Rope {
                    head_dim: 64,
                    n_rot,
                    style: crate::op::RopeStyle::NeoX,
                },
                vec![x, cos, sin],
                f32s(&[2, 8, width]),
            );
            g.set_outputs(vec![r]);
            g
        };
        assert!(
            verify(&rope(64, 128))
                .iter()
                .any(|e| e.message.contains("n_rot (128) exceeds head_dim (64)")),
            "{:?}",
            verify(&rope(64, 128))
        );
        assert!(
            verify(&rope(100, 64))
                .iter()
                .any(|e| e.message.contains("not a multiple of head_dim")),
            "a head-count mismatch must be caught at the Rope node"
        );
    }

    fn layer_norm(gamma: &[usize], beta: &[usize]) -> Graph {
        let mut g = Graph::new("ln");
        let x = g.input("x", f32s(&[2, 8, 64]));
        let gamma = g.param("gamma", f32s(gamma));
        let beta = g.param("beta", f32s(beta));
        let n = g.add_node(
            Op::LayerNorm { eps: 1e-5, axis: 2 },
            vec![x, gamma, beta],
            f32s(&[2, 8, 64]),
        );
        g.set_outputs(vec![n]);
        g
    }

    #[test]
    fn norm_affine_operands_must_match_the_normalised_axis() {
        assert!(
            verify(&layer_norm(&[64], &[32]))
                .iter()
                .any(|e| e.message.contains("beta width (32)")),
            "{:?}",
            verify(&layer_norm(&[64], &[32]))
        );
        let collapsible = verify(&layer_norm(&[1, 1, 64], &[1, 1, 64]));
        assert!(
            !collapsible
                .iter()
                .any(|e| e.message.contains("gamma") || e.message.contains("beta")),
            "[1,1,C] affine params should be accepted: {collapsible:?}"
        );
        assert!(
            verify(&layer_norm(&[2, 8, 64], &[64]))
                .iter()
                .any(|e| e.message.contains("collapse")),
            "wrong-element-count rank-3 gamma should be rejected"
        );
    }
}
