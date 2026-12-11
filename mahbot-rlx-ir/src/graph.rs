// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The computation graph — a DAG of typed tensor operations.

use crate::{Op, Shape};

use crate::provenance::NodeOrigin;

/// Stable identifier for a node in the graph. Indices are never reused.
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub u32);

impl core::fmt::Display for NodeId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "%{}", self.0)
    }
}

/// A single node in the computation graph.
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone)]
pub struct Node {
    pub id: NodeId,
    /// The operation this node performs.
    pub op: Op,
    /// Input node IDs (operands). Order matches `Op::num_inputs()`.
    pub inputs: Vec<NodeId>,
    /// Output tensor shape (computed at construction time).
    pub shape: Shape,
    /// Human-readable name for debugging.
    pub name: Option<String>,
    /// Cross-stage provenance (HIR block, fusion pass, …).
    pub origin: Option<NodeOrigin>,
}

#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Debug)]
pub struct Graph {
    pub name: String,
    nodes: Vec<Node>,
    /// Output node IDs (the graph's results).
    pub outputs: Vec<NodeId>,
    #[cfg_attr(feature = "serialize", serde(skip))]
    sym_attrs: Vec<crate::dynamic::SymAttr>,
    #[cfg_attr(feature = "serialize", serde(skip))]
    vars: Vec<(NodeId, usize)>,
    #[cfg_attr(feature = "serialize", serde(skip))]
    sym_defs: Vec<crate::dynamic::SymDef>,
    #[cfg_attr(feature = "serialize", serde(skip))]
    output_names: Vec<(usize, String)>,
}

impl PartialEq for Graph {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.nodes.len() == other.nodes.len()
            && self.outputs == other.outputs
    }
}

impl Graph {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            nodes: Vec::new(),
            outputs: Vec::new(),
            sym_attrs: Vec::new(),
            vars: Vec::new(),
            sym_defs: Vec::new(),
            output_names: Vec::new(),
        }
    }

    /// Op attributes that are a symbol's size ([`crate::dynamic::SymAttr`]).
    pub fn sym_attrs(&self) -> &[crate::dynamic::SymAttr] {
        &self.sym_attrs
    }

    /// Replace the symbolic op attributes.
    pub fn set_sym_attrs(&mut self, attrs: Vec<crate::dynamic::SymAttr>) {
        self.sym_attrs = attrs;
    }

    /// Symbols derived from others ([`crate::dynamic::SymDef`]).
    pub fn sym_defs(&self) -> &[crate::dynamic::SymDef] {
        &self.sym_defs
    }

    /// Replace the derived symbols.
    pub fn set_sym_defs(&mut self, defs: Vec<crate::dynamic::SymDef>) {
        self.sym_defs = defs;
    }

    /// Variables: `(input node, output index)` pairs, the output being the
    /// input's next value.
    pub fn vars(&self) -> &[(NodeId, usize)] {
        &self.vars
    }

    /// Replace the variables (kept in output order).
    pub fn set_vars(&mut self, mut vars: Vec<(NodeId, usize)>) {
        vars.sort_by_key(|(_, out)| *out);
        self.vars = vars;
    }

    /// The variable fed by `input`, if it is one: its output index.
    pub fn var_output(&self, input: NodeId) -> Option<usize> {
        self.vars.iter().find(|(i, _)| *i == input).map(|(_, o)| *o)
    }

    pub fn name_output(&mut self, index: usize, name: impl Into<String>) {
        let name = name.into();
        match self.output_names.binary_search_by_key(&index, |(i, _)| *i) {
            Ok(at) => self.output_names[at].1 = name,
            Err(at) => self.output_names.insert(at, (index, name)),
        }
    }

    /// Set the outputs and their names together, in order.
    pub fn set_named_outputs<S: Into<String>>(
        &mut self,
        outputs: impl IntoIterator<Item = (S, NodeId)>,
    ) {
        let (names, ids): (Vec<String>, Vec<NodeId>) = outputs
            .into_iter()
            .map(|(name, id)| (name.into(), id))
            .unzip();
        self.outputs = ids;
        self.output_names = names.into_iter().enumerate().collect();
    }

    /// The name of output `index`, if it has one.
    pub fn output_name(&self, index: usize) -> Option<&str> {
        self.output_names
            .binary_search_by_key(&index, |(i, _)| *i)
            .ok()
            .map(|at| self.output_names[at].1.as_str())
    }

    /// The index of the output named `name`.
    pub fn output_index(&self, name: &str) -> Option<usize> {
        self.output_names
            .iter()
            .find(|(_, n)| n == name)
            .map(|(i, _)| *i)
    }

    /// Named outputs: `(output index, name)` pairs, by index.
    pub fn output_names(&self) -> &[(usize, String)] {
        &self.output_names
    }

    /// Replace the output names.
    pub fn set_output_names(&mut self, mut names: Vec<(usize, String)>) {
        names.sort_by_key(|(i, _)| *i);
        names.dedup_by_key(|(i, _)| *i);
        self.output_names = names;
    }

    /// True if any shape or op attribute is symbolic.
    pub fn is_symbolic(&self) -> bool {
        !self.sym_attrs.is_empty() || self.has_dynamic_dims()
    }

    /// Number of nodes in the graph.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Get a node by ID.
    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.0 as usize]
    }

    /// Iterate all nodes in topological order (insertion order = topo order).
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Get the shape of a node's output.
    pub fn shape(&self, id: NodeId) -> &Shape {
        &self.nodes[id.0 as usize].shape
    }

    /// Set the graph outputs. Names of outputs past the new count are
    /// dropped; the rest keep their positions.
    pub fn set_outputs(&mut self, outputs: Vec<NodeId>) {
        self.output_names.retain(|(i, _)| *i < outputs.len());
        self.outputs = outputs;
    }

    pub fn set_inputs(&mut self, id: NodeId, inputs: Vec<NodeId>) {
        self.nodes[id.0 as usize].inputs = inputs;
    }

    pub fn node_mut(&mut self, id: NodeId) -> &mut Node {
        &mut self.nodes[id.0 as usize]
    }

    pub fn nodes_mut(&mut self) -> &mut [Node] {
        &mut self.nodes
    }

    // ── Node constructors ───────────────────────────────────────

    /// Append a node to the graph. `pub(crate)` so per-op builder
    /// files in `mahbot_rlx_ir::ops::*` can call it (plan #53).
    pub fn append_node(
        &mut self,
        op: Op,
        inputs: Vec<NodeId>,
        shape: Shape,
        name: Option<String>,
    ) -> NodeId {
        self.push(op, inputs, shape, name)
    }

    pub(crate) fn push(
        &mut self,
        op: Op,
        inputs: Vec<NodeId>,
        shape: Shape,
        name: Option<String>,
    ) -> NodeId {
        self.push_ext(op, inputs, shape, name, None)
    }

    pub(crate) fn push_ext(
        &mut self,
        op: Op,
        inputs: Vec<NodeId>,
        shape: Shape,
        name: Option<String>,
        origin: Option<NodeOrigin>,
    ) -> NodeId {
        let id = NodeId(self.nodes.len() as u32);
        self.nodes.push(Node {
            id,
            op,
            inputs,
            shape,
            name,
            origin,
        });
        id
    }

    // Per-op builders moved to `crate::ops::*` (plan #53).
    // Adding new op families = drop a new file in `ops/`, no edits here.

    // ── Analysis helpers ────────────────────────────────────────

    /// Find all nodes that use a given node's output.
    pub fn users(&self, id: NodeId) -> Vec<NodeId> {
        self.nodes
            .iter()
            .filter(|n| n.inputs.contains(&id))
            .map(|n| n.id)
            .collect()
    }

    /// Count how many nodes use a given node's output.
    pub fn use_count(&self, id: NodeId) -> usize {
        self.nodes.iter().filter(|n| n.inputs.contains(&id)).count()
    }

    pub fn node_id_by_name(&self, name: &str) -> Option<NodeId> {
        self.nodes.iter().find_map(|n| match &n.op {
            Op::Input { name: nm } | Op::Param { name: nm } if nm == name => Some(n.id),
            _ => None,
        })
    }

    /// [`node_id_by_name`](Self::node_id_by_name) restricted to graph inputs.
    pub fn input_id(&self, name: &str) -> Option<NodeId> {
        self.nodes.iter().find_map(|n| match &n.op {
            Op::Input { name: nm } if nm == name => Some(n.id),
            _ => None,
        })
    }

    /// [`node_id_by_name`](Self::node_id_by_name) restricted to parameters.
    pub fn param_id(&self, name: &str) -> Option<NodeId> {
        self.nodes.iter().find_map(|n| match &n.op {
            Op::Param { name: nm } if nm == name => Some(n.id),
            _ => None,
        })
    }

    /// Topological order (already guaranteed by construction — just node indices).
    pub fn topo_order(&self) -> impl Iterator<Item = NodeId> + '_ {
        (0..self.nodes.len()).map(|i| NodeId(i as u32))
    }

    /// Reverse topological order (outputs first).
    pub fn reverse_topo(&self) -> impl Iterator<Item = NodeId> + '_ {
        (0..self.nodes.len()).rev().map(|i| NodeId(i as u32))
    }

    // ── HIR / MIR / LIR pipeline (higher-order DX) ─────────────────

    pub fn define(
        name: impl Into<String>,
        build: impl FnOnce(&mut crate::hir::HirModule) -> crate::hir::HirNodeId,
    ) -> crate::GraphModule {
        crate::GraphModule::define(name, build)
    }

    /// Start an empty HIR-stage `GraphModule`.
    pub fn hir(name: impl Into<String>) -> crate::GraphModule {
        crate::GraphModule::hir(name)
    }

    /// Wrap this MIR graph in a `GraphModule` for pipeline operations.
    pub fn module(self) -> crate::GraphModule {
        crate::GraphModule::from_graph(self)
    }

    /// Lower a HIR module to a MIR graph.
    pub fn from_hir(hir: crate::hir::HirModule) -> Result<Self, crate::hir::LowerError> {
        hir.lower_to_mir().map(|m| m.into_graph())
    }

    /// View as `MirModule`.
    pub fn to_mir(self) -> crate::MirModule {
        crate::MirModule::from_graph(self)
    }

    /// Extract the MIR graph from optimized LIR.
    pub fn from_lir(lir: crate::LirModule) -> Self {
        lir.into_graph()
    }

    /// Annotated text dump (`inspect_graph`).
    pub fn inspect(&self) -> String {
        crate::inspect_graph(self)
    }

    /// True if any node shape uses a `Dim::Dynamic` symbol.
    pub fn has_dynamic_dims(&self) -> bool {
        crate::dynamic::has_dynamic_dims(self)
    }

    /// All dynamic symbols referenced in this graph.
    pub fn dynamic_symbols(&self) -> Vec<u32> {
        crate::dynamic::collect_dynamic_symbols(self)
    }

    /// Specialize symbolic dims to concrete sizes.
    pub fn bind(&self, bindings: &crate::DimBinding) -> Self {
        crate::dynamic::bind_graph(self, bindings)
    }

    /// Stage-aware dump when wrapped in `GraphModule`.
    pub fn inspect_module(module: &crate::GraphModule) -> String {
        module.inspect()
    }
}

/// Pretty-print the graph in a readable IR format.
impl core::fmt::Display for Graph {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        writeln!(f, "graph @{} {{", self.name)?;
        for node in &self.nodes {
            write!(f, "  {} = {}", node.id, node.op)?;
            if !node.inputs.is_empty() {
                write!(f, "(")?;
                for (i, inp) in node.inputs.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{inp}")?;
                }
                write!(f, ")")?;
            }
            writeln!(f, " : {}", node.shape)?;
        }
        if !self.outputs.is_empty() {
            write!(f, "  return ")?;
            for (i, o) in self.outputs.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{o}")?;
            }
            writeln!(f)?;
        }
        writeln!(f, "}}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DType,
        op::{Activation, BinaryOp},
    };

    #[test]
    fn build_simple_graph() {
        let mut g = Graph::new("test");

        let x = g.input("x", Shape::new(&[4, 15, 384], DType::F32));
        let w = g.param("weight", Shape::new(&[384, 1536], DType::F32));
        let b = g.param("bias", Shape::new(&[1536], DType::F32));

        let mm = g.matmul(x, w, Shape::new(&[4, 15, 1536], DType::F32));
        let add = g.binary(BinaryOp::Add, mm, b, Shape::new(&[4, 15, 1536], DType::F32));
        let out = g.activation(
            Activation::Gelu,
            add,
            Shape::new(&[4, 15, 1536], DType::F32),
        );

        g.set_outputs(vec![out]);

        assert_eq!(g.len(), 6);
        assert_eq!(g.use_count(mm), 1); // matmul used by add
        assert_eq!(g.use_count(x), 1); // x used by matmul

        let printed = format!("{g}");
        assert!(printed.contains("matmul(%0, %1)"));
        assert!(printed.contains("Gelu(%4)"));
        assert!(printed.contains("return %5"));
    }
}
