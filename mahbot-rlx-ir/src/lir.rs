// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! **LIR** — low-level IR.

use std::collections::HashMap;

use crate::mir::MirModule;
use crate::phase::{Phase, PhaseSchedule};
use crate::{Graph, NodeId, Op};

/// A buffer slot in the arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LirBufferSlot {
    pub offset: usize,
    pub size: usize,
}

/// A view node that aliases part of a root buffer (no separate allocation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LirViewAlias {
    pub root: NodeId,
    pub byte_offset: usize,
}

/// Named graph boundaries — stable handles for runtime I/O wiring.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LirIoManifest {
    pub inputs: Vec<(String, NodeId)>,
    pub params: Vec<(String, NodeId)>,
    pub outputs: Vec<NodeId>,
}

impl LirIoManifest {
    pub fn collect(graph: &Graph) -> Self {
        let mut inputs = Vec::new();
        let mut params = Vec::new();
        for node in graph.nodes() {
            match &node.op {
                Op::Input { name } => inputs.push((name.clone(), node.id)),
                Op::Param { name } => params.push((name.clone(), node.id)),
                _ => {}
            }
        }
        Self {
            inputs,
            params,
            outputs: graph.outputs.clone(),
        }
    }
}

/// Liveness-aware buffer assignment + execution metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LirBufferPlan {
    pub arena_size: usize,
    pub assignments: HashMap<NodeId, LirBufferSlot>,
    /// Topological execution order (node ids).
    pub schedule: Vec<NodeId>,
    /// Pure-view nodes (`Reshape`, identity `Cast`, axis-0 `Narrow`).
    pub view_aliases: HashMap<NodeId, LirViewAlias>,
    /// Streaming inference phase per node.
    pub phases: PhaseSchedule,
    /// Input / param / output node manifest.
    pub io: LirIoManifest,
    /// Arena alignment used when planning (bytes).
    pub alignment: usize,
    /// Dynamic symbols referenced by the graph at plan time.
    pub dynamic_symbols: Vec<u32>,
}

impl Default for LirBufferPlan {
    fn default() -> Self {
        Self {
            arena_size: 0,
            assignments: HashMap::new(),
            schedule: Vec::new(),
            view_aliases: HashMap::new(),
            phases: PhaseSchedule::new(),
            io: LirIoManifest::default(),
            alignment: 64,
            dynamic_symbols: Vec::new(),
        }
    }
}

impl LirBufferPlan {
    pub fn total_unshared_bytes(&self) -> usize {
        self.assignments.values().map(|s| s.size).sum()
    }

    pub fn bytes_saved(&self) -> usize {
        self.total_unshared_bytes().saturating_sub(self.arena_size)
    }

    pub fn slot(&self, id: NodeId) -> Option<&LirBufferSlot> {
        self.assignments.get(&id)
    }

    pub fn is_view(&self, id: NodeId) -> bool {
        self.view_aliases.contains_key(&id)
    }

    pub fn nodes_in_phase(&self, phase: Phase) -> Vec<NodeId> {
        self.phases.nodes_in_ordered(phase, Some(&self.schedule))
    }
}

/// Low-level module — backend compile input after optimization.
#[derive(Debug, Clone, PartialEq)]
pub struct LirModule {
    pub mir: MirModule,
    pub buffers: LirBufferPlan,
}

impl LirModule {
    pub fn new(mir: MirModule, buffers: LirBufferPlan) -> Self {
        Self { mir, buffers }
    }

    pub fn name(&self) -> &str {
        self.mir.name()
    }

    pub fn arena_size(&self) -> usize {
        self.buffers.arena_size
    }

    pub fn plan(&self) -> &LirBufferPlan {
        &self.buffers
    }

    /// Extract the optimized MIR graph for legacy backend entry points.
    pub fn into_graph(self) -> Graph {
        self.mir.into_graph()
    }

    pub fn as_graph(&self) -> &Graph {
        self.mir.as_graph()
    }

    pub fn has_dynamic_dims(&self) -> bool {
        crate::dynamic::has_dynamic_dims(self.as_graph())
    }

    pub fn is_fully_static(&self) -> bool {
        !self.has_dynamic_dims()
    }

    pub fn dynamic_symbols(&self) -> &[u32] {
        &self.buffers.dynamic_symbols
    }
}
