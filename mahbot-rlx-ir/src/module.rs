// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! [`GraphModule`] — unified higher-order DX over HIR / MIR.

use crate::hir::{HirModule, HirNodeId, LowerError};
use crate::mir::MirModule;
use crate::{Graph, NodeId};

/// Which stage of the HIR → MIR pipeline a [`GraphModule`] holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphStage {
    Hir,
    Mir,
}

#[derive(Debug, Clone)]
enum Stage {
    Hir(HirModule),
    Mir(MirModule),
}

/// Unified model module — primary builder surface above HIR/MIR.
#[derive(Debug, Clone)]
pub struct GraphModule {
    stage: Stage,
}

impl GraphModule {
    /// Start an empty HIR-stage module (like [`Graph::new`] for MIR).
    pub fn hir(name: impl Into<String>) -> Self {
        Self {
            stage: Stage::Hir(HirModule::new(name)),
        }
    }

    pub fn from_hir(hir: HirModule) -> Self {
        Self {
            stage: Stage::Hir(hir),
        }
    }

    pub fn from_graph(graph: Graph) -> Self {
        Self {
            stage: Stage::Mir(MirModule::from_graph(graph)),
        }
    }

    pub fn from_mir(mir: MirModule) -> Self {
        Self {
            stage: Stage::Mir(mir),
        }
    }

    pub fn io_dtypes(&self) -> Vec<(String, crate::DType)> {
        let graph = match &self.stage {
            Stage::Mir(m) => m.as_graph(),
            Stage::Hir(_) => return Vec::new(),
        };
        graph
            .nodes()
            .iter()
            .filter_map(|n| match &n.op {
                crate::Op::Input { name } | crate::Op::Param { name } => {
                    Some((name.clone(), n.shape.dtype()))
                }
                _ => None,
            })
            .collect()
    }

    pub fn set_outputs(&mut self, outputs: Vec<HirNodeId>) {
        match &mut self.stage {
            Stage::Hir(h) => h.set_outputs(outputs),
            Stage::Mir(m) => m.set_outputs(outputs.into_iter().map(|h| NodeId(h.0)).collect()),
        }
    }

    pub fn stage(&self) -> GraphStage {
        match &self.stage {
            Stage::Hir(_) => GraphStage::Hir,
            Stage::Mir(_) => GraphStage::Mir,
        }
    }

    pub fn into_hir(self) -> Option<HirModule> {
        match self.stage {
            Stage::Hir(h) => Some(h),
            _ => None,
        }
    }

    pub fn into_mir(self) -> Result<MirModule, LowerError> {
        match self.stage {
            Stage::Hir(hir) => hir.lower_to_mir(),
            Stage::Mir(m) => Ok(m),
        }
    }

    pub fn into_graph(self) -> Result<Graph, LowerError> {
        Ok(self.into_mir()?.into_graph())
    }

    pub fn as_hir(&self) -> Option<&HirModule> {
        match &self.stage {
            Stage::Hir(h) => Some(h),
            _ => None,
        }
    }

    pub fn as_hir_mut(&mut self) -> Option<&mut HirModule> {
        match &mut self.stage {
            Stage::Hir(h) => Some(h),
            _ => None,
        }
    }

    pub fn as_graph(&self) -> Option<&Graph> {
        match &self.stage {
            Stage::Mir(m) => Some(m.as_graph()),
            Stage::Hir(_) => None,
        }
    }
}

impl From<Graph> for GraphModule {
    fn from(graph: Graph) -> Self {
        Self::from_graph(graph)
    }
}

impl TryFrom<GraphModule> for Graph {
    type Error = LowerError;

    fn try_from(module: GraphModule) -> Result<Self, LowerError> {
        module.into_graph()
    }
}

impl From<MirModule> for GraphModule {
    fn from(mir: MirModule) -> Self {
        Self::from_mir(mir)
    }
}

impl From<HirModule> for GraphModule {
    fn from(hir: HirModule) -> Self {
        Self::from_hir(hir)
    }
}

impl std::fmt::Display for GraphModule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.stage {
            Stage::Hir(h) => write!(f, "{h}"),
            Stage::Mir(m) => write!(f, "{m}"),
        }
    }
}
