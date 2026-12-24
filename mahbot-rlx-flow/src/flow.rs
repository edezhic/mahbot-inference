// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! ModelFlow builder and built output.

use std::collections::HashMap;

use anyhow::Result;
use mahbot_rlx_ir::hir::HirModule;
use mahbot_rlx_ir::{Graph, GraphModule, GraphStage, Shape, hir_to_graph};

use crate::context::{FlowCtx, FlowState};
use crate::stage::FlowStage;
use crate::value::FlowValue;
use crate::weight::WeightSource;

/// Block assembly-line builder for model authors.
#[derive(Debug)]
pub struct ModelFlow {
    name: String,
    /// Graph inputs declared before block stages (do not participate in tensor flow).
    inputs: Vec<(String, Shape)>,
    pub(crate) stages: Vec<FlowStage>,
    share_past_generated: bool,
}

impl ModelFlow {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            inputs: Vec::new(),
            stages: Vec::new(),
            share_past_generated: false,
        }
    }

    /// Let this build's file-backed parameters declare a weight-sharing scope even though the build
    /// also generates parameters of its own: a generated parameter is not a weight, so it must not
    /// withhold the scope that gives a call's graphs one copy of the weights the file backs. Sound
    /// only where a generated parameter's bytes follow from its name and byte length — the pair a
    /// pool slot is keyed by, so a write the scope has already made can only be the same bytes.
    #[must_use]
    pub fn share_past_generated(mut self) -> Self {
        self.share_past_generated = true;
        self
    }

    /// Declare a graph input; only the first starts the tensor flow.
    pub fn input(mut self, name: impl Into<String>, shape: Shape) -> Self {
        self.inputs.push((name.into(), shape));
        self
    }

    /// Append a downstream-defined [`LayerStage`](crate::LayerStage) block — the extension front door, needing no [`FlowStage`] variant and no core edit.
    pub fn layer_stage(mut self, stage: impl crate::LayerStage + 'static) -> Self {
        self.stages.push(FlowStage::dynamic(stage));
        self
    }

    pub fn build(self, weights: &mut dyn WeightSource) -> Result<BuiltModel> {
        let mut module = GraphModule::hir(&self.name);
        let mut params = HashMap::new();
        let mut state = FlowState::default();
        let mut ctx = FlowCtx {
            module,
            params: &mut params,
            weights,
            state: &mut state,
        };

        let mut value: Option<FlowValue> = None;
        for (i, (name, shape)) in self.inputs.iter().enumerate() {
            let id = ctx.input(name, shape.clone());
            ctx.state.inputs.insert(name.clone(), (id, shape.clone()));
            if i == 0 {
                value = Some(ctx.wrap(id, shape.clone()));
            }
        }
        for stage in &self.stages {
            value = stage.emit(&mut ctx, value)?;
        }

        let primary = value.ok_or_else(|| anyhow::anyhow!("ModelFlow produced no output"))?;
        let mut outputs = vec![primary.id];
        // Side outputs are appended after the primary so existing output indices are preserved.
        outputs.extend(ctx.state.side_outputs.iter().map(|(_, id)| *id));

        // Packed U8 quant blobs, uploaded at session time.
        let typed_params = std::mem::take(&mut ctx.state.typed_params);

        ctx.module.set_outputs(outputs);
        module = ctx.module;

        Ok(BuiltModel {
            module,
            params,
            typed_params,
            primary_shape: primary.shape,
            share_past_generated: self.share_past_generated,
        })
    }
}

/// Result of assembling a model flow.
#[derive(Debug, Clone)]
pub struct BuiltModel {
    pub module: GraphModule,
    /// Whether this build asked to share past the parameters it generated: see
    /// [`ModelFlow::share_past_generated`].
    pub share_past_generated: bool,
    pub params: HashMap<String, Vec<f32>>,
    /// Packed U8 params attached after compile via `set_param_typed`.
    pub typed_params: Vec<(String, Vec<u8>, mahbot_rlx_ir::DType)>,
    primary_shape: Shape,
}

impl BuiltModel {
    pub fn primary_shape(&self) -> &Shape {
        &self.primary_shape
    }

    pub fn into_hir(self) -> Option<HirModule> {
        self.module.into_hir()
    }

    pub fn into_graph(self) -> Result<Graph> {
        if self.module.stage() == GraphStage::Hir {
            let hir = self
                .module
                .into_hir()
                .ok_or_else(|| anyhow::anyhow!("expected HIR stage"))?;
            hir_to_graph(hir).map_err(Into::into)
        } else {
            self.module.into_graph().map_err(Into::into)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight::WeightSource;
    use mahbot_rlx_ir::hir::HirOp;
    use mahbot_rlx_ir::quant::QuantScheme;
    use mahbot_rlx_ir::{DType, Shape};

    /// A source serving one Q4_K projection and no F32 weight, so reaching
    /// `DequantMatMul` proves `linear` took the packed branch. `declared` hands
    /// over the length without bytes, as a loader binding them later does.
    struct PackedOnly {
        declared: bool,
        in_dim: usize,
        out_dim: usize,
    }

    impl WeightSource for PackedOnly {
        fn take(&mut self, key: &str, _t: bool) -> anyhow::Result<(Vec<f32>, Vec<usize>)> {
            Err(anyhow::anyhow!(
                "no F32 weight for '{key}' (packed-only source)"
            ))
        }

        fn take_packed(&mut self, _key: &str) -> anyhow::Result<Option<crate::GgufPackedLinear>> {
            // Q4_K: 256 elems / 144 bytes per super-block, one block per row.
            let n = self.out_dim * (self.in_dim / 256).max(1) * 144;
            let w_q = if self.declared {
                crate::PackedBlob::declared(n)
            } else {
                vec![0u8; n].into()
            };
            Ok(Some(crate::GgufPackedLinear {
                w_q,
                scheme: QuantScheme::GgufQ4K,
                in_dim: self.in_dim,
                out_dim: self.out_dim,
                bias: Vec::new(),
            }))
        }
    }

    fn packed_flow(name: &str, declared: bool) -> BuiltModel {
        let mut w = PackedOnly {
            declared,
            in_dim: 256,
            out_dim: 8,
        };
        ModelFlow::new(name)
            .input("x", Shape::new(&[1, 1, 256], DType::F32))
            .linear("proj.weight", false)
            .build(&mut w)
            .unwrap()
    }

    #[test]
    fn packed_linear_emits_dequant_matmul() {
        let built = packed_flow("packed_smoke", false);
        let ps = built.primary_shape();
        assert_eq!(ps.rank(), 3);
        assert_eq!(ps.dim(2).unwrap_static(), 8);
        assert_eq!(built.typed_params.len(), 1);
        assert_eq!(built.typed_params[0].2, DType::U8);
        assert_eq!(built.typed_params[0].1.len(), 8 * 144);
        let hir = built.into_hir().unwrap();
        let has_dqmm = hir
            .nodes()
            .iter()
            .any(|n| matches!(&n.op, HirOp::DequantMatMul { .. }));
        assert!(has_dqmm, "packed linear must emit a DequantMatMul node");
    }

    #[test]
    fn a_declared_packed_blob_declares_its_length_and_carries_no_bytes() {
        let built = packed_flow("declared_packed_smoke", true);
        assert_eq!(built.typed_params.len(), 1);
        let (name, bytes, dtype) = &built.typed_params[0];
        assert_eq!(name, "proj.weight\0q");
        assert_eq!(*dtype, DType::U8);
        assert!(bytes.is_empty(), "the declaration carries no bytes");
        // The graph, not the HIR: a compile reads the length off the graph it
        // compiles, so a zero-length declaration must fail here.
        let graph = built.into_graph().unwrap();
        let param = graph
            .nodes()
            .iter()
            .find(
                |n| matches!(&n.op, mahbot_rlx_ir::Op::Param { name } if name == "proj.weight\0q"),
            )
            .expect("the declared blob is a graph parameter");
        assert_eq!(param.shape.num_elements(), Some(8 * 144));
    }
}
