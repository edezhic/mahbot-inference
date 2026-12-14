// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! ModelFlow builder and built output.

use std::collections::HashMap;

use anyhow::Result;
use mahbot_rlx_ir::hir::{HirModule, HirOp};
use mahbot_rlx_ir::{Graph, GraphModule, GraphStage, HirNodeId, Op, Shape, hir_to_graph};

use crate::context::{FlowCtx, FlowState};
use crate::execution::ModelExecutionConfig;
use crate::extension::FlowExtensionPlan;
use crate::profile::CompileProfile;
use crate::stage::FlowStage;
use crate::value::FlowValue;
use crate::weight::WeightSource;

/// Block assembly-line builder — tier-0 model author surface.
#[derive(Debug)]
pub struct ModelFlow {
    name: String,
    pub(crate) profile: CompileProfile,
    /// Graph inputs declared before block stages (do not participate in tensor flow).
    inputs: Vec<(String, Shape)>,
    pub(crate) stages: Vec<FlowStage>,
    output_names: Vec<String>,
    extra_outputs: Vec<HirNodeId>,
    extension_plan: FlowExtensionPlan,
    weight_storage: Option<crate::WeightStorage>,
    share_past_generated: bool,
}

impl ModelFlow {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            profile: CompileProfile::default(),
            inputs: Vec::new(),
            stages: Vec::new(),
            output_names: vec!["output".into()],
            extra_outputs: Vec::new(),
            extension_plan: FlowExtensionPlan::default(),
            weight_storage: None,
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

    /// Overrides `RLX_WEIGHT_STORAGE`; without it a flow keeps f32 unless the environment opts in.
    pub fn with_weight_storage(mut self, storage: crate::WeightStorage) -> Self {
        self.weight_storage = Some(storage);
        self
    }

    /// HIR extensions applied after assemble, before compile.
    pub fn with_extensions(mut self, plan: FlowExtensionPlan) -> Self {
        self.extension_plan = plan;
        self
    }

    /// Declare a graph input; only the first starts the tensor flow.
    pub fn input(mut self, name: impl Into<String>, shape: Shape) -> Self {
        self.inputs.push((name.into(), shape));
        self
    }

    pub fn with_profile(mut self, profile: CompileProfile) -> Self {
        self.profile = profile;
        self
    }

    pub fn profile(&self) -> &CompileProfile {
        &self.profile
    }

    pub fn stage(mut self, stage: FlowStage) -> Self {
        self.stages.push(stage);
        self
    }

    /// Append a downstream-defined [`LayerStage`](crate::LayerStage) block — the extension front door, needing no [`FlowStage`] variant and no core edit.
    pub fn layer_stage(mut self, stage: impl crate::LayerStage + 'static) -> Self {
        self.stages.push(FlowStage::dynamic(stage));
        self
    }

    pub fn output(mut self, name: impl Into<String>) -> Self {
        self.output_names = vec![name.into()];
        self
    }

    pub fn outputs(mut self, names: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.output_names = names.into_iter().map(Into::into).collect();
        self
    }

    /// Append side outputs after the primary output.
    pub fn with_extra_outputs(mut self, ids: Vec<HirNodeId>) -> Self {
        self.extra_outputs = ids;
        self
    }

    /// Build from a composable recipe, then optionally patch before compile.
    pub fn from_recipe(recipe: &impl crate::recipe::ModelRecipe) -> Self {
        recipe.assemble()
    }

    pub fn build(self, weights: &mut dyn WeightSource) -> Result<BuiltModel> {
        let mut module =
            GraphModule::hir(&self.name).with_fusion_policy(self.profile.fusion_policy());
        let mut params = HashMap::new();
        let mut state = FlowState {
            weight_storage: self.weight_storage,
            ..FlowState::default()
        };
        let mut ctx = FlowCtx {
            module,
            params: &mut params,
            weights,
            profile: &self.profile,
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

        // Other half of the decode cache contract: a flow declaring a spare row must have a layer that writes it.
        if let Some(past_len) = ctx.state.decode.as_ref().and_then(|d| d.past_len) {
            let appends = ctx
                .hir()
                .nodes()
                .iter()
                .filter(|n| matches!(n.op, HirOp::Mir(Op::KvAppend { .. })))
                .count();
            anyhow::ensure!(
                appends > 0,
                "decode cache contract: flow `{}` bound past_len={past_len} (so its K/V caches                  carry a spare row) but the built graph contains no `Op::KvAppend` — the new                  token would be `concat`-ed at row past_len + 1, leaving row past_len zeroed                  mid-history. Route the decode layer's cache growth through                  `mahbot_rlx_flow::blocks::append_kv_row` (it honours `DecodeBindings::past_len`), or                  bind with `bind_decode_inputs` and drop the spare row.",
                self.name,
            );
        }

        let primary = value.ok_or_else(|| anyhow::anyhow!("ModelFlow produced no output"))?;
        let mut outputs = vec![primary.id];
        outputs.extend(self.extra_outputs);
        // Appended after the primary + explicit extras so existing output indices are preserved.
        let side_names: Vec<String> = ctx
            .state
            .side_outputs
            .iter()
            .map(|(n, _)| n.clone())
            .collect();
        outputs.extend(ctx.state.side_outputs.iter().map(|(_, id)| *id));

        // Packed U8 quant blobs, uploaded at session time.
        let typed_params = std::mem::take(&mut ctx.state.typed_params);

        ctx.module.set_outputs(outputs);
        module = ctx.module;
        if let Some(hir) = module.as_hir_mut() {
            self.extension_plan.apply(hir);
        }

        let mut output_names = self.output_names;
        output_names.extend(side_names);

        Ok(BuiltModel {
            module,
            params,
            typed_params,
            profile: self.profile,
            output_names,
            primary_shape: primary.shape,
            share_past_generated: self.share_past_generated,
        })
    }

    /// Compatibility shim: the GGUF packed params argument is ignored — a [`WeightSource`] implementing [`WeightSource::take_packed`] gets fused `DequantMatMul` projections automatically.
    pub fn build_with(
        self,
        weights: &mut dyn WeightSource,
        _gguf_packed: Option<&crate::GgufPackedParams>,
    ) -> Result<BuiltModel> {
        self.build(weights)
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
    pub profile: CompileProfile,
    output_names: Vec<String>,
    primary_shape: Shape,
}

impl BuiltModel {
    /// Attach variant + execution preset.
    pub fn with_execution_config(mut self, config: &ModelExecutionConfig) -> Self {
        self.profile = config.compile_profile();
        self
    }

    /// Wrap a legacy HIR builder product as tier-0 flow output.
    pub fn from_hir(hir: HirModule, params: HashMap<String, Vec<f32>>) -> anyhow::Result<Self> {
        let primary = hir
            .outputs
            .first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("from_hir: module has no outputs"))?;
        let primary_shape = hir.node(primary).shape.clone();
        Ok(Self {
            module: GraphModule::from_hir(hir),
            params,
            typed_params: Vec::new(),
            profile: CompileProfile::default(),
            output_names: vec!["output".into()],
            primary_shape,
            share_past_generated: false,
        })
    }

    /// Wrap a legacy MIR graph builder product as tier-0 flow output.
    pub fn from_graph(graph: Graph, params: HashMap<String, Vec<f32>>) -> anyhow::Result<Self> {
        let primary = graph
            .outputs
            .first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("from_graph: graph has no outputs"))?;
        let primary_shape = graph.node(primary).shape.clone();
        Ok(Self {
            module: GraphModule::from_graph(graph),
            params,
            typed_params: Vec::new(),
            profile: CompileProfile::default(),
            output_names: vec!["output".into()],
            primary_shape,
            share_past_generated: false,
        })
    }

    pub fn profile(&self) -> &CompileProfile {
        &self.profile
    }

    pub fn params(&self) -> &HashMap<String, Vec<f32>> {
        &self.params
    }

    pub fn primary_shape(&self) -> &Shape {
        &self.primary_shape
    }

    pub fn output_names(&self) -> &[String] {
        &self.output_names
    }

    /// `(Graph, params)` for legacy compile paths; moves `params`.
    pub fn into_graph_parts(mut self) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
        let params = std::mem::take(&mut self.params);
        let graph = self.into_graph()?;
        Ok((graph, params))
    }

    pub fn into_graph_module(self) -> GraphModule {
        self.module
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

    pub fn lower(self) -> Result<GraphModule> {
        self.module.lower().map_err(Into::into)
    }

    /// Append side outputs after the primary output node.
    pub fn with_extra_hir_outputs(mut self, extra: impl IntoIterator<Item = HirNodeId>) -> Self {
        let primary = self.module.as_hir().expect("HIR stage").outputs[0];
        let mut outputs = vec![primary];
        outputs.extend(extra);
        self.module.set_outputs(outputs);
        self
    }

    /// Split into HIR module + param map.
    pub fn into_parts(mut self) -> Result<(HirModule, HashMap<String, Vec<f32>>)> {
        // Moved out rather than cloned: `into_hir` only reads `self.module`, and the weight map can be multi-GB.
        let params = std::mem::take(&mut self.params);
        let hir = self
            .into_hir()
            .ok_or_else(|| anyhow::anyhow!("expected HIR stage"))?;
        Ok((hir, params))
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
