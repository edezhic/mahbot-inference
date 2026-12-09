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
        }
    }

    /// Store this flow's dense matmul weights as `storage` says (see
    /// [`crate::WeightStorage`]); overrides `RLX_WEIGHT_STORAGE`. Without it a
    /// flow keeps f32 unless the environment opts in.
    pub fn with_weight_storage(mut self, storage: crate::WeightStorage) -> Self {
        self.weight_storage = Some(storage);
        self
    }

    /// HIR extensions to apply after assemble, before compile (retroactive plugins).
    pub fn with_extensions(mut self, plan: FlowExtensionPlan) -> Self {
        self.extension_plan = plan;
        self
    }

    /// Declare a graph input. The first input starts the tensor flow; later
    /// inputs are side declarations only (e.g. `last_token_idx`).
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

    /// Append a downstream-defined [`LayerStage`](crate::LayerStage) block.
    ///
    /// The **extension front door**: a model crate outside `mahbot-rlx-flow` implements
    /// `LayerStage` for its own architecture block and drops it straight into a
    /// flow — no [`FlowStage`] enum variant, no core edit. The block composes
    /// primitives through [`FlowCtx`](crate::FlowCtx)'s emission surface, so it
    /// fuses and hits the fast path on every backend.
    ///
    /// (Distinct from [`layer`](Self::layer), which builds a named
    /// [`LayerStack`](crate::LayerStack) from a closure of built-in blocks.)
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

    /// Append side outputs (e.g. per-layer KV taps) after the primary output.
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

        // Second half of the decode CACHE CONTRACT check, which only the
        // finished graph can answer.
        //
        // `BindDecodeInputsStage` verified "contract => the caches have a spare
        // row". This verifies the other direction: "contract => some layer
        // actually wrote into that spare row". A flow that declares the spare
        // row while its layers still `concat` puts the new token at
        // `past_len + 1` and leaves row `past_len` zero, so attention reads a
        // zero row in the middle of the history — wrong logits, no error, every
        // backend. It is the exact failure that made the in-place append dead
        // code once already, and it is easy to reach by migrating a flow whose
        // decode layer is crate-local and hand-rolls the `concat` (the model's
        // unlimited-ocr and voxtral-tts both do). Neither half can see it
        // alone: the shapes are legal and the op is simply absent.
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
        // Auxiliary outputs published by stages via `ctx.publish_side_output`
        // (KV taps, aux heads) — appended after the primary + explicit extras so
        // existing output indices are preserved.
        let side_names: Vec<String> = ctx
            .state
            .side_outputs
            .iter()
            .map(|(n, _)| n.clone())
            .collect();
        outputs.extend(ctx.state.side_outputs.iter().map(|(_, id)| *id));

        // Packed U8 quant blobs registered by `FlowCtx::linear` for packed
        // weights — carried out to be uploaded at session time.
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
        })
    }

    /// Compatibility shim: older callers passed GGUF packed matmul params
    /// out-of-band. Packed lowering now lives in the flow builder itself — a
    /// [`WeightSource`] that implements [`WeightSource::take_packed`] gets fused
    /// `DequantMatMul` projections automatically — so the extra argument is
    /// ignored. Prefer calling [`build`](Self::build) with a packed-aware
    /// weight source.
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
    pub params: HashMap<String, Vec<f32>>,
    /// Packed U8 params (GGUF quant blobs) attached after compile via `set_param_typed`.
    pub typed_params: Vec<(String, Vec<u8>, mahbot_rlx_ir::DType)>,
    pub profile: CompileProfile,
    output_names: Vec<String>,
    primary_shape: Shape,
}

impl BuiltModel {
    /// Attach variant + execution preset (shader-component bundle).
    pub fn with_execution_config(mut self, config: &ModelExecutionConfig) -> Self {
        self.profile = config.compile_profile();
        self
    }

    /// Wrap a legacy HIR builder product as tier-0 flow output (migration bridge).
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
        })
    }

    /// Wrap a legacy MIR graph builder product as tier-0 flow output (migration bridge).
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

    /// `(Graph, params)` for legacy compile paths. Moves `params` (no clone).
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

    /// Split into HIR module + param map (common compile path).
    pub fn into_parts(mut self) -> Result<(HirModule, HashMap<String, Vec<f32>>)> {
        // Move the param map out instead of cloning it — `into_hir` consumes
        // `self` but only reads `self.module`, so the original would just be
        // dropped. For a multi-GB weight map this avoids a full duplicate on
        // every compile.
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
    use crate::layer::LayerStack;
    use crate::weight::MapWeights;
    use mahbot_rlx_ir::{DType, Shape};

    #[test]
    fn minimal_embed_flow() {
        let mut w = MapWeights::default();
        w.insert("embed.weight", vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]);

        let flow = ModelFlow::new("smoke")
            .input("ids", Shape::new(&[1, 2], DType::F32))
            .embed("embed.weight");

        let built = flow.build(&mut w).unwrap();
        let hir = built.into_hir().unwrap();
        assert!(hir.len() >= 3);
    }

    #[test]
    fn packed_linear_emits_dequant_matmul() {
        use crate::weight::WeightSource;
        use mahbot_rlx_ir::hir::HirOp;
        use mahbot_rlx_ir::quant::QuantScheme;

        // A WeightSource that only serves a GGUF-packed blob (no F32 fallback),
        // so reaching `DequantMatMul` proves `linear` took the packed branch.
        struct PackedOnly {
            in_dim: usize,
            out_dim: usize,
        }
        impl WeightSource for PackedOnly {
            fn take(&mut self, key: &str, _t: bool) -> anyhow::Result<(Vec<f32>, Vec<usize>)> {
                Err(anyhow::anyhow!(
                    "no F32 weight for '{key}' (packed-only source)"
                ))
            }
            fn take_packed(
                &mut self,
                _key: &str,
            ) -> anyhow::Result<Option<crate::GgufPackedLinear>> {
                // Q4_K: 256 elems / 144 bytes per super-block, one block per row.
                let blocks = (self.in_dim / 256).max(1);
                let n_bytes = self.out_dim * blocks * 144;
                Ok(Some(crate::GgufPackedLinear {
                    w_q: vec![0u8; n_bytes].into(),
                    scheme: QuantScheme::GgufQ4K,
                    in_dim: self.in_dim,
                    out_dim: self.out_dim,
                    bias: Vec::new(),
                }))
            }
        }

        let mut w = PackedOnly {
            in_dim: 256,
            out_dim: 8,
        };
        let flow = ModelFlow::new("packed_smoke")
            .input("x", Shape::new(&[1, 1, 256], DType::F32))
            .linear("proj.weight", false);

        let built = flow.build(&mut w).unwrap();

        // Output shape: last dim → out_dim (8), leading dims preserved.
        let ps = built.primary_shape();
        assert_eq!(ps.rank(), 3);
        assert_eq!(ps.dim(2).unwrap_static(), 8);

        // The U8 quant blob rode out as a typed_param (uploaded at session time).
        assert_eq!(built.typed_params.len(), 1);
        assert_eq!(built.typed_params[0].2, DType::U8);
        assert_eq!(built.typed_params[0].1.len(), 8 * 144);

        // The graph carries a fused DequantMatMul — not a plain MatMul.
        let hir = built.into_hir().unwrap();
        let has_dqmm = hir
            .nodes()
            .iter()
            .any(|n| matches!(&n.op, HirOp::DequantMatMul { .. }));
        assert!(has_dqmm, "packed linear must emit a DequantMatMul node");
    }

    /// A source that declares a packed weight's length without carrying its bytes — a
    /// loader that binds them at session time — still declares the parameter at that
    /// length: the U8 param's shape is the blob's byte length, and the build allocates
    /// nothing for it. A zero-length parameter here would disable every re-upload skip
    /// downstream while the graph kept compiling, which is what this pins.
    #[test]
    fn a_declared_packed_blob_declares_its_length_and_carries_no_bytes() {
        use crate::weight::WeightSource;
        use mahbot_rlx_ir::quant::QuantScheme;

        struct Declared {
            in_dim: usize,
            out_dim: usize,
        }
        impl WeightSource for Declared {
            fn take(&mut self, key: &str, _t: bool) -> anyhow::Result<(Vec<f32>, Vec<usize>)> {
                Err(anyhow::anyhow!(
                    "no F32 weight for '{key}' (declared-only source)"
                ))
            }
            fn take_packed(
                &mut self,
                _key: &str,
            ) -> anyhow::Result<Option<crate::GgufPackedLinear>> {
                let blocks = (self.in_dim / 256).max(1);
                Ok(Some(crate::GgufPackedLinear {
                    w_q: crate::PackedBlob::declared(self.out_dim * blocks * 144),
                    scheme: QuantScheme::GgufQ4K,
                    in_dim: self.in_dim,
                    out_dim: self.out_dim,
                    bias: Vec::new(),
                }))
            }
        }

        let mut w = Declared {
            in_dim: 256,
            out_dim: 8,
        };
        let built = ModelFlow::new("declared_packed_smoke")
            .input("x", Shape::new(&[1, 1, 256], DType::F32))
            .linear("proj.weight", false)
            .build(&mut w)
            .unwrap();

        assert_eq!(built.typed_params.len(), 1);
        let (name, bytes, dtype) = &built.typed_params[0];
        assert_eq!(name, "proj.weight\0q");
        assert_eq!(*dtype, DType::U8);
        assert!(bytes.is_empty(), "the declaration carries no bytes");
        // The graph, not the HIR: a compile reads the parameter's length off the graph it
        // compiles, and a conversion that reshaped or dropped the param would leave the
        // declaration zero-length with nothing failing until the compile's guard ran.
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

    #[test]
    fn custom_stage_passthrough() {
        let mut w = MapWeights::default();
        w.insert("embed.weight", vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]);

        let flow = ModelFlow::new("custom")
            .input("ids", Shape::new(&[1, 2], DType::F32))
            .embed("embed.weight")
            .custom(|_emit, input| Ok(input));

        let built = flow.build(&mut w).unwrap();
        assert_eq!(built.primary_shape().rank(), 3);
    }

    #[test]
    fn layer_stack_builds_sequence() {
        let mut w = MapWeights::default();
        w.insert("ln.weight", vec![1.0; 4], vec![4]);

        let stage = LayerStack::named("block")
            .rms_norm("ln.weight", 1e-5)
            .build();

        let flow = ModelFlow::new("stack")
            .input("x", Shape::new(&[1, 2, 4], DType::F32))
            .zero_beta(4)
            .raw_stage(stage);

        let built = flow.build(&mut w).unwrap();
        assert!(built.into_hir().unwrap().len() >= 4);
    }

    #[test]
    fn when_conditional_embed() {
        let mut w = MapWeights::default();
        w.insert("embed.weight", vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]);

        let with_embed = ModelFlow::new("cond")
            .input("ids", Shape::new(&[1, 2], DType::F32))
            .when(true, |f| f.embed("embed.weight"))
            .build(&mut w)
            .unwrap();
        assert!(with_embed.into_hir().unwrap().len() >= 3);

        let mut w2 = MapWeights::default();
        w2.insert("embed.weight", vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]);
        let skipped = ModelFlow::new("cond")
            .input("ids", Shape::new(&[1, 2], DType::F32))
            .when(false, |f| f.embed("embed.weight"))
            .build(&mut w2)
            .unwrap();
        // Skipped embed — graph is input-only passthrough.
        assert_eq!(skipped.into_hir().unwrap().len(), 1);
    }
}
