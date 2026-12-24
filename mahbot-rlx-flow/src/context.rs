// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Flow context — internal HIR emission surface (not for model authors).

use std::collections::HashMap;

use anyhow::Result;
use mahbot_rlx_ir::hir::{HirModule, HirMut, HirNodeId};
use mahbot_rlx_ir::quant::QuantScheme;
use mahbot_rlx_ir::{DType, Dim, GraphModule, HirGraphExt, Shape};

use crate::GgufPackedLinear;
use crate::value::FlowValue;
use crate::weight::WeightSource;

/// Cross-stage shared handles (loaded params, side outputs, packed linears).
#[derive(Debug)]
pub struct FlowState {
    /// Reuse param nodes when several stages in one layer load the same key.
    pub loaded_params: HashMap<String, HirNodeId>,
    /// Auxiliary graph outputs, appended after the primary output by [`crate::ModelFlow::build`].
    pub side_outputs: Vec<(String, HirNodeId)>,
    /// Packed U8 quant blobs, drained into [`crate::BuiltModel::typed_params`].
    pub typed_params: Vec<(String, Vec<u8>, DType)>,
    /// `RLX_WEIGHT_STORAGE`, else f32.
    pub weight_storage: crate::WeightStorage,
    /// Trap: a second `take_packed` on a consuming loader sees `None` and would wrongly fall back to F32, so a shared projection reuses this entry.
    pub packed_linears: HashMap<String, (HirNodeId, usize, QuantScheme)>,
}

impl Default for FlowState {
    fn default() -> Self {
        Self {
            loaded_params: HashMap::new(),
            side_outputs: Vec::new(),
            typed_params: Vec::new(),
            weight_storage: crate::WeightStorage::from_env().unwrap_or(crate::WeightStorage::F32),
            packed_linears: HashMap::new(),
        }
    }
}

/// Internal builder context.
pub struct FlowCtx<'a> {
    pub(crate) module: GraphModule,
    pub(crate) params: &'a mut HashMap<String, Vec<f32>>,
    pub(crate) weights: &'a mut dyn WeightSource,
    pub(crate) state: &'a mut FlowState,
}

impl FlowCtx<'_> {
    pub fn hir(&mut self) -> &mut HirModule {
        self.module
            .as_hir_mut()
            .expect("flow context requires HIR stage")
    }

    pub fn node_shape(&self, id: HirNodeId) -> Result<Shape> {
        Ok(self
            .module
            .as_hir()
            .ok_or_else(|| anyhow::anyhow!("flow context requires HIR stage"))?
            .node(id)
            .shape
            .clone())
    }

    /// Load a matmul weight matrix under the flow's [`WeightStorage`](crate::WeightStorage); use for the `B` of a matmul only.
    pub fn load_matrix(&mut self, key: &str, transpose: bool) -> Result<HirNodeId> {
        let hir = self
            .module
            .as_hir_mut()
            .ok_or_else(|| anyhow::anyhow!("flow context requires HIR stage"))?;
        load_matrix_into(hir, self.params, self.weights, self.state, key, transpose)
    }

    /// Load a param with an explicit graph dtype; `F16`/`BF16` are narrowed from the f32 `params` map at bind time.
    pub fn load_param_typed(
        &mut self,
        key: &str,
        transpose: bool,
        dtype: DType,
    ) -> Result<HirNodeId> {
        let cache_key = param_cache_key(key, transpose);
        if let Some(&id) = self.state.loaded_params.get(&cache_key) {
            return Ok(id);
        }
        let (data, shape) = self.weights.take(key, transpose)?;
        let ir_shape = Shape::new(&shape, dtype);
        let id = self.hir().param(key, ir_shape);
        self.params.insert(key.to_string(), data);
        self.state.loaded_params.insert(cache_key, id);
        Ok(id)
    }

    pub fn synth_param(&mut self, name: &str, data: Vec<f32>, shape: Shape) -> HirNodeId {
        let id = self.hir().param(name, shape);
        self.params.insert(name.to_string(), data);
        id
    }

    /// A `Param` whose bytes are not f32 (a packed blob).
    pub fn synth_typed_param(&mut self, name: &str, bytes: Vec<u8>, shape: Shape) -> HirNodeId {
        let dtype = shape.dtype();
        let id = self.hir().param(name, shape);
        self.state
            .typed_params
            .push((name.to_string(), bytes, dtype));
        id
    }

    pub fn input(&mut self, name: &str, shape: Shape) -> HirNodeId {
        self.hir().input(name, shape)
    }

    pub fn wrap(&self, id: HirNodeId, shape: Shape) -> FlowValue {
        FlowValue::new(id, shape)
    }
}

/// Primitive builders for [`crate::LayerStage`] authors.
impl FlowCtx<'_> {
    /// Linear projection `input @ W[weight_key]`.
    pub fn linear(
        &mut self,
        input: &FlowValue,
        weight_key: &str,
        transpose: bool,
    ) -> Result<FlowValue> {
        // Reuse a registered packed projection; re-`take_packed` would consume.
        if let Some(&(wq_id, out_dim, scheme)) = self.state.packed_linears.get(weight_key) {
            return self.emit_dequant(input, weight_key, wq_id, out_dim, scheme);
        }
        if let Some(packed) = self.weights.take_packed(weight_key)? {
            return self.register_packed_linear(input, weight_key, packed);
        }
        let w = self.load_matrix(weight_key, transpose)?;
        Ok(self.binary_shaped(|gb| gb.mm(input.id, w)))
    }

    /// First load of a packed weight: register the U8 blob, remember it, emit.
    fn register_packed_linear(
        &mut self,
        input: &FlowValue,
        weight_key: &str,
        packed: GgufPackedLinear,
    ) -> Result<FlowValue> {
        let GgufPackedLinear {
            w_q,
            scheme,
            out_dim,
        } = packed;
        let wq_key = format!("{weight_key}\0q");
        // Declared even when the source carries no bytes: it is what the parameter is placed and compared at.
        let wq_shape = Shape::new(&[w_q.len], DType::U8);
        let wq_id = self.synth_typed_param(&wq_key, w_q.into_bytes(), wq_shape);
        self.state
            .packed_linears
            .insert(weight_key.to_string(), (wq_id, out_dim, scheme));
        self.emit_dequant(input, weight_key, wq_id, out_dim, scheme)
    }

    /// Emit a fused `DequantMatMul` for a registered packed weight: the last dim becomes `out_dim`, leading dims (including a dynamic `m`) are preserved.
    fn emit_dequant(
        &mut self,
        input: &FlowValue,
        weight_key: &str,
        wq_id: HirNodeId,
        out_dim: usize,
        scheme: QuantScheme,
    ) -> Result<FlowValue> {
        if input.shape.rank() == 0 {
            return Err(anyhow::anyhow!(
                "linear: cannot project scalar input for '{weight_key}'"
            ));
        }
        let mut dims: Vec<Dim> = input.shape.dims().to_vec();
        let last = dims.len() - 1;
        dims[last] = Dim::Static(out_dim);
        let out_shape = Shape::from_dims(&dims, input.shape.dtype());
        let out_for_op = out_shape.clone();
        let id = self
            .hir()
            .dequant_matmul(input.id, wq_id, None, None, scheme, out_for_op);
        Ok(self.wrap(id, out_shape))
    }

    /// Publish an auxiliary graph output (KV cache tap, aux head).
    pub fn publish_side_output(&mut self, name: impl Into<String>, value: &FlowValue) {
        self.state.side_outputs.push((name.into(), value.id));
    }

    /// Emit a node via `build` and wrap it with its inferred shape.
    fn binary_shaped(&mut self, build: impl FnOnce(&mut HirMut<'_>) -> HirNodeId) -> FlowValue {
        let (id, shape) = {
            let mut gb = HirMut::new(self.hir());
            let id = build(&mut gb);
            (id, gb.shape(id).clone())
        };
        self.wrap(id, shape)
    }
}

impl FlowState {
    /// The weight storage in force.
    pub fn weight_storage(&self) -> crate::WeightStorage {
        self.weight_storage
    }
}

/// Load a matmul weight under the flow's [`crate::WeightStorage`]: a rank-2 tensor resolving to f16 / bf16 becomes a param of that dtype, else f32.
fn load_matrix_into(
    hir: &mut HirModule,
    params: &mut HashMap<String, Vec<f32>>,
    weights: &mut dyn WeightSource,
    state: &mut FlowState,
    key: &str,
    transpose: bool,
) -> Result<HirNodeId> {
    let cache_key = param_cache_key(key, transpose);
    if let Some(&id) = state.loaded_params.get(&cache_key) {
        return Ok(id);
    }
    let stored = weights.stored_dtype(key);
    let dtype = state.weight_storage().resolve(stored);
    if matches!(dtype, DType::F16 | DType::BF16) && stored == Some(dtype) {
        if let Some((bytes, shape)) = weights.take_half(key, transpose)? {
            anyhow::ensure!(
                shape.len() == 2 && bytes.len() == 2 * shape.iter().product::<usize>(),
                "take_half `{key}`: {} bytes for shape {shape:?}",
                bytes.len()
            );
            let id = hir.param(key, Shape::new(&shape, dtype));
            state.typed_params.push((key.to_string(), bytes, dtype));
            state.loaded_params.insert(cache_key, id);
            return Ok(id);
        }
    }
    let (data, shape) = weights.take(key, transpose)?;
    let half = matches!(dtype, DType::F16 | DType::BF16) && shape.len() == 2;
    let id = hir.param(
        key,
        Shape::new(&shape, if half { dtype } else { DType::F32 }),
    );
    params.insert(key.to_string(), data);
    state.loaded_params.insert(cache_key, id);
    Ok(id)
}

fn param_cache_key(key: &str, transpose: bool) -> String {
    if transpose {
        format!("{key}\0t")
    } else {
        key.to_string()
    }
}
