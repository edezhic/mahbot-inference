// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Flow context — internal HIR emission surface (not for model authors).

use std::collections::HashMap;

use anyhow::Result;
use mahbot_rlx_ir::hir::{HirModule, HirMut, HirNodeId};
use mahbot_rlx_ir::op::Activation;
use mahbot_rlx_ir::quant::QuantScheme;
use mahbot_rlx_ir::{DType, Dim, GraphModule, HirGraphExt, Shape};

use crate::GgufPackedLinear;
use crate::profile::CompileProfile;
use crate::value::FlowValue;
use crate::weight::WeightSource;

/// Whether this process computes in f64 (`RLX_NUMBER_FORMAT=f64` / `f64x2`).
pub fn f64_format() -> bool {
    use mahbot_rlx_ir::NumberFormat;
    mahbot_rlx_ir::env::var("RLX_NUMBER_FORMAT")
        .and_then(|s| s.parse::<NumberFormat>().ok())
        .is_some_and(|f| matches!(f, NumberFormat::F64 | NumberFormat::F64x2))
}

/// Handles for a [`Op::GatedDeltaNet`](mahbot_rlx_ir::Op::GatedDeltaNet) carry scan.
#[derive(Debug, Clone, Copy)]
pub struct GdnInputSlots {
    pub q: HirNodeId,
    pub k: HirNodeId,
    pub v: HirNodeId,
    pub g: HirNodeId,
    pub beta: HirNodeId,
}

/// Cross-stage shared handles (RoPE tables, zero-beta, tied embed, …).
#[derive(Debug, Default)]
pub struct FlowState {
    pub rope_cos: Option<HirNodeId>,
    pub rope_sin: Option<HirNodeId>,
    pub zero_beta: Option<HirNodeId>,
    pub embed_weight: Option<HirNodeId>,
    pub hidden_shape: Option<Shape>,
    pub decode: Option<DecodeBindings>,
    pub residual_skip: Option<HirNodeId>,
    pub residual_shape: Option<Shape>,
    /// Named tensor streams (`img`, `txt`, …) for multi-stream models.
    pub streams: HashMap<String, FlowValue>,
    /// Graph inputs beyond the primary tensor flow (`encoder`, `temb`, …).
    pub inputs: HashMap<String, (HirNodeId, Shape)>,
    /// Named scalar/tensor node refs (RoPE tables, mod params, carry state, …).
    pub named: HashMap<String, HirNodeId>,
    /// Last-published GDN q/k/v/g/beta handles for [`crate::blocks::GdnScanStage`].
    pub gdn: Option<GdnInputSlots>,
    /// Reuse param nodes when several stages in one layer load the same key.
    pub loaded_params: HashMap<String, HirNodeId>,
    /// Auxiliary graph outputs, appended after the primary output by [`crate::ModelFlow::build`].
    pub side_outputs: Vec<(String, HirNodeId)>,
    /// Packed U8 quant blobs, drained into [`crate::BuiltModel::typed_params`].
    pub typed_params: Vec<(String, Vec<u8>, DType)>,
    /// `None` ⇒ `RLX_WEIGHT_STORAGE`, else f32.
    pub weight_storage: Option<crate::WeightStorage>,
    /// Trap: a second `take_packed` on a consuming loader sees `None` and would wrongly fall back to F32, so a shared projection reuses this entry.
    pub packed_linears: HashMap<String, (HirNodeId, usize, QuantScheme)>,
}

/// KV-cache decode inputs bound by [`crate::blocks::BindDecodeInputsStage`].
#[derive(Debug, Clone)]
pub struct DecodeBindings {
    pub cos: HirNodeId,
    pub sin: HirNodeId,
    pub mask: Option<HirNodeId>,
    pub past_k: Vec<HirNodeId>,
    pub past_v: Vec<HirNodeId>,
    /// How many rows of `past_k`/`past_v` hold real history.
    ///
    /// Trap: `None` means axis 1 IS the history; `Some(n)` means spare capacity, so
    /// a step writes row `n` in place. A capacity-shaped cache and a history-shaped
    /// one are the same tensor, so the caller must state which.
    pub past_len: Option<usize>,
}

/// Internal builder context.
pub struct FlowCtx<'a> {
    pub(crate) module: GraphModule,
    pub(crate) params: &'a mut HashMap<String, Vec<f32>>,
    pub(crate) weights: &'a mut dyn WeightSource,
    pub(crate) profile: &'a CompileProfile,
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

    pub fn load_param(&mut self, key: &str, transpose: bool) -> Result<HirNodeId> {
        self.load_param_typed(key, transpose, DType::F32)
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

    /// [`Self::synth_param`] from f64 values.
    pub fn synth_param_f64(&mut self, name: &str, data: &[f64], shape: Shape) -> HirNodeId {
        let hi = data.iter().map(|&x| x as f32).collect();
        let id = self.synth_param(name, hi, shape.clone());
        if !f64_format() {
            return id;
        }
        let lo = data
            .iter()
            .map(|&x| (x - (x as f32) as f64) as f32)
            .collect();
        let lo_id = self.synth_param(&format!("{name}.lo"), lo, shape);
        HirMut::new(self.hir()).add(id, lo_id)
    }

    pub fn synth_zeros(&mut self, name: &str, len: usize) -> HirNodeId {
        self.synth_param(name, vec![0f32; len], Shape::new(&[len], DType::F32))
    }

    pub fn input(&mut self, name: &str, shape: Shape) -> HirNodeId {
        self.hir().input(name, shape)
    }

    pub fn wrap(&self, id: HirNodeId, shape: Shape) -> FlowValue {
        FlowValue::new(id, shape)
    }
}

/// A linear projection weight resolved up front, for emission inside a hand-rolled [`HirMut`] block that cannot borrow the ctx again.
pub enum LinearWeight {
    /// Dense F32/F16 weight param → plain `mm`.
    Dense(HirNodeId),
    /// Packed U8 quant blob → fused `DequantMatMul`.
    Packed {
        wq: HirNodeId,
        out_dim: usize,
        scheme: QuantScheme,
    },
}

impl LinearWeight {
    /// Emit `input @ W` into `gb`; the GGUF blob is `[out_dim, in_dim]` and the op transposes internally.
    pub fn emit(&self, gb: &mut HirMut<'_>, input: HirNodeId) -> HirNodeId {
        match *self {
            LinearWeight::Dense(w) => gb.mm(input, w),
            LinearWeight::Packed {
                wq,
                out_dim,
                scheme,
            } => {
                let out = gb.shape(input).clone();
                let last = out.rank() - 1;
                let out = out.with_dim(last, Dim::Static(out_dim));
                gb.0.dequant_matmul(input, wq, None, None, scheme, out)
            }
        }
    }
}

/// Result of [`FlowCtx::resolve_linear_fused`]: one combined GEMV to split by `dims`, or projections that could not be fused.
pub enum FusedProj {
    Fused {
        weight: LinearWeight,
        dims: Vec<usize>,
    },
    Separate(Vec<LinearWeight>),
}

/// Primitive builders for [`crate::LayerStage`] authors.
impl FlowCtx<'_> {
    /// Load a weight as a [`FlowValue`] (param node + its shape).
    pub fn param(&mut self, key: &str, transpose: bool) -> Result<FlowValue> {
        let id = self.load_param(key, transpose)?;
        let shape = self.node_shape(id)?;
        Ok(self.wrap(id, shape))
    }

    /// Matrix multiply `lhs @ rhs`.
    pub fn matmul(&mut self, lhs: &FlowValue, rhs: &FlowValue) -> FlowValue {
        self.binary_shaped(|gb| gb.mm(lhs.id, rhs.id))
    }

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
    pub(crate) fn register_packed_linear(
        &mut self,
        input: &FlowValue,
        weight_key: &str,
        packed: GgufPackedLinear,
    ) -> Result<FlowValue> {
        let GgufPackedLinear {
            w_q,
            scheme,
            out_dim,
            ..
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

    /// Resolve a projection weight for a hand-rolled [`HirMut`] block (see `LinearWeight`); mirrors [`Self::linear`]'s packed dispatch.
    pub fn resolve_linear(
        &mut self,
        key: &str,
        transpose: bool,
        dtype: DType,
    ) -> Result<LinearWeight> {
        if let Some(packed) = self.weights.take_packed(key)? {
            let GgufPackedLinear {
                w_q,
                scheme,
                out_dim,
                ..
            } = packed;
            let wq_key = format!("{key}\0q");
            let shape = Shape::new(&[w_q.len], DType::U8);
            let wq = self.synth_typed_param(&wq_key, w_q.into_bytes(), shape);
            return Ok(LinearWeight::Packed {
                wq,
                out_dim,
                scheme,
            });
        }
        // An F32 request is "no explicit choice": `WeightStorage` decides.
        Ok(LinearWeight::Dense(if dtype == DType::F32 {
            self.load_matrix(key, transpose)?
        } else {
            self.load_param_typed(key, transpose, dtype)?
        }))
    }

    /// Fused multi-projection resolve: concatenate several packed weights that share an input dim and quant scheme (q/k/v from one hidden) into ONE `DequantMatMul`, returning each part's `out_dim` to split the result.
    pub fn resolve_linear_fused(
        &mut self,
        keys: &[&str],
        transpose: bool,
        dtype: DType,
    ) -> Result<FusedProj> {
        // Trap: `take_packed` CONSUMES on a GGUF source, so the caller must not also `resolve_linear` these keys.
        match self.weights.take_packed(keys[0])? {
            Some(first) => {
                let mut parts = vec![first];
                for &key in &keys[1..] {
                    parts.push(self.weights.take_packed(key)?.ok_or_else(|| {
                        anyhow::anyhow!("resolve_linear_fused: mixed packed/dense for {keys:?}")
                    })?);
                }
                let scheme = parts[0].scheme;
                if parts.iter().all(|p| p.scheme == scheme) {
                    // Uniform scheme → byte-concat the [out_i, in] blobs → one GEMV.
                    let mut dims = Vec::with_capacity(keys.len());
                    let mut bytes = Vec::new();
                    for p in &parts {
                        // A declared blob has no bytes to join; refuse by name.
                        let Some(part) = p.w_q.carried_bytes() else {
                            anyhow::bail!(
                                "resolve_linear_fused: `{:?}` is declared packed without \
                                 carrying its bytes, and the flow concatenates the parts' \
                                 own bytes",
                                keys
                            );
                        };
                        dims.push(p.out_dim);
                        bytes.extend_from_slice(part);
                    }
                    let out_dim: usize = dims.iter().sum();
                    let wq_key = format!("{}\0fused", keys[0]);
                    let shape = Shape::new(&[bytes.len()], DType::U8);
                    let wq = self.synth_typed_param(&wq_key, bytes, shape);
                    Ok(FusedProj::Fused {
                        weight: LinearWeight::Packed {
                            wq,
                            out_dim,
                            scheme,
                        },
                        dims,
                    })
                } else {
                    // Mixed K-quant schemes (Q4_K_M) cannot be concatenated.
                    let mut ws = Vec::with_capacity(keys.len());
                    for (i, p) in parts.into_iter().enumerate() {
                        let wq_key = format!("{}\0q", keys[i]);
                        let shape = Shape::new(&[p.w_q.len], DType::U8);
                        let wq = self.synth_typed_param(&wq_key, p.w_q.into_bytes(), shape);
                        ws.push(LinearWeight::Packed {
                            wq,
                            out_dim: p.out_dim,
                            scheme: p.scheme,
                        });
                    }
                    Ok(FusedProj::Separate(ws))
                }
            }
            // Under a half `WeightStorage`, an F32 request resolves per key.
            None if dtype == DType::F32
                && self.state.weight_storage() != crate::WeightStorage::F32 =>
            {
                let mut ws = Vec::with_capacity(keys.len());
                for &key in keys {
                    ws.push(LinearWeight::Dense(self.load_matrix(key, transpose)?));
                }
                Ok(FusedProj::Separate(ws))
            }
            None if dtype == DType::BF16 => {
                // BF16 stays separate: a `Concat` of packed BF16 params is misread on a backend that widens BF16 activations (wgpu).
                let mut ws = Vec::with_capacity(keys.len());
                for &key in keys {
                    ws.push(LinearWeight::Dense(
                        self.load_param_typed(key, transpose, dtype)?,
                    ));
                }
                Ok(FusedProj::Separate(ws))
            }
            None => {
                // Dense: concat the [in, out_i] weight nodes along the out axis.
                let mut nodes = Vec::with_capacity(keys.len());
                let mut dims = Vec::with_capacity(keys.len());
                for &key in keys {
                    let n = self.load_param_typed(key, transpose, dtype)?;
                    match self.node_shape(n)?.dims().last() {
                        Some(Dim::Static(d)) => dims.push(*d),
                        _ => {
                            // Unknown out dim → emit unfused rather than guess.
                            let mut ws: Vec<LinearWeight> =
                                nodes.into_iter().map(LinearWeight::Dense).collect();
                            ws.push(LinearWeight::Dense(n));
                            for &k2 in &keys[ws.len()..] {
                                ws.push(LinearWeight::Dense(
                                    self.load_param_typed(k2, transpose, dtype)?,
                                ));
                            }
                            return Ok(FusedProj::Separate(ws));
                        }
                    }
                    nodes.push(n);
                }
                let last_ax = self.node_shape(nodes[0])?.rank() - 1;
                let concat = HirMut::new(self.hir()).concat_(nodes, last_ax);
                Ok(FusedProj::Fused {
                    weight: LinearWeight::Dense(concat),
                    dims,
                })
            }
        }
    }

    /// Elementwise add, broadcasting.
    pub fn add(&mut self, a: &FlowValue, b: &FlowValue) -> FlowValue {
        self.binary_shaped(|gb| gb.add(a.id, b.id))
    }

    /// Elementwise subtract, broadcasting.
    pub fn sub(&mut self, a: &FlowValue, b: &FlowValue) -> FlowValue {
        self.binary_shaped(|gb| gb.sub(a.id, b.id))
    }

    /// Elementwise multiply, broadcasting.
    pub fn mul(&mut self, a: &FlowValue, b: &FlowValue) -> FlowValue {
        self.binary_shaped(|gb| gb.mul(a.id, b.id))
    }

    /// Residual add: [`add`](Self::add) reading as `input + skip`.
    pub fn residual(&mut self, input: &FlowValue, skip: &FlowValue) -> FlowValue {
        self.add(input, skip)
    }

    /// Apply an [`Activation`] (shape-preserving).
    pub fn activation(&mut self, act: Activation, input: &FlowValue) -> FlowValue {
        let shape = input.shape.clone();
        let out = shape.clone();
        let id = {
            let mut gb = HirMut::new(self.hir());
            gb.activation(act, input.id, out)
        };
        self.wrap(id, shape)
    }

    /// ReLU.
    pub fn relu(&mut self, input: &FlowValue) -> FlowValue {
        self.activation(Activation::Relu, input)
    }

    /// GELU.
    pub fn gelu(&mut self, input: &FlowValue) -> FlowValue {
        self.activation(Activation::Gelu, input)
    }

    /// SiLU.
    pub fn silu(&mut self, input: &FlowValue) -> FlowValue {
        self.activation(Activation::Silu, input)
    }

    /// RMSNorm over the last axis, reusing (or provisioning) the zero-beta slot.
    pub fn rms_norm(&mut self, input: &FlowValue, gamma_key: &str, eps: f32) -> Result<FlowValue> {
        let gamma = self.load_param(gamma_key, false)?;
        let zero_beta = match self.state.zero_beta {
            Some(z) => z,
            None => {
                let gs = self.node_shape(gamma)?;
                let len = gs.dim(gs.rank().saturating_sub(1)).unwrap_static();
                let z = self.synth_zeros("__flow_zero_beta", len);
                self.state.zero_beta = Some(z);
                z
            }
        };
        let shape = input.shape.clone();
        let id = {
            let mut gb = HirMut::new(self.hir());
            gb.rms_norm(input.id, gamma, zero_beta, eps)
        };
        Ok(self.wrap(id, shape))
    }

    /// Cast to a different dtype.
    pub fn cast(&mut self, input: &FlowValue, to: DType) -> FlowValue {
        self.binary_shaped(|gb| gb.cast(input.id, to))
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
    /// The weight storage in force: the flow's setting, else `RLX_WEIGHT_STORAGE`.
    pub fn weight_storage(&self) -> crate::WeightStorage {
        self.weight_storage
            .or_else(crate::WeightStorage::from_env)
            .unwrap_or(crate::WeightStorage::F32)
    }
}

/// Load a matmul weight under the flow's [`crate::WeightStorage`]: a rank-2 tensor resolving to f16 / bf16 becomes a param of that dtype, else f32.
pub(crate) fn load_matrix_into(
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
