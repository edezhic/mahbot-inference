// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Weights as the graphs declare them — packed bytes, host f32, or F16 widened at the device write.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use mahbot_rlx_flow::{FlowCtx, GgufPackedLinear, PackedBlob, WeightSource};
use mahbot_rlx_gguf::bytes_for_public;
use mahbot_rlx_ir::hir::{HirGraphExt, HirMut};
use mahbot_rlx_ir::op::{Activation, MaskKind, PadMode, ReduceOp};
use mahbot_rlx_ir::{DType, Dim, HirNodeId, HirOp, Op, Shape};

use crate::host_width::Layout;
use crate::loader::{self, Model, Store};

// The build record is per thread: a build and the compile that binds its parameters must not be
// split across threads, and two builds at once must not hand one model's weights another's scope.
thread_local! {
    static ORIGINS: std::cell::RefCell<Option<std::collections::HashMap<String, Arc<str>>>> =
        const { std::cell::RefCell::new(None) };
    static PLACEHOLDERS: std::cell::RefCell<Option<HashSet<String>>> =
        const { std::cell::RefCell::new(None) };
    static FUSED: std::cell::RefCell<Option<std::collections::HashMap<String, Fused>>> =
        const { std::cell::RefCell::new(None) };
    static BOUND: std::cell::RefCell<Option<std::collections::HashMap<String, Arc<Model>>>> =
        const { std::cell::RefCell::new(None) };
    static HOST_WIDTH: std::cell::RefCell<Option<HashMap<String, HostWidth>>> =
        const { std::cell::RefCell::new(None) };
}

pub(crate) struct HostWidth {
    pub model: Arc<Model>,
    pub key: String,
    pub file: mahbot_rlx_gguf::GgmlType,
    pub layout: Layout,
}

#[derive(Clone)]
pub struct Fused {
    pub model: Arc<Model>,
    pub parts: Vec<String>,
}

fn note_placeholder(key: &str) {
    let name = bare_name(key);
    PLACEHOLDERS.with(|cell| {
        cell.borrow_mut()
            .get_or_insert_with(HashSet::new)
            .insert(name.to_string());
    });
}

fn note_fused(key: &str, fused: Fused) {
    let name = bare_name(key);
    FUSED.with(|cell| {
        cell.borrow_mut()
            .get_or_insert_with(Default::default)
            .insert(name.to_string(), fused);
    });
}

pub fn fused_of(key: &str) -> Option<Fused> {
    FUSED.with(|cell| cell.borrow().as_ref()?.get(bare_name(key)).cloned())
}

fn note_bound(key: &str, model: &Arc<Model>) {
    BOUND.with(|cell| {
        cell.borrow_mut()
            .get_or_insert_with(Default::default)
            .insert(bare_name(key).to_string(), Arc::clone(model));
    });
}

pub fn bound_weight(name: &str) -> Option<(Arc<Model>, String)> {
    let key = name.strip_suffix("\0q")?;
    let model = BOUND.with(|cell| cell.borrow().as_ref()?.get(bare_name(name)).cloned())?;
    model.has(key).then(|| (model, key.to_string()))
}

pub fn is_placeholder(key: &str) -> bool {
    PLACEHOLDERS.with(|cell| {
        cell.borrow()
            .as_ref()
            .is_some_and(|names| names.contains(bare_name(key)))
    })
}

/// Whether `name` is a parameter whose bytes came from a model file rather than one the build
/// generated (a RoPE table, a zeros block).
pub fn is_model_weight(origins: &HashMap<String, Arc<str>>, name: &str) -> bool {
    origins.contains_key(bare_name(name))
}

/// The file-backed model-weight bytes of the build whose origins are current on this thread. This
/// is the same test [`crate::graphs::Runner::weights_bytes`] applies when it compiles; generated
/// parameters stay with graph work on both the planned and compiled sides.
pub(crate) fn built_weights_bytes(graph: &mahbot_rlx_ir::Graph) -> u64 {
    let origins = peek_origins().unwrap_or_default();
    graph
        .nodes()
        .iter()
        .filter_map(|node| match &node.op {
            Op::Param { name } if is_model_weight(&origins, name) => {
                Some(node.shape.size_bytes().unwrap_or(0) as u64)
            }
            _ => None,
        })
        .sum()
}

fn note_host_width(key: &str, width: HostWidth) {
    let name = bare_name(key);
    HOST_WIDTH.with(|cell| {
        cell.borrow_mut()
            .get_or_insert_with(HashMap::new)
            .insert(name.to_string(), width);
    });
}

pub(crate) fn take_host_width() -> HashMap<String, HostWidth> {
    HOST_WIDTH
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_default()
}

pub fn host_width_reads() -> Vec<(String, Arc<Model>, String)> {
    let mut reads: Vec<(String, Arc<Model>, String)> = HOST_WIDTH.with(|cell| {
        cell.borrow()
            .as_ref()
            .map(|widths| {
                widths
                    .iter()
                    .map(|(name, width)| {
                        (name.clone(), Arc::clone(&width.model), width.key.clone())
                    })
                    .collect()
            })
            .unwrap_or_default()
    });
    reads.sort_by(|a, b| a.0.cmp(&b.0));
    reads
}

pub fn placeholders() -> Vec<String> {
    let mut names: Vec<String> = PLACEHOLDERS.with(|cell| {
        cell.borrow()
            .as_ref()
            .map(|names| names.iter().cloned().collect())
            .unwrap_or_default()
    });
    names.sort();
    names
}

fn origin_label(model: &Model) -> Arc<str> {
    Arc::from(model.path.display().to_string())
}

fn bare_name(key: &str) -> &str {
    let key = key.split('\0').next().unwrap_or(key);
    split_step(key).map_or(key, |(name, _)| name)
}

fn note_origin(key: &str, model: &Model) {
    note_origin_label(key, &origin_label(model));
}

fn note_origin_label(key: &str, label: &Arc<str>) {
    let name = bare_name(key);
    ORIGINS.with(|cell| {
        cell.borrow_mut()
            .get_or_insert_with(Default::default)
            .insert(name.to_string(), Arc::clone(label));
    });
}

/// The one file every weight this build declared came from, or `None` when there is not one.
/// `past_generated` skips the parameters with no recorded origin — the ones the build generated
/// rather than read — which only a build that asked for
/// [`mahbot_rlx_flow::ModelFlow::share_past_generated`] may do.
pub fn scope_of<'a>(
    names: impl Iterator<Item = &'a str>,
    past_generated: bool,
) -> Option<Arc<str>> {
    let origins = peek_origins()?;
    let mut scope: Option<&Arc<str>> = None;
    for name in names {
        let Some(this) = origins.get(bare_name(name)) else {
            if past_generated {
                continue;
            }
            return None;
        };
        match scope {
            Some(known) if known.as_ref() != this.as_ref() => return None,
            Some(_) => {}
            None => scope = Some(this),
        }
    }
    scope.cloned()
}

fn peek_origins() -> Option<HashMap<String, Arc<str>>> {
    ORIGINS.with(|cell| cell.borrow().clone())
}

pub fn take_origins() -> HashMap<String, Arc<str>> {
    ORIGINS
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_default()
}

pub fn clear_weight_caches() {
    cached().lock().unwrap_or_else(|e| e.into_inner()).clear();
    FUSED.with(|cell| *cell.borrow_mut() = None);
    BOUND.with(|cell| *cell.borrow_mut() = None);
    HOST_WIDTH.with(|cell| *cell.borrow_mut() = None);
    SEEN.get_or_init(|| std::sync::Mutex::new(HashSet::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    ORIGINS.with(|cell| *cell.borrow_mut() = None);
}

pub fn clear_origins() {
    ORIGINS.with(|cell| *cell.borrow_mut() = None);
    FUSED.with(|cell| *cell.borrow_mut() = None);
    BOUND.with(|cell| *cell.borrow_mut() = None);
    HOST_WIDTH.with(|cell| *cell.borrow_mut() = None);
    PLACEHOLDERS.with(|cell| *cell.borrow_mut() = None);
    crate::host_width::forget();
}

pub struct LoaderWeights {
    pub model: Arc<Model>,
    fused: HashMap<String, FusePlan>,
}

impl LoaderWeights {
    pub fn new(model: Arc<Model>) -> Self {
        clear_origins();
        Self::of(model)
    }

    fn of(model: Arc<Model>) -> Self {
        Self {
            model,
            fused: HashMap::new(),
        }
    }

    pub fn fuse_packed(&mut self, name: &str, keys: &[&str]) -> Result<bool> {
        let Some(plan) = self.fuse_plan(keys)? else {
            return Ok(false);
        };
        self.fused.insert(name.to_string(), plan);
        Ok(true)
    }

    fn fuse_plan(&self, keys: &[&str]) -> Result<Option<FusePlan>> {
        let (mut scheme, mut in_dim, mut out_dim, mut total) = (None, None, 0usize, 0usize);
        for &key in keys {
            if split_step(key).is_some() {
                return Ok(None);
            }
            let p = self.model.plan(key)?;
            if p.store != Store::Packed {
                return Ok(None);
            }
            let Some(n) = bytes_for_public(p.file, p.ggml_shape[0] * p.ggml_shape[1]) else {
                return Ok(None);
            };
            let Some(q) = loader::quant_of(p.file) else {
                return Ok(None);
            };
            let (i, o) = p.in_out();
            match (scheme, in_dim) {
                (Some(known), Some(known_in)) if known != q || known_in != i => return Ok(None),
                (Some(_), Some(_)) => {}
                _ => {
                    scheme = Some(q);
                    in_dim = Some(i);
                }
            }
            total += n;
            out_dim += o;
        }
        Ok(match (scheme, in_dim) {
            (Some(scheme), Some(in_dim)) => Some(FusePlan {
                scheme,
                in_dim,
                out_dim,
                total,
                parts: keys.iter().map(|key| (*key).to_string()).collect(),
            }),
            _ => None,
        })
    }
}

struct FusePlan {
    scheme: mahbot_rlx_ir::quant::QuantScheme,
    in_dim: usize,
    out_dim: usize,
    total: usize,
    parts: Vec<String>,
}

static CACHED: std::sync::OnceLock<std::sync::Mutex<HashMap<(String, String), Kept>>> =
    std::sync::OnceLock::new();

struct Kept {
    values: Arc<Vec<f32>>,
    dims: Vec<usize>,
}

const CACHED_F32_MIN_BYTES: usize = 1 << 20;

static SEEN: std::sync::OnceLock<std::sync::Mutex<HashSet<(String, String)>>> =
    std::sync::OnceLock::new();

fn worth_keeping(model: &Model, key: &str) -> bool {
    let entry = (model.path.display().to_string(), key.to_string());
    match SEEN
        .get_or_init(|| std::sync::Mutex::new(HashSet::new()))
        .lock()
    {
        Ok(mut guard) => !guard.insert(entry),
        Err(_) => false,
    }
}

fn cached() -> &'static std::sync::Mutex<HashMap<(String, String), Kept>> {
    CACHED.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

pub fn host_weight(origins: &HashMap<String, Arc<str>>, name: &str) -> Option<Arc<Vec<f32>>> {
    let label = origins.get(bare_name(name))?;
    let guard = cached().lock().ok()?;
    let kept = guard.get(&(label.to_string(), name.to_string()))?;
    Some(Arc::clone(&kept.values))
}

fn serve_packed(key: &str, model: &Arc<Model>, len: usize) -> PackedBlob {
    note_bound(key, model);
    note_placeholder(key);
    PackedBlob::declared(len)
}

fn cached_dims(model: &Model, key: &str) -> Option<Vec<usize>> {
    let key = (model.path.display().to_string(), key.to_string());
    let guard = cached().lock().ok()?;
    Some(guard.get(&key)?.dims.clone())
}

fn serve_f32(
    model: &Model,
    key: &str,
    values: Vec<f32>,
    dims: Vec<usize>,
) -> (Vec<f32>, Vec<usize>) {
    if values.len() * 4 < CACHED_F32_MIN_BYTES || !worth_keeping(model, key) {
        return (values, dims);
    }
    let shared = Arc::new(values);
    if let Ok(mut guard) = cached().lock() {
        let entry = (model.path.display().to_string(), key.to_string());
        guard.insert(
            entry,
            Kept {
                values: Arc::clone(&shared),
                dims: dims.clone(),
            },
        );
    }
    note_placeholder(key);
    (Vec::new(), dims)
}

fn split_step(key: &str) -> Option<(&str, usize)> {
    let (name, step) = key.rsplit_once('#')?;
    if step.is_empty() || !step.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((name, step.parse().ok()?))
}

impl WeightSource for LoaderWeights {
    fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        note_origin(key, &self.model);
        if let Some((dims, widened)) = self.at_file_width(key, transpose)? {
            note_host_width(key, widened);
            return Ok((Vec::new(), dims));
        }
        let cached_key = if transpose {
            format!("{key}\0t")
        } else {
            key.to_string()
        };
        if let Some(dims) = cached_dims(&self.model, &cached_key) {
            note_placeholder(&cached_key);
            return Ok((Vec::new(), dims));
        }
        let (vals, dims) = self.take_read(key, transpose)?;
        Ok(serve_f32(&self.model, &cached_key, vals, dims))
    }

    fn has(&self, key: &str) -> bool {
        match split_step(key) {
            Some((name, _)) => self.model.has(name),
            None => self.model.has(key),
        }
    }

    fn take_packed(&mut self, key: &str) -> Result<Option<GgufPackedLinear>> {
        note_origin(key, &self.model);
        if let Some(plan) = self.fused.get(key) {
            note_fused(
                key,
                Fused {
                    model: Arc::clone(&self.model),
                    parts: plan.parts.clone(),
                },
            );
            note_placeholder(key);
            return Ok(Some(GgufPackedLinear {
                w_q: PackedBlob::declared(plan.total),
                scheme: plan.scheme,
                in_dim: plan.in_dim,
                out_dim: plan.out_dim,
                bias: Vec::new(),
            }));
        }
        if let Some((name, step)) = split_step(key) {
            return self.take_step_packed(name, step);
        }
        let p = self.model.plan(key)?.clone();
        match p.store {
            Store::Packed => {
                let scheme = loader::quant_of(p.file)
                    .ok_or_else(|| anyhow!("`{key}` is planned packed but has no scheme"))?;
                let (in_dim, out_dim) = p.in_out();
                let w_q = serve_packed(key, &self.model, self.model.raw_len(key)?);
                Ok(Some(GgufPackedLinear {
                    w_q,
                    scheme,
                    in_dim,
                    out_dim,
                    bias: Vec::new(),
                }))
            }
            Store::HostDequant | Store::F32File | Store::F16Widened | Store::F16Linear => Ok(None),
        }
    }
}

impl LoaderWeights {
    fn at_file_width(&self, key: &str, transpose: bool) -> Result<Option<(Vec<usize>, HostWidth)>> {
        if transpose || split_step(key).is_some() {
            return Ok(None);
        }
        let p = self.model.plan(key)?;
        if p.ggml_shape.len() != 2 {
            return Ok(None);
        }
        let (k, n) = p.in_out();
        Ok(file_width(&self.model, key, p, Layout::MatMul { k, n })?
            .map(|widened| (vec![k, n], widened)))
    }

    fn take_read(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        if let Some((name, step)) = split_step(key) {
            if transpose {
                bail!("`{key}`: transpose is only defined for a whole 2-D weight");
            }
            return self.take_step(name, step);
        }
        let p = self.model.plan(key)?.clone();
        if p.ggml_shape.len() == 2 {
            let (vals, k, n) = self.model.linear_f32(key)?;
            if transpose {
                return Ok((crate::loader::transpose(&vals, k, n), vec![n, k]));
            }
            return Ok((vals, vec![k, n]));
        }
        let (vals, dims) = self.model.f32_file_order(key)?;
        if transpose {
            bail!("`{key}`: transpose is only defined for 2-D weights");
        }
        Ok((vals, dims))
    }

    fn take_step(&mut self, name: &str, step: usize) -> Result<(Vec<f32>, Vec<usize>)> {
        let p = self.model.plan(name)?.clone();
        let (k, n) = (p.ggml_shape[0], p.ggml_shape[1]);
        let (vals, _) = self.model.f32_file_order(name)?;
        let w = linear_slice(&vals, step, k, n);
        Ok((w, vec![k, n]))
    }

    fn take_step_packed(&mut self, name: &str, step: usize) -> Result<Option<GgufPackedLinear>> {
        let p = self.model.plan(name)?.clone();
        if p.class != loader::Class::Stacked {
            bail!("`{name}#{step}`: `{name}` is not a stacked tensor");
        }
        let Some(scheme) = loader::quant_of(p.file) else {
            return Ok(None);
        };
        let (k, n) = (p.ggml_shape[0], p.ggml_shape[1]);
        let Some(per_step) = bytes_for_public(p.file, k * n) else {
            return Ok(None);
        };
        let at = step
            .checked_mul(per_step)
            .ok_or_else(|| anyhow!("`{name}#{step}`: step {step} at {per_step} bytes overflows"))?;
        let bytes = self
            .model
            .with_mapped_range(name, at, per_step, <[u8]>::to_vec)?;
        Ok(Some(GgufPackedLinear {
            w_q: bytes.into(),
            scheme,
            in_dim: k,
            out_dim: n,
            bias: Vec::new(),
        }))
    }
}

pub struct PairWeights {
    pub body: Arc<Model>,
    pub sound: Arc<Model>,
}

impl PairWeights {
    pub fn new(body: Arc<Model>, sound: Arc<Model>) -> Self {
        clear_origins();
        Self { body, sound }
    }

    fn file_of(&self, key: &str) -> Result<Arc<Model>> {
        let name = split_step(key).map(|(n, _)| n).unwrap_or(key);
        if self.body.has(name) {
            Ok(self.body.clone())
        } else if self.sound.has(name) {
            Ok(self.sound.clone())
        } else {
            bail!(
                "`{key}` is in neither file of the pair (`{}` / `{}`)",
                self.body.path.display(),
                self.sound.path.display()
            )
        }
    }

    fn on_owner<T>(
        &mut self,
        key: &str,
        f: impl FnOnce(&mut LoaderWeights) -> Result<T>,
    ) -> Result<T> {
        let mut one = LoaderWeights::of(self.file_of(key)?);
        f(&mut one)
    }
}

impl WeightSource for PairWeights {
    fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        self.on_owner(key, |w| w.take(key, transpose))
    }

    fn has(&self, key: &str) -> bool {
        let name = split_step(key).map(|(n, _)| n).unwrap_or(key);
        self.body.has(name) || self.sound.has(name)
    }

    fn take_packed(&mut self, key: &str) -> Result<Option<GgufPackedLinear>> {
        self.on_owner(key, |w| w.take_packed(key))
    }
}

pub fn h<'a>(ctx: &'a mut FlowCtx<'_>) -> HirMut<'a> {
    HirMut::new(ctx.hir())
}

pub fn constant(ctx: &mut FlowCtx<'_>, dims: &[usize], value: f32) -> HirNodeId {
    let n: usize = dims.iter().product();
    let mut data = Vec::with_capacity(n * 4);
    for _ in 0..n {
        data.extend_from_slice(&value.to_le_bytes());
    }
    ctx.hir()
        .mir(Op::Constant { data }, vec![], Shape::new(dims, DType::F32))
}

pub fn zeros(ctx: &mut FlowCtx<'_>, dims: &[usize]) -> HirNodeId {
    constant(ctx, dims, 0.0)
}

pub fn f32_param(
    ctx: &mut FlowCtx<'_>,
    model: &Arc<Model>,
    name: &str,
    dims: &[usize],
) -> Result<HirNodeId> {
    note_origin(name, model);
    let shape = Shape::new(dims, DType::F32);
    if let Some(id) = declared_param(ctx, name, &shape) {
        return Ok(id);
    }
    let want: usize = dims.iter().product();
    if let Some(widened) = file_width(model, name, model.plan(name)?, Layout::FileOrder)? {
        note_host_width(name, widened);
        return Ok(synth_param(ctx, name, Vec::new(), dims));
    }
    let (vals, file_dims) = model.f32_file_order(name)?;
    if vals.len() != want {
        bail!(
            "`{name}`: {want} values wanted for {dims:?}, file has {} ({file_dims:?})",
            vals.len()
        );
    }
    Ok(synth_param(ctx, name, vals, dims))
}

fn file_width(
    model: &Arc<Model>,
    name: &str,
    plan: &loader::Plan,
    layout: Layout,
) -> Result<Option<HostWidth>> {
    // An F16 tensor is declared F32 like every other parameter, but the host keeps the file's own
    // width: the compile widens it a piece at a time as it writes the device, so no f32 image is made.
    if plan.store != Store::F16Widened || !crate::host_width::keep()? {
        return Ok(None);
    }
    Ok(Some(HostWidth {
        model: Arc::clone(model),
        key: name.to_string(),
        file: plan.file,
        layout,
    }))
}

pub fn prefix_param(
    ctx: &mut FlowCtx<'_>,
    model: &Model,
    name: &str,
    dims: &[usize],
    count: usize,
) -> Result<HirNodeId> {
    note_origin(name, model);
    if let Some(id) = declared_param(ctx, name, &Shape::new(dims, DType::F32)) {
        return Ok(id);
    }
    let (vals, _) = model.f32_file_order(name)?;
    if count > vals.len() {
        bail!(
            "`{name}`: prefix {count} beyond the tensor's {} values",
            vals.len()
        );
    }
    if dims.iter().product::<usize>() != count {
        bail!("`{name}`: prefix {count} does not fill {dims:?}");
    }
    Ok(synth_param(ctx, name, vals[..count].to_vec(), dims))
}

pub fn conv_param(ctx: &mut FlowCtx<'_>, model: &Arc<Model>, name: &str) -> Result<HirNodeId> {
    note_origin(name, model);
    let p = model.plan(name)?.clone();
    let dims = match p.dims.len() {
        4 => p.dims.clone(),
        3 => {
            let mut d = p.dims.clone();
            let k = d.pop().expect("kernel");
            d.push(1);
            d.push(k);
            d
        }
        other => bail!("`{name}`: conv weight of rank {other}"),
    };
    f32_param(ctx, model, name, &dims)
}

pub fn conv2d_dilated(
    ctx: &mut FlowCtx<'_>,
    x: HirNodeId,
    weight: HirNodeId,
    kernel_size: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
    out_shape: Shape,
) -> HirNodeId {
    h(ctx).inner().mir(
        Op::Conv {
            kernel_size: kernel_size.to_vec(),
            stride: stride.to_vec(),
            padding: padding.to_vec(),
            dilation: dilation.to_vec(),
            groups,
        },
        vec![x, weight],
        out_shape,
    )
}

pub fn conv_transpose_param(
    ctx: &mut FlowCtx<'_>,
    model: &Model,
    name: &str,
) -> Result<(HirNodeId, usize, usize, usize)> {
    note_origin(name, model);
    let p = model.plan(name)?.clone();
    if p.dims.len() != 3 {
        bail!(
            "`{name}`: expected a rank-3 ConvTranspose kernel, got {:?}",
            p.dims
        );
    }
    let (cin, cout, k) = (p.dims[0], p.dims[1], p.dims[2]);
    let (vals, _) = model.f32_file_order(name)?;
    let node = synth_param(ctx, name, vals, &[cin, cout, 1, k]);
    Ok((node, cin, cout, k))
}

pub fn linear(
    ctx: &mut FlowCtx<'_>,
    x: &mahbot_rlx_flow::FlowValue,
    key: &str,
) -> Result<mahbot_rlx_flow::FlowValue> {
    ctx.linear(x, key, false)
}

pub fn linear_encoder(
    ctx: &mut FlowCtx<'_>,
    model: &Model,
    x: &mahbot_rlx_flow::FlowValue,
    key: &str,
) -> Result<mahbot_rlx_flow::FlowValue> {
    let p = model.plan(key)?;
    if p.store != Store::F16Linear {
        return linear(ctx, x, key);
    }
    note_origin(key, model);
    let rank = x.shape.rank();
    let m = x.shape.dims()[rank - 2].unwrap_static();
    let (k, n) = p.in_out();
    if !loader::f16_multiply_admits(m, n, k) {
        bail!(
            "`{key}`: the f16 route was taken for another row count, but this multiply is \
             {m}×{k}×{n}, which does not admit the cooperative f16 kernel's tile \
             (m % 64, k % 32, n % 64); take the packed route for this graph"
        );
    }
    let shape = Shape::new(&[k, n], DType::F16);
    let w = ctx.hir().param(key, shape.clone());
    Ok(ctx.matmul(x, &mahbot_rlx_flow::FlowValue::new(w, shape)))
}

pub fn linear_fused<const N: usize>(
    ctx: &mut FlowCtx<'_>,
    x: &mahbot_rlx_flow::FlowValue,
    key: &str,
    dims: [usize; N],
) -> Result<[HirNodeId; N]> {
    let fused = linear(ctx, x, key)?;
    let axis = ctx.node_shape(fused.hir_id())?.rank() - 1;
    let mut parts = [fused.hir_id(); N];
    let mut start = 0;
    for (part, len) in parts.iter_mut().zip(dims) {
        *part = narrow(ctx, fused.hir_id(), axis, start, len);
        start += len;
    }
    Ok(parts)
}

pub fn qkv_fused(
    ctx: &mut FlowCtx<'_>,
    x: &mahbot_rlx_flow::FlowValue,
    p: &str,
    widths: [usize; 3],
) -> Result<[HirNodeId; 3]> {
    linear_fused(ctx, x, &format!("{p}.qkv.fused"), widths)
}

pub fn qkv(
    ctx: &mut FlowCtx<'_>,
    model: &Model,
    x: HirNodeId,
    m: usize,
    d: usize,
    keys: [&str; 3],
) -> Result<[HirNodeId; 3]> {
    let value = mahbot_rlx_flow::FlowValue::new(x, Shape::new(&[m, d], DType::F32));
    let mut out = [x; 3];
    for (i, key) in keys.iter().enumerate() {
        out[i] = linear_encoder(ctx, model, &value, key)?.hir_id();
    }
    Ok(out)
}

pub fn conv_bias(
    ctx: &mut FlowCtx<'_>,
    model: &Arc<Model>,
    name: &str,
    c: usize,
) -> Result<HirNodeId> {
    f32_param(ctx, model, name, &[1, c, 1, 1])
}

pub fn to_lc(ctx: &mut FlowCtx<'_>, x: HirNodeId, c: usize, l: usize) -> HirNodeId {
    let t = h(ctx).reshape_(x, vec![c as i64, l as i64]);
    h(ctx).transpose_(t, vec![1, 0])
}

pub fn snake_beta(
    ctx: &mut FlowCtx<'_>,
    x: HirNodeId,
    alpha: HirNodeId,
    beta: HirNodeId,
    c: usize,
    l: usize,
) -> HirNodeId {
    let full = Shape::new(&[1, c, 1, l], DType::F32);
    let mut g = h(ctx);
    let a = g.reshape_(alpha, vec![1, c as i64, 1, 1]);
    let b = g.reshape_(beta, vec![1, c as i64, 1, 1]);
    let arg = g.mul(a, x);
    let s = g.activation(Activation::Sin, arg, full);
    let s2 = g.mul(s, s);
    let scale = g.mul(b, s2);
    g.add(x, scale)
}

pub fn attention(
    ctx: &mut FlowCtx<'_>,
    q: HirNodeId,
    k: HirNodeId,
    v: HirNodeId,
    heads: usize,
    head_dim: usize,
    kind: MaskKind,
    out: &[usize],
) -> HirNodeId {
    h(ctx).attention_kind(q, k, v, heads, head_dim, kind, Shape::new(out, DType::F32))
}

pub fn add(ctx: &mut FlowCtx<'_>, x: HirNodeId, y: HirNodeId) -> HirNodeId {
    h(ctx).add(x, y)
}

pub fn mul(ctx: &mut FlowCtx<'_>, x: HirNodeId, y: HirNodeId) -> HirNodeId {
    h(ctx).mul(x, y)
}

pub fn sub(ctx: &mut FlowCtx<'_>, x: HirNodeId, y: HirNodeId) -> HirNodeId {
    h(ctx).sub(x, y)
}

pub fn gelu(ctx: &mut FlowCtx<'_>, x: HirNodeId, dims: &[usize]) -> HirNodeId {
    h(ctx).activation(Activation::Gelu, x, Shape::new(dims, DType::F32))
}

pub fn silu(ctx: &mut FlowCtx<'_>, x: HirNodeId, dims: &[usize]) -> HirNodeId {
    h(ctx).activation(Activation::Silu, x, Shape::new(dims, DType::F32))
}

pub fn ln(
    ctx: &mut FlowCtx<'_>,
    x: HirNodeId,
    gamma: HirNodeId,
    beta: HirNodeId,
    eps: f32,
) -> HirNodeId {
    h(ctx).ln(x, gamma, beta, eps)
}

pub fn rms_norm(
    ctx: &mut FlowCtx<'_>,
    x: HirNodeId,
    gamma: HirNodeId,
    eps: f32,
    dims: &[usize],
) -> HirNodeId {
    let beta = zeros(ctx, &[dims[dims.len() - 1]]);
    h(ctx).rms_norm(x, gamma, beta, eps)
}

pub fn reshape(ctx: &mut FlowCtx<'_>, x: HirNodeId, dims: &[i64]) -> HirNodeId {
    h(ctx).reshape_(x, dims.to_vec())
}

pub fn narrow(
    ctx: &mut FlowCtx<'_>,
    x: HirNodeId,
    axis: usize,
    start: usize,
    len: usize,
) -> HirNodeId {
    h(ctx).narrow_(x, axis, start, len)
}

pub fn gather(ctx: &mut FlowCtx<'_>, table: HirNodeId, indices: HirNodeId) -> HirNodeId {
    h(ctx).gather_(table, indices, 0)
}

pub enum Table {
    Packed {
        node: HirNodeId,
        geometry: loader::PackedRows,
    },
    Widened(HirNodeId),
}

pub fn packed_table_param(geometry: &loader::PackedRows) -> Shape {
    Shape::new(&[geometry.bytes], DType::U8)
}

pub fn row_table(ctx: &mut FlowCtx<'_>, model: &Arc<Model>, name: &str) -> Result<Table> {
    let p = model.plan(name)?;
    match loader::row_route(p) {
        loader::Rows::Packed(geometry) => {
            let key = format!("{name}\0q");
            let shape = packed_table_param(&geometry);
            note_origin(name, model);
            if let Some(node) = declared_param(ctx, &key, &shape) {
                return Ok(Table::Packed { node, geometry });
            }
            let blob = serve_packed(&key, model, geometry.bytes);
            let node = ctx.synth_typed_param(&key, blob.into_bytes(), shape);
            Ok(Table::Packed { node, geometry })
        }
        loader::Rows::Widened { rows, cols } => {
            Ok(Table::Widened(f32_param(ctx, model, name, &[rows, cols])?))
        }
    }
}

pub fn gather_rows(
    ctx: &mut FlowCtx<'_>,
    table: &Table,
    indices: HirNodeId,
    bias: usize,
) -> HirNodeId {
    match table {
        Table::Packed { node, geometry } => {
            let mut attrs = Vec::with_capacity(12);
            for v in [geometry.cols as u32, geometry.rows as u32, bias as u32] {
                attrs.extend_from_slice(&v.to_le_bytes());
            }
            let mut dims = ctx.hir().node(indices).shape.dims().to_vec();
            dims.push(Dim::Static(geometry.cols));
            let out = Shape::from_dims(&dims, DType::F32);
            ctx.hir().mir(
                Op::Custom {
                    name: "mahbot.gather_packed".to_string(),
                    num_inputs: 2,
                    attrs,
                },
                vec![*node, indices],
                out,
            )
        }
        Table::Widened(node) => {
            let idx = if bias == 0 {
                indices
            } else {
                let at = constant(ctx, &[1], bias as f32);
                add(ctx, indices, at)
            };
            gather(ctx, *node, idx)
        }
    }
}

pub fn act(ctx: &mut FlowCtx<'_>, kind: Activation, x: HirNodeId, dims: &[usize]) -> HirNodeId {
    h(ctx).activation(kind, x, Shape::new(dims, DType::F32))
}

pub fn reduce_max(ctx: &mut FlowCtx<'_>, x: HirNodeId, axes: &[usize], out: &[usize]) -> HirNodeId {
    h(ctx).add_node(
        Op::Reduce {
            op: ReduceOp::Max,
            axes: axes.to_vec(),
            keep_dim: true,
        },
        vec![x],
        Shape::new(out, DType::F32),
    )
}

pub fn expand(ctx: &mut FlowCtx<'_>, x: HirNodeId, target: &[usize]) -> HirNodeId {
    h(ctx).expand_(x, target.iter().map(|d| *d as i64).collect())
}

pub fn pad_axis(
    ctx: &mut FlowCtx<'_>,
    x: HirNodeId,
    rank: usize,
    axis: usize,
    before: usize,
    after: usize,
    mode: PadMode,
) -> HirNodeId {
    if before == 0 && after == 0 {
        return x;
    }
    let mut pads = vec![[0usize, 0]; rank];
    pads[axis] = [before, after];
    h(ctx).pad_(x, pads, mode)
}

pub fn linear_slice(values: &[f32], step: usize, k: usize, n: usize) -> Vec<f32> {
    let base = step * k * n;
    crate::loader::transpose(&values[base..base + k * n], n, k)
}

pub fn synth_param(
    ctx: &mut FlowCtx<'_>,
    name: &str,
    values: Vec<f32>,
    dims: &[usize],
) -> HirNodeId {
    let shape = Shape::new(dims, DType::F32);
    if let Some(id) = declared_param(ctx, name, &shape) {
        return id;
    }
    ctx.synth_param(name, values, shape)
}

fn declared_param(ctx: &mut FlowCtx<'_>, name: &str, shape: &Shape) -> Option<HirNodeId> {
    ctx.hir().nodes().iter().rev().find_map(|n| match &n.op {
        HirOp::Param { name: p } if p == name && &n.shape == shape => Some(n.id),
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    struct Fixture(std::path::PathBuf);

    impl Fixture {
        fn new() -> Self {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            Self(std::env::temp_dir().join(format!(
                "mahbot-step-slice-{}-{nanos}.gguf",
                std::process::id()
            )))
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn a_stacked_tensors_step_is_read_from_its_own_bytes() {
        use crate::loader::Model;
        use mahbot_rlx_flow::WeightSource;

        const K: usize = 64;
        const N: usize = 8;
        const STEPS: usize = 3;
        const NAME: &str = "a.gen.code.head.weight";
        let per_step = mahbot_rlx_gguf::bytes_for_public(mahbot_rlx_gguf::GgmlType::Q8_0, K * N)
            .expect("64×8 elements are whole Q8_0 blocks");
        let step_bytes = |step: usize| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(per_step);
            for block in 0..(K * N / 32) {
                let scale = half::f16::from_f32((step * 100 + block) as f32);
                bytes.extend_from_slice(&scale.to_le_bytes());
                bytes.extend((0..32).map(|i| (step * 32 + block + i) as u8));
            }
            bytes
        };
        let stacked: Vec<u8> = (0..STEPS).flat_map(step_bytes).collect();
        let mut writer = mahbot_rlx_gguf::GgufWriter::new();
        writer.set_arch("clip");
        writer
            .add_tensor_bytes(
                NAME,
                vec![K, N, STEPS],
                mahbot_rlx_gguf::GgmlType::Q8_0,
                stacked,
            )
            .expect("the stack is a valid Q8_0 payload");
        let path = Fixture::new();
        writer
            .write_to_path(&path.0)
            .expect("the fixture is written");
        let model = Arc::new(Model::open(&path.0).expect("the fixture opens"));
        let mut weights = super::LoaderWeights::new(model.clone());

        for step in 0..STEPS {
            let blob = weights
                .take_packed(&format!("{NAME}#{step}"))
                .expect("a step of a packed stack is served")
                .expect("the stack is packed");
            assert_eq!(
                blob.w_q.carried_bytes(),
                Some(step_bytes(step).as_slice()),
                "step {step}'s bytes are its own, out of a stack whose steps all differ"
            );
        }
        assert_eq!(
            model
                .with_mapped_range(NAME, per_step * (STEPS - 1), per_step, <[u8]>::to_vec)
                .expect("the last step's range is inside the tensor"),
            step_bytes(STEPS - 1),
            "a window of the last step's bytes is that step's bytes"
        );
        let error = weights
            .take_packed(&format!("{NAME}#{STEPS}"))
            .expect_err("a step past the stack is refused")
            .to_string();
        assert!(
            error.contains(NAME) && error.contains("past its end"),
            "the refusal names the tensor and the range: {error}"
        );
        assert!(
            model
                .with_mapped_range(NAME, per_step * STEPS, 1, |_| ())
                .is_err(),
            "a range past the tensor is refused"
        );
    }

    #[test]
    fn a_build_declares_its_own_model_and_only_once() {
        let one: Arc<str> = Arc::from("/models/one.gguf");
        let two: Arc<str> = Arc::from("/models/two.gguf");
        super::note_origin_label("blk.0.attn_q.weight", &one);
        super::note_origin_label("blk.0.attn_k.weight#3", &one);
        let packed = "blk.0.attn_k.weight#3\0q";
        assert!(
            super::is_model_weight(
                &super::peek_origins().expect("the origins are recorded"),
                packed
            ),
            "a packed stacked key resolves to the model weight it came from"
        );
        assert_eq!(
            super::scope_of(
                ["blk.0.attn_q.weight", "blk.0.attn_k.weight#3", packed].into_iter(),
                false
            )
            .as_deref(),
            Some("/models/one.gguf"),
            "one model's names, with the `#step` a stacked tensor carries and its packed suffix"
        );
        let origins = super::take_origins();
        assert_eq!(
            origins.get("blk.0.attn_q.weight").map(AsRef::as_ref),
            Some("/models/one.gguf"),
            "the compile still reads the record the scope came from"
        );
        assert_eq!(
            super::scope_of(std::iter::empty(), false),
            None,
            "the compile emptied the record, so nothing is left to answer with"
        );
        super::note_origin_label("a", &one);
        super::note_origin_label("b", &two);
        assert_eq!(super::scope_of(["a", "b"].into_iter(), false), None);
        super::note_origin_label("a", &one);
        assert_eq!(
            super::scope_of(["a", "noted-by-nobody"].into_iter(), false),
            None,
            "a parameter with no origin withholds the scope"
        );
        assert_eq!(
            super::scope_of(["a", "noted-by-nobody"].into_iter(), true).as_deref(),
            Some("/models/one.gguf"),
            "a build that asked for it declares the scope past the parameters it generated"
        );
        super::clear_origins();
        assert!(
            super::take_origins().is_empty(),
            "a compile leaves nothing behind"
        );
    }
}
