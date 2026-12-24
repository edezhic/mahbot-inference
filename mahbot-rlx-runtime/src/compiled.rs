// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Compiled graph — the hot-path execution object.

use crate::backend::ExecutableGraph;
use mahbot_rlx_driver::Device;
use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;

/// Param-invariant "prepare" stage attached to a compiled graph.
struct Staging {
    prepare: Box<CompiledGraph>,
    prepared: bool,
    /// Boundary input names on the main graph, in `prepare`-output order.
    boundary: Vec<String>,
    prepare_params: HashSet<String>,
    main_params: HashSet<String>,
    bound: bool,
    /// Prepared boundary values, kept only for the feed-each-forward fallback.
    values: Vec<Vec<f32>>,
}

/// A compiled graph ready for execution.
pub struct CompiledGraph {
    inner: Box<dyn ExecutableGraph>,
    device: Device,
    /// Optional param-invariant prepare stage (None = ordinary graph).
    staging: Option<Box<Staging>>,
    io_dtypes: HashMap<String, mahbot_rlx_ir::DType>,
    /// Round weights to a number format as they are uploaded (see
    /// [`CompileOptions::number_format`](crate::CompileOptions::number_format)).
    /// `None` uploads them as given.
    upload_rounding: Option<UploadRounding>,
    df: Option<DfBoundary>,
    widened: std::collections::HashSet<String>,
    io: Option<Box<crate::io_check::IoSpec>>,
    /// The unbound-names warning has been considered (first run only).
    io_checked: bool,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct DfBoundary {
    pub inputs: std::collections::HashSet<String>,
    pub params: std::collections::HashSet<String>,
    pub outputs: Vec<usize>,
}

impl DfBoundary {
    fn f32_pairs(v: &[f32]) -> Vec<f32> {
        v.iter().flat_map(|&x| [x, 0.0]).collect()
    }
    fn f64_bytes_pairs(b: &[u8]) -> Vec<u8> {
        let v: Vec<f64> = b
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();
        mahbot_rlx_ir::double_single::split_f64(&v)
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect()
    }
    fn pairs_to_f64_bytes(b: &[u8]) -> Vec<u8> {
        let p: Vec<f32> = b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        mahbot_rlx_ir::double_single::join_f64(&p)
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct UploadRounding {
    pub format: mahbot_rlx_ir::FloatFormat,
    pub scaling: mahbot_rlx_ir::FormatScaling,
    pub row_len: HashMap<String, usize>,
}

impl UploadRounding {
    /// Rounded copy of `data` for `name`, or `None` when `name` is not rounded.
    fn apply(&self, name: &str, data: &[f32]) -> Option<Vec<f32>> {
        let row = *self.row_len.get(name)?;
        let mut v = data.to_vec();
        self.format.round_slice_scaled(&mut v, self.scaling, row);
        Some(v)
    }
}

impl Clone for CompiledGraph {
    /// Deep-clones the underlying executable via `ExecutableGraph::clone_box`.
    /// Backends that don't support cloning will panic at this point.
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone_box(),
            device: self.device,
            io_dtypes: self.io_dtypes.clone(),
            upload_rounding: self.upload_rounding.clone(),
            df: self.df.clone(),
            widened: self.widened.clone(),
            io: self.io.clone(),
            io_checked: self.io_checked,
            staging: self.staging.as_ref().map(|s| {
                Box::new(Staging {
                    prepare: s.prepare.clone(),
                    prepared: s.prepared,
                    boundary: s.boundary.clone(),
                    prepare_params: s.prepare_params.clone(),
                    main_params: s.main_params.clone(),
                    bound: s.bound,
                    values: s.values.clone(),
                })
            }),
        }
    }
}

impl CompiledGraph {
    /// Round the params named in `rounding` on every later upload.
    pub(crate) fn set_upload_rounding(&mut self, rounding: Option<UploadRounding>) {
        self.upload_rounding = rounding;
    }

    /// Widen the named params to f64 on upload (see [`Self::widened`]).
    pub(crate) fn set_widened_params(&mut self, names: Vec<String>) {
        self.widened = names.into_iter().collect();
    }

    /// Convert the boundary values `df` names between f64 and df pairs.
    pub(crate) fn set_df_boundary(&mut self, df: Option<DfBoundary>) {
        self.df = df;
    }

    fn df_input(&self, name: &str) -> bool {
        self.df.as_ref().is_some_and(|d| d.inputs.contains(name))
    }

    fn df_param(&self, name: &str) -> bool {
        self.df.as_ref().is_some_and(|d| d.params.contains(name))
    }

    /// `run` / `run_typed` for a graph with double-single boundary values.
    fn run_df(
        &mut self,
        inputs: &[(&str, &[u8], mahbot_rlx_ir::DType)],
    ) -> Vec<(Vec<u8>, mahbot_rlx_ir::DType)> {
        use mahbot_rlx_ir::DType;
        let owned: Vec<(&str, Vec<u8>, DType)> = inputs
            .iter()
            .map(|&(n, b, dt)| match (self.df_input(n), dt) {
                (true, DType::F64) => (n, DfBoundary::f64_bytes_pairs(b), DType::F32),
                (true, DType::F32) => {
                    let v: Vec<f32> = b
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c))
                        .collect();
                    let p = DfBoundary::f32_pairs(&v);
                    (
                        n,
                        p.iter().flat_map(|x| x.to_le_bytes()).collect(),
                        DType::F32,
                    )
                }
                (true, other) => panic!("input `{n}` is F64; fed as {other:?}"),
                (false, _) => (n, b.to_vec(), dt),
            })
            .collect();
        let typed: Vec<(&str, &[u8], DType)> = owned
            .iter()
            .map(|(n, b, d)| (*n, b.as_slice(), *d))
            .collect();
        self.ensure_prepared();
        let outs = self.inner.run_typed(&typed);
        let df_outs = self
            .df
            .as_ref()
            .map(|d| d.outputs.clone())
            .unwrap_or_default();
        outs.into_iter()
            .enumerate()
            .map(|(i, (b, dt))| match df_outs.contains(&i) {
                true => (DfBoundary::pairs_to_f64_bytes(&b), DType::F64),
                false => (b, dt),
            })
            .collect()
    }

    pub(crate) fn new(inner: Box<dyn ExecutableGraph>, device: Device) -> Self {
        Self {
            inner,
            device,
            staging: None,
            io_dtypes: HashMap::new(),
            upload_rounding: None,
            df: None,
            widened: Default::default(),
            io: None,
            io_checked: false,
        }
    }

    /// [`Self::set_param`] (see [`crate::io_check`]).
    pub(crate) fn set_io_spec(&mut self, spec: crate::io_check::IoSpec) {
        self.io = Some(Box::new(spec));
    }

    fn check_f32_run(&mut self, inputs: &[(&str, &[f32])]) -> Result<(), crate::io_check::IoError> {
        let elems: Vec<(&str, Option<usize>)> = inputs
            .iter()
            .map(|(n, d)| {
                let len = match self.io.as_ref() {
                    Some(io) => io.f32_elems(n, d.len()),
                    None => d.len(),
                };
                (*n, Some(len))
            })
            .collect();
        self.check_run(elems.into_iter())
    }

    fn check_run<'a>(
        &mut self,
        inputs: impl Iterator<Item = (&'a str, Option<usize>)> + Clone,
    ) -> Result<(), crate::io_check::IoError> {
        let Some(io) = self.io.as_mut() else {
            return Ok(());
        };
        io.check_inputs(inputs.clone())?;
        if !self.io_checked {
            self.io_checked = true;
            if let Some(st) = self.staging.as_ref() {
                for b in &st.boundary {
                    io.mark_input_bound(b);
                }
            }
            io.warn_unbound_once(inputs.map(|(n, _)| n));
        }
        Ok(())
    }

    pub fn try_run(
        &mut self,
        inputs: &[(&str, &[f32])],
    ) -> Result<Vec<Vec<f32>>, crate::io_check::IoError> {
        let inputs = self.upload_param_inputs(inputs)?;
        self.check_f32_run(&inputs)?;
        let outs = self.run_untapped(&inputs);
        Ok(outs)
    }

    pub fn inputs(&self) -> Vec<crate::io_check::TensorInfo> {
        self.io
            .as_ref()
            .map(|io| io.input_infos())
            .unwrap_or_default()
    }

    /// [`Self::set_param`] takes.
    pub fn params(&self) -> Vec<crate::io_check::TensorInfo> {
        self.io
            .as_ref()
            .map(|io| io.param_infos())
            .unwrap_or_default()
    }

    pub fn outputs(&self) -> Vec<crate::io_check::TensorInfo> {
        self.io
            .as_ref()
            .map(|io| io.output_infos().to_vec())
            .unwrap_or_default()
    }

    /// The position in [`Self::run`]'s result of the output named `name`.
    pub fn output_index(&self, name: &str) -> Result<usize, crate::io_check::IoError> {
        match self.io.as_ref() {
            Some(io) => io.output_index(name),
            None => Err(crate::io_check::IoError::UnknownOutput {
                name: name.to_string(),
                closest: Vec::new(),
            }),
        }
    }

    pub fn allow_unbound(&mut self, names: &[&str]) {
        if let Some(io) = self.io.as_mut() {
            for n in names {
                io.mark_input_bound(n);
                let _ = io.note_param(n, None);
            }
        }
    }

    pub fn check_bindings(&self, supplied: &[&str]) -> Result<(), crate::io_check::IoError> {
        let Some(io) = self.io.as_ref() else {
            return Ok(());
        };
        match io.unbound(supplied.iter().copied()) {
            crate::io_check::IoError::Unbound { inputs, params }
                if inputs.is_empty() && params.is_empty() =>
            {
                Ok(())
            }
            e => Err(e),
        }
    }

    /// Record the declared dtype of each named `Input` / `Param`.
    pub(crate) fn set_io_dtypes(
        &mut self,
        dtypes: impl IntoIterator<Item = (String, mahbot_rlx_ir::DType)>,
    ) {
        self.io_dtypes = dtypes.into_iter().collect();
    }

    fn narrow_boundary(&self, name: &str) -> Option<mahbot_rlx_ir::DType> {
        match self.io_dtypes.get(name) {
            Some(&dt) if matches!(dt, mahbot_rlx_ir::DType::F16 | mahbot_rlx_ir::DType::BF16) => {
                Some(dt)
            }
            _ => None,
        }
    }

    /// Attach a param-invariant `prepare` stage to a compiled MAIN graph.
    /// `prepare` and `boundary` come from [`mahbot_rlx_compile::split_param_invariant`].
    pub(crate) fn with_staging(
        mut self,
        prepare: CompiledGraph,
        boundary: Vec<String>,
        prepare_params: HashSet<String>,
        main_params: HashSet<String>,
    ) -> Self {
        self.staging = Some(Box::new(Staging {
            prepare: Box::new(prepare),
            prepared: false,
            boundary,
            prepare_params,
            main_params,
            bound: false,
            values: Vec::new(),
        }));
        self
    }

    fn ensure_prepared(&mut self) {
        let Some(st) = self.staging.as_mut() else {
            return;
        };
        if st.prepared {
            return;
        }
        st.prepare.finalize_params();
        let outs = st.prepare.run(&[]);
        let mut all_bound = !outs.is_empty();
        for (name, out) in st.boundary.iter().zip(outs.iter()) {
            if !self.inner.bind_handle(name, out) {
                all_bound = false;
            }
        }
        st.bound = all_bound;
        st.values = if all_bound { Vec::new() } else { outs };
        st.prepared = true;
    }

    /// Which device this graph runs on.
    pub fn device(&self) -> Device {
        self.device
    }

    pub fn host_execution_summary(&self) -> Option<String> {
        self.inner.wgpu_host_summary()
    }
    #[doc(hidden)]
    pub fn schedule_step_names(&self) -> Option<Vec<&'static str>> {
        self.inner.wgpu_step_names()
    }

    #[doc(hidden)]
    pub fn scratch_bytes(&self) -> Option<u64> {
        self.inner.wgpu_scratch_bytes()
    }

    #[doc(hidden)]
    pub fn arena_bytes(&self) -> Option<u64> {
        self.inner.wgpu_arena_bytes()
    }

    pub fn try_set_param(
        &mut self,
        name: &str,
        data: &[f32],
    ) -> Result<(), crate::io_check::IoError> {
        if let Some(io) = self.io.as_ref() {
            let elems = if self.df_param(name) {
                data.len() * 2
            } else {
                data.len()
            };
            io.check_param_len(name, elems)?;
        }
        self.set_param(name, data);
        Ok(())
    }

    /// Set a named parameter (model weight).
    /// Call once per parameter after compilation.
    pub fn set_param(&mut self, name: &str, data: &[f32]) {
        let elems = if self.df_param(name) {
            data.len() * 2
        } else {
            data.len()
        };
        if let Some(io) = self.io.as_mut()
            && let Err(e) = io.note_param(name, Some(elems))
        {
            panic!("{e}");
        }
        if self.df_param(name) {
            let pairs = DfBoundary::f32_pairs(data);
            self.inner.set_param(name, &pairs);
            return;
        }
        if self.widened.contains(name) {
            let wide: Vec<u8> = data
                .iter()
                .flat_map(|&x| (x as f64).to_le_bytes())
                .collect();
            self.set_param_typed(name, &wide, mahbot_rlx_ir::DType::F64);
            return;
        }
        let rounded = self
            .upload_rounding
            .as_ref()
            .and_then(|r| r.apply(name, data));
        let data = rounded.as_deref().unwrap_or(data);
        if let Some(dt) = self.narrow_boundary(name) {
            let bytes = crate::backend::narrow_f32_to_bytes(data, dt);
            self.set_param_typed(name, &bytes, dt);
            return;
        }
        if let Some(st) = self.staging.as_mut() {
            if st.prepare_params.contains(name) {
                st.prepare.set_param(name, data);
                st.prepared = false; // weight changed → re-run prepare next forward
            }
            if st.main_params.contains(name) {
                self.inner.set_param(name, data);
            }
        } else {
            self.inner.set_param(name, data);
        }
    }

    /// Execute the graph with named inputs.
    /// Returns one `Vec<f32>` per graph output (copies from arena).
    pub fn run(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        let inputs = match self.upload_param_inputs(inputs) {
            Ok(rest) => rest,
            Err(e) => panic!("{e}"),
        };
        if let Err(e) = self.check_f32_run(&inputs) {
            panic!("{e}");
        }
        self.run_untapped(&inputs)
    }

    fn upload_param_inputs<'a>(
        &mut self,
        inputs: &[(&'a str, &'a [f32])],
    ) -> Result<Vec<(&'a str, &'a [f32])>, crate::io_check::IoError> {
        let Some(io) = self.io.as_ref() else {
            return Ok(inputs.to_vec());
        };
        let (params, rest): (Vec<_>, Vec<_>) =
            inputs.iter().partition(|(n, _)| io.is_param_only(n));
        for (n, d) in &params {
            io.check_param_len(n, d.len())?;
        }
        for (n, d) in params {
            self.set_param(n, d);
        }
        Ok(rest)
    }

    fn run_untapped(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        self.try_run_untapped(inputs)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`Self::run_untapped`] with the backend's [`ExecutableGraph::try_run`]
    fn try_run_untapped(&mut self, inputs: &[(&str, &[f32])]) -> Result<Vec<Vec<f32>>, String> {
        if self.df.is_some() {
            let bytes: Vec<(&str, Vec<u8>)> = inputs
                .iter()
                .map(|(n, v)| (*n, v.iter().flat_map(|x| x.to_le_bytes()).collect()))
                .collect();
            let typed: Vec<(&str, &[u8], mahbot_rlx_ir::DType)> = bytes
                .iter()
                .map(|(n, b)| (*n, b.as_slice(), mahbot_rlx_ir::DType::F32))
                .collect();
            return Ok(self
                .run_df(&typed)
                .into_iter()
                .map(|(b, dt)| crate::backend::widen_bytes_to_f32(&b, dt))
                .collect());
        }
        if inputs
            .iter()
            .any(|(n, _)| self.narrow_boundary(n).is_some())
        {
            return Ok(self.run_narrowed(inputs));
        }
        self.ensure_prepared();
        match self.staging.as_ref() {
            Some(st) if !st.bound => {
                let mut merged: Vec<(&str, &[f32])> =
                    Vec::with_capacity(inputs.len() + st.boundary.len());
                merged.extend_from_slice(inputs);
                for (name, vals) in st.boundary.iter().zip(st.values.iter()) {
                    merged.push((name.as_str(), vals.as_slice()));
                }
                self.inner.try_run(&merged)
            }
            _ => self.inner.try_run(inputs),
        }
    }

    /// [`Self::run`] for graphs with an `F16`/`BF16` input boundary.
    fn run_narrowed(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        self.ensure_prepared();
        let owned: Vec<(&str, Vec<u8>, mahbot_rlx_ir::DType)> = inputs
            .iter()
            .map(|(name, vals)| {
                let dt = self
                    .narrow_boundary(name)
                    .unwrap_or(mahbot_rlx_ir::DType::F32);
                (*name, crate::backend::narrow_f32_to_bytes(vals, dt), dt)
            })
            .collect();
        let typed: Vec<(&str, &[u8], mahbot_rlx_ir::DType)> = owned
            .iter()
            .map(|(n, b, d)| (*n, b.as_slice(), *d))
            .collect();
        self.inner
            .run_typed(&typed)
            .into_iter()
            .map(|(bytes, dt)| crate::backend::widen_bytes_to_f32(&bytes, dt))
            .collect()
    }

    pub fn submit(&mut self, inputs: &[(&str, &[f32])]) -> Option<Result<(), String>> {
        if self.df.is_some() || self.staging.is_some() {
            return None;
        }
        if inputs
            .iter()
            .any(|(n, _)| self.narrow_boundary(n).is_some())
        {
            return None;
        }
        let inputs = match self.upload_param_inputs(inputs) {
            Ok(i) => i,
            Err(e) => return Some(Err(e.to_string())),
        };
        if let Err(e) = self.check_f32_run(&inputs) {
            return Some(Err(e.to_string()));
        }
        self.inner.try_submit(&inputs)
    }

    #[allow(clippy::type_complexity)]
    pub fn submit_half(
        &mut self,
        inputs: Vec<(String, Vec<u16>)>,
    ) -> Option<Result<Vec<(String, Vec<u16>)>, String>> {
        if self.df.is_some() || self.staging.is_some() {
            return None;
        }
        self.inner.try_submit_half(inputs)
    }

    /// The outputs of the oldest [`Self::submit`]ted run.
    pub fn collect(&mut self) -> Result<Vec<Vec<f32>>, String> {
        self.inner.try_collect()
    }

    /// Run `run` with the staging boundary inputs merged ahead of the caller's inputs, when the
    /// staging graph has not yet been bound.
    fn with_staged<T>(
        staging: Option<&Staging>,
        inputs: &[(&str, &[f32])],
        run: impl FnOnce(&[(&str, &[f32])]) -> T,
    ) -> T {
        match staging {
            Some(st) if !st.bound => {
                let mut merged: Vec<(&str, &[f32])> =
                    Vec::with_capacity(inputs.len() + st.boundary.len());
                merged.extend_from_slice(inputs);
                for (name, vals) in st.boundary.iter().zip(st.values.iter()) {
                    merged.push((name.as_str(), vals.as_slice()));
                }
                run(&merged)
            }
            _ => run(inputs),
        }
    }

    /// Run and read back only selected outputs (logits-only decode).
    pub fn run_read_outputs(
        &mut self,
        inputs: &[(&str, &[f32])],
        read_indices: Option<&[usize]>,
    ) -> Vec<Vec<f32>> {
        self.ensure_prepared();
        Self::with_staged(self.staging.as_deref(), inputs, |inputs| {
            self.inner.run_read_outputs(inputs, read_indices)
        })
    }

    /// Run and read the requested outputs as raw bytes with their dtype.
    pub fn run_read_output_bytes(
        &mut self,
        inputs: &[(&str, &[f32])],
        read_indices: &[usize],
    ) -> Vec<Option<(Vec<u8>, mahbot_rlx_ir::DType)>> {
        self.ensure_prepared();
        Self::with_staged(self.staging.as_deref(), inputs, |inputs| {
            self.inner.run_read_output_bytes(inputs, read_indices)
        })
    }

    /// Read one row from a row-major output tensor after a forward pass.
    pub fn read_output_row(
        &self,
        out_idx: usize,
        row: usize,
        row_inner: usize,
    ) -> Option<Vec<f32>> {
        self.inner.read_output_row(out_idx, row, row_inner)
    }

    /// Execute and return raw pointers to output data (zero-copy).
    /// Execute and return raw pointers into the arena.
    ///
    /// # Safety
    /// The returned pointers point into the arena; do not use them after the next
    /// `run`/`run_raw`, which overwrites the data.
    pub fn run_raw(&mut self, inputs: &[(&str, &[f32])]) -> Vec<(*const f32, usize)> {
        self.ensure_prepared();
        self.inner.run_raw(inputs)
    }

    /// Fastest execution: inputs by slot index (order matches graph input declaration).
    /// Returns output (offset, len) pairs. Read data via `arena_ptr().add(offset)`.
    /// Zero HashMap lookup, zero Vec allocation, zero name matching.
    pub fn run_slots(&mut self, inputs: &[&[f32]]) -> &[(usize, usize)] {
        self.ensure_prepared();
        self.inner.run_slots(inputs)
    }

    /// Arena pointer for reading output data after `run_slots`.
    pub fn arena_ptr(&self) -> *const u8 {
        self.inner.arena_ptr()
    }

    /// Bind a persistent buffer (KV-cache, optimizer state, etc.).
    pub fn bind_handle(&mut self, name: &str, data: &[f32]) -> bool {
        let ok = self.inner.bind_handle(name, data);
        if ok && let Some(io) = self.io.as_mut() {
            io.mark_input_bound(name);
        }
        ok
    }

    /// Read the current contents of a persistent buffer.
    pub fn read_handle(&self, name: &str) -> Option<Vec<f32>> {
        self.inner.read_handle(name)
    }

    /// What this executable can actually do.
    pub fn capabilities(&self) -> crate::ExecutableCapabilities {
        self.inner.capabilities()
    }

    pub fn bind_gpu_handle(&mut self, name: &str, data: &[f32]) -> bool {
        let ok = self.inner.bind_gpu_handle(name, data);
        if ok && let Some(io) = self.io.as_mut() {
            io.mark_input_bound(name);
        }
        ok
    }

    /// Write `rows` into the handle starting at `row`, each row `row_elems` wide.
    pub fn write_gpu_handle_rows(
        &mut self,
        name: &str,
        row: usize,
        row_elems: usize,
        rows: &[f32],
    ) -> bool {
        self.inner.write_gpu_handle_rows(name, row, row_elems, rows)
    }

    /// Write rows already in the form the handle holds them, for a plane whose row is not f32.
    pub fn write_gpu_handle_bytes(
        &mut self,
        name: &str,
        row: usize,
        row_bytes: usize,
        bytes: &[u8],
    ) -> bool {
        self.inner
            .write_gpu_handle_bytes(name, row, row_bytes, bytes)
    }

    /// Rewrite the draw seeds of the graph's seedable `Sample` steps/thunks, in order; a greedy
    /// graph has none and takes an empty slice.
    pub fn set_sample_seeds(&mut self, seeds: &[u64]) -> bool {
        self.inner.set_sample_seeds(seeds)
    }

    pub fn has_gpu_handle(&self, name: &str) -> bool {
        self.inner.has_gpu_handle(name)
    }

    pub fn set_gpu_handle_feed(&mut self, handle_name: &str, output_index: usize) -> bool {
        self.inner.set_gpu_handle_feed(handle_name, output_index)
    }

    pub fn read_gpu_handle(&self, name: &str) -> Option<Vec<f32>> {
        self.inner.read_gpu_handle(name)
    }

    /// [`Self::restore_inputs`] can put them back. False when unsupported.
    pub fn save_inputs(&mut self, names: &[&str]) -> bool {
        self.inner.save_inputs(names)
    }

    /// Put back what [`Self::save_inputs`] copied aside.
    pub fn restore_inputs(&mut self) -> bool {
        self.inner.restore_inputs()
    }

    /// Read one row from a resident GPU input handle without full-tensor D2H.
    pub fn read_gpu_handle_row(
        &self,
        name: &str,
        row: usize,
        row_inner: usize,
    ) -> Option<Vec<f32>> {
        self.inner.read_gpu_handle_row(name, row, row_inner)
    }

    pub fn read_gpu_handle_rows(&self, rows: &[(&str, usize, usize)]) -> Vec<Option<Vec<f32>>> {
        self.inner.read_gpu_handle_rows(rows)
    }
    pub fn read_gpu_handle_spans(&self, spans: &[(&str, usize, usize)]) -> Vec<Option<Vec<u8>>> {
        self.inner.read_gpu_handle_spans(spans)
    }

    pub fn register_kv_row_feed(
        &mut self,
        handle_name: &str,
        output_index: usize,
        ring: Option<NonZeroUsize>,
    ) -> bool {
        self.inner
            .register_kv_row_feed(handle_name, output_index, ring)
    }

    /// Fold each registered row feed's new-token row (`src_row` of its output)
    pub fn feed_kv_row(&mut self, src_row: usize, dst_row: usize, row_elems: usize) -> bool {
        self.inner.feed_kv_row(src_row, dst_row, row_elems)
    }

    /// Fold each registered feed's new-token row into its resident handle: feeds registered
    /// with a ring receive at `position % ring`, whole-context feeds (no ring) at `whole_dst`.
    pub fn feed_kv_row_split(
        &mut self,
        src_row: usize,
        position: usize,
        whole_dst: usize,
        row_elems: usize,
    ) -> bool {
        self.inner
            .feed_kv_row_split(src_row, position, whole_dst, row_elems)
    }

    /// Batch-major resident KV feed (`past[b, dst_row]` ← `new[b, 0]`).
    pub fn feed_kv_batch_major(
        &mut self,
        dst_row: usize,
        batch: usize,
        seq_cap: usize,
        row_elems: usize,
    ) -> bool {
        self.inner
            .feed_kv_batch_major(dst_row, batch, seq_cap, row_elems)
    }

    pub fn feed_kv_batch_major_src(
        &mut self,
        src_row: usize,
        src_seq_cap: usize,
        dst_row: usize,
        batch: usize,
        dst_seq_cap: usize,
        row_elems: usize,
    ) -> bool {
        self.inner.feed_kv_batch_major_src(
            src_row,
            src_seq_cap,
            dst_row,
            batch,
            dst_seq_cap,
            row_elems,
        )
    }

    pub fn feed_kv_batch_major_ragged(
        &mut self,
        src_row: usize,
        src_seq_cap: usize,
        dst_rows: &[usize],
        dst_seq_cap: usize,
        row_elems: usize,
    ) -> bool {
        self.inner.feed_kv_batch_major_ragged(
            src_row,
            src_seq_cap,
            dst_rows,
            dst_seq_cap,
            row_elems,
        )
    }

    /// Mark a graph input as device-resident without host staging.
    pub fn prepare_resident_gpu_handle(&mut self, name: &str) -> bool {
        self.inner.prepare_resident_gpu_handle(name)
    }

    /// Register a resident handle as the destination of a step's state block.
    pub fn register_state_feed(&mut self, handle_name: &str, output_index: usize) -> bool {
        self.inner.register_state_feed(handle_name, output_index)
    }

    /// Copy every registered state block into its resident handle.
    pub fn feed_state(&mut self) -> bool {
        self.inner.feed_state()
    }

    /// Upload bound (non-resident) GPU handle mirrors into the arena.
    pub fn stage_bound_gpu_handles_to_arena(&mut self) -> bool {
        self.inner.stage_bound_gpu_handles_to_arena();
        true
    }

    /// D2D copy resident KV rows `[from_row..to_row)` from another compiled graph.
    pub fn seed_resident_kv_prefix_from(
        &mut self,
        src: &CompiledGraph,
        prefix_tokens: usize,
        outgoing_upper: usize,
        kv_dim: usize,
        n_layers: usize,
    ) -> bool {
        if self.device != src.device {
            return false;
        }
        self.inner.seed_resident_kv_prefix_from(
            src.inner.as_ref(),
            prefix_tokens,
            outgoing_upper,
            kv_dim,
            n_layers,
        )
    }

    /// D2D copy resident KV rows `[from_row..to_row)` from another compiled graph.
    pub fn copy_resident_kv_rows_from(
        &mut self,
        src: &CompiledGraph,
        from_row: usize,
        to_row: usize,
        outgoing_upper: usize,
        kv_dim: usize,
        n_layers: usize,
    ) -> bool {
        if self.device != src.device {
            return false;
        }
        self.inner.copy_resident_kv_rows_from(
            src.inner.as_ref(),
            from_row,
            to_row,
            outgoing_upper,
            kv_dim,
            n_layers,
        )
    }

    /// Copy parameter buffers from `src` when layouts match (same device/backend).
    pub fn copy_params_from(&mut self, src: &CompiledGraph) -> bool {
        if self.device != src.device {
            return false;
        }
        let ok = self.inner.copy_params_from(src.inner.as_ref());
        if ok && let Some(io) = self.io.as_mut() {
            io.mark_all_params();
        }
        ok
    }

    /// Returns false (caller must upload) on device mismatch or differing layout.
    pub fn share_params_from(&mut self, src: &CompiledGraph) -> bool {
        if self.device != src.device {
            return false;
        }
        let ok = self.inner.share_params_from(src.inner.as_ref());
        if ok && let Some(io) = self.io.as_mut() {
            io.mark_all_params();
        }
        ok
    }

    pub fn param_already_set(&self, name: &str) -> bool {
        self.inner.param_already_set(name)
    }

    /// Run, refresh GPU handle from output, return that output vector.
    pub fn run_feed_gpu_handle(
        &mut self,
        inputs: &[(&str, &[f32])],
        handle_name: &str,
        output_index: usize,
    ) -> Option<Vec<f32>> {
        self.inner
            .run_feed_gpu_handle(inputs, handle_name, output_index)
    }

    pub fn set_active_extent(&mut self, extent: Option<(usize, usize)>) {
        #[cfg(feature = "cpu")]
        if let Some((actual, _)) = extent {
            crate::onnx_active::set_active_token_count(Some(actual))
        }
        self.inner.set_active_extent(extent);
    }

    pub fn release_scratch(&mut self) {
        self.inner.release_scratch();
    }

    /// TIDE merged MoE placement (`mask[expert]` device-resident if any layer has it).
    pub fn set_moe_resident_experts(&mut self, mask: &[bool]) {
        self.inner.set_moe_resident_experts(mask);
    }

    /// Per MoE layer placement (forward order). Preferred on CPU over merged mask.
    pub fn set_moe_resident_experts_per_layer(&mut self, masks: &[&[bool]]) {
        self.inner.set_moe_resident_experts_per_layer(masks);
    }

    /// Capture MoE router TopK on next forward (CPU). Returns false if unsupported.
    pub fn enable_moe_topk_capture(&mut self, num_experts: usize) -> bool {
        self.inner.enable_moe_topk_capture(num_experts)
    }

    /// Per-layer expert indices from the last forward (MoE router TopK order).
    pub fn take_moe_topk_capture(&mut self) -> Option<Vec<Vec<u32>>> {
        self.inner.take_moe_topk_capture()
    }

    /// GroupedMatMul GPU/CPU token accounting from the last forward (CPU).
    pub fn take_moe_residency_stats(&mut self) -> Option<crate::MoeResidencyStats> {
        self.inner.take_moe_residency_stats()
    }

    // ── Pipelined / async execution (Phase C) ─────────────────────────

    /// Encode + commit a forward pass without waiting for the device.
    pub fn commit_no_wait(&mut self, inputs: &[(&str, &[f32])]) {
        self.inner.commit_no_wait(inputs);
    }

    /// Wait for every command queued by `commit_no_wait`. CPU is a no-op.
    pub fn sync_pending(&mut self) {
        self.inner.sync_pending();
    }

    pub fn run_pipelined(&mut self, input_sets: &[Vec<(&str, &[f32])>]) -> Vec<Vec<Vec<f32>>> {
        self.inner.run_pipelined(input_sets)
    }

    pub fn set_param_typed(&mut self, name: &str, data: &[u8], dtype: mahbot_rlx_ir::DType) {
        if let Some(io) = self.io.as_mut() {
            let _ = io.note_param(name, None);
        }
        if self.df_param(name) {
            let pairs = match dtype {
                mahbot_rlx_ir::DType::F64 => DfBoundary::f64_bytes_pairs(data),
                _ => {
                    let wide = crate::backend::widen_bytes_to_f32(data, dtype);
                    DfBoundary::f32_pairs(&wide)
                        .iter()
                        .flat_map(|x| x.to_le_bytes())
                        .collect()
                }
            };
            self.inner
                .set_param_typed(name, &pairs, mahbot_rlx_ir::DType::F32);
            return;
        }
        if self.widened.contains(name) && dtype != mahbot_rlx_ir::DType::F64 {
            let wide: Vec<u8> = crate::backend::widen_bytes_to_f32(data, dtype)
                .iter()
                .flat_map(|&x| (x as f64).to_le_bytes())
                .collect();
            self.set_param_typed(name, &wide, mahbot_rlx_ir::DType::F64);
            return;
        }
        let rounded = match &self.upload_rounding {
            Some(r) if dtype.is_float() => {
                let wide = crate::backend::widen_bytes_to_f32(data, dtype);
                r.apply(name, &wide)
                    .map(|v| crate::backend::narrow_f32_to_bytes(&v, dtype))
            }
            _ => None,
        };
        let data = rounded.as_deref().unwrap_or(data);
        if let Some(st) = self.staging.as_mut() {
            if st.prepare_params.contains(name) {
                st.prepare.set_param_typed(name, data, dtype);
                st.prepared = false;
            }
            if st.main_params.contains(name) {
                self.inner.set_param_typed(name, data, dtype);
            }
        } else {
            self.inner.set_param_typed(name, data, dtype);
        }
    }

    pub fn set_param_range(&mut self, name: &str, byte_offset: usize, data: &[u8]) -> bool {
        if let Some(io) = self.io.as_mut() {
            let _ = io.note_param(name, None);
        }
        if self.widened.contains(name)
            || self
                .upload_rounding
                .as_ref()
                .is_some_and(|r| r.row_len.contains_key(name))
        {
            return false;
        }
        if let Some(st) = self.staging.as_mut() {
            let mut done = false;
            if st.prepare_params.contains(name) {
                done |= st.prepare.set_param_range(name, byte_offset, data);
                st.prepared = false;
            }
            if st.main_params.contains(name) {
                done |= self.inner.set_param_range(name, byte_offset, data);
            }
            done
        } else {
            self.inner.set_param_range(name, byte_offset, data)
        }
    }

    pub fn param_resident(&self, name: &str, len: usize) -> bool {
        if let Some(st) = self.staging.as_ref() {
            let mut asked = false;
            let mut there = true;
            if st.prepare_params.contains(name) {
                asked = true;
                there = st.prepare.param_resident(name, len);
            }
            if there && st.main_params.contains(name) {
                asked = true;
                there = self.inner.param_resident(name, len);
            }
            asked && there
        } else {
            self.inner.param_resident(name, len)
        }
    }

    pub fn mark_param_bound(&mut self, name: &str) {
        if let Some(io) = self.io.as_mut() {
            let _ = io.note_param(name, None);
        }
    }

    pub fn mark_param_written(&mut self, name: &str) {
        self.ensure_prepared();
        if let Some(st) = self.staging.as_mut()
            && st.prepare_params.contains(name)
        {
            st.prepare.mark_param_written(name);
        }
        self.inner.mark_param_written(name);
    }

    /// Finish param upload — warms backend caches when supported.
    pub fn finalize_params(&mut self) {
        self.ensure_prepared();
        self.inner.finalize_params();
    }

    pub fn run_typed(
        &mut self,
        inputs: &[(&str, &[u8], mahbot_rlx_ir::DType)],
    ) -> Vec<(Vec<u8>, mahbot_rlx_ir::DType)> {
        let elems: Vec<(&str, Option<usize>)> = inputs
            .iter()
            .map(|(n, b, dt)| {
                let e = self
                    .io
                    .as_ref()
                    .and_then(|io| io.typed_elems(n, b.len(), *dt));
                (*n, e)
            })
            .collect();
        if let Err(e) = self.check_run(elems.iter().copied()) {
            panic!("{e}");
        }
        self.run_typed_untapped(inputs)
    }

    fn run_typed_untapped(
        &mut self,
        inputs: &[(&str, &[u8], mahbot_rlx_ir::DType)],
    ) -> Vec<(Vec<u8>, mahbot_rlx_ir::DType)> {
        if self.df.is_some() {
            return self.run_df(inputs);
        }
        self.ensure_prepared();
        self.inner.run_typed(inputs)
    }

    /// Override RNG policy for in-graph random ops without recompiling.
    pub fn set_rng(&mut self, rng: mahbot_rlx_ir::RngOptions) {
        self.inner.set_rng(rng);
    }

    /// Current RNG compile/execute policy.
    pub fn rng(&self) -> mahbot_rlx_ir::RngOptions {
        self.inner.rng()
    }
}

#[cfg(test)]
mod tests {
    use crate::*;

    #[test]
    #[cfg(feature = "cpu")]
    fn a_parameter_marked_bound_is_not_reported_unbound() {
        let mut g = Graph::new("pooled_param");
        let w = g.param("w", Shape::new(&[2], DType::F32));
        g.set_outputs(vec![w]);
        let mut compiled = Session::new(Device::Cpu).compile(g);

        let unbound = |c: &CompiledGraph| {
            let IoError::Unbound { params, .. } =
                c.io.as_ref().unwrap().unbound(std::iter::empty::<&str>())
            else {
                unreachable!("no unbound input was left unsupplied")
            };
            params
        };
        assert_eq!(unbound(&compiled), ["w"]);
        assert!(
            !compiled.param_resident("w", 8),
            "the CPU backend holds no parameter residency"
        );
        assert_eq!(
            unbound(&compiled),
            ["w"],
            "asking must not mark a parameter the device does not hold"
        );

        compiled.mark_param_bound("w");
        assert!(unbound(&compiled).is_empty());
    }

    #[test]
    #[cfg(feature = "cpu")]
    fn end_to_end_session() {
        let mut g = Graph::new("matmul_bias_gelu");
        let x = g.input("x", Shape::new(&[2, 4], DType::F32));
        let w = g.param("w", Shape::new(&[4, 3], DType::F32));
        let b = g.param("b", Shape::new(&[3], DType::F32));
        let mm = g.matmul(x, w, Shape::new(&[2, 3], DType::F32));
        let add = g.binary(op::BinaryOp::Add, mm, b, Shape::new(&[2, 3], DType::F32));
        let out = g.activation(op::Activation::Gelu, add, Shape::new(&[2, 3], DType::F32));
        g.set_outputs(vec![out]);

        let session = Session::new(Device::Cpu);
        let mut compiled = session.compile(g);

        compiled.set_param(
            "w",
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        );
        compiled.set_param("b", &[0.5, -0.5, 0.0]);

        let x_data = vec![
            1.0, 0.0, 0.0, 0.0, // row 0: [1,0,0,0] @ w = [1,0,0] + bias = [1.5,-0.5,0]
            0.0, 1.0, 0.0, 0.0, // row 1: [0,1,0,0] @ w = [0,1,0] + bias = [0.5, 0.5,0]
        ];
        let outputs = compiled.run(&[("x", &x_data)]);

        assert_eq!(outputs.len(), 1);
        let result = &outputs[0];
        assert_eq!(result.len(), 6); // [2, 3]

        assert!(
            (result[0] - 1.399).abs() < 0.01,
            "gelu(1.5) = {}",
            result[0]
        );
        assert!(
            (result[1] - -0.154).abs() < 0.01,
            "gelu(-0.5) = {}",
            result[1]
        );
        assert!((result[2]).abs() < 0.01, "gelu(0) = {}", result[2]);

        assert!(
            (result[3] - 0.346).abs() < 0.01,
            "gelu(0.5) = {}",
            result[3]
        );
        assert!(
            (result[4] - 0.346).abs() < 0.01,
            "gelu(0.5) = {}",
            result[4]
        );

        let x2 = vec![0.0f32; 8];
        let outputs2 = compiled.run(&[("x", &x2)]);
        let r2 = &outputs2[0];
        assert!((r2[0] - 0.346).abs() < 0.01, "gelu(0.5) = {}", r2[0]); // gelu(0+0.5)
    }

    #[test]
    #[cfg(feature = "cpu")]
    fn device_display() {
        use crate::device_ext::is_available;
        assert!(format!("{}", Device::Cpu).starts_with("CPU"));
        assert!(is_available(Device::Cpu));
        #[cfg(not(feature = "gpu"))]
        assert!(!is_available(Device::Gpu));
    }
}
