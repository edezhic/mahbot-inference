// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Session — the main entry point for compiling and executing graphs.

use crate::backend::Backend;
use crate::compiled::CompiledGraph;
use crate::precision::Precision;
use mahbot_rlx_compile::PrecisionPolicy;
use mahbot_rlx_driver::Device;
use mahbot_rlx_ir::Graph;
use mahbot_rlx_ir::GraphModule;
use mahbot_rlx_ir::hir::HirModule;

/// A session manages graph compilation and execution on a device.
pub struct Session {
    device: Device,
    precision: Precision,
    policy: Option<PrecisionPolicy>,
}

impl Session {
    /// Create a session for the given device at default (F32) precision.
    pub fn new(device: Device) -> Self {
        Self::new_with_precision(device, Precision::F32)
    }

    /// Create a session targeting a specific numeric precision.
    /// Backends fall back to F32 if the requested precision isn't supported.
    pub fn new_with_precision(device: Device, precision: Precision) -> Self {
        assert!(
            crate::device_ext::is_available(device),
            "device {} is not available — {}",
            device,
            if crate::device_ext::feature_compiled(device) {
                format!(
                    "the `{}` feature is enabled but no such device/driver was found on this host",
                    feature_name(device)
                )
            } else {
                format!("enable the `{}` Cargo feature", feature_name(device))
            }
        );
        Self {
            device,
            precision,
            policy: None,
        }
    }

    pub fn with_policy(mut self, policy: PrecisionPolicy) -> Self {
        self.policy = Some(policy);
        self
    }

    pub fn device(&self) -> Device {
        self.device
    }
    pub fn precision(&self) -> Precision {
        self.precision
    }
    pub fn policy(&self) -> Option<&PrecisionPolicy> {
        self.policy.as_ref()
    }

    /// Compile a MIR graph through the fusion-first pipeline (`GraphModule` → LIR).
    pub fn compile(&self, mut graph: Graph) -> CompiledGraph {
        mahbot_rlx_ir::apply_fft_policy(&mut graph);
        self.compile_untapped(graph)
    }

    fn compile_untapped(&self, graph: Graph) -> CompiledGraph {
        if mahbot_rlx_ir::dynamic::has_dynamic_dims(&graph) {
            return self.compile_deferred(graph, self.default_options());
        }
        let opts = self.default_options();
        if opts
            .number_format
            .is_some_and(|f| f != mahbot_rlx_ir::NumberFormat::F32)
            || opts.half_casts == crate::HalfCasts::Round
        {
            return self.compile_with(graph, &opts);
        }
        let (graph, df) = self.lower_f64(graph, &opts);
        let mut compiled = if opts.cache_param_invariant
            && let Some(staged) = self.try_hoist_param_invariant(&graph, &opts)
        {
            staged
        } else {
            self.compile_module(GraphModule::from_graph(graph))
                .expect("compile MIR graph through fusion pipeline")
        };
        compiled.set_df_boundary(df);
        compiled
    }

    fn try_hoist_param_invariant(
        &self,
        graph: &Graph,
        options: &crate::CompileOptions,
    ) -> Option<CompiledGraph> {
        let split = mahbot_rlx_compile::split_param_invariant(graph)?;
        let mut sub = options.clone();
        sub.cache_param_invariant = false;
        let prepare = self.compile_with(split.prepare, &sub);
        let main = self.compile_with(split.main, &sub);
        Some(main.with_staging(
            prepare,
            split.boundary,
            split.prepare_params,
            split.main_params,
        ))
    }

    /// Wrap a dynamic-shape graph so it specializes + recompiles per input shape.
    fn compile_deferred(&self, graph: Graph, options: crate::CompileOptions) -> CompiledGraph {
        let backend = self.create_backend();
        let io_dtypes: Vec<(String, mahbot_rlx_ir::DType)> = graph
            .nodes()
            .iter()
            .filter_map(|n| match &n.op {
                mahbot_rlx_ir::Op::Input { name } | mahbot_rlx_ir::Op::Param { name } => {
                    Some((name.clone(), n.shape.dtype()))
                }
                _ => None,
            })
            .collect();
        let inner = Box::new(crate::deferred::DeferredExecutable::new(
            graph,
            backend,
            options,
            self.device,
        ));
        let mut compiled = CompiledGraph::new(inner, self.device);
        compiled.set_io_dtypes(io_dtypes);
        compiled
    }

    /// Explicit legacy alias — same as [`Self::compile`].
    pub fn compile_graph(&self, graph: Graph) -> CompiledGraph {
        self.compile(graph)
    }

    /// Compile with explicit options (full control over the pipeline).
    pub fn compile_with(&self, mut graph: Graph, options: &crate::CompileOptions) -> CompiledGraph {
        mahbot_rlx_ir::apply_fft_policy(&mut graph);
        self.compile_with_untapped(graph, options)
    }

    fn compile_with_untapped(
        &self,
        graph: Graph,
        options: &crate::CompileOptions,
    ) -> CompiledGraph {
        let graph = match options.scaled_quant {
            Some(cfg) => mahbot_rlx_compile::scaled_quant_insert::insert_scaled_matmul(graph, cfg),
            None => graph,
        };
        let graph = if options.half_casts == crate::HalfCasts::Round {
            crate::cpu_low_precision::round_half_casts(graph)
        } else {
            graph
        };
        let upload_rounding = upload_rounding(&graph, options);
        let (graph, widened) = apply_number_format(graph, options);
        self.check_native_f64(&graph, options);
        let unfused;
        let options = if self.device == Device::Cpu && !widened.is_empty() {
            let mut o = options.clone();
            o.fusion_opts.skip_fusion = true;
            unfused = o;
            &unfused
        } else {
            options
        };
        let (graph, df) = self.lower_f64(graph, options);
        let mut compiled = self.compile_graph_stage(graph, options);
        compiled.set_upload_rounding(upload_rounding);
        compiled.set_widened_params(widened);
        compiled.set_df_boundary(df);
        compiled
    }

    #[cfg_attr(not(feature = "cpu"), allow(unused_variables))]
    fn check_native_f64(&self, graph: &Graph, options: &crate::CompileOptions) {
        if self.device != Device::Cpu
            || options.number_format != Some(mahbot_rlx_ir::NumberFormat::F64)
        {
            return;
        }
        #[cfg(feature = "cpu")]
        {
            let f64_at = |id: &mahbot_rlx_ir::NodeId| {
                graph.node(*id).shape.dtype() == mahbot_rlx_ir::DType::F64
            };
            let bad = graph.nodes().iter().find(|n| {
                (f64_at(&n.id) || n.inputs.iter().any(f64_at))
                    && !mahbot_rlx_cpu::f64_kernels::native_f64(&n.op)
            });
            if let Some(n) = bad {
                panic!(
                    "number format f64: the CPU has no f64 kernel for {} (node {:?} in `{}`)",
                    n.op, n.id, graph.name
                );
            }
        }
    }

    fn lower_f64(
        &self,
        graph: Graph,
        options: &crate::CompileOptions,
    ) -> (Graph, Option<crate::compiled::DfBoundary>) {
        use mahbot_rlx_compile::lower_f64;
        let forced = match options.number_format {
            Some(mahbot_rlx_ir::NumberFormat::F64x2) => true,
            Some(mahbot_rlx_ir::NumberFormat::F64) => self.device != Device::Cpu,
            _ => false,
        };
        if !lower_f64::has_f64(&graph) || (self.device == Device::Cpu && !forced) {
            return (graph, None);
        }
        let decomposed = if forced {
            match mahbot_rlx_compile::decompose_f64::decompose_f64(&graph) {
                Ok(d) => Some(d),
                Err(e) => panic!(
                    "{e}: number format {} on {:?}",
                    options.number_format.expect("forced implies a format"),
                    self.device
                ),
            }
        } else {
            None
        };
        let l = match lower_f64::lower_f64(decomposed.as_ref().unwrap_or(&graph)) {
            Ok(l) => l,
            Err(e) if forced => panic!(
                "{e}: number format {} needs double-single kernels on {:?}{}",
                options.number_format.expect("forced implies a format"),
                self.device,
                match options.number_format {
                    Some(mahbot_rlx_ir::NumberFormat::F64) => " (use --device cpu for native f64)",
                    _ => "",
                }
            ),
            Err(e) => {
                if mahbot_rlx_ir::env::flag("RLX_LOG_F64_LOWERING") {
                    eprintln!("rlx: F64 graph left as is on {:?}: {e}", self.device);
                }
                return (graph, None);
            }
        };
        if let Some((_, op)) =
            crate::device_ext::first_unsupported_op_with_options(self.device, &l.graph, options)
        {
            if forced {
                panic!(
                    "number format f64x2: {:?} has no kernel for {op}",
                    self.device
                );
            }
            return (graph, None);
        }
        let df = crate::compiled::DfBoundary {
            inputs: l.df_inputs.into_iter().collect(),
            params: l.df_params.into_iter().collect(),
            outputs: l.df_outputs,
        };
        (l.graph, Some(df))
    }

    fn compile_graph_stage(&self, graph: Graph, options: &crate::CompileOptions) -> CompiledGraph {
        if mahbot_rlx_ir::dynamic::has_dynamic_dims(&graph) {
            return self.compile_deferred(graph, options.clone());
        }
        if options.cache_param_invariant
            && let Some(staged) = self.try_hoist_param_invariant(&graph, options)
        {
            return staged;
        }
        self.compile_module_with(GraphModule::from_graph(graph), options)
            .expect("compile MIR graph through fusion pipeline")
    }

    /// Compile a fusion-first HIR module through HIR → MIR → LIR.
    pub fn compile_hir(
        &self,
        hir: HirModule,
    ) -> Result<CompiledGraph, mahbot_rlx_ir::hir::LowerError> {
        self.compile_hir_with(hir, &self.default_options())
    }

    /// Compile HIR with explicit compile options.
    pub fn compile_hir_with(
        &self,
        hir: HirModule,
        options: &crate::CompileOptions,
    ) -> Result<CompiledGraph, mahbot_rlx_ir::hir::LowerError> {
        if options
            .number_format
            .is_some_and(|f| f != mahbot_rlx_ir::NumberFormat::F32)
        {
            return Ok(self.compile_with(hir.lower_to_mir()?.into_graph(), options));
        }
        let backend = self.create_backend();
        let executable = backend.compile_hir(hir, self.device, options)?;
        Ok(CompiledGraph::new(executable, self.device))
    }

    /// Compile a [`GraphModule`] (HIR/MIR/LIR stage) through the pipeline.
    pub fn compile_module(
        &self,
        module: GraphModule,
    ) -> Result<CompiledGraph, mahbot_rlx_ir::hir::LowerError> {
        self.compile_module_with(module, &self.default_options())
    }

    /// Compile a [`GraphModule`] with explicit compile options.
    pub fn compile_module_with(
        &self,
        module: GraphModule,
        options: &crate::CompileOptions,
    ) -> Result<CompiledGraph, mahbot_rlx_ir::hir::LowerError> {
        let backend = self.create_backend();
        let io_dtypes = module.io_dtypes();
        let io_spec = module.as_graph().map(|g| {
            let mut spec = crate::io_check::IoSpec::from_graph(g);
            if let Some(b) = &options.param_bindings {
                spec.mark_params(b.keys());
            }
            spec
        });
        let executable = backend.compile_module(module, self.device, options)?;
        let mut compiled = CompiledGraph::new(executable, self.device);
        compiled.set_io_dtypes(io_dtypes);
        if let Some(spec) = io_spec {
            compiled.set_io_spec(spec);
        }
        Ok(compiled)
    }

    fn default_options(&self) -> crate::CompileOptions {
        let opts = crate::CompileOptions::new().precision(self.precision);
        match &self.policy {
            Some(p) => opts.policy(p.clone()),
            None => opts,
        }
    }

    fn create_backend(&self) -> Box<dyn Backend> {
        crate::registry::backend_for(self.device).unwrap_or_else(|| {
            panic!(
                "no backend registered for device {} — enable feature `{}` \
                 (or call `mahbot_rlx_runtime::register_backend` for an external backend)",
                self.device,
                feature_name(self.device)
            )
        })
    }
}

pub(crate) fn feature_name(device: Device) -> &'static str {
    match device {
        Device::Cpu => "cpu",
        Device::Gpu => "gpu",
    }
}

fn upload_rounding(
    graph: &Graph,
    options: &crate::CompileOptions,
) -> Option<crate::compiled::UploadRounding> {
    let (format, scaling) = options.number_format.and_then(|f| f.weights())?;
    let o = &options.number_format_options;
    if o.params_in_graph || o.params_prerounded {
        return None;
    }
    let tables = mahbot_rlx_compile::emulate_format::position_table_params(graph);
    let row_len = graph
        .nodes()
        .iter()
        .filter_map(|n| match &n.op {
            mahbot_rlx_ir::Op::Param { name }
                if n.shape.dtype().is_float()
                    && !tables.contains(name)
                    && mahbot_rlx_compile::emulate_format::rounds_param_shape(format, &n.shape)
                    && !o.keep_params.iter().any(|k| name.contains(k.as_str())) =>
            {
                let row = match n.shape.dims().last() {
                    Some(mahbot_rlx_ir::Dim::Static(r)) => *r,
                    _ => 1,
                };
                Some((name.clone(), row.max(1)))
            }
            _ => None,
        })
        .collect();
    Some(crate::compiled::UploadRounding {
        format,
        scaling,
        row_len,
    })
}

/// Apply [`CompileOptions::number_format`](crate::CompileOptions::number_format).
fn apply_number_format(graph: Graph, options: &crate::CompileOptions) -> (Graph, Vec<String>) {
    use mahbot_rlx_ir::NumberFormat;
    match options.number_format {
        None | Some(NumberFormat::F32) => (graph, Vec::new()),
        Some(f @ (NumberFormat::Float { .. } | NumberFormat::Mixed { .. })) => (
            mahbot_rlx_compile::emulate_format::emulate_number_format(
                graph,
                f.weights(),
                f.activations(),
                &options.number_format_options,
            ),
            Vec::new(),
        ),
        Some(NumberFormat::F64 | NumberFormat::F64x2)
            if mahbot_rlx_compile::lower_f64::has_f64(&graph) =>
        {
            (graph, Vec::new())
        }
        Some(NumberFormat::F64 | NumberFormat::F64x2) => {
            let p = mahbot_rlx_compile::promote_f64::promote_to_f64(&graph);
            (p.graph, p.widened_params)
        }
    }
}
