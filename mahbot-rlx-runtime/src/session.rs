// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Session — the main entry point for compiling and executing graphs.

use crate::Device;
use crate::backend::Backend;
use crate::compiled::CompiledGraph;
use mahbot_rlx_ir::Graph;
use mahbot_rlx_ir::GraphModule;

/// A session manages graph compilation and execution on a device.
pub struct Session {
    device: Device,
}

impl Session {
    /// Create a session for the given device.
    pub fn new(device: Device) -> Self {
        assert!(
            crate::device_ext::is_available(device),
            "device {} is not available — {}",
            device,
            if crate::device_ext::feature_compiled(device) {
                format!(
                    "the `{}` feature is enabled but no such device/driver was found on this host",
                    device.as_arg()
                )
            } else {
                format!("enable the `{}` Cargo feature", device.as_arg())
            }
        );
        Self { device }
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Compile a MIR graph through the fusion-first pipeline (`GraphModule` → LIR).
    pub fn compile(&self, graph: Graph) -> CompiledGraph {
        self.compile_with(graph, &self.default_options())
    }

    /// Compile with explicit options (full control over the pipeline).
    pub fn compile_with(&self, graph: Graph, options: &crate::CompileOptions) -> CompiledGraph {
        if options.cache_param_invariant
            && let Some(staged) = self.try_hoist_param_invariant(&graph, options)
        {
            return staged;
        }
        self.compile_module_with(GraphModule::from_graph(graph), options)
            .expect("compile MIR graph through fusion pipeline")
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

    /// Compile a [`GraphModule`] (HIR or MIR stage) through the pipeline.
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
        crate::CompileOptions::new()
    }

    fn create_backend(&self) -> Box<dyn Backend> {
        crate::registry::backend_for(self.device).unwrap_or_else(|| {
            panic!(
                "no backend registered for device {} — enable feature `{}` \
                 (or call `mahbot_rlx_runtime::register_backend` for an external backend)",
                self.device,
                self.device.as_arg()
            )
        })
    }
}
