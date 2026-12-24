// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Unified compile options.

use mahbot_rlx_compile::FusionOptions;
use mahbot_rlx_ir::OpKind;
use std::collections::HashMap;

/// All knobs the compile pipeline understands.
/// Add new fields here rather than introducing new compile entry points.
#[derive(Debug, Clone)]
pub struct CompileOptions {
    /// Run dead-code elimination as part of compile. Default: true.
    pub dce: bool,
    /// Run constant folding. Default: true (cheap, only helps).
    pub constant_folding: bool,
    /// Per-target fusion toggles (skip fusion, weight concat, …).
    pub fusion_opts: FusionOptions,
    /// Arena alignment for buffer planning. Default: 64.
    pub arena_alignment: usize,
    /// Panic at compile time if fusion diagnostics report missed patterns.
    pub assert_fusion_clean: bool,
    pub supported_ops: Option<&'static [OpKind]>,
    /// Bake fixed param tensors into constants before DCE / constant folding.
    pub param_bindings: Option<HashMap<String, Vec<f32>>>,
    pub cache_param_invariant: bool,
    /// Print fusion before/after report (`RLX_FUSION_REPORT`).
    pub fusion_report: bool,
    /// Skip Conv+Bias+Act fusion (`RLX_DISABLE_CONV_BIAS_ACT_FUSION`).
    pub disable_conv_bias_act_fusion: bool,
    pub simplify_transposes: bool,
    /// Whether a graphics executable may take the cooperative-matrix GEMM route for a
    /// multi-row GGUF multiply. Default: on unless `RLX_WGPU_GEMM_COOP_DISABLE` is set.
    pub wgpu_gemm_coop: bool,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self::from_env()
    }
}

impl CompileOptions {
    /// Defaults with **no** process-env overlay (tests / explicit builders).
    pub fn baseline() -> Self {
        Self {
            dce: true,
            constant_folding: true,
            fusion_opts: FusionOptions::default(),
            arena_alignment: 64,
            assert_fusion_clean: false,
            supported_ops: None,
            param_bindings: None,
            cache_param_invariant: false,
            fusion_report: false,
            disable_conv_bias_act_fusion: false,
            simplify_transposes: false,
            wgpu_gemm_coop: true,
        }
    }

    /// `baseline` plus Public/compile-layer `RLX_*` overlays from the registry.
    pub fn from_env() -> Self {
        let mut opts = Self::baseline();
        opts.apply_env();
        opts
    }

    /// Overlay compile-layer env keys (idempotent). Uses [`mahbot_rlx_ir::env_registry`]
    pub fn apply_env(&mut self) {
        use mahbot_rlx_ir::env_registry;
        if env_registry::flag("RLX_CACHE_PARAM_INVARIANT") {
            self.cache_param_invariant = true;
        }
        if env_registry::flag("RLX_FUSION_REPORT") {
            self.fusion_report = true;
        }
        if env_registry::flag("RLX_DISABLE_CONV_BIAS_ACT_FUSION") {
            self.disable_conv_bias_act_fusion = true;
        }
        if env_registry::flag("RLX_SIMPLIFY_TRANSPOSES") {
            self.simplify_transposes = true;
        }
        if env_registry::flag("RLX_WGPU_GEMM_COOP_DISABLE") {
            self.wgpu_gemm_coop = false;
        }
    }

    pub fn new() -> Self {
        Self::from_env()
    }

    pub fn wgpu_gemm_coop(mut self, on: bool) -> Self {
        self.wgpu_gemm_coop = on;
        self
    }
    pub fn fusion_opts(mut self, opts: FusionOptions) -> Self {
        self.fusion_opts = opts;
        self
    }
}
