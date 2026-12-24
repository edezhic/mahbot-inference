// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Unified compile options.

use crate::Precision;
use mahbot_rlx_compile::scaled_quant_insert::ScaledQuantConfig;
use mahbot_rlx_compile::{FusionOptions, FusionTarget, PrecisionPolicy};
use mahbot_rlx_ir::OpKind;
use mahbot_rlx_ir::logical_kernel::KernelDispatchConfig;
use std::collections::HashMap;

/// All knobs the compile pipeline understands.
/// Add new fields here rather than introducing new compile entry points.
#[derive(Debug, Clone)]
pub struct CompileOptions {
    /// Target numeric precision for execution. Default: F32.
    pub precision: Precision,
    /// Optional per-op precision policy (mixed precision rewrite).
    pub policy: Option<PrecisionPolicy>,
    pub scaled_quant: Option<ScaledQuantConfig>,
    pub number_format: Option<mahbot_rlx_ir::NumberFormat>,
    pub number_format_options: mahbot_rlx_compile::emulate_format::EmulateOptions,
    /// RNG policy for in-graph [`Op::RngNormal`](mahbot_rlx_ir::Op::RngNormal) / [`Op::RngUniform`](mahbot_rlx_ir::Op::RngUniform) nodes.
    pub rng: mahbot_rlx_ir::RngOptions,
    /// Run dead-code elimination as part of compile. Default: true.
    pub dce: bool,
    /// Run constant folding. Default: true (cheap, only helps).
    pub constant_folding: bool,
    /// Override fusion pipeline target (default: inferred from device).
    pub fusion_target: Option<FusionTarget>,
    /// Per-target fusion toggles (skip fusion, elementwise regions, …).
    pub fusion_opts: FusionOptions,
    /// Arena alignment for buffer planning. Default: 64.
    pub arena_alignment: usize,
    /// Panic at compile time if fusion diagnostics report missed patterns.
    pub assert_fusion_clean: bool,
    pub supported_ops: Option<&'static [OpKind]>,
    /// When set, specialize symbolic dims before backend lowering.
    pub dim_binding: Option<mahbot_rlx_ir::DimBinding>,
    /// Bake fixed param tensors into constants before DCE / constant folding.
    pub param_bindings: Option<HashMap<String, Vec<f32>>>,
    /// Native vs common IR lowering ([`KernelDispatchConfig`], `RLX_KERNEL_DISPATCH=common`).
    pub kernel_dispatch: KernelDispatchConfig,
    pub scan_unroll_max_length: u32,
    pub cache_param_invariant: bool,
    /// Static provable NaN/Inf lint during compile (`RLX_LINT_NUMERICS`).
    pub lint_numerics: bool,
    /// Print fusion before/after report (`RLX_FUSION_REPORT`).
    pub fusion_report: bool,
    /// Skip Conv+Bias+Act fusion (`RLX_DISABLE_CONV_BIAS_ACT_FUSION`).
    pub disable_conv_bias_act_fusion: bool,
    /// Disable IO-gated peaks-only fusion (`RLX_NO_IO_PEAKS_OUTPUT`).
    pub no_io_peaks_output: bool,
    pub simplify_transposes: bool,
    pub half_casts: HalfCasts,
    /// Whether a graphics executable may take the cooperative-matrix GEMM route for a
    /// multi-row GGUF multiply. Default: on unless `RLX_WGPU_GEMM_COOP_DISABLE` is set.
    pub wgpu_gemm_coop: bool,
}

/// See [`CompileOptions::half_casts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HalfCasts {
    #[default]
    Widen,
    Round,
}

impl std::str::FromStr for HalfCasts {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "widen" | "f32" | "off" | "0" => Ok(Self::Widen),
            "round" | "on" | "1" => Ok(Self::Round),
            o => Err(format!("RLX_HALF_CASTS={o}: expected widen or round")),
        }
    }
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
            precision: Precision::F32,
            policy: None,
            scaled_quant: None,
            number_format: None,
            number_format_options: Default::default(),
            rng: mahbot_rlx_ir::RngOptions::default(),
            dce: true,
            constant_folding: true,
            fusion_target: None,
            fusion_opts: FusionOptions::default(),
            arena_alignment: 64,
            assert_fusion_clean: false,
            supported_ops: None,
            dim_binding: None,
            param_bindings: None,
            kernel_dispatch: KernelDispatchConfig::default(),
            scan_unroll_max_length: 64,
            cache_param_invariant: false,
            lint_numerics: false,
            fusion_report: false,
            disable_conv_bias_act_fusion: false,
            no_io_peaks_output: false,
            simplify_transposes: false,
            half_casts: HalfCasts::Widen,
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
        self.kernel_dispatch = KernelDispatchConfig::from_env();
        if env_registry::flag("RLX_LINT_NUMERICS") {
            self.lint_numerics = true;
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
        if env_registry::flag("RLX_NO_IO_PEAKS_OUTPUT") {
            self.no_io_peaks_output = true;
        }
        if let Some(v) = env_registry::var("RLX_HALF_CASTS") {
            match v.parse::<HalfCasts>() {
                Ok(h) => self.half_casts = h,
                Err(e) => panic!("{e}"),
            }
        }
        if let Some(spec) = env_registry::var("RLX_NUMBER_FORMAT") {
            match spec.parse::<mahbot_rlx_ir::NumberFormat>() {
                Ok(f) => self.number_format = Some(f),
                Err(e) => panic!("RLX_NUMBER_FORMAT: {e}"),
            }
        }
        if env_registry::flag("RLX_NUMBER_FORMAT_PARAMS_PREROUNDED") {
            self.number_format_options.params_prerounded = true;
        }
        if let Some(list) = env_registry::var("RLX_NUMBER_FORMAT_KEEP") {
            self.number_format_options.keep_ops = parse_keep_ops(&list);
        }
        if let Some(list) = env_registry::var("RLX_NUMBER_FORMAT_KEEP_PARAMS") {
            self.number_format_options.keep_params = list
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect();
        }
        if let Some(v) = env_registry::var("RLX_NUMBER_FORMAT_ROUND_RESIDUAL") {
            self.number_format_options.round_residual = match v.trim() {
                "1" | "true" => Some(true),
                "0" | "false" => Some(false),
                other => panic!("RLX_NUMBER_FORMAT_ROUND_RESIDUAL: expected 0 or 1, got {other:?}"),
            };
        }
    }

    pub fn new() -> Self {
        Self::from_env()
    }

    pub fn precision(mut self, p: Precision) -> Self {
        self.precision = p;
        self
    }
    /// Run the graph in `format` (see [`Self::number_format`]).
    pub fn number_format(mut self, format: mahbot_rlx_ir::NumberFormat) -> Self {
        self.number_format = Some(format);
        self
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

fn parse_keep_ops(list: &str) -> Vec<OpKind> {
    let kind = |name: &str| {
        OpKind::ALL
            .iter()
            .copied()
            .find(|k| format!("{k:?}").eq_ignore_ascii_case(name.trim()))
            .unwrap_or_else(|| panic!("RLX_NUMBER_FORMAT_KEEP: unknown op kind {name:?}"))
    };
    if let Some(only) = list.trim().strip_prefix('!') {
        let only = kind(only);
        return OpKind::ALL.iter().copied().filter(|k| *k != only).collect();
    }
    list.split(',')
        .filter(|s| !s.trim().is_empty())
        .map(kind)
        .collect()
}
