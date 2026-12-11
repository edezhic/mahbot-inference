// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lower logical kernels to common IR when native backend ops are unavailable.

use crate::lower_vae_ops::{LowerBatchNormInference, LowerGroupNorm, LowerResizeNearest2x};
use crate::pass::Pass;
use mahbot_rlx_ir::logical_kernel::{self, KernelDispatchConfig};
use mahbot_rlx_ir::{Graph, OpKind};

pub fn lower_logical_kernels(
    graph: Graph,
    supported: &[OpKind],
    config: KernelDispatchConfig,
) -> Graph {
    if supported.is_empty()
        && config.policy != mahbot_rlx_ir::logical_kernel::KernelDispatchPolicy::ForceCommon
        && config.force_common_kinds.is_empty()
    {
        return graph;
    }

    let to_lower = logical_kernel::logical_kinds_in_graph(&graph, supported, config);
    if to_lower.is_empty() {
        return graph;
    }

    let mut g = graph;
    for kind in to_lower {
        g = match kind {
            OpKind::GroupNorm => LowerGroupNorm.run(g),
            OpKind::BatchNormInference => LowerBatchNormInference.run(g),
            OpKind::ResizeNearest2x => LowerResizeNearest2x.run(g),
            _ => g,
        };
    }
    g
}
