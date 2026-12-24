// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Thunks — pre-compiled kernel dispatch with zero per-call overhead.

// Edition 2024: bodies of `unsafe fn` are safe by default; `sl`/`sl_mut` stay `unsafe fn`.
#![allow(unsafe_op_in_unsafe_fn)]
//! No match dispatch, no HashMap lookup, no dimension computation.

use crate::arena::Arena;
use crate::op_registry::CpuKernel;
use mahbot_rlx_ir::op::{Activation, BinaryOp, CmpOp, ReduceOp};
use mahbot_rlx_ir::{Graph, NodeId, Op, RngOptions, Shape};
use std::collections::HashMap;
use std::sync::Arc;

/// Graph, arena, matmul-fold map and RNG state a `compile_*` function reads.
#[derive(Clone, Copy)]
pub(crate) struct CompileCtx<'a> {
    pub(crate) graph: &'a Graph,
    pub(crate) arena: &'a Arena,
    pub(crate) matmul_fold: &'a HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    pub(crate) rng: RngOptions,
}

mod types;
pub use types::*;

mod compile_dispatch;
pub use compile_dispatch::*;

mod exec_dispatch;
pub use exec_dispatch::*;

mod ops;
pub use ops::*;

mod scan;
pub use scan::*;

mod host_op;
pub use host_op::*;

mod while_loop;
pub use while_loop::*;

mod indexing_host;
pub use indexing_host::*;

#[cfg(test)]
mod tests;
