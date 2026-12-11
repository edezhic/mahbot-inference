// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Op registry — pluggable, trait-based extension point for custom ops.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::{OnceLock, RwLock};

use crate::{Graph, Node, NodeId, Shape};

pub struct LowerContext<'a> {
    pub inputs: &'a [NodeId],
    pub out: &'a mut Graph,
}

pub trait OpExtension: Send + Sync {
    /// Stable string identifier. Used as the registry key and as the
    /// `name` field on `Op::Custom { name, .. }`.
    fn name(&self) -> &str;

    fn num_inputs(&self) -> usize;

    fn infer_shape(&self, inputs: &[&Shape], attrs: &[u8]) -> Shape;

    fn lower(&self, _node: &Node, _ctx: &mut LowerContext) -> Option<NodeId> {
        None
    }

    /// Op-local invariants, checked by [`crate::verify`](fn@crate::verify).
    fn verify(&self, _node: &Node, _inputs: &[&Shape]) -> Vec<String> {
        Vec::new()
    }
}

/// Global registry. Read-mostly: backed by `RwLock` over a name-keyed
/// `HashMap`.
pub struct OpRegistry {
    ops: RwLock<HashMap<String, Arc<dyn OpExtension>>>,
}

impl OpRegistry {
    pub fn new() -> Self {
        Self {
            ops: RwLock::new(HashMap::new()),
        }
    }

    pub fn register(&self, op: Arc<dyn OpExtension>) {
        let name = op.name().to_string();
        let mut g = self.ops.write().unwrap();
        if g.contains_key(&name) {
            eprintln!(
                "mahbot-rlx-ir: OpExtension '{name}' was already registered — \
                 replacing the previous entry"
            );
        }
        g.insert(name, op);
    }

    pub fn try_register(&self, op: Arc<dyn OpExtension>) -> Result<(), CustomOpError> {
        let name = op.name().to_string();
        let mut g = self.ops.write().unwrap();
        if g.contains_key(&name) {
            return Err(CustomOpError::AlreadyRegistered(name));
        }
        g.insert(name, op);
        Ok(())
    }

    pub fn lookup(&self, name: &str) -> Option<Arc<dyn OpExtension>> {
        self.ops.read().unwrap().get(name).cloned()
    }

    /// Whether an op with this name is registered — check before
    /// [`Graph::custom_op`](crate::Graph::custom_op) to avoid its panic.
    pub fn contains(&self, name: &str) -> bool {
        self.ops.read().unwrap().contains_key(name)
    }

    pub fn list(&self) -> Vec<String> {
        self.ops.read().unwrap().keys().cloned().collect()
    }
}

/// Error building an `Op::Custom` node or registering an op extension.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CustomOpError {
    /// No [`OpExtension`] is registered under this name.
    NotRegistered(String),
    /// The op takes a different number of inputs than supplied.
    ArityMismatch {
        name: String,
        expected: usize,
        got: usize,
    },
    /// [`OpRegistry::try_register`] hit an existing name.
    AlreadyRegistered(String),
}

impl core::fmt::Display for CustomOpError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            CustomOpError::NotRegistered(n) => write!(
                f,
                "custom op '{n}' is not registered — call `mahbot_rlx_ir::register_op` first"
            ),
            CustomOpError::ArityMismatch {
                name,
                expected,
                got,
            } => write!(
                f,
                "custom op '{name}': registered op expects {expected} inputs, got {got}"
            ),
            CustomOpError::AlreadyRegistered(n) => {
                write!(f, "custom op '{n}' is already registered")
            }
        }
    }
}

impl core::error::Error for CustomOpError {}

impl Default for OpRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Process-wide default registry. Lazily initialized on first access.
pub fn global_registry() -> &'static OpRegistry {
    static REGISTRY: OnceLock<OpRegistry> = OnceLock::new();
    REGISTRY.get_or_init(OpRegistry::new)
}

/// Convenience: register an op with the global registry.
pub fn register_op(op: Arc<dyn OpExtension>) {
    global_registry().register(op);
}

/// Convenience: register with the global registry, erroring on a name clash
/// (strict variant of [`register_op`]).
pub fn register_op_strict(op: Arc<dyn OpExtension>) -> Result<(), CustomOpError> {
    global_registry().try_register(op)
}

/// Convenience: look up an op in the global registry.
pub fn lookup_op(name: &str) -> Option<Arc<dyn OpExtension>> {
    global_registry().lookup(name)
}

/// Convenience: whether an op name is registered in the global registry.
pub fn is_op_registered(name: &str) -> bool {
    lookup_op(name).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DType, Shape};

    struct DummyOp;
    impl OpExtension for DummyOp {
        fn name(&self) -> &str {
            "dummy"
        }
        fn num_inputs(&self) -> usize {
            1
        }
        fn infer_shape(&self, inputs: &[&Shape], _: &[u8]) -> Shape {
            inputs[0].clone()
        }
    }

    #[test]
    fn register_and_lookup() {
        let reg = OpRegistry::new();
        reg.register(Arc::new(DummyOp));
        let op = reg.lookup("dummy").expect("should find");
        assert_eq!(op.name(), "dummy");
        assert_eq!(op.num_inputs(), 1);
        let s = Shape::new(&[2, 3], DType::F32);
        let out = op.infer_shape(&[&s], &[]);
        assert_eq!(out, s);
    }

    #[test]
    fn contains_and_try_register_collision() {
        let reg = OpRegistry::new();
        assert!(!reg.contains("dummy"));
        reg.try_register(Arc::new(DummyOp))
            .expect("first register ok");
        assert!(reg.contains("dummy"));
        let err = reg.try_register(Arc::new(DummyOp)).unwrap_err();
        assert_eq!(err, CustomOpError::AlreadyRegistered("dummy".into()));
    }
}
