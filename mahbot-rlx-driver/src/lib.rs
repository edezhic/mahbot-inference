// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! RLX driver layer — devices, arenas, buffers, command streams.
//!
//! Borrowed from MAX's three-layer separation: graph (IR) →
//! engine (compiled artifacts, sessions) → driver (devices,
//! buffers). This crate owns the *physical* concerns (which device,
//! which buffer slot, which command stream); `mahbot-rlx-runtime` owns the
//! *logical* engine (Session, CompiledGraph).
//!
//! The split keeps the `mahbot-rlx-ir → mahbot-rlx-driver → backends → mahbot-rlx-runtime`
//! chain strictly one-way: a backend can reach `Device` without a
//! circular dependency on the engine, and a `Buffer` test does not pull
//! in the compile + execute pipeline.

pub mod arena;
pub mod buffer;
pub mod device;
pub mod handle;
pub mod stream;

pub use arena::DeviceArena;
pub use buffer::Buffer;
pub use device::{Device, DeviceFromStrError};
pub use handle::BufferHandle;
pub use stream::{CommandStream, SyncStream};
