// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! RLX driver layer — devices, arenas, buffers, command streams.
//!
//! The `mahbot-rlx-ir → mahbot-rlx-driver → backends → mahbot-rlx-runtime`
//! chain stays strictly one-way.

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
