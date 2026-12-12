// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Where a copy step runs, as a pure function of its offsets, byte count and the arena — the
//! contiguous `Step::BufferCopy` and the row-move `Step::BufferCopyRows` alike.

const WINDOW_ALIGN: u64 = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CopyRoute {
    Skip,
    Device { base: u64, size: u64 },
    Host,
}

impl CopyRoute {
    pub(crate) fn joins_batch(self) -> bool {
        self.join_window().is_some()
    }

    /// The window a joining copy's dispatch covers, or `None` when the copy keeps its own submission.
    /// This is the whole of the join rule: only the device route joins, because `Host` reads and writes
    /// through the host (so it keeps its own submission, its own wait(s) and its own readback, with the
    /// device drained before it goes through the host) and `Skip` moves nothing.
    pub(crate) fn join_window(self) -> Option<(u64, u64)> {
        match self {
            CopyRoute::Device { base, size } => Some((base, size)),
            CopyRoute::Host | CopyRoute::Skip => None,
        }
    }
}

#[derive(Debug)]
pub(crate) struct CopyRouteInputs {
    pub src: u64,
    pub dst: u64,
    pub nbytes: u64,
    pub arena_size: u64,
    pub max_binding: u64,
    pub shard_size: u64,
    pub weight_operand: bool,
    pub deferred_writes: bool,
    pub force_host: bool,
}

/// The one storage-binding window that covers the byte range `[lo, hi)`, or `None` when this
/// adapter cannot bind one. `hi` must exceed `lo` — every caller passes a non-empty range — so the
/// rounded size is at least one block.
pub(crate) fn copy_window(
    lo: u64,
    hi: u64,
    arena_size: u64,
    max_binding: u64,
) -> Option<(u64, u64)> {
    let base = (lo / WINDOW_ALIGN) * WINDOW_ALIGN;
    let mut size = hi.saturating_sub(base).div_ceil(WINDOW_ALIGN) * WINDOW_ALIGN;
    if base.saturating_add(size) > arena_size {
        size = arena_size.saturating_sub(base);
    }
    if size > max_binding || base.saturating_add(size) < hi {
        return None;
    }
    Some((base, size))
}

pub(crate) fn copy_span(src: u64, dst: u64, nbytes: u64) -> (u64, u64) {
    (src.min(dst), src.max(dst).saturating_add(nbytes))
}

pub(crate) fn buffer_copy_route(i: &CopyRouteInputs) -> CopyRoute {
    if i.nbytes == 0 {
        return CopyRoute::Skip;
    }
    let (lo, hi) = if i.weight_operand {
        (0, i.max_binding.saturating_add(1))
    } else {
        copy_span(i.src, i.dst, i.nbytes)
    };
    let cross_shard = i.shard_size != 0 && !i.weight_operand && {
        let s = i.shard_size;
        let src_hi = i.src.saturating_add(i.nbytes.saturating_sub(1));
        let dst_hi = i.dst.saturating_add(i.nbytes.saturating_sub(1));
        i.src / s != src_hi / s || i.dst / s != dst_hi / s || i.src / s != i.dst / s
    };
    if hi.saturating_sub(lo) > i.max_binding
        || cross_shard
        || i.shard_size != 0
        || i.weight_operand
        || i.deferred_writes
        || i.force_host
    {
        return CopyRoute::Host;
    }
    // Otherwise the copy runs on the device — unless no window can cover the requested range, in which
    // case it is hosted rather than clipped.
    match copy_window(lo, hi, i.arena_size, i.max_binding) {
        Some((base, size)) => CopyRoute::Device { base, size },
        None => CopyRoute::Host,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ARENA: u64 = 1 << 20;
    const BIND: u64 = 1 << 16;

    fn inputs(src: u64, dst: u64, nbytes: u64) -> CopyRouteInputs {
        CopyRouteInputs {
            src,
            dst,
            nbytes,
            arena_size: ARENA,
            max_binding: BIND,
            shard_size: 0,
            weight_operand: false,
            deferred_writes: false,
            force_host: false,
        }
    }

    fn device_window(i: &CopyRouteInputs) -> (u64, u64) {
        match buffer_copy_route(i) {
            CopyRoute::Device { base, size } => (base, size),
            other => panic!("expected a device copy, got {other:?} for {i:?}"),
        }
    }

    #[test]
    fn unconstrained_copy_runs_on_the_device_and_its_window_covers_both_operands() {
        for (src, dst, nbytes) in [
            (0, 4096, 16),
            (8192, 256, 4096),
            (200, 4200, 1024),
            (BIND - 300, 8, 256),
        ] {
            let i = inputs(src, dst, nbytes);
            let (base, size) = device_window(&i);
            assert!(base <= src && src + nbytes <= base + size, "{i:?} window");
            assert!(base <= dst && dst + nbytes <= base + size, "{i:?} window");
            assert!(size <= BIND);
        }
    }

    #[test]
    fn a_zero_byte_copy_is_skipped_under_every_condition() {
        for (src, dst) in [(0, 0), (0, 32896), (32896, 0), (ARENA - 4, 7)] {
            let i = inputs(src, dst, 0);
            assert_eq!(buffer_copy_route(&i), CopyRoute::Skip, "{i:?}");
            let forced = CopyRouteInputs {
                weight_operand: true,
                deferred_writes: true,
                force_host: true,
                shard_size: 4096,
                ..inputs(src, dst, 0)
            };
            assert_eq!(buffer_copy_route(&forced), CopyRoute::Skip, "{forced:?}");
        }
    }

    #[test]
    fn a_range_ending_in_the_arena_tail_is_covered_not_clipped() {
        for arena_size in [ARENA + 16, ARENA - 16, 272, 528] {
            let nbytes = 64;
            let src = arena_size - nbytes; // last block of the arena
            let mut i = inputs(src, src - 64, nbytes);
            i.arena_size = arena_size;
            let (base, size) = device_window(&i);
            assert!(base <= i.dst, "{i:?}");
            assert!(
                base + size >= src + nbytes,
                "window [{base}, {}) clips the source tail of {i:?}",
                base + size
            );
            assert!(base + size <= arena_size, "window past the arena: {i:?}");
        }
    }

    #[test]
    fn an_uncoverable_window_is_hosted_rather_than_clipped() {
        let nbytes = 1000;
        let i = inputs(200 + BIND - nbytes, 200, nbytes);
        let (lo, hi) = copy_span(i.src, i.dst, i.nbytes);
        assert_eq!(
            hi - lo,
            BIND,
            "the span itself fits the binding limit exactly"
        );
        assert_eq!(copy_window(lo, hi, ARENA, BIND), None);
        assert_eq!(buffer_copy_route(&i), CopyRoute::Host);
    }

    #[test]
    fn each_hosting_condition_still_hosts() {
        let fits = inputs(0, 4096, 64);
        assert!(matches!(buffer_copy_route(&fits), CopyRoute::Device { .. }));

        let over_span = inputs(0, 0, BIND + 4);
        assert_eq!(buffer_copy_route(&over_span), CopyRoute::Host);

        let sharded = CopyRouteInputs {
            shard_size: 1 << 20,
            ..inputs(0, 4096, 64)
        };
        assert_eq!(buffer_copy_route(&sharded), CopyRoute::Host);

        let cross_shard = CopyRouteInputs {
            shard_size: 4096,
            ..inputs(0, 8192, 64)
        };
        assert_eq!(buffer_copy_route(&cross_shard), CopyRoute::Host);

        let weight = CopyRouteInputs {
            weight_operand: true,
            ..inputs(0, 4096, 64)
        };
        assert_eq!(buffer_copy_route(&weight), CopyRoute::Host);

        let deferred = CopyRouteInputs {
            deferred_writes: true,
            ..inputs(0, 4096, 64)
        };
        assert_eq!(buffer_copy_route(&deferred), CopyRoute::Host);

        let forced = CopyRouteInputs {
            force_host: true,
            ..inputs(0, 4096, 64)
        };
        assert_eq!(buffer_copy_route(&forced), CopyRoute::Host);
    }

    #[test]
    fn only_the_device_route_joins_the_enclosing_batch() {
        let row_write = CopyRouteInputs {
            max_binding: 4 << 30,
            ..inputs(262_400, 130_560, 256)
        };
        let CopyRoute::Device { base, size } = buffer_copy_route(&row_write) else {
            panic!("the pin's row write must take the device route");
        };
        assert!(base <= 130_560 && 262_400 + 256 <= base + size);
        assert_eq!(
            buffer_copy_route(&row_write).join_window(),
            Some((base, size))
        );

        let deferred = CopyRouteInputs {
            deferred_writes: true,
            ..inputs(0, 4096, 64)
        };
        assert!(buffer_copy_route(&deferred).join_window().is_none());
    }
}
