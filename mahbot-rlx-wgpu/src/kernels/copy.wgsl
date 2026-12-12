// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// Generic flat copy. Handles Reshape (zero work, same byte content)
// and Cast (identity, since the arena is f32-uniform).

struct Params {
    n: u32,
    in_off: u32,
    out_off: u32,
    rows: u32,
    in_stride: u32,
    out_stride: u32,
    _p0: u32, _p1: u32,
};

@group(0) @binding(0) var<storage, read_write> arena: array<f32>;
@group(0) @binding(1) var<uniform>              params: Params;

@compute @workgroup_size(64)
fn copy(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ngs: vec3<u32>) {
    if (params.rows > 1u) {
        // One workgroup row per row move: `gid.y` is the row, `gid.x` the word in it.
        if (gid.y >= params.rows || gid.x >= params.n) { return; }
        arena[params.out_off + gid.y * params.out_stride + gid.x] =
            arena[params.in_off + gid.y * params.in_stride + gid.x];
        return;
    }
    let i = gid.x + gid.y * ngs.x * 64u;
    if (i >= params.n) { return; }
    arena[params.out_off + i] = arena[params.in_off + i];
}
