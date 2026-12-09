// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// BatchNormInference, channels-last (`idx = row * channels + c`).
// Mirrors `mahbot_rlx_cpu::kernels::batch_norm_inference`.
//
//   y   = γ · x̂ + β,   x̂ = (x − μ) / sqrt(σ² + ε)
//
// Without this kernel a batch-norm layer is host-routed, which costs a full
// arena readback per BN layer — dozens per forward pass in a CNN.
//
// **`1 / sqrt(v + eps)`, not `inverseSqrt(v + eps)`.** The CPU oracle computes a
// correctly-rounded `sqrt` then a correctly-rounded divide; `inverseSqrt` is an
// approximation, and neither WGSL `sqrt` nor `/` is correctly rounded. `inv`
// multiplies every element of its channel, so that error is not local — a bare
// `1.0 / sqrt(x)` measured 1 ULP off the oracle and broke the parity gate.
//
// What remains after that is a genuine difference, not a gap: Metal contracts
// the multiply-ADD in the forward into an `fma`, one rounding where the CPU does
// two.
//
struct Params {
    /// Total elements — `count * channels`.
    n: u32,
    channels: u32,
    eps: f32,
    src_off: u32,
    gamma_off: u32,
    beta_off: u32,
    mean_off: u32,
    var_off: u32,
    dst_off: u32,
};

@group(0) @binding(0) var<storage, read_write> arena: array<f32>;
@group(0) @binding(1) var<uniform>             params: Params;

// `rlx_div_rn` / `rlx_sqrt_rn` (correctly rounded, from `rlxsl::exact`) are
// prepended by build.rs. A Newton step on `sqrt` used to stand in for the
// latter: it repaired Metal's approximate root but moved NVIDIA's exact one by
// 1 ULP.
fn inv_std(c: u32) -> f32 {
    return rlx_div_rn(1.0, rlx_sqrt_rn(arena[params.var_off + c] + params.eps));
}

fn tid(gid: vec3<u32>, ngs: vec3<u32>) -> u32 {
    return gid.x + gid.y * ngs.x * 64u;
}

@compute @workgroup_size(64)
fn batch_norm_inference(@builtin(global_invocation_id) gid: vec3<u32>,
                        @builtin(num_workgroups) ngs: vec3<u32>) {
    let i = tid(gid, ngs);
    if (i >= params.n || params.channels == 0u) { return; }
    let c = i % params.channels;
    let xhat = (arena[params.src_off + i] - arena[params.mean_off + c]) * inv_std(c);
    arena[params.dst_off + i] =
        arena[params.gamma_off + c] * xhat + arena[params.beta_off + c];
}
