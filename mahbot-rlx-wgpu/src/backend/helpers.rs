// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use mahbot_rlx_ir::op::{Activation, BinaryOp, CmpOp, ReduceOp};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MatmulCompute {
    F32,
    F16,
    Coop16,
    /// Cooperative-matrix on Apple's `simdgroup_float8x8` — same hardware GEMM unit as Coop16 but with
    /// f32 operands and f32 accumulator. No precision loss vs F32 baseline; no f16 overflow risk in
    /// deep FFN sums.
    CoopF32,
    CoopF16Vk,
    CoopF16F32Acc,
    CoopF16F32AccScratch,
    Bf16Packed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MatmulQkvKind {
    F32,
    CoopF32,
    CoopF16Vk,
}

pub(crate) fn fft_dtype_tag(dtype: mahbot_rlx_ir::DType) -> u32 {
    match dtype {
        mahbot_rlx_ir::DType::F32 => 0,
        mahbot_rlx_ir::DType::F64 => 1,
        mahbot_rlx_ir::DType::C64 => 2,
        other => panic!("mahbot-rlx-wgpu Op::Fft: unsupported dtype {other:?}"),
    }
}

pub(crate) fn fft_dtype_from_tag(tag: u32) -> mahbot_rlx_ir::DType {
    match tag {
        0 => mahbot_rlx_ir::DType::F32,
        1 => mahbot_rlx_ir::DType::F64,
        2 => mahbot_rlx_ir::DType::C64,
        other => panic!("mahbot-rlx-wgpu Op::Fft: bad dtype tag {other}"),
    }
}

pub(crate) fn binary_op_id(op: BinaryOp) -> u32 {
    op.opcode()
}

pub(crate) fn compare_op_id(op: CmpOp) -> u32 {
    op.opcode()
}

pub(crate) fn reduce_op_id(op: ReduceOp) -> u32 {
    op.opcode()
}

pub(crate) fn activation_op_id(act: Activation) -> u32 {
    act.opcode_relu_first()
}

/// True when a matmul reads its weight `B` from the separate f16 shadow buffer (so `B` is NOT bound
/// through the arena binding). For these precisions the arena window must cover only the activation
/// + output, never the weight.
pub(crate) fn matmul_b_from_f16(precision: MatmulCompute, b_is_param: bool) -> bool {
    // The dense attention route's form reads B from its own f16 operand buffer — a side buffer, so it
    // is never the arena's to cover — whether or not a weight operand is involved (it has none).
    precision == MatmulCompute::CoopF16F32AccScratch
        || (b_is_param
            && matches!(
                precision,
                MatmulCompute::F16
                    | MatmulCompute::Coop16
                    | MatmulCompute::CoopF16Vk
                    | MatmulCompute::CoopF16F32Acc
            ))
}

/// True when a matmul reads its weight `B` from the packed-BF16 side buffer (`bf16_weight_buffer`)
/// instead of the arena — so the arena window must cover only the activation + output, never the
/// weight.
pub(crate) fn matmul_b_from_packed_bf16(precision: MatmulCompute, b_is_param: bool) -> bool {
    b_is_param && precision == MatmulCompute::Bf16Packed
}

/// The geometry `matmul_coop_f16_f32acc` admits, `(m, n, k)`: a cooperative store cannot be masked
/// (so `m` and `n` are whole 64×64 tiles) and a partial K stage would need a per-element bounds test
/// (so `k` is whole 32-word stages).
pub fn coop_f16_f32acc_admits(m: u64, n: u64, k: u64) -> bool {
    m.is_multiple_of(64) && n.is_multiple_of(64) && k.is_multiple_of(32)
}

/// Whether the crate's absolute f32 pin (`RLX_WGPU_MATMUL_F32_ONLY`) is in force: every 16-bit
/// matrix route stands down, including the cooperative f16-operand form. Read live, as the lowering
/// reads it (`lower.rs`'s `coop_ok`), not from a config snapshot — a pin set after the snapshot
/// must still stand the route down.
#[must_use]
pub fn f32_matmul_pinned() -> bool {
    mahbot_rlx_ir::env::flag("RLX_WGPU_MATMUL_F32_ONLY")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_matmul_pinned_tracks_the_live_switch() {
        let _pin =
            mahbot_rlx_ir::env::RuntimeOverrides::install(Some(("RLX_WGPU_MATMUL_F32_ONLY", "1")));
        assert!(f32_matmul_pinned());
        drop(_pin);
        let _off =
            mahbot_rlx_ir::env::RuntimeOverrides::install(Some(("RLX_WGPU_MATMUL_F32_ONLY", "0")));
        assert!(!f32_matmul_pinned());
    }
}
