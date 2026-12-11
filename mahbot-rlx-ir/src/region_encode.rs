// RLX - versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared [`Op::ElementwiseRegion`] metadata encoding for GPU region kernels.

use crate::op::*;
use crate::shape::Shape;

pub const REGION_META_INPUT_WORDS: usize = 16;
pub const REGION_META_CHAIN_WORDS: usize = 128;
pub const REGION_META_TAIL_WORDS: usize = 6;
pub const REGION_META_WORDS: usize =
    REGION_META_INPUT_WORDS + REGION_META_CHAIN_WORDS + REGION_META_TAIL_WORDS;

/// Max batch slices for the single-launch batch region kernel.
pub const FK_BATCH_SINGLE_KERNEL_MAX: usize = 64;

/// `RLX_FK_BATCH_SINGLE_KERNEL=1` at compile time.
pub fn fk_batch_single_kernel_enabled() -> bool {
    crate::env::flag("RLX_FK_BATCH_SINGLE_KERNEL")
}

/// Whether `BatchElementwiseRegion` should use one batch-region launch.
pub fn fk_batch_use_single_launch(num_batch: usize, prologue: RegionPrologue) -> bool {
    fk_batch_single_kernel_enabled()
        && prologue == RegionPrologue::None
        && num_batch <= FK_BATCH_SINGLE_KERNEL_MAX
}

pub const REGION_PROLOGUE_NONE: u32 = 0;
pub const REGION_PROLOGUE_RESIZE_NEAREST_2X_NCHW: u32 = 1;

/// NCHW output dimensions for prologue kernels (`n,c,h,w`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionNchwDims {
    pub n: u32,
    pub c: u32,
    pub h: u32,
    pub w: u32,
}

impl RegionNchwDims {
    pub fn from_shape(shape: &Shape) -> Option<Self> {
        if shape.rank() != 4 {
            return None;
        }
        Some(Self {
            n: shape.dim(0).unwrap_static() as u32,
            c: shape.dim(1).unwrap_static() as u32,
            h: shape.dim(2).unwrap_static() as u32,
            w: shape.dim(3).unwrap_static() as u32,
        })
    }

    /// Linear element count for an NCHW tensor.
    pub fn num_elements(self) -> u32 {
        self.n * self.c * self.h * self.w
    }
}

/// 3D launch grid for resize-prologue region kernels (width x height x N*C).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrologueLaunchGrid {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

impl PrologueLaunchGrid {
    pub fn from_output_shape(shape: &Shape) -> Option<Self> {
        let d = RegionNchwDims::from_shape(shape)?;
        Some(Self {
            width: d.w,
            height: d.h,
            depth: d.n * d.c,
        })
    }
}

/// Encode operand for region chain steps (shared across CPU and wgpu).
pub fn encode_chain_operand(op: &ChainOperand) -> u32 {
    match *op {
        ChainOperand::Input(i) => i & 0x7FFF_FFFFu32,
        ChainOperand::Step(i) => 0x8000_0000u32 | (i & 0x7FFF_FFFFu32),
    }
}

pub fn activation_sub(a: Activation) -> u32 {
    match a {
        Activation::Gelu => 0,
        Activation::GeluApprox => 1,
        Activation::Silu => 2,
        Activation::Relu => 3,
        Activation::Sigmoid => 4,
        Activation::Tanh => 5,
        Activation::Exp => 6,
        Activation::Log => 7,
        Activation::Sqrt => 8,
        Activation::Rsqrt => 9,
        Activation::Neg => 10,
        Activation::Abs => 11,
        Activation::Round => 12,
        Activation::Sin => 13,
        Activation::Cos => 14,
        Activation::Tan => 15,
        Activation::Atan => 16,
        Activation::Recip => 17,
        Activation::Floor => 18,
        Activation::Ceil => 19,
        Activation::Sign => 20,
        Activation::Softplus => 21,
        Activation::Elu => 22,
        Activation::Erf => 23,
        Activation::HardSwish => 24,
        Activation::HardSigmoid => 25,
        Activation::Mish => 26,
        Activation::Softsign => 27,
        Activation::LogSigmoid => 28,
    }
}

pub fn binary_sub(b: BinaryOp) -> u32 {
    match b {
        BinaryOp::Add => 0,
        BinaryOp::Sub => 1,
        BinaryOp::Mul => 2,
        BinaryOp::Div => 3,
        BinaryOp::Max => 4,
        BinaryOp::Min => 5,
        BinaryOp::Pow => 6,
        BinaryOp::Mod => 7,
        BinaryOp::BitAnd => 8,
        BinaryOp::BitOr => 9,
        BinaryOp::BitXor => 10,
        BinaryOp::Shl => 11,
        BinaryOp::Shr => 12,
        BinaryOp::Atan2 => 13,
    }
}

pub fn compare_sub(c: CmpOp) -> u32 {
    match c {
        CmpOp::Eq => 0,
        CmpOp::Ne => 1,
        CmpOp::Lt => 2,
        CmpOp::Le => 3,
        CmpOp::Gt => 4,
        CmpOp::Ge => 5,
    }
}

/// Pack chain steps into 128 u32 words.
pub fn encode_chain_steps(chain: &[ChainStep]) -> [u32; REGION_META_CHAIN_WORDS] {
    let mut chain_enc = [0u32; REGION_META_CHAIN_WORDS];
    for (k, step) in chain.iter().enumerate() {
        let base = k * 4;
        let (kind, sub, lhs, rhs) = match step {
            ChainStep::Activation(a, src) => {
                (0u32, activation_sub(*a), encode_chain_operand(src), 0u32)
            }
            ChainStep::Cast(_, src) => (1u32, 0, encode_chain_operand(src), 0u32),
            ChainStep::Binary(op, l, r) => (
                2u32,
                binary_sub(*op),
                encode_chain_operand(l),
                encode_chain_operand(r),
            ),
            ChainStep::Compare(op, l, r) => (
                3u32,
                compare_sub(*op),
                encode_chain_operand(l),
                encode_chain_operand(r),
            ),
            ChainStep::Where(c, t, f) => (
                4u32,
                encode_chain_operand(c),
                encode_chain_operand(t),
                encode_chain_operand(f),
            ),
        };
        chain_enc[base] = kind;
        chain_enc[base + 1] = sub;
        chain_enc[base + 2] = lhs;
        chain_enc[base + 3] = rhs;
    }
    chain_enc
}

/// Prologue tag + NCHW shape + external input index for the region output tensor.
pub fn encode_prologue_tail(
    prologue: RegionPrologue,
    out_shape: &Shape,
    prologue_input: u32,
) -> [u32; REGION_META_TAIL_WORDS] {
    let mut tail = [0u32; REGION_META_TAIL_WORDS];
    match prologue {
        RegionPrologue::None => {}
        RegionPrologue::ResizeNearest2x => {
            if let Some(d) = RegionNchwDims::from_shape(out_shape) {
                tail[0] = REGION_PROLOGUE_RESIZE_NEAREST_2X_NCHW;
                tail[1] = d.n;
                tail[2] = d.c;
                tail[3] = d.h;
                tail[4] = d.w;
            }
        }
    }
    tail[5] = prologue_input.min(15);
    tail
}

/// Per-slice output shape for [`Op::BatchElementwiseRegion`] (batch axis 0 ? 1).
pub fn batch_region_slice_shape(batch_out: &Shape) -> Shape {
    if batch_out.rank() >= 1 {
        batch_out.clone().with_dim(0, crate::shape::Dim::Static(1))
    } else {
        batch_out.clone()
    }
}

/// Element count of one batch slice in a contiguous batch output tensor.
pub fn batch_region_slice_elems(batch_out: &Shape, num_batch: usize) -> Option<u32> {
    let total = batch_out.num_elements()?;
    let n = num_batch.max(1);
    Some((total / n) as u32)
}

/// f32-linear offset of batch slice `index` within a packed output buffer.
pub fn batch_region_slice_dst_off_f32(base_dst_off: u32, slice_elems: u32, index: usize) -> u32 {
    base_dst_off.saturating_add(index as u32 * slice_elems)
}

pub fn region_input_modulus(output: &Shape, input: &Shape) -> Result<u32, String> {
    let Some(out_elems) = output.num_elements() else {
        return Err("the region output's element count is not static".to_string());
    };
    let Some(in_elems) = input.num_elements() else {
        return Err("its element count is not static".to_string());
    };
    if in_elems == 0 {
        return Err("it has no elements".to_string());
    }
    if in_elems == out_elems {
        // Contiguous row-major: element `gid` of the operand is element `gid` of the
        // output, so the divisor is the identity whatever the axis layout says.
        return Ok(0);
    }
    if input.rank() > output.rank() {
        return Err(format!(
            "its rank {} exceeds the region output's {}",
            input.rank(),
            output.rank()
        ));
    }
    let lead = output.rank() - input.rank();
    let dim = |i: usize| input.dim(i).unwrap_static();
    let out_dim = |i: usize| output.dim(lead + i).unwrap_static();
    for i in 0..input.rank() {
        let (s, t) = (dim(i), out_dim(i));
        if s != 1 && s != t {
            return Err(format!(
                "its axis {i} is {s} against the output's {t}, which is not a broadcast, so \
                 one divisor would read a different element than the unfused path"
            ));
        }
    }
    // The kept axes have to be one contiguous block that reaches the last axis.
    let Some(first) = (0..input.rank()).find(|&i| dim(i) == out_dim(i) && dim(i) != 1) else {
        return Ok(1); // every operand axis is 1 — a scalar
    };
    if (first..input.rank()).any(|i| dim(i) != out_dim(i)) {
        return Err(
            "it keeps a mid-axis extent, and one divisor can only tile a trailing slice, \
             so it would read a different element than the unfused path"
                .to_string(),
        );
    }
    u32::try_from(in_elems).map_err(|_| format!("it has {in_elems} elements, beyond a u32 divisor"))
}

/// Bitmask of the operand slots `chain` reads: bit `i` is set when a step takes
/// `ChainOperand::Input(i)`.
fn region_input_slots(chain: &[ChainStep]) -> u32 {
    fn mark(slots: &mut u32, op: ChainOperand) {
        if let ChainOperand::Input(i) = op
            && i < 32
        {
            *slots |= 1 << i;
        }
    }
    let mut slots = 0u32;
    for step in chain {
        match step {
            ChainStep::Activation(_, x) | ChainStep::Cast(_, x) => mark(&mut slots, *x),
            ChainStep::Binary(_, l, r) | ChainStep::Compare(_, l, r) => {
                mark(&mut slots, *l);
                mark(&mut slots, *r);
            }
            ChainStep::Where(c, t, f) => {
                mark(&mut slots, *c);
                mark(&mut slots, *t);
                mark(&mut slots, *f);
            }
        }
    }
    slots
}

fn region_operand_refusal(
    output: &Shape,
    input: &Shape,
    stored: u32,
    operand: usize,
) -> Option<String> {
    match region_input_modulus(output, input) {
        Err(why) => Some(format!(
            "operand {operand} ({input}) over the {output} region output: {why}"
        )),
        Ok(expected) if !divisor_is_equivalent(expected, stored, output) => Some(format!(
            "operand {operand} ({input}) over the {output} region output admits \
             input_modulus={expected}, but the region stores {stored}: the divisor is the whole \
             broadcast rule, not a free parameter"
        )),
        Ok(_) => None,
    }
}

fn divisor_is_equivalent(expected: u32, stored: u32, output: &Shape) -> bool {
    if expected == stored {
        return true;
    }
    expected == 0 && output.num_elements().is_none_or(|n| stored as usize >= n)
}

pub fn region_modulus_refusals(graph: &crate::Graph, node: &crate::Node) -> Vec<String> {
    let (chain, declared, scalar_input_mask, input_modulus, prologue, prologue_input, batch) =
        match &node.op {
            Op::ElementwiseRegion {
                chain,
                num_inputs,
                scalar_input_mask,
                input_modulus,
                prologue,
                prologue_input,
            } => (
                chain,
                *num_inputs as usize,
                *scalar_input_mask,
                input_modulus,
                *prologue,
                *prologue_input as usize,
                false,
            ),
            Op::BatchElementwiseRegion {
                chain,
                num_batch_inputs,
                scalar_input_mask,
                input_modulus,
                prologue,
                prologue_input,
            } => (
                chain,
                *num_batch_inputs as usize,
                *scalar_input_mask,
                input_modulus,
                *prologue,
                *prologue_input as usize,
                true,
            ),
            _ => return Vec::new(),
        };
    // Report rather than index past the divisor array. A batch region's count names
    // slices of one operand, not operand slots, so it is not bounded by that array.
    if !batch && declared > REGION_META_INPUT_WORDS {
        return vec![format!(
            "declares {declared} operand(s) and the encoding has {REGION_META_INPUT_WORDS} \
             `input_modulus` slots"
        )];
    }
    let read = region_input_slots(chain);
    let mut refusals = Vec::new();
    for (i, id) in node.inputs.iter().enumerate().take(declared) {
        let slot = if batch { 0 } else { i };
        if read & (1 << slot) == 0
            || scalar_input_mask & (1 << slot) != 0
            || (prologue != RegionPrologue::None && slot == prologue_input)
            || (id.0 as usize) >= graph.len()
        {
            continue;
        }
        let input = graph.shape(*id);
        // `slot` is where the divisor lives (a batch region keeps its one operand's
        // divisor in slot 0); the message names the input that failed, `i`.
        let refusal = match (batch, node.shape.rank(), input.rank()) {
            (true, out_rank, in_rank) if out_rank >= 1 && in_rank >= 1 => {
                let basis = node.shape.clone().with_dim(0, input.dim(0));
                region_operand_refusal(&basis, input, input_modulus[slot], i)
            }
            _ => region_operand_refusal(&node.shape, input, input_modulus[slot], i),
        };
        if let Some(reason) = refusal {
            refusals.push(reason);
        }
    }
    refusals
}

/// Full device metadata buffer for [`Op::ElementwiseRegion`].
pub fn encode_elementwise_region_meta(
    input_offs: &[u32; REGION_META_INPUT_WORDS],
    chain: &[ChainStep],
    prologue: RegionPrologue,
    out_shape: &Shape,
    prologue_input: u32,
) -> [u32; REGION_META_WORDS] {
    let mut meta = [0u32; REGION_META_WORDS];
    meta[..REGION_META_INPUT_WORDS].copy_from_slice(input_offs);
    meta[REGION_META_INPUT_WORDS..REGION_META_INPUT_WORDS + REGION_META_CHAIN_WORDS]
        .copy_from_slice(&encode_chain_steps(chain));
    let tail = encode_prologue_tail(prologue, out_shape, prologue_input);
    let tail_start = REGION_META_INPUT_WORDS + REGION_META_CHAIN_WORDS;
    meta[tail_start..tail_start + REGION_META_TAIL_WORDS].copy_from_slice(&tail);
    meta
}

pub const WGSL_REGION_KERNEL_ACTIVATION_SUBS: &[u32] = &[
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28,
];

/// The first activation step in `chain` whose code `subs` has no arm for — the step
/// that would silently be computed as its own input.
pub fn first_unimplemented_activation(subs: &[u32], chain: &[ChainStep]) -> Option<Activation> {
    chain.iter().find_map(|step| match step {
        ChainStep::Activation(a, _) if !subs.contains(&activation_sub(*a)) => Some(*a),
        _ => None,
    })
}

/// Whether `subs` has an arm for every activation step in `chain`.
pub fn activation_subs_cover_chain(subs: &[u32], chain: &[ChainStep]) -> bool {
    first_unimplemented_activation(subs, chain).is_none()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DType;

    #[test]
    fn a_region_with_more_slots_than_the_encoding_reports_rather_than_panics() {
        let shape = Shape::new(&[16], DType::F32);
        let mut g = crate::Graph::new("wide");
        let inputs: Vec<crate::NodeId> = (0..17)
            .map(|i| g.input(format!("x{i}"), shape.clone()))
            .collect();
        let region = g.add_node(
            Op::ElementwiseRegion {
                chain: vec![ChainStep::Activation(
                    Activation::Relu,
                    ChainOperand::Input(0),
                )],
                num_inputs: 17,
                scalar_input_mask: 0,
                input_modulus: [0; 16],
                prologue: RegionPrologue::None,
                prologue_input: 0,
            },
            inputs,
            shape.clone(),
        );
        g.set_outputs(vec![region]);
        let refusals = region_modulus_refusals(&g, g.node(region));
        assert_eq!(refusals.len(), 1);
        assert!(refusals[0].contains("17"), "{:?}", refusals[0]);
    }

    #[test]
    fn a_stored_divisor_cannot_rescue_a_mid_axis_operand() {
        for stored in [0u32, 64] {
            let mut modulus = [0u32; 16];
            modulus[1] = stored;
            let mut g = crate::Graph::new("mid");
            let x = g.input("x", Shape::new(&[1, 64, 1, 32], DType::F32));
            let bias = g.input("bias", Shape::new(&[1, 64, 1, 1], DType::F32));
            let region = g.add_node(
                Op::ElementwiseRegion {
                    chain: vec![ChainStep::Binary(
                        BinaryOp::Add,
                        ChainOperand::Input(0),
                        ChainOperand::Input(1),
                    )],
                    num_inputs: 2,
                    scalar_input_mask: 0,
                    input_modulus: modulus,
                    prologue: RegionPrologue::None,
                    prologue_input: 0,
                },
                vec![x, bias],
                Shape::new(&[1, 64, 1, 32], DType::F32),
            );
            g.set_outputs(vec![region]);
            let refusals = region_modulus_refusals(&g, g.node(region));
            assert_eq!(refusals.len(), 1, "stored={stored}: {refusals:?}");
            assert!(
                refusals[0].contains("operand 1") && refusals[0].contains("mid-axis"),
                "stored={stored}: {}",
                refusals[0]
            );
        }
    }
}
