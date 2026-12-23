// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Graph I/O builders: inputs, parameters (plan #53).

use crate::{Graph, Node, NodeId, Op, Shape};

impl Graph {
    /// Graph input (runtime-provided tensor).
    pub fn input(&mut self, name: impl Into<String>, shape: Shape) -> NodeId {
        let name: String = name.into();
        self.push(Op::Input { name: name.clone() }, vec![], shape, Some(name))
    }

    /// Model parameter (weight loaded at init).
    pub fn param(&mut self, name: impl Into<String>, shape: Shape) -> NodeId {
        let name: String = name.into();
        self.push(Op::Param { name: name.clone() }, vec![], shape, Some(name))
    }

    /// Generic node constructor for custom ops.
    pub fn add_node(&mut self, op: Op, inputs: Vec<NodeId>, shape: Shape) -> NodeId {
        self.push(op, inputs, shape, None)
    }

    /// Add a copy of `node` with the given inputs, preserving its op, shape,
    /// debug name and origin.
    pub fn add_node_like(&mut self, node: &Node, inputs: Vec<NodeId>) -> NodeId {
        self.push_ext(
            node.op.clone(),
            inputs,
            node.shape.clone(),
            node.name.clone(),
            node.origin.clone(),
        )
    }

    /// Materialize a row-major f32 `Op::Constant` tensor of the given shape.
    pub(crate) fn const_f32_tensor(&mut self, data: Vec<f32>, dims: &[usize]) -> NodeId {
        debug_assert_eq!(
            data.len(),
            dims.iter().product::<usize>(),
            "const_f32_tensor: data length does not match dims"
        );
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in &data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.add_node(
            Op::Constant { data: bytes },
            vec![],
            Shape::new(dims, crate::DType::F32),
        )
    }

    pub fn custom_op(
        &mut self,
        name: impl Into<String>,
        attrs: Vec<u8>,
        inputs: Vec<NodeId>,
    ) -> NodeId {
        let name: String = name.into();
        let ext = crate::lookup_op(&name)
            .unwrap_or_else(|| panic!("custom_op: '{name}' is not registered in the op registry"));
        assert_eq!(
            ext.num_inputs(),
            inputs.len(),
            "custom_op '{name}': registered op expects {} inputs, got {}",
            ext.num_inputs(),
            inputs.len(),
        );
        let in_shapes: Vec<&Shape> = inputs.iter().map(|id| self.shape(*id)).collect();
        let out_shape = ext.infer_shape(&in_shapes, &attrs);
        let num_inputs = ext.num_inputs() as u32;
        self.push(
            Op::Custom {
                name,
                num_inputs,
                attrs,
            },
            inputs,
            out_shape,
            None,
        )
    }

    pub fn custom_op_packed(
        &mut self,
        name: impl Into<String>,
        attrs: Vec<u8>,
        inputs: Vec<NodeId>,
        out_shape: Shape,
    ) -> NodeId {
        let name: String = name.into();
        let ext = crate::lookup_op(&name).unwrap_or_else(|| {
            panic!("custom_op_packed: '{name}' is not registered in the op registry")
        });
        assert_eq!(
            ext.num_inputs(),
            inputs.len(),
            "custom_op_packed '{name}': registered op expects {} inputs, got {}",
            ext.num_inputs(),
            inputs.len(),
        );
        let num_inputs = ext.num_inputs() as u32;
        self.push(
            Op::Custom {
                name,
                num_inputs,
                attrs,
            },
            inputs,
            out_shape,
            None,
        )
    }

    pub fn fft(&mut self, x: NodeId, inverse: bool) -> NodeId {
        self.fft_norm(x, inverse, crate::fft::FftNorm::Backward)
    }

    /// 1D FFT with explicit normalization mode.
    pub fn fft_norm(&mut self, x: NodeId, inverse: bool, norm: crate::fft::FftNorm) -> NodeId {
        self.fft_algo(x, inverse, norm, crate::fft::FftAlgo::Native)
    }

    /// 1D FFT with explicit normalization and algorithm (rounding) — see
    /// [`crate::fft::FftAlgo`]; `FftAlgo::SCIPY` reproduces `scipy.fft` bits.
    pub fn fft_algo(
        &mut self,
        x: NodeId,
        inverse: bool,
        norm: crate::fft::FftNorm,
        algo: crate::fft::FftAlgo,
    ) -> NodeId {
        let s = self.shape(x).clone();
        crate::fft::fft_meta(&s);
        self.push(
            Op::Fft {
                inverse,
                norm,
                algo,
            },
            vec![x],
            s,
            None,
        )
    }

    pub fn fft_q(
        &mut self,
        x: NodeId,
        inverse: bool,
        norm: crate::fft::FftNorm,
        scale: crate::fft::FftQScale,
    ) -> NodeId {
        let s = self.shape(x).clone();
        let meta = crate::fft::fft_meta(&s);
        assert!(
            meta.n_complex.is_power_of_two(),
            "Op::FftQ length {} is not a power of two; only radix-2 is supported",
            meta.n_complex
        );
        self.push(
            Op::FftQ {
                inverse,
                norm,
                scale,
            },
            vec![x],
            s,
            None,
        )
    }

    /// Ternary pruned radix-2 butterfly stage — see [`Op::FftButterflyStage`].
    pub fn fft_butterfly_stage(
        &mut self,
        state: NodeId,
        gate: NodeId,
        rev: NodeId,
        tw_re: NodeId,
        tw_im: NodeId,
        stage: u32,
        n_fft: u32,
    ) -> NodeId {
        let s = self.shape(state).clone();
        self.push(
            Op::FftButterflyStage { stage, n_fft },
            vec![state, gate, rev, tw_re, tw_im],
            s,
            None,
        )
    }
}
