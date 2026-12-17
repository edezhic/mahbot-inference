// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use mahbot_rlx_ir::OpKind;
use mahbot_rlx_wgpu::backend::WgpuExecutable;
use std::num::NonZeroUsize;

pub struct WgpuBackend;

impl Backend for WgpuBackend {
    fn supported_ops(&self) -> &'static [OpKind] {
        mahbot_rlx_wgpu::SUPPORTED_OPS
    }

    fn compile(&self, graph: Graph, options: &CompileOptions) -> Box<dyn ExecutableGraph> {
        use mahbot_rlx_fusion::Pass as _;
        let graph = mahbot_rlx_fusion::LowerIf.run(graph);
        let graph = mahbot_rlx_compile::legalize_or_rewrite_for_backend(
            graph,
            mahbot_rlx_wgpu::SUPPORTED_OPS,
        )
        .unwrap_or_else(|errors| {
            panic!(
                "{}",
                mahbot_rlx_compile::format_legalize_error("wgpu", &errors)
            );
        });
        let graph = apply_scan_device_preference(graph, options);
        let graph = crate::precompile::precompile_cleanup(graph, options);
        let graph = mahbot_rlx_compile::LegalizeBroadcast.run(graph);
        let compile_result = crate::stages::compile_graph_stages_for_backend(
            mahbot_rlx_driver::Device::Gpu,
            graph,
            options,
            mahbot_rlx_wgpu::SUPPORTED_OPS,
        );
        crate::stages::maybe_log_fusion(&compile_result.fusion);
        let graph = compile_result.lir.into_graph();
        let graph = match options.policy.clone() {
            Some(p) => mahbot_rlx_compile::AutoMixedPrecision::new(p).run(graph),
            None => graph,
        };
        let (graph, io_manifest) = cpu_low_precision::prepare_f32_exec_graph(graph);
        Box::new(WgpuExecutableWrapper {
            inner: WgpuExecutable::compile_rng_with_gemm_coop(
                graph,
                options.rng,
                options.wgpu_gemm_coop,
            ),
            io_manifest,
        })
    }

    fn compile_lir(&self, lir: LirModule, options: &CompileOptions) -> Box<dyn ExecutableGraph> {
        use mahbot_rlx_fusion::Pass as _;
        let graph = mahbot_rlx_compile::LegalizeBroadcast.run(lir.into_graph());
        let graph = prepare_fused_graph(graph, options, mahbot_rlx_wgpu::SUPPORTED_OPS, "wgpu");
        let (graph, io_manifest) = cpu_low_precision::prepare_f32_exec_graph(graph);
        Box::new(WgpuExecutableWrapper {
            inner: WgpuExecutable::compile_rng_with_gemm_coop(
                graph,
                options.rng,
                options.wgpu_gemm_coop,
            ),
            io_manifest,
        })
    }
}

struct WgpuExecutableWrapper {
    inner: WgpuExecutable,
    io_manifest: cpu_low_precision::IoDtypeManifest,
}

unsafe impl Send for WgpuExecutableWrapper {}

impl ExecutableGraph for WgpuExecutableWrapper {
    fn capabilities(&self) -> crate::ExecutableCapabilities {
        crate::ExecutableCapabilities {
            clone: true,
            gpu_handles: true,
            kv_resident: true,
            typed_io: true,
            active_extent: true,
            ..crate::ExecutableCapabilities::NONE
        }
    }

    fn set_param(&mut self, name: &str, data: &[f32]) {
        self.inner.set_param(name, data);
    }
    fn param_resident(&self, name: &str, len: usize) -> bool {
        self.inner.param_resident(name, len)
    }
    fn set_param_range(&mut self, name: &str, byte_offset: usize, data: &[u8]) -> bool {
        self.inner.set_param_range(name, byte_offset, data)
    }
    fn run(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        self.inner.run(inputs)
    }
    fn run_read_outputs(
        &mut self,
        inputs: &[(&str, &[f32])],
        read_indices: Option<&[usize]>,
    ) -> Vec<Vec<f32>> {
        self.inner.run_read_outputs(inputs, read_indices)
    }
    fn run_read_output_bytes(
        &mut self,
        inputs: &[(&str, &[f32])],
        read_indices: &[usize],
    ) -> Vec<Option<(Vec<u8>, mahbot_rlx_ir::DType)>> {
        let _ = self.inner.run_read_outputs(inputs, Some(&[]));
        read_indices
            .iter()
            .map(|&idx| self.inner.read_output_bytes(idx))
            .collect()
    }
    fn set_sample_seeds(&mut self, seeds: &[u64]) -> bool {
        self.inner.set_sample_seeds(seeds)
    }
    fn bind_gpu_handle(&mut self, name: &str, data: &[f32]) -> bool {
        self.inner.bind_gpu_handle(name, data)
    }
    fn write_gpu_handle_rows(
        &mut self,
        name: &str,
        row: usize,
        row_elems: usize,
        rows: &[f32],
    ) -> bool {
        self.inner.write_gpu_handle_rows(name, row, row_elems, rows)
    }
    fn write_gpu_handle_bytes(
        &mut self,
        name: &str,
        row: usize,
        row_bytes: usize,
        bytes: &[u8],
    ) -> bool {
        self.inner.write_handle_bytes(name, row, row_bytes, bytes)
    }
    fn register_kv_row_feed(
        &mut self,
        handle_name: &str,
        output_index: usize,
        ring: Option<NonZeroUsize>,
    ) -> bool {
        self.inner
            .register_kv_row_feed(handle_name, output_index, ring)
    }
    fn feed_kv_row(&mut self, src_row: usize, dst_row: usize, row_elems: usize) -> bool {
        self.inner.feed_kv_row(src_row, dst_row, row_elems)
    }
    fn feed_kv_row_split(
        &mut self,
        src_row: usize,
        position: usize,
        whole_dst: usize,
        row_elems: usize,
    ) -> bool {
        self.inner
            .feed_kv_row_split(src_row, position, whole_dst, row_elems)
    }
    fn feed_kv_batch_major_ragged(
        &mut self,
        src_row: usize,
        src_seq_cap: usize,
        dst_rows: &[usize],
        dst_seq_cap: usize,
        row_elems: usize,
    ) -> bool {
        self.inner.feed_kv_batch_major_ragged(
            src_row,
            src_seq_cap,
            dst_rows,
            dst_seq_cap,
            row_elems,
        )
    }
    fn read_output_row(&self, out_idx: usize, row: usize, row_inner: usize) -> Option<Vec<f32>> {
        self.inner.read_output_row(out_idx, row, row_inner)
    }
    fn has_gpu_handle(&self, name: &str) -> bool {
        self.inner.has_gpu_handle(name)
    }
    fn set_gpu_handle_feed(&mut self, handle_name: &str, output_index: usize) -> bool {
        self.inner.set_gpu_handle_feed(handle_name, output_index)
    }
    fn read_gpu_handle(&self, name: &str) -> Option<Vec<f32>> {
        self.inner.read_gpu_handle(name)
    }
    fn save_inputs(&mut self, names: &[&str]) -> bool {
        self.inner.save_inputs(names)
    }
    fn restore_inputs(&mut self) -> bool {
        self.inner.restore_inputs()
    }
    fn read_gpu_handle_row(&self, name: &str, row: usize, row_inner: usize) -> Option<Vec<f32>> {
        self.inner.read_gpu_handle_row(name, row, row_inner)
    }
    fn read_gpu_handle_rows(&self, rows: &[(&str, usize, usize)]) -> Vec<Option<Vec<f32>>> {
        self.inner.read_gpu_handle_rows(rows)
    }
    fn read_gpu_handle_spans(&self, spans: &[(&str, usize, usize)]) -> Vec<Option<Vec<u8>>> {
        self.inner.read_gpu_handle_spans(spans)
    }
    fn prepare_resident_gpu_handle(&mut self, name: &str) -> bool {
        self.inner.prepare_resident_gpu_handle(name)
    }
    fn register_state_feed(&mut self, handle_name: &str, output_index: usize) -> bool {
        self.inner.register_state_feed(handle_name, output_index)
    }
    fn feed_state(&mut self) -> bool {
        self.inner.feed_state()
    }
    fn set_active_extent(&mut self, extent: Option<(usize, usize)>) {
        self.inner.set_active_extent(extent);
    }

    fn set_rng(&mut self, rng: mahbot_rlx_ir::RngOptions) {
        self.inner.set_rng(rng);
    }

    fn rng(&self) -> mahbot_rlx_ir::RngOptions {
        self.inner.rng()
    }

    fn set_param_typed(&mut self, name: &str, data: &[u8], dtype: mahbot_rlx_ir::DType) {
        match dtype {
            mahbot_rlx_ir::DType::U8 | mahbot_rlx_ir::DType::I8 => {
                self.inner.set_param_bytes(name, data);
            }
            mahbot_rlx_ir::DType::F32 => {
                let f32_slice = mahbot_rlx_ir::bytes::decode_le::<f32>(data);
                self.inner.set_param(name, f32_slice.as_ref());
            }
            mahbot_rlx_ir::DType::BF16 => {
                if !self.inner.set_param_bf16_packed(name, data) {
                    self.inner.set_param_bytes(name, data);
                }
            }
            mahbot_rlx_ir::DType::F16
            | mahbot_rlx_ir::DType::F64
            | mahbot_rlx_ir::DType::I64
            | mahbot_rlx_ir::DType::I32
            | mahbot_rlx_ir::DType::U32
            | mahbot_rlx_ir::DType::Bool => {
                let f32 = super::widen_bytes_to_f32(data, dtype);
                self.inner.set_param(name, &f32);
            }
            other => panic!(
                "mahbot-rlx-wgpu set_param_typed: dtype {other:?} unsupported \
                             (f32-uniform arena; widen small ints/floats to F32)"
            ),
        }
    }

    fn run_typed(
        &mut self,
        inputs: &[(&str, &[u8], mahbot_rlx_ir::DType)],
    ) -> Vec<(Vec<u8>, mahbot_rlx_ir::DType)> {
        let mut owned: Vec<(String, Vec<f32>)> = Vec::with_capacity(inputs.len());
        for (name, data, dt) in inputs {
            let v: Vec<f32> = match *dt {
                mahbot_rlx_ir::DType::F32 => mahbot_rlx_ir::bytes::decode_le_vec::<f32>(data),
                mahbot_rlx_ir::DType::F16 => mahbot_rlx_ir::bytes::decode_le::<u16>(data)
                    .iter()
                    .map(|&b| half::f16::from_bits(b).to_f32())
                    .collect(),
                mahbot_rlx_ir::DType::BF16 => mahbot_rlx_ir::bytes::decode_le::<u16>(data)
                    .iter()
                    .map(|&b| half::bf16::from_bits(b).to_f32())
                    .collect(),
                mahbot_rlx_ir::DType::I64 => mahbot_rlx_ir::bytes::decode_le::<i64>(data)
                    .iter()
                    .map(|&x| x as f32)
                    .collect(),
                mahbot_rlx_ir::DType::I32 => mahbot_rlx_ir::bytes::decode_le::<i32>(data)
                    .iter()
                    .map(|&x| x as f32)
                    .collect(),
                mahbot_rlx_ir::DType::U8
                | mahbot_rlx_ir::DType::I8
                | mahbot_rlx_ir::DType::Bool => data.iter().map(|&b| b as f32).collect(),
                other => {
                    panic!("mahbot-rlx-wgpu run_typed: input '{name}' dtype {other:?} unsupported")
                }
            };
            owned.push((name.to_string(), v));
        }
        let refs: Vec<(&str, &[f32])> = owned
            .iter()
            .map(|(n, d)| (n.as_str(), d.as_slice()))
            .collect();
        let dtypes = super::declared_output_dtypes(&self.io_manifest, self.inner.output_dtypes());
        let outs = self.inner.run(&refs);
        outs.into_iter()
            .zip(
                dtypes
                    .into_iter()
                    .chain(std::iter::repeat(mahbot_rlx_ir::DType::F32)),
            )
            .map(|(v, dt)| (narrow_to_dtype(&v, dt), dt))
            .collect()
    }

    fn share_params_from(&mut self, src: &dyn ExecutableGraph) -> bool {
        let Some(src) = src
            .executable_as_any()
            .and_then(|a| a.downcast_ref::<WgpuExecutableWrapper>())
        else {
            return false;
        };
        self.inner.share_weights_from(&src.inner)
    }

    fn executable_as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn executable_as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }

    fn clone_box(&self) -> Box<dyn ExecutableGraph> {
        Box::new(WgpuExecutableWrapper {
            inner: self.inner.clone_for_cache(),
            io_manifest: self.io_manifest.clone(),
        })
    }

    fn wgpu_host_summary(&self) -> Option<String> {
        self.inner.host_summary()
    }

    fn wgpu_step_names(&self) -> Option<Vec<&'static str>> {
        Some(self.inner.test_step_names())
    }

    fn wgpu_scratch_bytes(&self) -> Option<u64> {
        Some(self.inner.test_scratch_bytes())
    }

    fn wgpu_arena_bytes(&self) -> Option<u64> {
        Some(self.inner.test_arena_bytes())
    }
}

fn narrow_to_dtype(v: &[f32], dt: mahbot_rlx_ir::DType) -> Vec<u8> {
    use mahbot_rlx_ir::DType;
    match dt {
        DType::F32 => {
            let mut bytes = Vec::with_capacity(v.len() * 4);
            for &x in v {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
            bytes
        }
        DType::F16 => {
            let mut bytes = Vec::with_capacity(v.len() * 2);
            for &x in v {
                bytes.extend_from_slice(&half::f16::from_f32(x).to_le_bytes());
            }
            bytes
        }
        DType::BF16 => {
            let mut bytes = Vec::with_capacity(v.len() * 2);
            for &x in v {
                bytes.extend_from_slice(&half::bf16::from_f32(x).to_le_bytes());
            }
            bytes
        }
        DType::F64 => {
            let mut bytes = Vec::with_capacity(v.len() * 8);
            for &x in v {
                bytes.extend_from_slice(&(x as f64).to_le_bytes());
            }
            bytes
        }
        DType::I8 => v.iter().map(|&x| x as i8 as u8).collect(),
        DType::U8 => v.iter().map(|&x| x as u8).collect(),
        DType::I16 => {
            let mut bytes = Vec::with_capacity(v.len() * 2);
            for &x in v {
                bytes.extend_from_slice(&(x as i16).to_le_bytes());
            }
            bytes
        }
        DType::I32 => {
            let mut bytes = Vec::with_capacity(v.len() * 4);
            for &x in v {
                bytes.extend_from_slice(&(x as i32).to_le_bytes());
            }
            bytes
        }
        DType::U32 => {
            let mut bytes = Vec::with_capacity(v.len() * 4);
            for &x in v {
                bytes.extend_from_slice(&(x as u32).to_le_bytes());
            }
            bytes
        }
        DType::I64 => {
            let mut bytes = Vec::with_capacity(v.len() * 8);
            for &x in v {
                bytes.extend_from_slice(&(x as i64).to_le_bytes());
            }
            bytes
        }
        DType::Bool => v
            .iter()
            .map(|&x| if x != 0.0 { 1u8 } else { 0u8 })
            .collect(),
        DType::C64 => {
            let mut bytes = Vec::with_capacity(v.len() * 4);
            for &x in v {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
            bytes
        }
        DType::C128 => {
            let mut bytes = Vec::with_capacity(v.len() * 8);
            for &x in v {
                bytes.extend_from_slice(&(x as f64).to_le_bytes());
            }
            bytes
        }
    }
}
