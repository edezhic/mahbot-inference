// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `dequant_gemm_gguf.wgsl` (the m > 1 row-grouped Q4_K / Q6_K / Q8_0 GEMM)

#[test]
fn wgsl_parses_validates_and_keeps_the_scheme_entry_points() {
    let module = naga::front::wgsl::parse_str(mahbot_rlx_wgpu::kernels::DEQUANT_GEMM_GGUF_WGSL)
        .expect("wgsl parse");
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("wgsl validate without any optional capability");
    let names: Vec<&str> = module
        .entry_points
        .iter()
        .map(|e| e.name.as_str())
        .collect();
    for want in [
        "dequant_gemm_q4k",
        "dequant_gemm_q6k",
        "dequant_gemm_q8_0",
        "dequant_gemm_q8_0_reassembly",
    ] {
        assert!(
            names.contains(&want),
            "missing entry point {want}: {names:?}"
        );
    }
    assert_eq!(names.len(), 4, "unexpected extra entry points: {names:?}");
    for avoided in ["atomic", "subgroup"] {
        assert!(
            !mahbot_rlx_wgpu::kernels::DEQUANT_GEMM_GGUF_WGSL.contains(avoided),
            "the shader must not use `{avoided}`"
        );
    }
}
