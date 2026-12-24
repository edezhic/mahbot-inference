// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Assembles the generated WGSL shaders in `$OUT_DIR`, each `include_str!`d by
// `src/kernels/mod.rs`: the unary/activation, binary, elementwise-region and
// compare kernels (their dispatch switches are @generated from the single
// scalar-expression manifest in `mahbot_rlxsl` and prepended to the hand-written
// plumbing in `src/kernels/*_main.wgsl` / `elementwise_region.wgsl`), the
// batch-norm kernel, and the conv3d / conv3d_ctile / group-norm kernels (plus
// the `conv3d_ctile_split` and `group_norm_split` arena-striped variants) whose
// folded activation reuses the generated unary math.

use std::{env, fs, path::Path};

fn main() {
    let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
    let main_src = fs::read_to_string("src/kernels/unary_main.wgsl")
        .expect("read src/kernels/unary_main.wgsl");
    // The generated modules call the correctly-rounded helpers but do not
    // define them; every shader except `compare` (which uses no `rlx_*`
    // helpers) gets exactly one copy.
    let helpers = mahbot_rlxsl::exact::wgsl_numeric_helpers();
    let activation = mahbot_rlxsl::wgsl_activation_module(mahbot_rlxsl::OpcodeScheme::ReluFirst);
    let combined = format!("{helpers}\n{activation}\n{main_src}");
    fs::write(Path::new(&out_dir).join("unary.wgsl"), combined).expect("write $OUT_DIR/unary.wgsl");

    // Standalone `binary` kernel: per-op math (`rlx_binary_apply`) @generated from
    // the shared mahbot_rlxsl manifest, prepended to the plumbing in binary_main.wgsl.
    let bin_main = fs::read_to_string("src/kernels/binary_main.wgsl")
        .expect("read src/kernels/binary_main.wgsl");
    let bin = mahbot_rlxsl::binary::wgsl_binary_module();
    fs::write(
        Path::new(&out_dir).join("binary.wgsl"),
        format!("{helpers}\n{bin}\n{bin_main}"),
    )
    .expect("write $OUT_DIR/binary.wgsl");

    // Fused elementwise regions: binary and activation steps call the same
    // generated math as the standalone kernels, the activation switch keyed by
    // the region's own `sub` codes (`OpcodeScheme::Region`).
    let region_act = mahbot_rlxsl::wgsl_activation_module(mahbot_rlxsl::OpcodeScheme::Region);
    let region_main = fs::read_to_string("src/kernels/elementwise_region.wgsl")
        .expect("read src/kernels/elementwise_region.wgsl");
    fs::write(
        Path::new(&out_dir).join("elementwise_region.wgsl"),
        format!("{helpers}\n{bin}\n{region_act}\n{region_main}"),
    )
    .expect("write $OUT_DIR/elementwise_region.wgsl");

    // Batch norm: `inv = 1 / sqrt(var + eps)` with the correctly-rounded helpers.
    let bn_main = fs::read_to_string("src/kernels/batch_norm_inference.wgsl")
        .expect("read src/kernels/batch_norm_inference.wgsl");
    fs::write(
        Path::new(&out_dir).join("batch_norm_inference.wgsl"),
        format!("{helpers}\n{bn_main}"),
    )
    .expect("write $OUT_DIR/batch_norm_inference.wgsl");

    // Standalone `compare` kernel: per-op comparison (`rlx_compare_apply`)
    // @generated from the shared mahbot_rlxsl manifest, prepended to compare_main.wgsl.
    let cmp_main = fs::read_to_string("src/kernels/compare_main.wgsl")
        .expect("read src/kernels/compare_main.wgsl");
    let cmp = mahbot_rlxsl::compare::wgsl_compare_module();
    fs::write(
        Path::new(&out_dir).join("compare.wgsl"),
        format!("{cmp}\n{cmp_main}"),
    )
    .expect("write $OUT_DIR/compare.wgsl");

    // conv3d and group-norm kernels: the store applies an optional folded activation with
    // the same generated math as the unary kernel.
    // `put` / `got` write the output into the arena binding, or in a
    // `{k}_split.wgsl` variant into binding 2, the output's own window — for an
    // arena striped past one storage binding, where input and output sit in
    // different stripes (`Conv3dParams::split`, `GroupNormParams::split`).
    // Each kernel gets only the helpers its source calls: conv3d writes the
    // arena directly and uses neither, conv3d_ctile calls only `put`, and
    // group_norm calls both — update this table when a kernel's source changes.
    let io_prelude = |target: &str, got: bool| {
        let mut s = format!("fn put(i: u32, v: f32) {{ {target}[i] = v; }}\n");
        if got {
            s.push_str(&format!(
                "fn got(i: u32) -> f32 {{ return {target}[i]; }}\n"
            ));
        }
        s
    };
    const DST_BINDING: &str = "@group(0) @binding(2) var<storage, read_write> dst: array<f32>;\n";
    for k in ["conv3d", "conv3d_ctile", "group_norm"] {
        let src = fs::read_to_string(format!("src/kernels/{k}.wgsl"))
            .unwrap_or_else(|e| panic!("read src/kernels/{k}.wgsl: {e}"));
        let io = match k {
            "conv3d" => String::new(),
            "conv3d_ctile" => io_prelude("arena", false),
            _ => io_prelude("arena", true),
        };
        let split = match k {
            "conv3d" => String::new(),
            _ => format!("{DST_BINDING}{}", io_prelude("dst", k == "group_norm")),
        };
        for (name, io) in [(k.to_string(), io), (format!("{k}_split"), split)] {
            if name.ends_with("_split") && k == "conv3d" {
                continue;
            }
            fs::write(
                Path::new(&out_dir).join(format!("{name}.wgsl")),
                format!("{helpers}\n{activation}\n{io}{src}"),
            )
            .unwrap_or_else(|e| panic!("write $OUT_DIR/{name}.wgsl: {e}"));
        }
        println!("cargo:rerun-if-changed=src/kernels/{k}.wgsl");
    }

    // Rebuild tracking is already correct: every read file is listed here, and
    // Cargo re-runs on a path build-dependency (`mahbot-rlxsl`) change, so no
    // `../mahbot-rlxsl/src/...` paths are needed.
    println!("cargo:rerun-if-changed=src/kernels/unary_main.wgsl");
    println!("cargo:rerun-if-changed=src/kernels/binary_main.wgsl");
    println!("cargo:rerun-if-changed=src/kernels/compare_main.wgsl");
    println!("cargo:rerun-if-changed=src/kernels/elementwise_region.wgsl");
    println!("cargo:rerun-if-changed=src/kernels/batch_norm_inference.wgsl");
    println!("cargo:rerun-if-changed=build.rs");
}
