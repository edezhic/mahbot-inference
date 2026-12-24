// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Assembles the generated WGSL shaders in `$OUT_DIR`, each `include_str!`d by
// `src/kernels/mod.rs`: the unary/activation, binary and elementwise-region
// kernels (their dispatch switches are @generated from the single
// scalar-expression manifest in `mahbot_rlxsl` and prepended to the hand-written
// plumbing in `src/kernels/*_main.wgsl` / `elementwise_region.wgsl`).

use std::{env, fs, path::Path};

fn main() {
    let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
    let main_src = fs::read_to_string("src/kernels/unary_main.wgsl")
        .expect("read src/kernels/unary_main.wgsl");
    // The generated modules call the correctly-rounded helpers but do not
    // define them; every shader gets exactly one copy.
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

    // Rebuild tracking is already correct: every read file is listed here, and
    // Cargo re-runs on a path build-dependency (`mahbot-rlxsl`) change, so no
    // `../mahbot-rlxsl/src/...` paths are needed.
    println!("cargo:rerun-if-changed=src/kernels/unary_main.wgsl");
    println!("cargo:rerun-if-changed=src/kernels/binary_main.wgsl");
    println!("cargo:rerun-if-changed=src/kernels/elementwise_region.wgsl");
    println!("cargo:rerun-if-changed=build.rs");
}
