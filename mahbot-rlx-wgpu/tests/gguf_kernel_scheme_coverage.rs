// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

const NEEDLE: &str = "params.scheme_id == ";
const ENTRY: &str = "@compute";

fn scheme_ids(src: &str) -> BTreeSet<u32> {
    let mut ids = BTreeSet::new();
    for (i, _) in src.match_indices(NEEDLE) {
        let tail = &src[i + NEEDLE.len()..];
        let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(id) = digits.parse::<u32>() {
            ids.insert(id);
        }
    }
    ids
}

fn branches_by_entry(src: &str) -> BTreeMap<String, BTreeSet<u32>> {
    let mut by_entry = BTreeMap::new();
    let mut rest = src;
    while let Some(at) = rest.find(ENTRY) {
        let body = &rest[at..];
        let len = body[ENTRY.len()..]
            .find(ENTRY)
            .map_or(body.len(), |i| i + ENTRY.len());
        let chunk = &body[..len];
        let name = chunk
            .split("fn ")
            .nth(1)
            .and_then(|s| s.split(['(', ' ', '\n']).next())
            .unwrap_or_else(|| panic!("no `fn <name>` in entry point: {chunk}"));
        by_entry.insert(name.to_string(), scheme_ids(chunk));
        rest = &body[len..];
    }
    by_entry
}

fn branches_in_shader() -> BTreeSet<u32> {
    scheme_ids(mahbot_rlx_wgpu::kernels::DEQUANT_GGUF_WGSL)
}

fn registered_ids() -> BTreeSet<u32> {
    (0u32..=64)
        .filter(|id| mahbot_rlx_ir::quant::QuantScheme::from_gpu_dequant_scheme_id(*id).is_some())
        .collect()
}

#[test]
fn wgsl_branch_set_matches_kernel_supports_scheme() {
    let in_shader = branches_in_shader();
    assert!(
        !in_shader.is_empty(),
        "parsed no `{NEEDLE}Nu` branches — the shader or this parser changed shape"
    );
    let claimed: BTreeSet<u32> = (0u32..=64)
        .filter(|id| mahbot_rlx_wgpu::gguf_gpu::kernel_supports_scheme(*id))
        .collect();
    let claimed_not_branched: Vec<u32> = claimed.difference(&in_shader).copied().collect();
    assert!(
        claimed_not_branched.is_empty(),
        "kernel_supports_scheme claims {claimed_not_branched:?} but the WGSL \
         shader has no branch for them — these dispatch to the kernel, match \
         nothing, and read back as zeros"
    );
    let branched_not_claimed: Vec<u32> = in_shader.difference(&claimed).copied().collect();
    assert!(
        branched_not_claimed.is_empty(),
        "the WGSL shader branches on {branched_not_claimed:?} but \
         kernel_supports_scheme host-routes them — correct, but slower than \
         it needs to be; add them to the list"
    );
}

#[test]
fn each_one_row_arm_branches_on_exactly_the_schemes_routed_to_it() {
    fn legacy(id: u32) -> bool {
        mahbot_rlx_wgpu::gguf_gpu::gemv_supports_scheme(id)
            && !mahbot_rlx_wgpu::gguf_gpu::gemv_tiled_supports_scheme(id)
    }
    let entries = branches_by_entry(mahbot_rlx_wgpu::kernels::DEQUANT_GEMV_GGUF_WGSL);
    let names: Vec<&str> = entries.keys().map(String::as_str).collect();
    assert_eq!(
        names,
        ["dequant_gemv", "dequant_gemv_tiled"],
        "the one-row shader's entry points changed — routing and this check \
         both name them"
    );
    let claimed_for = |routed: fn(u32) -> bool| -> BTreeSet<u32> {
        (0u32..=64).filter(|id| routed(*id)).collect()
    };
    let tiled_claimed = claimed_for(mahbot_rlx_wgpu::gguf_gpu::gemv_tiled_supports_scheme);
    let legacy_claimed = claimed_for(legacy);
    for (entry, claimed) in [
        ("dequant_gemv_tiled", &tiled_claimed),
        ("dequant_gemv", &legacy_claimed),
    ] {
        assert!(
            !claimed.is_empty(),
            "{entry}: no scheme is routed to this arm at all"
        );
        assert_eq!(
            entries[entry], *claimed,
            "{entry}: branches {:?} vs the schemes routed to it {claimed:?}",
            entries[entry]
        );
    }
    let wide = branches_by_entry(mahbot_rlx_wgpu::kernels::DEQUANT_GEMV_GGUF_WIDE_WGSL);
    for entry in ["dequant_gemv_wide", "dequant_gemv_wide_ilp"] {
        assert_eq!(
            wide.get(entry),
            Some(&tiled_claimed),
            "{entry}: branches {:?} vs the schemes routed to it {tiled_claimed:?}",
            wide.get(entry)
        );
    }
}

#[test]
fn the_one_row_device_guard_requires_a_vec4_addressable_x_window() {
    use mahbot_rlx_wgpu::gguf_gpu::{gemv_one_row_device_ok as ok, gemv_tiled_supports_scheme};
    let tiled: Vec<u32> = (0u32..=64)
        .filter(|id| gemv_tiled_supports_scheme(*id))
        .collect();
    assert!(!tiled.is_empty(), "the tiled arm has at least one scheme");
    for id in tiled {
        for aligned in [0usize, 16, 64, 1024, 256 * 3 + 32] {
            assert!(
                ok(id, aligned, 4096),
                "id {id}: an X window {aligned} bytes in is readable as vec4"
            );
        }
        for misaligned in [4usize, 8, 12, 256 + 12, 1024 + 4] {
            assert!(
                !ok(id, misaligned, 4096),
                "id {id}: an X window {misaligned} bytes in is not addressable as vec4"
            );
        }
        assert!(
            !ok(id, 16, 257 * 4),
            "id {id}: a 257-element contraction's row stride"
        );
    }
    assert!(!ok(24, 4, 257 * 4));
    assert!(ok(24, 16, 257 * 4));
}

#[test]
fn every_registered_scheme_is_branched_or_deliberately_host_routed() {
    const HOST_ONLY: &[(u32, &str)] = &[];
    let in_shader = branches_in_shader();
    let registered = registered_ids();
    assert!(
        registered.len() >= 29,
        "expected the full shared id table, walked {}",
        registered.len()
    );
    for id in &registered {
        let branched = in_shader.contains(id);
        let host_only = HOST_ONLY.iter().any(|(h, _)| h == id);
        let scheme = mahbot_rlx_ir::quant::QuantScheme::from_gpu_dequant_scheme_id(*id).unwrap();
        assert!(
            branched || host_only,
            "scheme {scheme:?} (id {id}) has no WGSL branch and is not listed \
             as host-only — this is the configuration that returns zeros"
        );
        assert!(
            !(branched && host_only),
            "scheme {scheme:?} (id {id}) is both branched and listed host-only"
        );
    }
}

fn const_u32(src: &str, name: &str) -> u32 {
    let head = format!("const {name}: u32 = ");
    let at = src
        .find(&head)
        .unwrap_or_else(|| panic!("no `{head}` in the shader"));
    let tail = &src[at + head.len()..];
    let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits
        .parse()
        .unwrap_or_else(|_| panic!("`{name}` is not a plain integer: {tail:.20}"))
}

#[test]
fn each_fused_entry_point_is_the_one_its_scheme_is_routed_to() {
    use mahbot_rlx_ir::quant::QuantScheme;
    const GROUPED: [(u32, &str, u32, u32); 3] = [
        (0, "dequant_gemm_q4k", 256, 144),
        (2, "dequant_gemm_q6k", 256, 210),
        (20, "dequant_gemm_q8_0", 32, 34),
    ];
    let grouped_entries = branches_by_entry(mahbot_rlx_wgpu::kernels::DEQUANT_GEMM_GGUF_WGSL);
    for (id, entry, block_elems, block_bytes) in GROUPED {
        assert_eq!(
            mahbot_rlx_wgpu::gguf_gpu::grouped_scheme_entry(id),
            Some(entry),
            "scheme {id} is routed to a different entry point than this pin names"
        );
        assert!(
            grouped_entries.contains_key(entry),
            "scheme {id} is routed to `{entry}`, which `dequant_gemm_gguf.wgsl` does \
             not declare: {:?}",
            grouped_entries.keys().collect::<Vec<_>>()
        );
        let scheme = QuantScheme::from_gpu_dequant_scheme_id(id).expect("a registered id");
        assert_eq!(
            (scheme.gguf_block_size(), scheme.gguf_block_bytes()),
            (block_elems, block_bytes),
            "{scheme:?} (id {id}) packs {block_elems} elements into {block_bytes} bytes \
             — a change here has to reach `{entry}`'s reader"
        );
    }
    let supported: Vec<u32> = (0u32..=64)
        .filter(|id| mahbot_rlx_wgpu::gguf_gpu::grouped_scheme_supported(*id))
        .collect();
    assert_eq!(supported, GROUPED.map(|(id, ..)| id).to_vec());
    let gemm = mahbot_rlx_wgpu::kernels::DEQUANT_GEMM_GGUF_WGSL;
    assert_eq!(
        (
            const_u32(gemm, "Q8_0_BLK_ELEMS"),
            const_u32(gemm, "Q8_0_BLK_BYTES")
        ),
        (
            QuantScheme::GgufQ8_0.gguf_block_size(),
            QuantScheme::GgufQ8_0.gguf_block_bytes()
        ),
        "the Q8_0 entry point's block is not the scheme's"
    );
    assert_eq!(
        const_u32(gemm, "BLK_ELEMS"),
        QuantScheme::GgufQ4K.gguf_block_size(),
        "the K-quant entries' staged tile is not their scheme's block"
    );
    assert_eq!(
        QuantScheme::GgufQ4K.gguf_block_size(),
        QuantScheme::GgufQ6K.gguf_block_size(),
        "one staged tile serves both K-quant entries"
    );
    let coop: Vec<String> =
        branches_by_entry(mahbot_rlx_wgpu::kernels::DEQUANT_GEMM_COOP_GGUF_WGSL)
            .into_keys()
            .collect();
    assert_eq!(
        coop,
        [
            "dequant_gemm_coop_q4k",
            "dequant_gemm_coop_q6k",
            "dequant_gemm_coop_q8_0"
        ],
        "the cooperative tile's entry points changed — `dequant_gemm_coop_kernel` \
         names them"
    );
    let q1_0: Vec<String> = branches_by_entry(mahbot_rlx_wgpu::kernels::DEQUANT_GEMM_Q1_0_WGSL)
        .into_keys()
        .collect();
    assert_eq!(
        q1_0,
        ["dequant_gemm_q1_0"],
        "the Q1_0 GEMM's entry point changed — the encoder names it"
    );
    assert!(
        mahbot_rlx_wgpu::gguf_gpu::gemv_supports_scheme(24),
        "Q1_0 is this entry point's scheme and must be routed to the fused ladder"
    );
}
