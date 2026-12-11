// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Op::KvAppend` must stay emittable by a PORTABLE model: an unclaiming backend
//! takes the lowering, and even a native one must lower it when the output cannot
//! alias the cache. `cargo test -p mahbot-rlx-compile --features hand-run --test
//! kv_append_portability`

use mahbot_rlx_ir::{DType, Graph, Op, OpKind, Shape};

const F: DType = DType::F32;

fn kv_graph(pos: usize) -> Graph {
    let mut g = Graph::new("kv_portable");
    let cache = g.input("cache", Shape::new(&[1, 8, 4], F));
    let row = g.input("row", Shape::new(&[1, 1, 4], F));
    let out = g.add_node(
        Op::KvAppend { axis: 1, pos },
        vec![cache, row],
        Shape::new(&[1, pos + 1, 4], F),
    );
    g.set_outputs(vec![out]);
    g
}

/// `[1, heads, seq_cap, dim]` with `axis = 2`: `heads > 1` precedes the axis, so the
/// prefix is strided and cannot alias the cache at any offset.
fn kv_graph_strided(pos: usize) -> Graph {
    let mut g = Graph::new("kv_strided");
    let cache = g.input("cache", Shape::new(&[1, 2, 8, 4], F));
    let row = g.input("row", Shape::new(&[1, 2, 1, 4], F));
    let out = g.add_node(
        Op::KvAppend { axis: 2, pos },
        vec![cache, row],
        Shape::new(&[1, 2, pos + 1, 4], F),
    );
    g.set_outputs(vec![out]);
    g
}

/// Whether the native append survives for a backend claiming `KvAppend` and for one
/// that does not. NOT `&[]` for the latter: `legalize_for_backend` reads an empty list
/// as "no restriction", so it must name the ops the fallback needs.
#[test]
fn kv_append_survives_only_where_it_is_both_claimed_and_aliasable() {
    let primitives = [OpKind::Input, OpKind::Narrow, OpKind::Concat];
    let native = [
        OpKind::Input,
        OpKind::Narrow,
        OpKind::Concat,
        OpKind::KvAppend,
    ];
    let kept = |g: Graph, supported: &[OpKind]| {
        mahbot_rlx_compile::rewrite::rewrite_for_backend(g, supported)
            .nodes()
            .iter()
            .any(|n| matches!(n.op, Op::KvAppend { .. }))
    };

    for pos in [0usize, 1, 5] {
        assert!(
            !kept(kv_graph(pos), &primitives),
            "pos={pos}: KvAppend survived for a backend that cannot run it"
        );
        assert!(
            kept(kv_graph(pos), &native),
            "pos={pos}: a native backend lost its O(1) KV append to the fallback"
        );
    }
    for pos in [1usize, 3] {
        assert!(
            !kept(kv_graph_strided(pos), &native),
            "pos={pos}: a strided-prefix KvAppend survived on a native backend — \
             its output would alias a buffer whose prefix is not contiguous"
        );
    }
}
