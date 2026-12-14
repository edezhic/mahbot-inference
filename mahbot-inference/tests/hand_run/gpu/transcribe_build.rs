// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use mahbot_inference::emit;
use mahbot_inference::graphs;
use mahbot_inference::loader::{self, Pair, Role};

#[test]
fn an_unresolvable_weight_fails_and_a_failed_build_leaves_nothing_behind() {
    if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available()) {
        return;
    }
    mahbot_inference::device::pin_gpu();
    let Ok(dir) = loader::models_dir() else {
        eprintln!(
            "skipped: the model directory is not installed, so the build's failure paths were \
             not checked"
        );
        return;
    };
    let Some((body, sound)) = loader::pair_files(Role::Recognition) else {
        eprintln!("skipped: the model directory names no ASR pair");
        return;
    };
    if !dir.join(body).exists() || !dir.join(sound).exists() {
        eprintln!("skipped: the ASR pair is not under {}", dir.display());
        return;
    }
    let pair = Arc::new(Pair::open(dir.join(body), dir.join(sound)).expect("the ASR pair opens"));
    // A body graph, not the sound encoder: the body's packed weights are the placeholders the
    // compile binds from the file the build's record names — the case this test is about.
    let built = graphs::body_new_rows_head_chain(pair.body.clone(), 8, 1, 0, false)
        .expect("the body builds");
    // Released between the build and its compile, exactly as a caller that dropped the model
    // would leave them.
    emit::clear_weight_caches();
    // Read before the compile clears it: which parameters the refusal must name is the file's
    // answer, not a spelling here.
    let placeholders = emit::placeholders();
    assert!(
        !placeholders.is_empty(),
        "the body's packed weights are placeholders the compile has to resolve"
    );
    let error = match graphs::Compiled::new(built) {
        Ok(_) => panic!("a graph whose weights are gone compiled anyway"),
        Err(error) => format!("{error:#}"),
    };
    assert!(
        error.contains("placeholder"),
        "the refusal says the bytes were a placeholder: {error}"
    );
    assert!(
        placeholders
            .iter()
            .any(|name| name.starts_with("blk.0.") && error.contains(name)),
        "the refusal names the body's first parameter, not just the graph: {error}"
    );
    // The failed compile left nothing behind: a name still marked a placeholder would refuse a
    // later build that carries its own bytes.
    for name in &placeholders {
        assert!(
            !emit::is_placeholder(name),
            "a failed compile left `{name}` in the build's placeholder record"
        );
    }
    // Nothing of the failed build survives it: the same graph, built again, compiles.
    let again = graphs::body_new_rows_head_chain(pair.body.clone(), 8, 1, 0, false)
        .expect("the body builds again");
    let compiled = graphs::Compiled::new(again).expect("a build after a failed build compiles");
    assert!(
        emit::scope_of(placeholders.iter().map(String::as_str), false).is_none(),
        "a successful compile left the build's origin record behind"
    );
    drop(compiled);
}
