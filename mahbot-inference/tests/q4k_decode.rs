// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The four-bit block decode the row-widening routes call, on the product's own weights: every
//! Q4_K block of both model files against `mahbot_rlx_gguf::dequant_q4_k_block`, every row of the
//! one-row multiply against `mahbot_rlx_gguf::q4_k_dot_q8_k`, and the route's answer with and
//! without `RLX_GGUF_ROW_DECODE`.

use mahbot_inference::loader::{Class, Model, Role, Store};
use mahbot_inference::reference::LISTEN_PIECE_PROMPT_ROWS;
use mahbot_rlx_gguf::{GgmlType, Q4K_BLOCK_BYTES, QK_K};
use mahbot_rlx_ir::quant::QuantScheme;

mod support;

/// The prefill's row count: the widest piece the shipped aim can leave, from its one home.
const BODY_ROWS: usize = LISTEN_PIECE_PROMPT_ROWS;

/// The recognition pair's two files, the body first — a tree without them skips.
fn models() -> Option<Vec<Model>> {
    let (dir, body, sound) = support::pair_paths(Role::Recognition, &[])?;
    Some(
        [body, sound]
            .into_iter()
            .map(|name| {
                let path = dir.join(name);
                Model::open(&path).unwrap_or_else(|error| panic!("{}: {error:#}", path.display()))
            })
            .collect(),
    )
}

/// One packed linear of `ggml`: the file it lives in, its name and its shape.
struct Weight<'a> {
    model: &'a Model,
    name: &'a str,
    k: usize,
    n: usize,
}

/// The pair's widest packed linear of `ggml`.
fn widest<'a>(models: &'a [Model], ggml: GgmlType) -> Option<Weight<'a>> {
    models
        .iter()
        .flat_map(|model| model.plans.iter().map(move |plan| (model, plan)))
        .filter(|(_, plan)| {
            plan.file == ggml && plan.store == Store::Packed && plan.class == Class::Linear2D
        })
        .max_by_key(|(_, plan)| plan.ggml_shape.iter().product::<usize>())
        .map(|(model, plan)| Weight {
            model,
            name: &plan.name,
            k: plan.ggml_shape[0],
            n: plan.ggml_shape[1],
        })
}

/// `m` activation rows of width `k`: the route's answer is held against itself.
fn activation(m: usize, k: usize) -> Vec<f32> {
    (0..m * k)
        .map(|i| ((i as f32 + 1.0) * 0.013).sin())
        .collect()
}

/// Run one packed multiply with the arm it takes asserted from the counter, so a take never
/// prices an inert switch.
fn on_arm<T>(arm: bool, rows: usize, call: impl FnOnce() -> T) -> T {
    let before = mahbot_rlx_cpu::gguf_matmul::row_decodes();
    let out = call();
    let after = mahbot_rlx_cpu::gguf_matmul::row_decodes();
    let widened = (after.0 - before.0, after.1 - before.1);
    let want = if arm {
        (rows as u64, 0)
    } else {
        (0, rows as u64)
    };
    assert_eq!(
        widened, want,
        "the switch is inert, or this host's route decodes through dequant_block: rows \
         widened (direct, staged) was {widened:?}, expected {want:?}"
    );
    out
}

/// Both model files, every packed four-bit block, held against
/// `mahbot_rlx_gguf::dequant_q4_k_block` value by value: not a tolerance.
#[test]
#[ignore = "needs the installed model tree"]
fn every_real_four_bit_block_is_the_reference_value() {
    let Some(models) = models() else { return };
    let (mut blocks, mut differing) = (0usize, 0usize);
    let mut want = [0f32; QK_K];
    let mut got = [0f32; QK_K];
    for model in &models {
        for plan in &model.plans {
            if plan.file != GgmlType::Q4K || plan.store != Store::Packed {
                continue;
            }
            model
                .with_mapped(&plan.name, |bytes| {
                    assert_eq!(
                        bytes.len() % Q4K_BLOCK_BYTES,
                        0,
                        "{} is not a whole number of blocks",
                        plan.name
                    );
                    for b in bytes.chunks_exact(Q4K_BLOCK_BYTES) {
                        mahbot_rlx_gguf::dequant_q4_k_block(b, &mut want);
                        mahbot_rlx_gguf::q4k_fast::block(
                            b.try_into().expect("one block"),
                            &mut got,
                        );
                        blocks += 1;
                        for (g, w) in got.iter().zip(&want) {
                            if g.to_bits() != w.to_bits() {
                                differing += 1;
                            }
                        }
                    }
                })
                .unwrap_or_else(|error| panic!("{}: {error:#}", plan.name));
        }
    }
    assert!(blocks > 0, "the pair carries no packed four-bit weight");
    assert_eq!(differing, 0, "the decode is not the reference's");
}

/// Every row of the one-row multiply the processor's decode takes, held bit for bit against a
/// fold of `mahbot_rlx_gguf::q4_k_dot_q8_k` on the product's own weights. Three ambient switches
/// are pinned, because each moves either side off the integer Q8_K arm: `RLX_DEQUANT_CACHE=0`
/// (the product's own run form), `RLX_REPRODUCIBLE` and `RLX_Q4K_EXACT_GEMV`.
#[test]
#[ignore = "needs the installed model tree"]
fn every_real_four_bit_row_dot_is_the_reference_value() {
    let _alone = support::solo("the four-bit row dot against the reference");
    let Some(models) = models() else { return };
    let (mut rows, mut differing) = (0usize, 0usize);
    // Pinned for the whole sweep, process-wide as the route reads them.
    fn pinned<T>(body: impl FnOnce() -> T) -> T {
        support::with_env("RLX_REPRODUCIBLE", "0", || {
            support::with_env("RLX_Q4K_EXACT_GEMV", "0", || {
                support::with_env("RLX_DEQUANT_CACHE", "0", body)
            })
        })
    }
    pinned(|| {
        for model in &models {
            for plan in &model.plans {
                if plan.file != GgmlType::Q4K
                    || plan.store != Store::Packed
                    || plan.class != Class::Linear2D
                {
                    continue;
                }
                let (k, n) = (plan.ggml_shape[0], plan.ggml_shape[1]);
                if !k.is_multiple_of(QK_K) || n == 0 {
                    continue;
                }
                let x = activation(1, k);
                let mut x_q8 = vec![0u8; k / QK_K * mahbot_rlx_gguf::Q8K_BLOCK_BYTES];
                mahbot_rlx_gguf::quantize_q8_k_row(&x, &mut x_q8);
                let mut got = vec![0f32; n];
                model
                    .with_mapped(&plan.name, |bytes| {
                        mahbot_rlx_cpu::gguf_matmul::gguf_matmul_bt_dispatch_at(
                            &x,
                            bytes,
                            &mut got,
                            1,
                            k,
                            n,
                            QuantScheme::GgufQ4K,
                            0,
                        );
                        let row_bytes = k / QK_K * Q4K_BLOCK_BYTES;
                        for (j, g) in got.iter().enumerate() {
                            let row = &bytes[j * row_bytes..(j + 1) * row_bytes];
                            let want: f32 = row
                                .chunks_exact(Q4K_BLOCK_BYTES)
                                .zip(x_q8.chunks_exact(mahbot_rlx_gguf::Q8K_BLOCK_BYTES))
                                .fold(0.0f32, |acc, (q4, q8)| {
                                    acc + mahbot_rlx_gguf::q4_k_dot_q8_k(q4, q8)
                                });
                            rows += 1;
                            if g.to_bits() != want.to_bits() {
                                differing += 1;
                            }
                        }
                    })
                    .unwrap_or_else(|error| panic!("{}: {error:#}", plan.name));
            }
        }
    });
    assert!(rows > 0, "the pair carries no packed four-bit linear");
    assert_eq!(differing, 0, "the row dot is not the reference's");
}

/// The widest real weight of each scheme the pair's files carry, answered with and without the
/// change. The eight-bit block is not the super-block, so it has no second arm to compare.
#[test]
#[ignore = "needs the installed model tree"]
fn the_route_answers_the_same_with_and_without_the_change() {
    let _alone = support::solo("the route's answer with and without the change");
    let Some(models) = models() else { return };
    for (ggml, scheme, m) in [
        (GgmlType::Q4K, QuantScheme::GgufQ4K, BODY_ROWS),
        (GgmlType::Q6K, QuantScheme::GgufQ6K, BODY_ROWS),
    ] {
        let Some(w) = widest(&models, ggml) else {
            println!("skip: the pair carries no packed {ggml:?} linear");
            continue;
        };
        let x = activation(m, w.k);
        let mut on = vec![0f32; m * w.n];
        let mut off = vec![0f32; m * w.n];
        w.model
            .with_mapped(w.name, |bytes| {
                on_arm(true, w.n, || {
                    support::with_env("RLX_GGUF_ROW_DECODE", "1", || {
                        mahbot_rlx_cpu::gguf_matmul::gguf_matmul_bt(
                            &x, bytes, &mut on, m, w.k, w.n, scheme,
                        )
                    })
                });
                on_arm(false, w.n, || {
                    support::with_env("RLX_GGUF_ROW_DECODE", "0", || {
                        mahbot_rlx_cpu::gguf_matmul::gguf_matmul_bt(
                            &x, bytes, &mut off, m, w.k, w.n, scheme,
                        )
                    })
                });
            })
            .unwrap_or_else(|error| panic!("{}: {error:#}", w.name));
        let (differing, _) = support::output_difference(&[on], &[off]);
        assert_eq!(differing, 0, "the route's answer moved for {ggml:?}");
    }
}
