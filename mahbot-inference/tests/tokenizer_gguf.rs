// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::io::Cursor;

use mahbot_inference::loader::Model;
use mahbot_inference::tokenizer::{Decoder, Encoder};
use mahbot_rlx_gguf::{GgmlType, GgufWriter, MetaValue};

/// The smallest `qwen3tts` body the loader accepts, with the test's own keys over it.
fn synthetic(overrides: &[(&str, MetaValue)]) -> GgufWriter {
    let mut w = GgufWriter::new();
    w.set_arch("qwen3tts");
    let base = [
        ("qwen3tts.block_count", MetaValue::U32(1)),
        ("qwen3tts.embedding_length", MetaValue::U32(8)),
        ("qwen3tts.feed_forward_length", MetaValue::U32(8)),
        ("qwen3tts.attention.head_count", MetaValue::U32(1)),
        ("qwen3tts.attention.head_count_kv", MetaValue::U32(1)),
        (
            "qwen3tts.attention.layer_norm_rms_epsilon",
            MetaValue::F32(1e-6),
        ),
        ("qwen3tts.rope.freq_base", MetaValue::F32(1e4)),
        ("tokenizer.ggml.model", MetaValue::String("gpt2".into())),
        (
            "tokenizer.ggml.tokens",
            MetaValue::Array(
                ["a", "b", "c"]
                    .map(|t| MetaValue::String(t.into()))
                    .to_vec(),
            ),
        ),
        (
            "tokenizer.ggml.token_type",
            MetaValue::Array(vec![MetaValue::U32(1); 3]),
        ),
        (
            "tokenizer.ggml.merges",
            MetaValue::Array(vec![MetaValue::String("a b".into())]),
        ),
    ];
    // The defaults first, then the test's own keys over them.
    for (key, value) in base
        .into_iter()
        .chain(overrides.iter().map(|(key, value)| (*key, value.clone())))
    {
        w.set_meta(key.to_string(), value);
    }
    let mut dense = |name: &str, dims: &[usize]| {
        let bytes = vec![0u8; dims.iter().product::<usize>() * 4];
        w.add_tensor_bytes(name, dims.to_vec(), GgmlType::F32, bytes)
            .expect("a dense tensor");
    };
    dense("token_embd.weight", &[8, 3]);
    dense("output.weight", &[8, 3]);
    dense("output_norm.weight", &[8]);
    w
}

/// The model a synthetic file opens, or the reason it was refused.
fn model(w: &GgufWriter) -> Result<Model, String> {
    let path = std::env::temp_dir().join(format!(
        "mahbot-synthetic-{}-{:p}.gguf",
        std::process::id(),
        w as *const _
    ));
    let mut buf = Cursor::new(Vec::new());
    w.write(&mut buf).expect("the synthetic file writes");
    std::fs::write(&path, buf.into_inner()).expect("the synthetic file lands");
    let out = Model::open(&path).map_err(|e| format!("{e:#}"));
    let _ = std::fs::remove_file(&path);
    out
}

fn encoder(w: &GgufWriter) -> Result<Encoder, String> {
    model(w).and_then(|m| Encoder::from_model(&m).map_err(|e| format!("{e:#}")))
}

fn decoder(w: &GgufWriter) -> Result<Decoder, String> {
    model(w).and_then(|m| Decoder::from_model(&m).map_err(|e| format!("{e:#}")))
}

/// Without this the refusals below could be failing for an unrelated reason.
#[test]
fn the_synthetic_file_loads() {
    encoder(&synthetic(&[])).expect("the baseline file opens an encoder");
    decoder(&synthetic(&[])).expect("the baseline file opens a decoder");
}

/// Neither half materialises the vocabulary: the open leaves the three tables in the file.
#[test]
fn the_vocabulary_is_left_in_the_file() {
    let m = model(&synthetic(&[])).expect("the synthetic file opens");
    for key in [
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.merges",
    ] {
        assert!(
            !m.file.metadata.contains_key(key),
            "`{key}` must not be materialised by the open"
        );
        assert!(m.file.skipped(key).is_some(), "`{key}` is in the file");
    }
}

/// Each half reads the tables of its own direction out of that mapping.
#[test]
fn the_two_halves_read_the_file_they_were_built_from() {
    let control = |t: &str| MetaValue::String(t.into());
    let m = model(&synthetic(&[
        (
            "tokenizer.ggml.tokens",
            MetaValue::Array(vec![control("a"), control("<ctrl>"), control("c")]),
        ),
        (
            "tokenizer.ggml.token_type",
            MetaValue::Array(vec![
                MetaValue::I32(1),
                MetaValue::I32(3),
                MetaValue::I32(1),
            ]),
        ),
    ]))
    .expect("the synthetic file opens");
    let decoder = Decoder::from_model(&m).expect("the decoder");
    assert_eq!(
        decoder.decode(&[0, 1, 2]),
        "ac",
        "control tokens are not text"
    );
    let encoder = Encoder::from_model(&m).expect("the encoder");
    assert_eq!(encoder.encode("a"), vec![0]);
    assert_eq!(encoder.encode("c"), vec![2]);
}

/// A malformed tokenizer key is a refusal both halves state by name, though neither keeps
/// the key it names.
#[test]
fn a_malformed_tokenizer_key_is_refused_by_both_halves() {
    let cases: [(&str, MetaValue, &str); 3] = [
        (
            "tokenizer.ggml.bos_token_id",
            MetaValue::F32(2.0),
            "not an unsigned integer",
        ),
        (
            "tokenizer.ggml.model",
            MetaValue::U32(1),
            "`tokenizer.ggml.model` is missing or not a string",
        ),
        (
            "tokenizer.ggml.model",
            MetaValue::String("llama".into()),
            "does not implement",
        ),
    ];
    for (key, value, expected) in cases {
        let file = synthetic(&[(key, value)]);
        for err in [
            encoder(&file).err().expect("the encoder refuses it"),
            decoder(&file).err().expect("the decoder refuses it"),
        ] {
            assert!(err.contains(expected), "{key}: {err}");
        }
    }
}

/// A context length is read only where it is asked for, and only as a row count: a body
/// that states none still loads, a stated one reads, and a mistyped one is refused by name
/// rather than read as absent.
#[test]
fn a_context_length_is_read_only_where_it_is_asked_for() {
    let absent = model(&synthetic(&[])).expect("a body stating no context length loads");
    let err = format!(
        "{:#}",
        absent
            .context_length()
            .expect_err("a file stating none has none to read")
    );
    assert!(err.contains("`qwen3tts.context_length`"), "{err}");

    let stated = model(&synthetic(&[(
        "qwen3tts.context_length",
        MetaValue::U32(4096),
    )]))
    .expect("the synthetic file opens");
    assert_eq!(stated.context_length().expect("the stated rows"), 4096);

    let mistyped = model(&synthetic(&[(
        "qwen3tts.context_length",
        MetaValue::F32(1.0),
    )]))
    .expect("a mistyped key does not stop the file loading");
    let err = format!(
        "{:#}",
        mistyped
            .context_length()
            .expect_err("a float is not a row count")
    );
    assert!(
        err.contains("`qwen3tts.context_length`") && err.contains("not a u32"),
        "{err}"
    );
}

/// The GPT-2 bodies state no `bos`, so an omitted id is no reason to refuse the file.
#[test]
fn the_gpt2_rule_set_needs_no_bos() {
    encoder(&synthetic(&[(
        "tokenizer.ggml.eos_token_id",
        MetaValue::U32(154_086),
    )]))
    .expect("the gpt2 rule set reads no bos");
}
