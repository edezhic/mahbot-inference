// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! What the product admits, opened through the product's own path: the four files it serves and
//! the generation family, whose declarations are read and held against its tensors. Hand-run —
//! `cargo test -p mahbot-inference --features hand-run --test model_admission -- --include-ignored`
//! — because the generation file is 1.72 GiB and nothing here is a routine check. A file that is
//! not installed is a skip; one that is installed and does not open is a failure.

use std::collections::BTreeSet;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use mahbot_inference::ced::CED_MODEL;
use mahbot_inference::loader::{self, Class, Head, Lfm3Layer, Model, Pair, Role};
use mahbot_rlx_gguf::GgufFile;

/// The generation file's declarations, reported as numbers and pinned: a fine-tuned replacement
/// keeps every one of them.
#[test]
#[ignore = "needs the installed model tree; run by hand"]
fn the_generation_file_declares_itself() {
    let Some(dir) = model_dir() else { return };
    if !installed(&dir.join(loader::LFM3_MODEL)) {
        return;
    }
    let model = Model::open_lfm3().unwrap_or_else(|error| {
        panic!("the generation file is installed and does not open: {error:#}")
    });
    let c = model.lfm3();
    let layers = |keep: fn(&Lfm3Layer) -> bool| -> Vec<usize> {
        c.kinds
            .iter()
            .enumerate()
            .filter(|(_, kind)| keep(kind))
            .map(|(layer, _)| layer)
            .collect()
    };
    let conv = layers(|kind| *kind == Lfm3Layer::ShortConv);
    let windowed = layers(|kind| matches!(kind, Lfm3Layer::Attention { windowed: true, .. }));
    let kv: BTreeSet<usize> = c
        .kinds
        .iter()
        .filter_map(|kind| match kind {
            Lfm3Layer::Attention { kv_heads, .. } => Some(*kv_heads),
            Lfm3Layer::ShortConv => None,
        })
        .collect();
    eprintln!(
        "lfm3: layers {} d {} ffn {} heads {} head_dim {} eps {:.0e} rope_base {} rope_base_swa \
         {} rope_dim {} window {} conv_width {} head {:?}",
        c.kinds.len(),
        c.d,
        c.ffn,
        c.heads,
        c.head_dim,
        c.eps,
        c.rope_base,
        c.rope_base_swa,
        c.rope_dim,
        c.window,
        c.conv_width,
        c.head,
    );
    eprintln!("lfm3: convolution layers {conv:?}");
    eprintln!("lfm3: windowed layers {windowed:?}");
    eprintln!("lfm3: key/value heads {kv:?}");
    for (name, class) in [
        ("blk.0.shortconv.conv.weight", Class::ShortConvKernel),
        ("blk.2.attn_gate.weight", Class::AttentionGate),
        ("blk.0.post_attention_norm.weight", Class::PostAttentionNorm),
        ("blk.0.post_ffw_norm.weight", Class::PostFfnNorm),
        ("rope_freqs.weight", Class::Vector),
    ] {
        assert_eq!(model.plan(name).expect(name).class, class, "`{name}`");
        eprintln!("lfm3: `{name}` reads as {class:?}");
    }

    assert_eq!((c.kinds.len(), c.d, c.ffn), (24, 2048, 7680));
    assert_eq!((c.heads, c.head_dim, c.heads * c.head_dim), (16, 128, c.d));
    assert_eq!((c.rope_base, c.rope_base_swa, c.rope_dim), (1e6, 1e4, 128));
    assert_eq!((c.window, c.conv_width), (256, 7));
    assert_eq!(c.context_length, 262_144);
    assert_eq!(
        c.head,
        Head::Tied {
            table: "token_embd.weight",
            vocab: 128_000
        }
    );
    assert_eq!(conv, [0, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23]);
    assert_eq!(windowed, [4, 8, 12, 16, 20]);
    assert_eq!(kv.into_iter().collect::<Vec<_>>(), [4]);
}

/// The four files the product serves today, opened and reading what they read before this
/// family's admission went in.
#[test]
#[ignore = "needs the installed model tree; run by hand"]
fn the_four_existing_models_open_as_they_do() {
    let Some(dir) = model_dir() else { return };
    for (role, vocab) in [(Role::Recognition, 151_936), (Role::Synthesis, 3072)] {
        let (body, sound) = loader::pair_files(role).expect("every role is pinned");
        if !(installed(&dir.join(body)) && installed(&dir.join(sound))) {
            continue;
        }
        let pair = Pair::of_role(role).unwrap_or_else(|error| {
            panic!(
                "the {} pair is installed and does not open: {error:#}",
                role.name()
            )
        });
        let config = pair.body.config();
        eprintln!(
            "{}: layers {} d {} ffn {} heads {} kv_heads {} head_dim {} vocab {}",
            role.name(),
            config.layers,
            config.d,
            config.ffn,
            config.heads,
            config.kv_heads,
            config.head_dim,
            config.head.vocab(),
        );
        assert_eq!((config.layers, config.d, config.ffn), (28, 2048, 6144));
        assert_eq!(
            (config.heads, config.kv_heads, config.head_dim),
            (16, 8, 128)
        );
        assert_eq!(config.head.vocab(), vocab);
        assert_eq!(pair.sound.clip().projection_dim, config.d);
    }
    let path = dir.join(CED_MODEL);
    if !installed(&path) {
        return;
    }
    let ced = Model::open_ced(&path).unwrap_or_else(|error| {
        panic!(
            "{} is installed and does not open: {error:#}",
            path.display()
        )
    });
    let tagger = ced.ced.as_ref().expect("a tagger config");
    eprintln!(
        "tagger: depth {} embed_dim {} heads {} output_dim {} mel_bins {}",
        tagger.depth, tagger.embed_dim, tagger.heads, tagger.output_dim, tagger.n_mels
    );
    assert_eq!((tagger.depth, tagger.embed_dim, tagger.heads), (12, 384, 6));
    assert_eq!((tagger.output_dim, tagger.n_mels), (527, 64));
}

/// The same file with its header patched, one declaration at a time, into disagreement with the
/// tensors it carries. Every patch is the same length as what it replaces, so the copy is the
/// original file byte for byte everywhere else and no offset moves.
#[test]
#[ignore = "needs the installed model tree; run by hand"]
fn a_declaration_that_disagrees_with_the_tensors_is_refused() {
    let Some(dir) = model_dir() else { return };
    let source = dir.join(loader::LFM3_MODEL);
    if !installed(&source) {
        return;
    }
    let copy = Scratch::of(&source);
    let path = copy.path();
    let header = header_of(path);
    let mut file = OpenOptions::new()
        .write(true)
        .open(path)
        .expect("the copy is writable");

    // A layer declared a short convolution whose kernel is absent: entry 2's four key/value
    // heads become the family's zero mark, and layer 2 carries no `shortconv` tensors.
    let entry = kv_entry(&header, 2);
    patch(&mut file, entry, &[0]);
    let error = refused(path);
    assert!(
        error.contains("blk.2.shortconv.conv.weight") && error.contains("missing"),
        "{error}"
    );
    patch(&mut file, entry, &[4]);

    // A layer index out of range: layer 22's query projection moved onto layer 24.
    let query = at(&header, "blk.22.attn_q.weight");
    patch(&mut file, query, b"blk.24");
    let error = refused(path);
    assert!(
        error.contains("layer 24") && error.contains("block_count"),
        "{error}"
    );
    patch(&mut file, query, b"blk.22");

    // A vocabulary table wider than the head: the tied table narrowed by a thousand rows.
    let rows = head_rows(&header);
    patch(&mut file, rows, &127_000u64.to_le_bytes());
    let error = refused(path);
    assert!(
        error.contains("the token table is 128000 wide") && error.contains("127000"),
        "{error}"
    );
    patch(&mut file, rows, &128_000u64.to_le_bytes());

    // The generation path's context declarations: a changed value is read as the bound, and a
    // file that declares no `lfm3.context_length` is refused by name.
    const CONTEXT_KEY: &str = "lfm3.context_length";
    let context = at(&header, CONTEXT_KEY);
    let context_value = context + CONTEXT_KEY.len() as u64 + 4;
    patch(&mut file, context_value, &8192u32.to_le_bytes());
    let bound = Model::open(path)
        .expect("the copy with another context opens")
        .lfm3()
        .context_length;
    assert_eq!(bound, 8192, "the file's declared context is the bound");
    patch(&mut file, context_value, &262_144u32.to_le_bytes());
    patch(&mut file, context, b"lfm3.context_lengtX");
    let error = refused(path);
    assert!(
        error.contains("lfm3.context_length") && error.contains("does not declare"),
        "{error}"
    );
    patch(&mut file, context, CONTEXT_KEY.as_bytes());

    // The restored copy opens: every refusal above was its patch, not the copy.
    Model::open(path).expect("the restored copy opens");
}

/// The model root, or the reason this instrument cannot run on this machine.
fn model_dir() -> Option<PathBuf> {
    match loader::models_dir() {
        Ok(dir) => Some(dir),
        Err(error) => {
            eprintln!("skip: {error:#}");
            None
        }
    }
}

/// Whether `path` is installed. Absence is a skip; every caller then opens what is here and fails
/// on an error, so a model the product refuses can never pass this instrument.
fn installed(path: &Path) -> bool {
    if path.is_file() {
        return true;
    }
    eprintln!("skip: {} is not installed", path.display());
    false
}

/// This run's scratch copy of the generation file, removed when it goes out of scope: a panicking
/// assertion must not leave 1.8 GiB behind.
struct Scratch(PathBuf);

impl Scratch {
    fn of(source: &Path) -> Self {
        let path = std::env::temp_dir().join(format!(
            "mahbot-generation-{}-corrupt.gguf",
            std::process::id()
        ));
        // A clone on the copy-on-write filesystem the tree is installed on; a byte copy elsewhere.
        std::fs::copy(source, &path).expect("a copy of the generation file");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn patch(file: &mut File, offset: u64, bytes: &[u8]) {
    file.seek(SeekFrom::Start(offset)).expect("seek");
    file.write_all(bytes).expect("patch");
    file.sync_data().expect("flush");
}

fn refused(path: &Path) -> String {
    match Model::open(path) {
        Ok(_) => panic!(
            "{} opened with a declaration that disagrees with its tensors",
            path.display()
        ),
        Err(error) => format!("{error:#}"),
    }
}

/// The header, up to where the data region begins: names and dims live there, weights do not.
fn header_of(path: &Path) -> Vec<u8> {
    let end = GgufFile::from_path_mmap(path)
        .expect("the copy's header parses")
        .data_offset();
    let mut bytes = Vec::new();
    File::open(path)
        .expect("open")
        .take(end)
        .read_to_end(&mut bytes)
        .expect("read the header");
    assert_eq!(
        bytes.len() as u64,
        end,
        "the file is shorter than its header"
    );
    bytes
}

/// Where `needle` sits in the header. A patch lands on the one record it names, or not at all:
/// a vocabulary that happens to spell a tensor's name is a refusal here, not a silent patch.
fn at(header: &[u8], needle: &str) -> u64 {
    let mut found = header
        .windows(needle.len())
        .enumerate()
        .filter(|(_, window)| *window == needle.as_bytes())
        .map(|(index, _)| index);
    let first = found
        .next()
        .unwrap_or_else(|| panic!("`{needle}` is not in the header"));
    assert!(
        found.next().is_none(),
        "`{needle}` is in the header more than once"
    );
    first as u64
}

/// `lfm3.attention.head_count_kv`'s entry for one layer: the key, its value type, its element
/// type and its count, then four bytes per layer.
fn kv_entry(header: &[u8], layer: usize) -> u64 {
    const KEY: &str = "lfm3.attention.head_count_kv";
    at(header, KEY) + KEY.len() as u64 + 4 + 4 + 8 + 4 * layer as u64
}

/// `token_embd.weight`'s row count: its name, its rank, then `[width, rows]` as 64-bit lengths.
fn head_rows(header: &[u8]) -> u64 {
    const NAME: &str = "token_embd.weight";
    at(header, NAME) + NAME.len() as u64 + 4 + 8
}
