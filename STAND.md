# Stand

| row | cold | warm | resting system | resting GPU | peak system | peak GPU |
|---|---|---|---|---|---|---|
| recognition 10s | 1.66s | 937.0ms | 151.6MiB | 1.70GiB | 126.7MiB | 1.74GiB |
| recognition 30s | 3.60s | 3.01s | 208.1MiB | 1.75GiB | 208.1MiB | 1.77GiB |
| recognition 318s | 22.73s | 21.48s | 224.2MiB | 1.85GiB | 228.8MiB | 2.07GiB |
| synthesis 25 chars | 1.35s | 898.8ms | 330.0MiB | 1.25GiB | 369.3MiB | 1.44GiB |
| synthesis 129 chars | 3.77s | 3.31s | 329.6MiB | 1.50GiB | 337.8MiB | 1.56GiB |
| wake background 1s | 182.8ms | 247µs | 36.2MiB | 448.3MiB | 38.2MiB | 491.5MiB |
| wake active 1s | 283.1ms | 76.8ms | 45.4MiB | 459.4MiB | 42.3MiB | 490.2MiB |
| generation 128 tokens | 3.09s | 2.51s | 96.5MiB | 1.80GiB | 80.2MiB | 2.02GiB |

_Measured 2026-12-14 15:13 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 6.44 · 7.64 · 7.54 (1m · 5m · 15m)
- code: bdfbe51 tree-sha256 8adbd7ba9f9cd068 (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo run --release -p mahbot-inference
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
