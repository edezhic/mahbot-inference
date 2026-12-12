# Stand

| row | cold | warm | resting system | resting GPU | peak system | peak GPU |
|---|---|---|---|---|---|---|
| recognition 10s | 1.57s | 964.2ms | 141.5MiB | 1.70GiB | 103.0MiB | 1.79GiB |
| recognition 30s | 3.63s | 2.99s | 205.0MiB | 1.75GiB | 217.8MiB | 1.78GiB |
| recognition 318s | 21.67s | 20.89s | 228.3MiB | 1.85GiB | 228.7MiB | 2.08GiB |
| synthesis 25 chars | 1.28s | 835.7ms | 334.0MiB | 1.25GiB | 355.9MiB | 1.48GiB |
| synthesis 129 chars | 3.78s | 3.50s | 332.7MiB | 1.50GiB | 355.2MiB | 1.59GiB |
| wake background 1s | 200.8ms | 251µs | 39.9MiB | 448.3MiB | 40.5MiB | 492.4MiB |
| wake active 1s | 301.5ms | 75.6ms | 47.9MiB | 459.4MiB | 44.0MiB | 492.3MiB |

_Measured 2026-12-12 18:21 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 3.22 · 4.97 · 6.31 (1m · 5m · 15m)
- code: c27b12b tree-sha256 0cb348aa16a78f4c (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo run --release -p mahbot-inference
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
