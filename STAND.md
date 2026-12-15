# Stand

| row | cold | warm | resting system | resting GPU | peak system | peak GPU |
|---|---|---|---|---|---|---|
| recognition 10s | 1.45s | 867.4ms | 137.1MiB | 1.70GiB | 100.7MiB | 1.84GiB |
| recognition 30s | 3.30s | 2.72s | 205.9MiB | 1.75GiB | 207.6MiB | 1.77GiB |
| recognition 318s | 20.93s | 20.30s | 224.9MiB | 1.85GiB | 225.4MiB | 2.07GiB |
| synthesis 25 chars | 1.29s | 836.7ms | 330.7MiB | 1.25GiB | 386.3MiB | 1.45GiB |
| synthesis 129 chars | 3.52s | 3.34s | 331.3MiB | 1.50GiB | 375.8MiB | 1.55GiB |
| wake background 1s | 185.9ms | 248µs | 36.5MiB | 448.3MiB | 39.7MiB | 489.2MiB |
| wake active 1s | 276.5ms | 74.7ms | 45.5MiB | 459.4MiB | 44.6MiB | 489.6MiB |
| generation 128 tokens | 3.57s | 2.53s | 97.7MiB | 1.80GiB | 83.3MiB | 2.00GiB |

_Measured 2026-12-15 17:25 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 3.63 · 4.74 · 5.91 (1m · 5m · 15m)
- code: bc01cff tree-sha256 6acb7145537c667b (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo run --release -p mahbot-inference
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
