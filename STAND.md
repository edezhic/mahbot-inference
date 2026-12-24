# Stand

| row | cold | warm | resting system | resting GPU | peak system | peak GPU |
|---|---|---|---|---|---|---|
| recognition 10s | 1.55s | 885.0ms | 135.9MiB | 1.70GiB | 99.3MiB | 1.79GiB |
| recognition 30s | 3.29s | 2.76s | 205.6MiB | 1.75GiB | 214.8MiB | 1.77GiB |
| recognition 318s | 21.04s | 20.47s | 219.4MiB | 1.85GiB | 222.9MiB | 2.07GiB |
| synthesis 25 chars | 1.26s | 836.0ms | 328.9MiB | 1.23GiB | 374.9MiB | 1.43GiB |
| synthesis 129 chars | 3.43s | 3.02s | 327.6MiB | 1.48GiB | 347.2MiB | 1.51GiB |
| wake background 1s | 174.6ms | 241µs | 35.1MiB | 448.3MiB | 35.2MiB | 492.3MiB |
| wake active 1s | 271.9ms | 74.8ms | 44.5MiB | 459.4MiB | 41.0MiB | 490.8MiB |
| generation 128 tokens | 3.01s | 2.43s | 92.2MiB | 1.80GiB | 82.7MiB | 1.92GiB |

_Measured 2026-12-24 19:54 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 3.28 · 3.95 · 3.83 (1m · 5m · 15m)
- code: 361b3a0 tree-sha256 a59928b730b2d5b9 (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo run --release -p mahbot-inference
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
