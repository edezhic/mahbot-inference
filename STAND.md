# Stand

| row | cold | warm | resting system | resting GPU | peak system | peak GPU |
|---|---|---|---|---|---|---|
| recognition 10s | 1.49s | 857.9ms | 134.0MiB | 1.70GiB | 101.1MiB | 1.77GiB |
| recognition 30s | 3.26s | 2.70s | 206.2MiB | 1.75GiB | 205.1MiB | 1.77GiB |
| recognition 318s | 20.84s | 20.34s | 222.5MiB | 1.85GiB | 225.5MiB | 2.07GiB |
| synthesis 25 chars | 1.28s | 828.6ms | 333.6MiB | 1.25GiB | 343.8MiB | 1.49GiB |
| synthesis 129 chars | 3.46s | 3.00s | 332.6MiB | 1.50GiB | 376.6MiB | 1.51GiB |
| wake background 1s | 188.6ms | 273µs | 37.0MiB | 448.3MiB | 38.1MiB | 492.5MiB |
| wake active 1s | 271.8ms | 73.1ms | 45.6MiB | 459.4MiB | 42.1MiB | 503.9MiB |
| generation 128 tokens | 2.87s | 2.29s | 97.2MiB | 1.80GiB | 88.1MiB | 1.84GiB |

_Measured 2026-12-16 13:32 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 4.13 · 6.27 · 8.55 (1m · 5m · 15m)
- code: c47cc94 tree-sha256 3c7a6e7720bca464 (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo run --release -p mahbot-inference
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
