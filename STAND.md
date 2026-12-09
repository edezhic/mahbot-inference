# Stand

| row | cold | warm | resting system | resting GPU | peak system | peak GPU |
|---|---|---|---|---|---|---|
| recognition 10s | 1.53s | 880.2ms | 116.3MiB | 1.70GiB | 98.0MiB | 1.84GiB |
| recognition 30s | 3.33s | 2.76s | 147.1MiB | 1.75GiB | 167.5MiB | 1.78GiB |
| recognition 318s | 21.41s | 20.84s | 208.8MiB | 1.85GiB | 211.4MiB | 2.07GiB |
| synthesis 25 chars | 1.30s | 845.7ms | 332.6MiB | 1.25GiB | 338.0MiB | 1.49GiB |
| synthesis 129 chars | 3.64s | 3.28s | 331.3MiB | 1.50GiB | 343.4MiB | 1.55GiB |
| wake background 1s | 192.2ms | 248µs | 38.1MiB | 448.3MiB | 40.5MiB | 490.4MiB |
| wake active 1s | 290.5ms | 75.5ms | 46.1MiB | 459.4MiB | 42.8MiB | 491.3MiB |

_Measured 2026-12-09 10:23 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 3.04 · 4.18 · 4.60 (1m · 5m · 15m)
- code: 99e56067 tree-sha256 2e45e438f06d0e9c (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo run --release -p mahbot-inference
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
