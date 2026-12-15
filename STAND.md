# Stand

| row | cold | warm | resting system | resting GPU | peak system | peak GPU |
|---|---|---|---|---|---|---|
| recognition 10s | 1.48s | 881.9ms | 137.7MiB | 1.70GiB | 100.2MiB | 1.79GiB |
| recognition 30s | 3.33s | 2.74s | 201.3MiB | 1.75GiB | 201.4MiB | 1.77GiB |
| recognition 318s | 24.11s | 21.28s | 234.1MiB | 1.85GiB | 236.5MiB | 2.08GiB |
| synthesis 25 chars | 1.30s | 848.5ms | 330.0MiB | 1.25GiB | 366.7MiB | 1.45GiB |
| synthesis 129 chars | 3.51s | 3.05s | 329.1MiB | 1.50GiB | 371.4MiB | 1.51GiB |
| wake background 1s | 179.7ms | 242µs | 36.0MiB | 448.3MiB | 39.7MiB | 489.1MiB |
| wake active 1s | 290.9ms | 73.5ms | 45.7MiB | 459.4MiB | 40.8MiB | 491.6MiB |
| generation 128 tokens | 2.93s | 2.37s | 94.8MiB | 1.80GiB | 85.9MiB | 2.02GiB |

_Measured 2026-12-15 13:25 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 5.65 · 5.08 · 4.05 (1m · 5m · 15m)
- code: 0c73fa5 tree-sha256 f9e981c978f1825c (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo run --release -p mahbot-inference
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
