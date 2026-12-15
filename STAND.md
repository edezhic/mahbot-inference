# Stand

| row | cold | warm | resting system | resting GPU | peak system | peak GPU |
|---|---|---|---|---|---|---|
| recognition 10s | 1.54s | 964.5ms | 138.5MiB | 1.70GiB | 105.7MiB | 1.82GiB |
| recognition 30s | 3.59s | 3.02s | 207.0MiB | 1.75GiB | 208.5MiB | 1.77GiB |
| recognition 318s | 22.76s | 22.13s | 225.4MiB | 1.85GiB | 226.6MiB | 2.08GiB |
| synthesis 25 chars | 1.37s | 945.6ms | 330.5MiB | 1.25GiB | 352.4MiB | 1.48GiB |
| synthesis 129 chars | 3.88s | 3.43s | 328.8MiB | 1.50GiB | 338.9MiB | 1.57GiB |
| wake background 1s | 179.9ms | 242µs | 36.2MiB | 448.3MiB | 37.0MiB | 491.5MiB |
| wake active 1s | 285.4ms | 80.1ms | 45.3MiB | 459.4MiB | 41.6MiB | 503.6MiB |
| generation 128 tokens | 3.24s | 2.66s | 95.9MiB | 1.80GiB | 78.4MiB | 2.01GiB |

_Measured 2026-12-15 06:49 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 4.67 · 6.22 · 7.52 (1m · 5m · 15m)
- code: a4b6159 tree-sha256 15c8d528acc2d7b7 (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo run --release -p mahbot-inference
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
