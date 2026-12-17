# Stand

| row | cold | warm | resting system | resting GPU | peak system | peak GPU |
|---|---|---|---|---|---|---|
| recognition 10s | 1.87s | 855.7ms | 137.4MiB | 1.70GiB | 105.5MiB | 1.77GiB |
| recognition 30s | 3.22s | 2.68s | 206.1MiB | 1.75GiB | 208.3MiB | 1.77GiB |
| recognition 318s | 20.68s | 20.11s | 224.9MiB | 1.85GiB | 225.8MiB | 2.07GiB |
| synthesis 25 chars | 1.27s | 877.7ms | 332.2MiB | 1.25GiB | 378.5MiB | 1.45GiB |
| synthesis 129 chars | 3.60s | 2.97s | 330.6MiB | 1.50GiB | 366.7MiB | 1.51GiB |
| wake background 1s | 177.4ms | 246µs | 37.2MiB | 448.3MiB | 38.2MiB | 491.3MiB |
| wake active 1s | 269.1ms | 72.0ms | 45.7MiB | 459.4MiB | 43.8MiB | 490.2MiB |
| generation 128 tokens | 2.83s | 2.27s | 94.8MiB | 1.80GiB | 87.8MiB | 1.85GiB |

_Measured 2026-12-17 00:30 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 4.50 · 5.85 · 5.65 (1m · 5m · 15m)
- code: 09b8061 tree-sha256 d9d42e0cb69cbdea (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo run --release -p mahbot-inference
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
