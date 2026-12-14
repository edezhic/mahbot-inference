# Stand

| row | cold | warm | resting system | resting GPU | peak system | peak GPU |
|---|---|---|---|---|---|---|
| recognition 10s | 1.58s | 956.8ms | 138.3MiB | 1.70GiB | 99.0MiB | 1.82GiB |
| recognition 30s | 3.53s | 2.97s | 205.3MiB | 1.75GiB | 212.2MiB | 1.77GiB |
| recognition 318s | 22.66s | 22.10s | 230.7MiB | 1.85GiB | 234.6MiB | 2.08GiB |
| synthesis 25 chars | 1.36s | 917.3ms | 329.0MiB | 1.25GiB | 358.7MiB | 1.48GiB |
| synthesis 129 chars | 3.85s | 3.36s | 327.8MiB | 1.50GiB | 338.8MiB | 1.55GiB |
| wake background 1s | 178.9ms | 240µs | 36.2MiB | 448.3MiB | 36.8MiB | 491.8MiB |
| wake active 1s | 279.8ms | 78.5ms | 45.3MiB | 459.4MiB | 43.4MiB | 489.5MiB |
| generation 128 tokens | 3.16s | 2.60s | 97.2MiB | 1.80GiB | 82.3MiB | 2.01GiB |

_Measured 2026-12-14 20:07 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 6.47 · 7.15 · 7.52 (1m · 5m · 15m)
- code: baffccb tree-sha256 2edee61912ebabcf (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo run --release -p mahbot-inference
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
