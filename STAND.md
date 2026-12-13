# Stand

| row | cold | warm | resting system | resting GPU | peak system | peak GPU |
|---|---|---|---|---|---|---|
| recognition 10s | 1.66s | 999.8ms | 139.8MiB | 1.70GiB | 105.6MiB | 1.77GiB |
| recognition 30s | 3.71s | 2.78s | 206.6MiB | 1.75GiB | 227.3MiB | 1.77GiB |
| recognition 318s | 21.90s | 21.60s | 227.9MiB | 1.85GiB | 234.1MiB | 2.07GiB |
| synthesis 25 chars | 1.38s | 874.6ms | 332.0MiB | 1.25GiB | 365.5MiB | 1.46GiB |
| synthesis 129 chars | 3.59s | 3.17s | 331.3MiB | 1.50GiB | 352.4MiB | 1.54GiB |
| wake background 1s | 181.6ms | 244µs | 38.1MiB | 448.3MiB | 38.9MiB | 492.0MiB |
| wake active 1s | 282.6ms | 74.9ms | 46.6MiB | 459.4MiB | 45.1MiB | 501.8MiB |
| generation 128 tokens | 4.17s | 2.39s | 92.9MiB | 4.49GiB | 92.1MiB | 4.86GiB |

_Measured 2026-12-13 22:20 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 5.51 · 6.07 · 6.09 (1m · 5m · 15m)
- code: 95d7a06 tree-sha256 6cbd1cd2aed674bb (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo run --release -p mahbot-inference
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
