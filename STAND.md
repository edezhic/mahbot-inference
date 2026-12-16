# Stand

| row | cold | warm | resting system | resting GPU | peak system | peak GPU |
|---|---|---|---|---|---|---|
| recognition 10s | 2.33s | 1.00s | 139.0MiB | 1.70GiB | 140.0MiB | 1.72GiB |
| recognition 30s | 3.51s | 2.83s | 213.4MiB | 1.75GiB | 213.4MiB | 1.77GiB |
| recognition 318s | 22.11s | 22.24s | 229.3MiB | 1.85GiB | 234.1MiB | 2.08GiB |
| synthesis 25 chars | 1.45s | 975.5ms | 329.6MiB | 1.25GiB | 350.6MiB | 1.47GiB |
| synthesis 129 chars | 4.18s | 4.10s | 328.2MiB | 1.50GiB | 339.0MiB | 1.53GiB |
| wake background 1s | 224.9ms | 249µs | 36.3MiB | 448.3MiB | 36.3MiB | 505.2MiB |
| wake active 1s | 323.9ms | 78.4ms | 47.2MiB | 459.4MiB | 42.4MiB | 492.2MiB |
| generation 128 tokens | 3.49s | 2.94s | 95.9MiB | 1.80GiB | 89.0MiB | 1.85GiB |

_Measured 2026-12-16 01:07 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 5.28 · 5.80 · 6.41 (1m · 5m · 15m)
- code: 8b6621c tree-sha256 0e4d6021f924e5f5 (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo run --release -p mahbot-inference
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
