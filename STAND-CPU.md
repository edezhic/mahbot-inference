# Stand (processor)

| row | cold | warm | resting system | peak system |
|---|---|---|---|---|
| recognition 10s | 2.08s | 1.59s | 317.0MiB | 543.2MiB |
| recognition 30s | 5.53s | 5.20s | 543.5MiB | 824.0MiB |
| recognition 318s | 43.70s | 44.13s | 1.35GiB | 2.19GiB |
| synthesis 25 chars | 1.62s | 1.21s | 818.2MiB | 1.25GiB |
| synthesis 129 chars | 4.39s | 4.05s | 1.41GiB | 3.04GiB |
| wake background 1s | 138.6ms | 241µs | 27.8MiB | 27.9MiB |
| wake active 1s | 383.3ms | 246.4ms | 104.7MiB | 106.1MiB |

_Measured 2026-12-13 04:50 UTC._
- machine: arm64 · Apple M3 Pro
- device: cpu (MAHBOT_DEVICE=cpu)
- profile: release
- load: 7.25 · 6.15 · 5.42 (1m · 5m · 15m)
- code: 6ddcdd4 tree-sha256 6390325000511469 (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: MAHBOT_DEVICE=cpu cargo run --release -p mahbot-inference
- run form: RLX_DEQUANT_CACHE=0
- pool: 5 workers
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
