# Stand (processor)

| row | cold | warm | resting system | peak system |
|---|---|---|---|---|
| recognition 10s | 2.24s | 1.85s | 321.3MiB | 552.8MiB |
| recognition 30s | 5.90s | 5.62s | 545.7MiB | 830.0MiB |
| recognition 318s | 42.93s | 41.01s | 1.35GiB | 2.18GiB |
| synthesis 25 chars | 1.57s | 1.24s | 821.5MiB | 1.25GiB |
| synthesis 129 chars | 4.47s | 4.17s | 1.41GiB | 3.04GiB |
| wake background 1s | 141.5ms | 236µs | 27.8MiB | 27.8MiB |
| wake active 1s | 445.0ms | 240.4ms | 104.0MiB | 104.7MiB |
| generation 128 tokens | 3.65s | 2.83s | 1.83GiB | 1.84GiB |

_Measured 2026-12-13 22:25 UTC._
- machine: arm64 · Apple M3 Pro
- device: cpu (MAHBOT_DEVICE=cpu)
- profile: release
- load: 7.33 · 6.92 · 6.50 (1m · 5m · 15m)
- code: 95d7a06 tree-sha256 6cbd1cd2aed674bb (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: MAHBOT_DEVICE=cpu cargo run --release -p mahbot-inference
- run form: RLX_DEQUANT_CACHE=0
- pool: 5 workers
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
