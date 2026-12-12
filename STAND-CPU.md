# Stand (processor)

| row | cold | warm | resting system | peak system |
|---|---|---|---|---|
| recognition 10s | 2.26s | 1.69s | 321.1MiB | 548.4MiB |
| recognition 30s | 5.86s | 5.38s | 545.8MiB | 826.1MiB |
| recognition 318s | 52.66s | 51.73s | 684.5MiB | 1.54GiB |
| synthesis 25 chars | 1.75s | 1.36s | 818.8MiB | 1.25GiB |
| synthesis 129 chars | 4.95s | 4.51s | 1.41GiB | 3.04GiB |
| wake background 1s | 146.4ms | 247µs | 27.8MiB | 27.8MiB |
| wake active 1s | 410.8ms | 251.9ms | 103.9MiB | 104.6MiB |

_Measured 2026-12-12 02:46 UTC._
- machine: arm64 · Apple M3 Pro
- device: cpu (MAHBOT_DEVICE=cpu)
- profile: release
- load: 7.02 · 5.94 · 5.83 (1m · 5m · 15m)
- code: 2b37515 tree-sha256 7010f7868cba4a89 (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: MAHBOT_DEVICE=cpu cargo run --release -p mahbot-inference
- run form: RLX_DEQUANT_CACHE=0
- pool: 5 workers
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
