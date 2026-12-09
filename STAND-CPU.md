# Stand (processor)

| row | cold | warm | resting system | peak system |
|---|---|---|---|---|
| recognition 10s | 2.12s | 1.63s | 278.4MiB | 465.4MiB |
| recognition 30s | 6.24s | 5.36s | 511.6MiB | 749.2MiB |
| recognition 318s | 53.46s | 52.24s | 485.0MiB | 1.16GiB |
| synthesis 25 chars | 1.55s | 1.17s | 820.4MiB | 1.25GiB |
| synthesis 129 chars | 4.27s | 3.89s | 1.41GiB | 3.04GiB |
| wake background 1s | 143.5ms | 244µs | 27.7MiB | 27.7MiB |
| wake active 1s | 372.7ms | 222.3ms | 103.3MiB | 104.1MiB |

_Measured 2026-12-09 12:01 UTC._
- machine: arm64 · Apple M3 Pro
- device: cpu (MAHBOT_DEVICE=cpu)
- profile: release
- load: 4.79 · 3.30 · 3.47 (1m · 5m · 15m)
- code: 99e56067 tree-sha256 2e45e438f06d0e9c (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: MAHBOT_DEVICE=cpu cargo run --release -p mahbot-inference
- run form: RLX_DEQUANT_CACHE=0
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
