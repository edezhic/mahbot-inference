# Stand (processor)

| row | cold | warm | resting system | peak system |
|---|---|---|---|---|
| recognition 10s | 2.48s | 1.75s | 279.0MiB | 470.8MiB |
| recognition 30s | 6.15s | 5.73s | 514.3MiB | 750.1MiB |
| recognition 318s | 58.27s | 56.82s | 579.5MiB | 1.24GiB |
| synthesis 25 chars | 1.70s | 1.30s | 824.5MiB | 1.26GiB |
| synthesis 129 chars | 5.11s | 4.41s | 1.41GiB | 3.04GiB |
| wake background 1s | 141.4ms | 250µs | 27.6MiB | 27.6MiB |
| wake active 1s | 369.0ms | 224.9ms | 103.9MiB | 104.6MiB |

_Measured 2026-12-11 08:45 UTC._
- machine: arm64 · Apple M3 Pro
- device: cpu (MAHBOT_DEVICE=cpu)
- profile: release
- load: 5.64 · 6.28 · 6.77 (1m · 5m · 15m)
- code: 8d6c09f tree-sha256 461d0216b4b98e64 (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: MAHBOT_DEVICE=cpu cargo run --release -p mahbot-inference
- run form: RLX_DEQUANT_CACHE=0
- pool: 5 workers
- memory: footprint
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
