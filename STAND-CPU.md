# Stand (processor)

| row | cold | warm | resting system | peak system |
|---|---|---|---|---|
| recognition 10s | 2.20s | 1.70s | 320.8MiB | 535.5MiB |
| recognition 30s | 6.31s | 5.50s | 517.3MiB | 799.2MiB |
| recognition 318s | 43.18s | 41.88s | 1.09GiB | 1.93GiB |
| synthesis 25 chars | 1.76s | 1.32s | 787.2MiB | 1.22GiB |
| synthesis 129 chars | 4.88s | 4.45s | 1.38GiB | 3.01GiB |
| wake background 1s | 137.2ms | 249µs | 27.6MiB | 27.7MiB |
| wake active 1s | 367.2ms | 225.9ms | 103.4MiB | 104.6MiB |
| generation 128 tokens | 3.50s | 2.95s | 1.82GiB | 1.82GiB |

_Measured 2026-12-17 00:32 UTC._
- machine: arm64 · Apple M3 Pro
- device: cpu (MAHBOT_DEVICE=cpu)
- profile: release
- load: 7.07 · 6.48 · 5.93 (1m · 5m · 15m)
- code: 09b8061 tree-sha256 d9d42e0cb69cbdea (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: MAHBOT_DEVICE=cpu cargo run --release -p mahbot-inference
- run form: RLX_DEQUANT_CACHE=0
- pool: 5 workers
- memory: mixed (the generation row counts what the process holds — the footprint plus the pool's one copy of the weights, not the kernel's resident figure, which counts that copy once per mapping)
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
