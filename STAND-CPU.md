# Stand (processor)

| row | cold | warm | resting system | peak system |
|---|---|---|---|---|
| recognition 10s | 2.71s | 1.82s | 317.8MiB | 532.5MiB |
| recognition 30s | 6.15s | 7.94s | 519.2MiB | 799.3MiB |
| recognition 318s | 55.64s | 46.17s | 1.11GiB | 1.94GiB |
| synthesis 25 chars | 1.71s | 1.28s | 788.7MiB | 1.22GiB |
| synthesis 129 chars | 4.52s | 5.26s | 1.38GiB | 3.01GiB |
| wake background 1s | 140.5ms | 252µs | 27.8MiB | 27.8MiB |
| wake active 1s | 620.9ms | 237.9ms | 103.9MiB | 104.6MiB |
| generation 128 tokens | 4.14s | 3.43s | 1.82GiB | 1.83GiB |

_Measured 2026-12-16 01:10 UTC._
- machine: arm64 · Apple M3 Pro
- device: cpu (MAHBOT_DEVICE=cpu)
- profile: release
- load: 7.00 · 6.60 · 6.65 (1m · 5m · 15m)
- code: 8b6621c tree-sha256 0e4d6021f924e5f5 (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: MAHBOT_DEVICE=cpu cargo run --release -p mahbot-inference
- run form: RLX_DEQUANT_CACHE=0
- pool: 5 workers
- memory: mixed (the generation row counts what the process holds — the footprint plus the pool's one copy of the weights, not the kernel's resident figure, which counts that copy once per mapping)
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
