# Stand (processor)

| row | cold | warm | resting system | peak system |
|---|---|---|---|---|
| recognition 10s | 2.31s | 1.82s | 322.0MiB | 549.7MiB |
| recognition 30s | 8.36s | 6.72s | 547.2MiB | 837.4MiB |
| recognition 318s | 45.11s | 54.15s | 1.34GiB | 2.19GiB |
| synthesis 25 chars | 1.91s | 1.84s | 821.0MiB | 1.26GiB |
| synthesis 129 chars | 5.16s | 4.72s | 1.41GiB | 3.05GiB |
| wake background 1s | 194.7ms | 256µs | 29.9MiB | 29.9MiB |
| wake active 1s | 569.5ms | 272.3ms | 105.0MiB | 105.7MiB |
| generation 128 tokens | 4.89s | 3.91s | 1.83GiB | 1.84GiB |

_Measured 2026-12-14 20:10 UTC._
- machine: arm64 · Apple M3 Pro
- device: cpu (MAHBOT_DEVICE=cpu)
- profile: release
- load: 8.96 · 7.85 · 7.71 (1m · 5m · 15m)
- code: baffccb tree-sha256 2edee61912ebabcf (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: MAHBOT_DEVICE=cpu cargo run --release -p mahbot-inference
- run form: RLX_DEQUANT_CACHE=0
- pool: 5 workers
- memory: mixed (the generation row counts what the process holds — the footprint plus the pool's one copy of the weights, not the kernel's resident figure, which counts that copy once per mapping)
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
