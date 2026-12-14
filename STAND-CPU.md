# Stand (processor)

| row | cold | warm | resting system | peak system |
|---|---|---|---|---|
| recognition 10s | 2.35s | 1.75s | 324.8MiB | 552.0MiB |
| recognition 30s | 5.91s | 5.45s | 546.0MiB | 826.9MiB |
| recognition 318s | 46.60s | 42.82s | 1.35GiB | 2.18GiB |
| synthesis 25 chars | 1.68s | 1.37s | 822.2MiB | 1.25GiB |
| synthesis 129 chars | 4.83s | 4.45s | 1.41GiB | 3.04GiB |
| wake background 1s | 138.7ms | 248µs | 27.7MiB | 27.7MiB |
| wake active 1s | 406.2ms | 263.1ms | 104.7MiB | 105.4MiB |
| generation 128 tokens | 4.17s | 3.23s | 1.83GiB | 1.84GiB |

_Measured 2026-12-14 16:17 UTC._
- machine: arm64 · Apple M3 Pro
- device: cpu (MAHBOT_DEVICE=cpu)
- profile: release
- load: 7.19 · 6.63 · 7.74 (1m · 5m · 15m)
- code: bdfbe51 tree-sha256 8adbd7ba9f9cd068 (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: MAHBOT_DEVICE=cpu cargo run --release -p mahbot-inference
- run form: RLX_DEQUANT_CACHE=0
- pool: 5 workers
- memory: mixed (the generation row counts what the process holds — the footprint plus the pool's one copy of the weights, not the kernel's resident figure, which counts that copy once per mapping)
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
