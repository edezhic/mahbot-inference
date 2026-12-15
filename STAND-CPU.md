# Stand (processor)

| row | cold | warm | resting system | peak system |
|---|---|---|---|---|
| recognition 10s | 2.78s | 2.18s | 322.6MiB | 541.2MiB |
| recognition 30s | 7.55s | 6.86s | 521.6MiB | 801.6MiB |
| recognition 318s | 57.37s | 44.16s | 767.3MiB | 1.93GiB |
| synthesis 25 chars | 2.24s | 2.07s | 789.4MiB | 1.22GiB |
| synthesis 129 chars | 7.60s | 6.04s | 1.37GiB | 3.01GiB |
| wake background 1s | 159.0ms | 251µs | 27.7MiB | 27.8MiB |
| wake active 1s | 607.9ms | 233.6ms | 104.5MiB | 105.2MiB |
| generation 128 tokens | 4.69s | 3.29s | 1.83GiB | 1.83GiB |

_Measured 2026-12-15 17:28 UTC._
- machine: arm64 · Apple M3 Pro
- device: cpu (MAHBOT_DEVICE=cpu)
- profile: release
- load: 8.11 · 6.31 · 6.35 (1m · 5m · 15m)
- code: bc01cff tree-sha256 6acb7145537c667b (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: MAHBOT_DEVICE=cpu cargo run --release -p mahbot-inference
- run form: RLX_DEQUANT_CACHE=0
- pool: 5 workers
- memory: mixed (the generation row counts what the process holds — the footprint plus the pool's one copy of the weights, not the kernel's resident figure, which counts that copy once per mapping)
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
