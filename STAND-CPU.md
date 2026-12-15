# Stand (processor)

| row | cold | warm | resting system | peak system |
|---|---|---|---|---|
| recognition 10s | 2.21s | 1.74s | 322.1MiB | 540.5MiB |
| recognition 30s | 6.01s | 5.51s | 517.4MiB | 797.7MiB |
| recognition 318s | 43.60s | 43.15s | 1.10GiB | 1.93GiB |
| synthesis 25 chars | 1.76s | 1.37s | 790.2MiB | 1.22GiB |
| synthesis 129 chars | 4.99s | 4.60s | 1.38GiB | 3.02GiB |
| wake background 1s | 275.8ms | 237µs | 27.8MiB | 27.8MiB |
| wake active 1s | 539.9ms | 263.8ms | 105.2MiB | 105.3MiB |
| generation 128 tokens | 4.13s | 3.25s | 1.83GiB | 1.83GiB |

_Measured 2026-12-15 06:52 UTC._
- machine: arm64 · Apple M3 Pro
- device: cpu (MAHBOT_DEVICE=cpu)
- profile: release
- load: 7.39 · 6.77 · 7.56 (1m · 5m · 15m)
- code: a4b6159 tree-sha256 15c8d528acc2d7b7 (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: MAHBOT_DEVICE=cpu cargo run --release -p mahbot-inference
- run form: RLX_DEQUANT_CACHE=0
- pool: 5 workers
- memory: mixed (the generation row counts what the process holds — the footprint plus the pool's one copy of the weights, not the kernel's resident figure, which counts that copy once per mapping)
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
