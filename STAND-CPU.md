# Stand (processor)

| row | cold | warm | resting system | peak system |
|---|---|---|---|---|
| recognition 10s | 2.17s | 1.61s | 322.2MiB | 536.8MiB |
| recognition 30s | 5.58s | 4.89s | 519.0MiB | 799.1MiB |
| recognition 318s | 70.31s | 38.91s | 1.10GiB | 1.94GiB |
| synthesis 25 chars | 1.59s | 1.24s | 789.9MiB | 1.22GiB |
| synthesis 129 chars | 4.56s | 4.45s | 1.38GiB | 3.01GiB |
| wake background 1s | 136.9ms | 245µs | 27.8MiB | 27.9MiB |
| wake active 1s | 364.4ms | 225.4ms | 103.9MiB | 106.1MiB |
| generation 128 tokens | 3.32s | 2.81s | 1.82GiB | 1.82GiB |

_Measured 2026-12-15 13:28 UTC._
- machine: arm64 · Apple M3 Pro
- device: cpu (MAHBOT_DEVICE=cpu)
- profile: release
- load: 6.80 · 6.51 · 4.85 (1m · 5m · 15m)
- code: 0c73fa5 tree-sha256 f9e981c978f1825c (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: MAHBOT_DEVICE=cpu cargo run --release -p mahbot-inference
- run form: RLX_DEQUANT_CACHE=0
- pool: 5 workers
- memory: mixed (the generation row counts what the process holds — the footprint plus the pool's one copy of the weights, not the kernel's resident figure, which counts that copy once per mapping)
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
