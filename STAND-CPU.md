# Stand (processor)

| row | cold | warm | resting system | peak system |
|---|---|---|---|---|
| recognition 10s | 2.32s | 1.87s | 318.6MiB | 533.3MiB |
| recognition 30s | 6.30s | 5.94s | 517.1MiB | 801.8MiB |
| recognition 318s | 50.24s | 46.66s | 1.10GiB | 1.94GiB |
| synthesis 25 chars | 1.75s | 1.33s | 787.7MiB | 1.22GiB |
| synthesis 129 chars | 5.46s | 4.68s | 1.38GiB | 3.02GiB |
| wake background 1s | 139.0ms | 246µs | 27.9MiB | 27.9MiB |
| wake active 1s | 371.2ms | 230.9ms | 104.1MiB | 104.8MiB |
| generation 128 tokens | 3.58s | 3.10s | 1.82GiB | 1.82GiB |

_Measured 2026-12-16 13:34 UTC._
- machine: arm64 · Apple M3 Pro
- device: cpu (MAHBOT_DEVICE=cpu)
- profile: release
- load: 7.47 · 6.93 · 8.46 (1m · 5m · 15m)
- code: c47cc94 tree-sha256 3c7a6e7720bca464 (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: MAHBOT_DEVICE=cpu cargo run --release -p mahbot-inference
- run form: RLX_DEQUANT_CACHE=0
- pool: 5 workers
- memory: mixed (the generation row counts what the process holds — the footprint plus the pool's one copy of the weights, not the kernel's resident figure, which counts that copy once per mapping)
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
