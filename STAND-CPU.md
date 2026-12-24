# Stand (processor)

| row | cold | warm | resting system | peak system |
|---|---|---|---|---|
| recognition 10s | 3.70s | 1.61s | 325.4MiB | 540.4MiB |
| recognition 30s | 5.54s | 4.92s | 512.2MiB | 794.6MiB |
| recognition 318s | 39.68s | 38.91s | 1.09GiB | 1.93GiB |
| synthesis 25 chars | 1.54s | 1.24s | 673.8MiB | 1.11GiB |
| synthesis 129 chars | 4.35s | 4.26s | 1.27GiB | 2.90GiB |
| wake background 1s | 134.8ms | 248µs | 27.2MiB | 27.2MiB |
| wake active 1s | 377.8ms | 241.4ms | 102.9MiB | 103.0MiB |
| generation 128 tokens | 3.42s | 2.78s | 1.82GiB | 1.82GiB |

_Measured 2026-12-24 20:11 UTC._
- machine: arm64 · Apple M3 Pro
- device: cpu (MAHBOT_DEVICE=cpu)
- profile: release
- load: 5.99 · 4.64 · 4.08 (1m · 5m · 15m)
- code: 361b3a0 tree-sha256 a59928b730b2d5b9 (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: MAHBOT_DEVICE=cpu cargo run --release -p mahbot-inference
- run form: RLX_DEQUANT_CACHE=0
- pool: 5 workers
- memory: mixed (the generation row counts what the process holds — the footprint plus the pool's one copy of the weights, not the kernel's resident figure, which counts that copy once per mapping)
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
