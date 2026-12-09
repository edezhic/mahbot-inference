# Wake-word bench

| metric | value |
|---|---|
| corpus | 1956 clips |
| negatives | 1161 clips · 1144 speech · 11 voices · 17 non-speech |
| negative overall (pooled speech) | 41/1144 (3.6 %) |
| non-speech | 0/17 (0.0 %) · 3 untested |
| positives (pooled) | 55/550 (10.0 %) |
| false accepts | 1 events · 1.2382/h over VAD-active speech (0.808 h) · 0.9378/h over wall-clock audio (1.066 h) · one event = 1.2382/h |
| derived point | floor 0.7500 · fire factor 0.3520 · static bar 1.0560 · reset 0.3344 |
| wall clock | 542.9 s |
| peak resident | 585.9MiB |
| peak resident (GPU) | not measured |

| voice | phonetic near-misses (56) | unrelated sentences (40) | wake phrase inside a sentence (8) | overall (104) |
|---|---|---|---|---|
| enrolled | 33/56 (58.9 %) | 6/40 (15.0 %) | 0/8 (0.0 %) | 39/104 (37.5 %) |
| voice01 | 0/56 (0.0 %) | 0/40 (0.0 %) | 0/8 (0.0 %) | 0/104 (0.0 %) |
| voice02 | 0/56 (0.0 %) | 0/40 (0.0 %) | 0/8 (0.0 %) | 0/104 (0.0 %) |
| voice03 | 0/56 (0.0 %) | 0/40 (0.0 %) | 0/8 (0.0 %) | 0/104 (0.0 %) |
| voice04 | 1/56 (1.8 %) | 0/40 (0.0 %) | 0/8 (0.0 %) | 1/104 (1.0 %) |
| voice05 | 0/56 (0.0 %) | 0/40 (0.0 %) | 0/8 (0.0 %) | 0/104 (0.0 %) |
| voice06 | 0/56 (0.0 %) | 0/40 (0.0 %) | 1/8 (12.5 %) | 1/104 (1.0 %) |
| voice07 | 0/56 (0.0 %) | 0/40 (0.0 %) | 0/8 (0.0 %) | 0/104 (0.0 %) |
| voice08 | 0/56 (0.0 %) | 0/40 (0.0 %) | 0/8 (0.0 %) | 0/104 (0.0 %) |
| voice09 | 0/56 (0.0 %) | 0/40 (0.0 %) | 0/8 (0.0 %) | 0/104 (0.0 %) |
| voice10 | 0/56 (0.0 %) | 0/40 (0.0 %) | 0/8 (0.0 %) | 0/104 (0.0 %) |
| pooled over 11 voices · 104 clips each | 34/616 (5.5 %) | 6/440 (1.4 %) | 1/88 (1.1 %) | 41/1144 (3.6 %) |

| voice | detected | of | rate |
|---|---|---|---|
| enrolled | 47 | 50 | 94.0 % |
| voice01 | 1 | 50 | 2.0 % |
| voice02 | 0 | 50 | 0.0 % |
| voice03 | 0 | 50 | 0.0 % |
| voice04 | 0 | 50 | 0.0 % |
| voice05 | 0 | 50 | 0.0 % |
| voice06 | 3 | 50 | 6.0 % |
| voice07 | 0 | 50 | 0.0 % |
| voice08 | 0 | 50 | 0.0 % |
| voice09 | 0 | 50 | 0.0 % |
| voice10 | 4 | 50 | 8.0 % |
| pooled over 11 voices · 50 clips each | 55 | 550 | 10.0 % |

_Measured 2026-12-09 12:30 UTC._
- machine: arm64 · Apple M3 Pro
- device: Apple M3 Pro (Metal)
- profile: release
- load: 3.89 · 4.16 · 3.75 (1m · 5m · 15m)
- code: 99e56067 tree-sha256 2e45e438f06d0e9c (SHA-256 of the tree's content, not a difference from the commit: every file git tracks or lists as untracked and not ignored is read (ignored build output is not; a path the worktree no longer holds is not part of the tree); in Rust sources comments are stripped (literals respected), `#[cfg(test)]` and `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is collapsed; `*.md`, `tests`, `tests.rs` and writer temporaries are left out; an unreadable file leaves the digest unavailable)
- command: cargo bench -p mahbot-inference --features bench --bench wake_word -- --report <file>
- run: complete
- memory: resident
- models: `/Users/Shared/MahBot/models`
- corpus: `/Users/Shared/MahBot/models/corpus/real-audio`
- ASR body: `Qwen3-ASR-1.7B-Q4_K_M.gguf` · 1282435552 bytes · sha256 3893b8926065bbff3da7586d21d8711a9b4fa4fa8f12cd0cefad58e31b2660b6
- ASR sound: `mmproj-Qwen3-ASR-1.7B-Q8_0.gguf` · 355709344 bytes · sha256 46c1d533af3f354ceb37ce855dbceff7da7fa7cf1e6a523df3b13440bd164c0d
- TTS body: `Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf` · 1035965280 bytes · sha256 8d18c94acb2addd042f97da63c98be144eafa76d0d9495177eab65130cf85129
- TTS sound: `mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf` · 446422912 bytes · sha256 6fd65188839bcd6ecc91b277ad471e22a0edfada4699a0fe82f1165c18cfcce2
- voice01: `speech/librivox/speech-librivox-0002.wav` · 11.40 s + 15.00 s · sha256 f907f96e69eb8e680c86964f63ff570d2c24458beacd7d94520c44b2a5c10868
- voice02: `speech/librivox/speech-librivox-0039.wav` · 2.80 s + 15.00 s · sha256 41fb73636b15dc76815fff9f816c97e897d2d920acef4b89097f8f05fe682fca
- voice03: `speech/librivox/speech-librivox-0094.wav` · 14.80 s + 15.00 s · sha256 b529147404ffd239df9a5eaddfe19e7130393fb756e4f56f4ee85d68cd63cc7d
- voice04: `speech/librivox/speech-librivox-0092.wav` · 106.60 s + 15.00 s · sha256 00eaf9379dfd80075731d89a9f83df2139b4959037513f61597f848a5668fff0
- voice05: `speech/librivox/speech-librivox-0079.wav` · 131.60 s + 15.00 s · sha256 116937d90638753623eabc97626e0d18b7b73ffd523534caf055a48171c67d81
- voice06: `speech/librivox/speech-librivox-0168.wav` · 141.10 s + 15.00 s · sha256 d5f2d58fffc2ed0694e5362ac047e3f0386a864fa0ff5f1c9d6ce66c399e4731
- voice07: `speech/librivox/speech-librivox-0009.wav` · 3.10 s + 15.00 s · sha256 afdfc48bb6ac16ffd97cf0663cc90122d7defa17d07d6b3c5017a6523c086cef
- voice08: `speech/librivox/speech-librivox-0089.wav` · 13.80 s + 15.00 s · sha256 cf8dfec778ea249d67282b7a7396fa954d212280ff44cb723cdb45e15f2ed01b
- voice09: `speech/librivox/speech-librivox-0129.wav` · 40.60 s + 15.00 s · sha256 75252026b534c7bb730c44cb721e6c7105220cbf1b4023eee9c7d5af40256adf
- voice10: `speech/librivox/speech-librivox-0065.wav` · 5.90 s + 15.00 s · sha256 725adb1ab5289dbcd8c8016285ae34890c96ac4f150995f20d078a1cfd1ecbf3
