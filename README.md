# Goals

This is a fork of RLX(https://github.com/MIT-RLX/rlx) whose sole goal is to serve mahbot's built-in models as efficient as possible on GPU(wgpu) & CPU backends. Not intended to be a general-purpose inference engine, and compatibility with the upstream rlx code is not expected at all.

While stand is measuring only on the current machine, focus must be on optimizations that speed up these models on wgpu / cpu backends in general. Wgpu backend itself should be optimized along the way. In-browser wgpu support is explicitly out of the scope. 

Stand records (STAND.md, STAND-CPU.md) are updated with the changes once they are done in full, and only its own record: a graphics-path change writes the graphics record, a processor-path change the processor record. That is the whole rule: the engineer made a change, ran the stand, the record file is updated. Do not add criteria, verdicts, gates, paired-measurement requirements, re-shoot rules or any other machinery around the record.

# Don't waste time

Run the gates once, after a whole batch of planned changes — never after every small edit. Pipeline will ensure that all the basic linting, build & tests are completing successfully so agents do not need to verify trivial things. The stand, wake-word bench and transcription corpus are measurements, not gates. Unless changes are expected to change affect outcomes - do not waste time on running them.

Gates are `cargo clippy --lib --bins --tests --features hand-run -- -D warnings`, `cargo build` and `cargo test`. On an arm64 host none of them compiles, lints or runs code under `#[cfg(target_arch = "x86_64")]`, so `mahbot-rlx-cpu`'s `x86_target` test lints that crate for the other architecture of the same OS and then runs its unit tests — the only way an x86 route's arithmetic and its dispatch decision execute, and the only place an x86-only lint is seen. It steps aside where that target cannot be built or executed here.

