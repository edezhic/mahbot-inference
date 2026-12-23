// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A scoped worker thread that runs one task while the calling thread runs another — the tagger open
//! alongside the transcription pair's decoder, the vocabulary alongside the predictor frame's compile.
//! Caller precondition: the worker must touch no compile state.

use anyhow::{Result, anyhow};

use crate::loader;

const OPEN_STACK_BYTES: usize = 8 * 1024 * 1024;

pub(crate) fn opens<T, U>(
    name: &str,
    worker: impl Fn() -> Result<T> + Send + Sync,
    alongside: impl FnOnce() -> Result<U>,
) -> Result<(T, U)>
where
    T: Send,
{
    std::thread::scope(|scope| {
        let spawned = std::thread::Builder::new()
            .name(name.to_string())
            .stack_size(OPEN_STACK_BYTES)
            .spawn_scoped(scope, || {
                let out = worker();
                (out, loader::take_opened())
            });
        let alongside = alongside();
        let (out, opened) = match spawned {
            Ok(handle) => match handle.join() {
                Ok(out) => out,
                Err(payload) => return Err(panicked(name, payload)),
            },
            Err(error) => {
                eprintln!(
                    "overlap: cannot start the {name} thread ({error}) — running it here instead"
                );
                (worker(), Vec::new())
            }
        };
        for path in opened {
            loader::opened(&path);
        }
        Ok((out?, alongside?))
    })
}

fn panicked(name: &str, payload: Box<dyn std::any::Any + Send>) -> anyhow::Error {
    let what = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("no message");
    anyhow!("the {name} thread panicked: {what}")
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;

    #[test]
    fn the_worker_is_joined_when_this_thread_fails_first() {
        let done = AtomicBool::new(false);
        let result = opens::<(), ()>(
            "test-open",
            || {
                std::thread::sleep(std::time::Duration::from_millis(50));
                done.store(true, Ordering::Release);
                Ok(())
            },
            || anyhow::bail!("this thread's own chain failed"),
        );
        assert!(result.is_err());
        assert!(
            done.load(Ordering::Acquire),
            "the worker outlived the error"
        );
    }
}
