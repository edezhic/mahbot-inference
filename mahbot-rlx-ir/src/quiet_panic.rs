// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! [`catch_unwind`] with the panicking thread's message suppressed.

use std::any::Any;
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;

thread_local! {
    static QUIET: Cell<bool> = const { Cell::new(false) };
}

struct FlagRestore<'a>(&'a Cell<bool>, bool);

impl Drop for FlagRestore<'_> {
    fn drop(&mut self) {
        self.0.set(self.1);
    }
}

/// [`catch_unwind`] with this thread's panic message suppressed; other threads keep their messages.
///
/// The suppressing hook is installed once on first use and chains to whatever hook was installed at
/// that moment, so a hook installed later supersedes it and suppression stops working. Under
/// `panic = "abort"` there is no unwinding to catch, so `f` runs directly and nothing is silenced.
pub fn catch_quiet<T>(f: impl FnOnce() -> T) -> Result<T, Box<dyn Any + Send>> {
    if !cfg!(panic = "unwind") {
        return Ok(f());
    }
    static INSTALLED: OnceLock<()> = OnceLock::new();
    INSTALLED.get_or_init(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if !QUIET.with(Cell::get) {
                previous(info);
            }
        }));
    });
    QUIET.with(|quiet| {
        let _guard = FlagRestore(quiet, quiet.replace(true));
        catch_unwind(AssertUnwindSafe(f))
    })
}
