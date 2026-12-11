// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The wake-word bench: recall, false reactions and false accepts per hour.
fn main() {
    if let Err(error) = mahbot_inference::bench::run() {
        eprintln!("wake-word bench: {error:#}");
        std::process::exit(mahbot_inference::bench::exit_code(&error));
    }
}
