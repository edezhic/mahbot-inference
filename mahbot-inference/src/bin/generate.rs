// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The product's one call: the text as arguments, and what the model produced on stdout.
//!
//! `mahbot-generate [--seed N] [--max N] [--] <text…>` — greedy unless a seed is given, in which
//! case the call samples with the file's own temperature, top-k and repetition penalty. A bare `--`
//! ends the flags, so a prompt may begin with a dash.

use anyhow::{Result, anyhow, bail};
use mahbot_inference::generate::{Generator, Mode, PREFIX_MAX_TOKENS, check_request};

fn main() {
    let args = match parse() {
        Ok(args) => args,
        Err(error) => {
            eprintln!("mahbot-generate: {error:#}");
            std::process::exit(2);
        }
    };
    if let Err(error) = run(args) {
        eprintln!("mahbot-generate: {error:#}");
        std::process::exit(1);
    }
}

struct Args {
    text: String,
    max: usize,
    mode: Mode,
}

fn parse() -> Result<Args> {
    let mut seed: Option<u64> = None;
    let mut max = 128usize;
    let mut words: Vec<String> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--seed" => {
                let value = args
                    .next()
                    .ok_or_else(|| anyhow!("--seed takes a number"))?;
                seed = Some(
                    value
                        .parse()
                        .map_err(|_| anyhow!("--seed takes a number, not `{value}`"))?,
                );
            }
            "--max" => {
                let value = args.next().ok_or_else(|| anyhow!("--max takes a number"))?;
                max = value
                    .parse()
                    .map_err(|_| anyhow!("--max takes a number, not `{value}`"))?;
            }
            "--" => {
                words.extend(args.by_ref());
            }
            _ if arg.starts_with("--") => {
                bail!("`{arg}` is not a flag this program knows: --seed, --max, or -- to end them")
            }
            _ => words.push(arg),
        }
    }
    Ok(Args {
        text: words.join(" "),
        max,
        mode: match seed {
            Some(seed) => Mode::Sample { seed },
            None => Mode::Greedy,
        },
    })
}

fn run(args: Args) -> Result<()> {
    // A malformed request is refused before the model is opened; the capacity refusal needs the
    // opened model's declared context and planned weight floor.
    check_request(&args.text, args.max)?;
    let mut generator = Generator::open_single_call()?;
    let answer = generator.generate(&args.text, args.max, args.mode)?;
    println!("{}", answer.text);
    eprintln!("mahbot-generate: {}", answer.footprint.cache_line());
    let not_restorable = if answer.shared_prefix > answer.reused_prefix {
        format!(
            ", and {} shared tokens were not restorable",
            answer.shared_prefix - answer.reused_prefix
        )
    } else {
        String::new()
    };
    eprintln!(
        "mahbot-generate: reused prefix {} of {} prompt tokens (the divergence position); the \
         stored prefix holds at most {PREFIX_MAX_TOKENS} tokens{not_restorable}",
        answer.reused_prefix, answer.footprint.prompt_rows,
    );
    if answer.at_bound {
        let produced = answer.tokens.len();
        if produced < args.max {
            eprintln!(
                "mahbot-generate: the answer ran to its {produced}-token bound, the {} asked for \
                 reduced to fit the declared context",
                args.max
            );
        } else {
            eprintln!("mahbot-generate: the answer ran to its {produced}-token bound");
        }
    }
    Ok(())
}
