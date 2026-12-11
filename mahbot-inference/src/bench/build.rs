// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use serde_json::{Value, json};

use crate::guard::{Abort, Deadline, EXIT_STOPPED, MemoryCeiling, RunLock, Watch};

use super::audio::{self, SynthStats};
use super::config::{BenchConfig, Inputs, Mode, Phases, Refused};
use super::voices;
use super::{Progress, open_corpus, open_pairs, state};

pub fn main_entry() {
    if let Err(error) = run() {
        eprintln!("wake-word build: {error:#}");
        std::process::exit(super::exit_code(&error));
    }
}

fn run() -> Result<()> {
    let started = std::time::Instant::now();
    let cfg = BenchConfig::from_env(Mode::Build)?;
    let _lock = RunLock::acquire(&cfg.lock)?;
    super::resolve_device("[wake-word build] ")?;
    let inputs = super::config::pin_inputs(&cfg)?;
    let deadline = Deadline::unbounded();
    let ceiling = MemoryCeiling::with_swap_growth(cfg.max_rss_mib, cfg.swap_growth_mib);
    if let Some(note) = ceiling.unarmed() {
        eprintln!("[wake-word build] {note}");
    }
    let progress = Arc::new(Mutex::new(Progress::default()));
    let account = Account::new(&cfg.cache, inputs.synthesis_hash(), started);
    if let Some(refusal) = &account.refusal {
        account.stop(state(&progress).synthesis, &refusal.to_string());
        return Err(refusal.clone().into());
    }
    let account = Arc::new(account);
    let watchdog = match Watch::install(
        "wake-word corpus build",
        deadline.clone(),
        ceiling,
        true,
        {
            let progress = Arc::clone(&progress);
            move || state(&progress).current
        },
        {
            let progress = Arc::clone(&progress);
            let account = Arc::clone(&account);
            move |abort: Abort| {
                if account.claim() {
                    eprintln!("[wake-word build] stopped: {abort}");
                    account.stop(state(&progress).synthesis, &abort.to_string());
                    std::process::exit(EXIT_STOPPED);
                }
            }
        },
    ) {
        Ok(watchdog) => watchdog,
        Err(error) => {
            account.stop(state(&progress).synthesis, &format!("{error:#}"));
            return Err(error.context("cannot start the guard thread"));
        }
    };

    eprintln!(
        "[wake-word build] models {} · corpus {} · cache {} · {} verification voices · \
         ceiling {} MiB · swap growth {} MiB · no stall bound (a build is not a \
         measurement) · lock {}",
        cfg.models.display(),
        cfg.corpus.display(),
        cfg.cache.display(),
        cfg.voices,
        cfg.max_rss_mib,
        cfg.swap_growth_mib,
        cfg.lock.display()
    );

    match render(&cfg, &inputs, &progress, &account, &deadline, ceiling) {
        Ok((clips, stats)) => {
            watchdog.finish();
            account.finish(clips, stats)
        }
        Err(error) => {
            watchdog.finish();
            if account.claim() {
                let abort = error.downcast_ref::<Abort>();
                if let Some(abort) = abort {
                    eprintln!("[wake-word build] stopped: {abort}");
                }
                account.stop(state(&progress).synthesis, &format!("{error:#}"));
                if abort.is_some() {
                    std::process::exit(EXIT_STOPPED);
                }
            }
            Err(error)
        }
    }
}

struct Account {
    cache: PathBuf,
    generation: String,
    started: std::time::Instant,
    refusal: Option<Refused>,
    clips: Mutex<Option<usize>>,
    swept: Mutex<Option<u64>>,
    complete: AtomicBool,
    claimed: AtomicBool,
}

impl Account {
    fn new(cache: &Path, generation: String, started: std::time::Instant) -> Self {
        let refusal = super::prepare_cache()
            .and_then(|()| audio::read_build_manifest(cache, &generation).map(|_| ()))
            .err();
        Self {
            cache: cache.to_path_buf(),
            generation,
            started,
            refusal,
            clips: Mutex::new(None),
            swept: Mutex::new(None),
            complete: AtomicBool::new(false),
            claimed: AtomicBool::new(false),
        }
    }

    fn plan(&self, clips: usize) {
        *state(&self.clips) = Some(clips);
    }

    fn whole(&self) {
        self.complete.store(true, Ordering::SeqCst);
    }

    fn swept(&self, entries: Option<u64>) {
        *state(&self.swept) = entries;
    }

    fn claim(&self) -> bool {
        !self.claimed.swap(true, Ordering::SeqCst)
    }

    fn finish(&self, clips: usize, stats: SynthStats) -> Result<()> {
        eprintln!("{}", self.line(&self.figures(stats)));
        eprintln!(
            "[wake-word build] all {clips} planned clips are present; the measurement renders \
             none of them"
        );
        audio::write_build_manifest(&self.cache, &self.manifest(stats, None))
    }

    fn stop(&self, stats: SynthStats, reason: &str) {
        eprintln!("{}", self.line(&self.figures(stats)));
        if stats.rendered() == 0 {
            return;
        }
        eprintln!(
            "[wake-word build] what this build rendered is in the cache; the next build resumes \
             from it"
        );
        let manifest = self.manifest(stats, Some(reason));
        if let Err(error) = audio::write_build_manifest(&self.cache, &manifest) {
            eprintln!("[wake-word build] cannot record the manifest: {error:#}");
        }
    }

    fn figures(&self, stats: SynthStats) -> String {
        let clips = *state(&self.clips);
        let complete = self.complete.load(Ordering::SeqCst);
        let mut figures = Vec::new();
        match clips {
            Some(clips) => figures.push(format!("{clips} clips")),
            None => figures.push("corpus not stated: the build stopped before its plan".into()),
        }
        figures.push(format!(
            "{} clip reads: {} reused, {} rendered",
            stats.reads,
            stats.cache_hits,
            stats.rendered()
        ));
        if let Some(clips) = clips
            && complete
            && stats.reads > clips
        {
            figures.push(format!(
                "{} of those reads are probes of candidates the check rejected",
                stats.reads - clips
            ));
        }
        figures.push(match *state(&self.swept) {
            Some(swept) => format!("{} cleared", audio::superseded(swept)),
            None if complete => "the sweep did not finish".into(),
            None => "nothing swept: the sweep waits for a complete corpus".into(),
        });
        figures.push(format!("{:.1} s of synthesis", stats.synth_secs));
        figures.join(" · ")
    }

    fn line(&self, figures: &str) -> String {
        format!(
            "[wake-word build] corpus {}: {figures} · {:.1} s wall · peak {}",
            self.cache.display(),
            self.started.elapsed().as_secs_f64(),
            crate::report::shown(crate::report::peak_rss())
        )
    }

    fn manifest(&self, stats: SynthStats, stopped: Option<&str>) -> Value {
        let clips = *state(&self.clips);
        let swept = state(&self.swept).map_or(Value::Null, |entries| json!(entries));
        json!({
            "generation": self.generation,
            "clips": clips,
            "reused": stats.cache_hits,
            "rendered": stats.rendered(),
            "synthesis_secs": stats.synth_secs,
            "swept": swept,
            "wall_secs": self.started.elapsed().as_secs_f64(),
            "stopped": stopped.map_or(Value::Null, |reason| json!({
                "reason": reason,
                "corpus_complete": self.complete.load(Ordering::SeqCst),
            })),
        })
    }
}

fn render(
    cfg: &BenchConfig,
    inputs: &Inputs,
    progress: &Arc<Mutex<Progress>>,
    account: &Account,
    deadline: &Deadline,
    ceiling: MemoryCeiling,
) -> Result<(usize, SynthStats)> {
    let (asr, tts) = open_pairs(cfg)?;
    let mut synth = open_corpus(
        cfg,
        Arc::clone(&tts),
        inputs.synthesis_hash(),
        audio::Missing::Render,
        progress,
        deadline,
        ceiling,
    )?;
    let records = audio::read_build_keys(&cfg.cache)?;

    state(progress).current = "voices";
    let selection = voices::select(&tts, &asr, &mut synth, cfg, deadline, ceiling)?;
    let speakers = selection.speakers();

    state(progress).current = "plan";
    let requests = audio::plan(&speakers, Phases::ALL);
    account.plan(requests.len());
    state(progress).current = "corpus build";
    for request in &requests {
        if !synth.touched(request) {
            synth.clip(&request.speaker, request.text, request.seed)?;
        }
    }
    let (missing, names) = synth.missing(&requests);
    if missing > 0 {
        anyhow::bail!(
            "{missing} of {} clips are still missing after the build: {}",
            requests.len(),
            names.join(", ")
        );
    }
    account.whole();

    state(progress).current = "sweep";
    let produced: HashSet<String> = synth
        .live()
        .iter()
        .cloned()
        .chain(selection.spans.iter().filter_map(|path| {
            path.file_name()
                .map(|name| name.to_string_lossy().into_owned())
        }))
        .collect();
    let (swept, survivors) = audio::sweep(&cfg.cache, &produced, &records);
    account.swept(swept);
    audio::write_build_keys(&cfg.cache, &account.generation, &produced, &survivors)?;

    let stats = state(progress).synthesis;
    eprintln!(
        "[wake-word build] {} voices selected from {} candidates tried, {} replaced",
        selection.voices.len(),
        selection.voices.len() + selection.replacements.len(),
        selection.replacements.len()
    );
    Ok((requests.len(), stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir =
            std::env::temp_dir().join(format!("mahbot-build-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    fn stats(reads: usize, hits: usize) -> SynthStats {
        SynthStats {
            reads,
            cache_hits: hits,
            synth_secs: 1.5,
        }
    }

    fn account_for(dir: &Path, clips: usize) -> Account {
        let account = Account::new(dir, "gen".into(), std::time::Instant::now());
        account.plan(clips);
        account
    }

    #[test]
    fn a_stop_is_stated_once_and_a_whole_corpus_is_not_an_incomplete_build() {
        let dir = temp_dir("stop");
        let account = account_for(&dir, 1_956);
        assert!(account.claim(), "the first caller states the stop");
        account.stop(stats(10, 5), "the `corpus build` phase exceeded");
        assert!(
            !account.claim(),
            "the other writer returns instead of stating it twice"
        );
        let written = audio::read_build_manifest(&dir, "gen")
            .expect("the manifest")
            .expect("this generation");
        assert_eq!(
            written["rendered"], 5,
            "one statement of this build's renders: {written}"
        );
        assert_eq!(written["stopped"]["corpus_complete"], false);
        assert!(
            written["swept"].is_null(),
            "a sweep that never ran is not a zero: {written}"
        );

        let account = account_for(&dir, 1_956);
        account.whole();
        assert!(account.claim());
        account.stop(stats(20, 1), "the sweep failed");
        let written = audio::read_build_manifest(&dir, "gen")
            .expect("the manifest")
            .expect("this generation");
        assert_eq!(written["stopped"]["corpus_complete"], true);
        assert!(written["swept"].is_null(), "{written}");

        let account = account_for(&dir, 1_956);
        account.whole();
        account.swept(Some(7));
        assert!(account.claim());
        account.stop(stats(30, 2), "the figures could not be written");
        let written = audio::read_build_manifest(&dir, "gen")
            .expect("the manifest")
            .expect("this generation");
        assert_eq!(written["swept"], 7, "{written}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_refused_input_is_not_a_failed_render() {
        let refused: anyhow::Error = Refused::new(anyhow::anyhow!("unknown flag `--nope`")).into();
        assert_eq!(
            crate::bench::exit_code(&refused),
            2,
            "a refused input exits 2"
        );
        assert!(
            format!("{refused:#}").contains("unknown flag"),
            "the refusal states its cause: {refused:#}"
        );
        let failed = anyhow::anyhow!("synthesis failed for `hey mahbot`");
        assert_eq!(
            crate::bench::exit_code(&failed),
            1,
            "a failed render exits 1"
        );
    }
}
