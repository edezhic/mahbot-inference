// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The four record files: taken before measuring, written whole at the end, and only by a complete unscreened run.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::source::rust_code;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Record {
    Stand,
    StandProcessor,
    TranscriptionCorpus,
    TranscriptionAccuracy,
    WakeWordBench,
}

impl Record {
    pub const ALL: [Self; 5] = [
        Self::Stand,
        Self::StandProcessor,
        Self::TranscriptionCorpus,
        Self::TranscriptionAccuracy,
        Self::WakeWordBench,
    ];

    #[must_use]
    pub const fn optional(self) -> bool {
        matches!(self, Self::TranscriptionAccuracy)
    }

    #[must_use]
    pub const fn file(self) -> &'static str {
        match self {
            Self::Stand => "STAND.md",
            Self::StandProcessor => "STAND-CPU.md",
            Self::TranscriptionCorpus => "TRANSCRIPTION-CORPUS.md",
            Self::TranscriptionAccuracy => "TRANSCRIPTION-ACCURACY.md",
            Self::WakeWordBench => "WAKE-WORD-BENCH.md",
        }
    }

    #[must_use]
    pub const fn heading(self) -> &'static str {
        match self {
            Self::Stand => "# Stand",
            Self::StandProcessor => "# Stand (processor)",
            Self::TranscriptionCorpus => "# Transcription corpus",
            Self::TranscriptionAccuracy => "# Transcription accuracy",
            Self::WakeWordBench => "# Wake-word bench",
        }
    }

    fn dir() -> Result<PathBuf> {
        let dir = match std::env::var_os("MAHBOT_MEASUREMENTS").filter(|path| !path.is_empty()) {
            Some(path) => PathBuf::from(path),
            None => Path::new(env!("CARGO_MANIFEST_DIR")).join(".."),
        };
        if !dir.is_dir() {
            anyhow::bail!(
                "`{}` is not a directory — each record is written under its own name",
                dir.display()
            );
        }
        Ok(dir)
    }

    fn path(self) -> Result<PathBuf> {
        Ok(Self::dir()?.join(self.file()))
    }

    fn command(self, arrival: Option<crate::device::Arrival>) -> &'static str {
        use crate::device::Arrival;
        match self {
            Self::Stand | Self::StandProcessor => match arrival {
                Some(Arrival::Forced(mahbot_rlx_runtime::Device::Gpu)) => {
                    "MAHBOT_DEVICE=gpu cargo run --release -p mahbot-inference"
                }
                Some(Arrival::Forced(_)) => {
                    "MAHBOT_DEVICE=cpu cargo run --release -p mahbot-inference"
                }
                Some(Arrival::Absent | Arrival::Refused | Arrival::Fit) | None => {
                    "cargo run --release -p mahbot-inference"
                }
            },
            Self::TranscriptionCorpus => {
                "cargo run --release -p mahbot-inference --features bench --bin \
                 transcription-corpus"
            }
            Self::TranscriptionAccuracy => {
                "cargo run --release -p mahbot-inference --features bench --bin \
                 transcription-accuracy"
            }
            Self::WakeWordBench => {
                "cargo bench -p mahbot-inference --features bench --bench wake_word -- \
                 --report <file>"
            }
        }
    }

    fn command_line(self, arrival: Option<crate::device::Arrival>) -> String {
        format!("- command: {}\n", self.command(arrival))
    }

    pub fn prepare(self) -> Result<()> {
        let path = self.path()?;
        sweep_beside(&path);
        let probe = temporary(&path, std::process::id());
        std::fs::write(&probe, b"")
            .and_then(|()| std::fs::remove_file(&probe))
            .with_context(|| format!("cannot write {}", path.display()))
    }

    pub fn reclaim(self) {
        if let Ok(path) = self.path() {
            sweep_beside(&path);
        }
    }
}

pub(crate) fn write(
    record: Record,
    on: mahbot_rlx_runtime::Device,
    arrival: Option<crate::device::Arrival>,
    body: &str,
    inputs: &str,
) -> Result<()> {
    write_at(
        &record.path()?,
        record,
        body,
        &provenance(record, on, arrival, inputs),
    )
}

fn write_at(path: &Path, record: Record, body: &str, provenance: &str) -> Result<()> {
    let body = format!(
        "{}\n\n{}\n\n{}\n",
        record.heading(),
        body.trim(),
        provenance.trim(),
    );
    write_atomic(path, |tmp| Ok(std::fs::write(tmp, body.as_bytes())?))
}

const TEMP_MARK: &str = ".tmp-";

fn temporary(path: &Path, pid: u32) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(TEMP_MARK);
    name.push(pid.to_string());
    path.with_file_name(name)
}

fn leftover(name: &str) -> Option<(&str, u32)> {
    let (target, pid) = name.rsplit_once(TEMP_MARK)?;
    let whole =
        !target.is_empty() && !pid.is_empty() && pid.bytes().all(|byte| byte.is_ascii_digit());
    whole
        .then(|| pid.parse().ok())
        .flatten()
        .map(|pid| (target, pid))
}

pub(crate) fn write_atomic(path: &Path, write: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    let tmp = temporary(path, std::process::id());
    let written = write(&tmp)
        .and_then(|()| {
            Ok(std::fs::OpenOptions::new()
                .write(true)
                .open(&tmp)?
                .sync_all()?)
        })
        .and_then(|()| {
            std::fs::rename(&tmp, path)
                .with_context(|| format!("cannot move {} into place", tmp.display()))
        })
        .map(|()| {
            if let Some(dir) = path.parent() {
                let _ = std::fs::File::open(dir).and_then(|dir| dir.sync_all());
            }
        });
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written.with_context(|| format!("cannot write {}", path.display()))
}

pub(crate) fn sweep(dir: &Path, target: Option<&str>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let file = entry.file_name();
        let Some((owner, pid)) = file.to_str().and_then(leftover) else {
            continue;
        };
        let named = target.is_none_or(|target| owner == target);
        if named && (pid == std::process::id() || !running(pid)) {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

pub(crate) fn sweep_beside(path: &Path) {
    if let (Some(dir), Some(name)) = (path.parent(), path.file_name().and_then(|n| n.to_str())) {
        sweep(dir, Some(name));
    }
}

fn running(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(unix)]
    {
        const EPERM: i32 = 1;

        unsafe extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        let Ok(pid) = i32::try_from(pid) else {
            return true;
        };
        unsafe {
            kill(pid, 0) == 0 || std::io::Error::last_os_error().raw_os_error() == Some(EPERM)
        }
    }
    #[cfg(not(unix))]
    {
        true
    }
}

#[must_use]
fn now() -> String {
    std::process::Command::new("date")
        .args(["-u", "+%Y-%m-%d %H:%M UTC"])
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map_or_else(
            || "unknown date".to_string(),
            |text| text.trim().to_string(),
        )
}

#[must_use]
fn machine() -> String {
    let arch = std::process::Command::new("uname")
        .arg("-m")
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map_or_else(
            || "unknown arch".to_string(),
            |text| text.trim().to_string(),
        );
    let cpu = std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty())
        .or_else(|| {
            std::fs::read_to_string("/proc/cpuinfo")
                .ok()
                .and_then(|text| {
                    text.lines()
                        .find(|line| line.starts_with("model name"))
                        .and_then(|line| line.split(':').nth(1))
                        .map(|value| value.trim().to_string())
                })
        })
        .unwrap_or_else(|| "unknown CPU".to_string());
    format!("{arch} · {cpu}")
}

#[must_use]
fn device(on: mahbot_rlx_runtime::Device, arrival: Option<crate::device::Arrival>) -> String {
    if on == mahbot_rlx_runtime::Device::Cpu {
        return match arrival {
            Some(arrival) => format!("cpu ({})", arrival.text()),
            None => "cpu".to_string(),
        };
    }
    let adapter =
        mahbot_rlx_wgpu::device::adapter_label().unwrap_or_else(|| "no wgpu adapter".to_string());
    match arrival {
        Some(arrival) => format!("{adapter} — {}", arrival.text()),
        None => adapter,
    }
}

#[must_use]
fn profile() -> String {
    if cfg!(debug_assertions) {
        "debug".to_string()
    } else {
        "release".to_string()
    }
}

#[must_use]
pub fn load() -> String {
    let raw = std::process::Command::new("sysctl")
        .args(["-n", "vm.loadavg"])
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .filter(|text| !text.is_empty())
        .or_else(|| std::fs::read_to_string("/proc/loadavg").ok());
    let figures: Vec<&str> = raw
        .as_deref()
        .unwrap_or_default()
        .split_whitespace()
        .filter(|word| word.chars().all(|c| c.is_ascii_digit() || c == '.'))
        .take(3)
        .collect();
    figures.join(" · ")
}

#[must_use]
fn provenance(
    record: Record,
    on: mahbot_rlx_runtime::Device,
    arrival: Option<crate::device::Arrival>,
    inputs: &str,
) -> String {
    let mut body = format!("_Measured {}._\n", now());
    body.push_str(&format!("- machine: {}\n", machine()));
    body.push_str(&format!("- device: {}\n", device(on, arrival)));
    body.push_str(&format!("- profile: {}\n", profile()));
    let load = load();
    if !load.is_empty() {
        body.push_str(&format!("- load: {load} (1m · 5m · 15m)\n"));
    }
    body.push_str(&format!(
        "- code: {} ({})\n",
        code_state(),
        exclusions_note(),
    ));
    body.push_str(&record.command_line(arrival));
    body.push_str(&run_form(on));
    body.push_str(inputs);
    body
}

fn run_form(on: mahbot_rlx_runtime::Device) -> String {
    let set = run_form_pairs(
        on,
        crate::device::dequant_cache_switched_off(),
        std::env::vars_os(),
    );
    if set.is_empty() {
        return String::new();
    }
    let pairs: Vec<String> = set
        .iter()
        .map(|(name, value)| format!("{name}={value}"))
        .collect();
    format!("- run form: {}\n", pairs.join(" · "))
}

fn run_form_pairs(
    on: mahbot_rlx_runtime::Device,
    cache_off: bool,
    vars: impl Iterator<Item = (std::ffi::OsString, std::ffi::OsString)>,
) -> Vec<(String, String)> {
    let mut set: Vec<(String, String)> = vars
        .filter(|(name, _)| {
            let name = name.to_string_lossy();
            name.starts_with("RLX_") || name.starts_with("WGPU_")
        })
        .map(|(name, value)| {
            (
                name.to_string_lossy().into_owned(),
                value.to_string_lossy().into_owned(),
            )
        })
        .collect();
    if on == mahbot_rlx_runtime::Device::Cpu && cache_off {
        set.push((crate::device::DEQUANT_CACHE.to_string(), "0".to_string()));
    }
    set.sort();
    set
}

fn code_state() -> String {
    let describe = std::process::Command::new("git")
        .args(["describe", "--always"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty())
        .unwrap_or_else(|| "no commit".to_string());
    match tree_digest(exclusions()) {
        Some(digest) => format!("{describe} tree-sha256 {digest}"),
        None => format!("{describe} tree-sha256 unavailable"),
    }
}

fn exclusions() -> &'static [&'static str] {
    &["*.md", "tests", "tests.rs"]
}

fn exclusions_note() -> String {
    let names: Vec<String> = exclusions()
        .iter()
        .map(|path| format!("`{path}`"))
        .collect();
    format!(
        "SHA-256 of the tree's content, not a difference from the commit: every file \
         git tracks or lists as untracked and not ignored is read (ignored build \
         output is not; a path the worktree no longer holds is not part of the tree); in \
         Rust sources comments are stripped (literals respected), `#[cfg(test)]` and \
         `#[cfg(all(test, ...))]` items are cut, and whitespace outside literals is \
         collapsed; {} and writer temporaries are left out; an unreadable file leaves \
         the digest unavailable",
        names.join(", ")
    )
}

fn excluded(path: &str, exclude: &[&str]) -> bool {
    if Path::new(path)
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(leftover)
        .is_some()
    {
        return true;
    }
    exclude.iter().any(|rule| match *rule {
        "*.md" => path.ends_with(".md"),
        "tests" => path.split('/').any(|component| component == "tests"),
        "tests.rs" => path == "tests.rs" || path.ends_with("/tests.rs"),
        rule => path == rule || path.starts_with(&format!("{rule}/")),
    })
}

fn tree_digest(exclude: &[&str]) -> Option<String> {
    use sha2::{Digest as _, Sha256};

    const FILE: u8 = 1;
    const DIRECTORY: u8 = 2;

    let root = std::process::Command::new("git")
        .args(["rev-parse", "--show-toplevel"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .ok()?;
    let root = PathBuf::from(String::from_utf8(root.stdout).ok()?.trim().to_string());
    let listed = std::process::Command::new("git")
        .args([
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ])
        .current_dir(&root)
        .output()
        .ok()?;
    if !listed.status.success() {
        return None;
    }
    let mut paths: Vec<String> = std::str::from_utf8(&listed.stdout)
        .ok()?
        .split('\0')
        .filter(|path| !path.is_empty())
        .map(str::to_string)
        .collect();
    paths.sort_unstable();
    paths.dedup();

    let mut buf = vec![0u8; 64 * 1024];
    let mut hasher = Sha256::new();
    for path in paths {
        if excluded(&path, exclude) {
            continue;
        }
        let full = root.join(&path);
        let link = match std::fs::symlink_metadata(&full) {
            Ok(meta) => meta,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return None,
        };
        hasher.update(path.as_bytes());
        hasher.update([0]);
        if link.is_dir()
            || (link.file_type().is_symlink()
                && std::fs::metadata(&full).is_ok_and(|target| target.is_dir()))
        {
            hasher.update([DIRECTORY]);
            continue;
        }
        let mut file = match std::fs::File::open(&full) {
            Ok(file) => file,
            Err(_) => return None,
        };
        hasher.update([FILE]);
        if path.ends_with(".rs") {
            let mut bytes = Vec::new();
            if std::io::Read::read_to_end(&mut file, &mut bytes).is_err() {
                return None;
            }
            let content = rust_code(&bytes);
            hasher.update(&content);
            hasher.update(
                u64::try_from(content.len())
                    .unwrap_or(u64::MAX)
                    .to_le_bytes(),
            );
        } else {
            let mut len = 0u64;
            loop {
                let n = match std::io::Read::read(&mut file, &mut buf) {
                    Ok(0) => break,
                    Ok(n) => n,
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => return None,
                };
                len += n as u64;
                hasher.update(&buf[..n]);
            }
            hasher.update(len.to_le_bytes());
        }
    }
    Some(hex(&hasher.finalize())[..16].to_string())
}

pub(crate) fn sha256_file(path: &Path) -> Result<String> {
    use sha2::{Digest as _, Sha256};
    use std::io::Read;

    let mut file =
        std::fs::File::open(path).with_context(|| format!("cannot read {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file
            .read(&mut buf)
            .with_context(|| format!("cannot read {}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex(&hasher.finalize()))
}

pub(crate) fn check_pin(path: &Path, what: &str, bytes: u64, sha256: &str) -> Result<()> {
    let len = std::fs::metadata(path)
        .with_context(|| format!("cannot read {what} {}", path.display()))?
        .len();
    if len != bytes {
        bail!(
            "{what} {} is {len} bytes, the pin says {bytes}",
            path.display()
        );
    }
    let actual = sha256_file(path)?;
    if actual != sha256 {
        bail!(
            "{what} {} hashes {actual}, the pin says {sha256}",
            path.display()
        );
    }
    Ok(())
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;

    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(out, "{byte:02x}").expect("writing to a String cannot fail");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repository_root() -> Option<PathBuf> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let there = |record: &Record| root.join(record.file()).is_file();
        if !Record::ALL.iter().any(there) {
            return None;
        }
        let missing: Vec<&str> = Record::ALL
            .iter()
            .filter(|record| !record.optional() && !there(record))
            .map(|record| record.file())
            .collect();
        assert!(
            missing.is_empty(),
            "a record this crate ships is missing from {}: {missing:?}",
            root.display()
        );
        Some(root)
    }

    #[test]
    fn the_code_state_carries_the_digest_of_the_trees_content() {
        let Some(_root) = repository_root() else {
            eprintln!("skipped: no records beside this crate");
            return;
        };
        let state = code_state();
        eprintln!("code_state: {state}");
        let (_describe, digest) = state
            .split_once(" tree-sha256 ")
            .expect("git must answer inside the repository");
        assert_eq!(digest.len(), 16, "16 hex characters: {state}");
        assert!(
            digest.chars().all(|c| c.is_ascii_hexdigit()),
            "hexadecimal: {state}"
        );
        let rule = exclusions_note();
        for path in exclusions() {
            assert!(
                rule.contains(&format!("`{path}`")),
                "the printed rule names `{path}`: {rule}"
            );
        }
    }

    #[test]
    fn the_digest_excludes_documents_and_tests() {
        let rule = exclusions();
        for record in Record::ALL {
            assert!(
                excluded(record.file(), rule),
                "{} is not excluded",
                record.file()
            );
        }
        for path in [
            "TRANSCRIPTION-CORPUS.md",
            "mahbot-inference/NOTES.md",
            "mahbot-inference/tests/hand_run_gpu.rs",
            "mahbot-rlx-cpu/src/thunk/tests.rs",
            "STAND.md.tmp-12",
        ] {
            assert!(excluded(path, rule), "{path} is not excluded");
        }
        for path in [
            "mahbot-inference/src/measurements.rs",
            "mahbot-rlx-wgpu/src/kernels/matmul.wgsl",
            "Cargo.toml",
            "mahbot-inference/benches/wake_word.rs",
        ] {
            assert!(!excluded(path, rule), "{path} is excluded");
        }
    }

    #[test]
    fn a_record_states_the_processor_switch_only_where_the_run_applied_it() {
        fn none() -> std::iter::Empty<(std::ffi::OsString, std::ffi::OsString)> {
            std::iter::empty()
        }
        assert_eq!(
            run_form_pairs(mahbot_rlx_runtime::Device::Cpu, true, none()),
            vec![("RLX_DEQUANT_CACHE".to_string(), "0".to_string())],
            "the record does not state the arrangement its rows ran under"
        );
        assert!(run_form_pairs(mahbot_rlx_runtime::Device::Cpu, false, none()).is_empty());
        assert!(run_form_pairs(mahbot_rlx_runtime::Device::Gpu, true, none()).is_empty());
    }
}
