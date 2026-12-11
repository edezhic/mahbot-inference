// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The one model root per OS; a missing path is an error, never a created directory.

use std::path::PathBuf;

use anyhow::{Result, bail};

#[cfg(target_os = "macos")]
pub const ROOT: &str = "/Users/Shared/MahBot/models";
#[cfg(target_os = "linux")]
pub const ROOT: &str = "/var/lib/mahbot/models";
#[cfg(target_os = "windows")]
pub const ROOT: &str = r"C:\ProgramData\MahBot\models";
#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
compile_error!(
    "mahbot-inference has one input location per operating system: macOS, Linux and Windows"
);

#[must_use]
pub fn root() -> PathBuf {
    PathBuf::from(ROOT)
}

#[must_use]
pub fn corpus() -> PathBuf {
    root().join("corpus").join("real-audio")
}

#[must_use]
pub fn music() -> PathBuf {
    root().join("corpus").join("music")
}

#[must_use]
pub fn wake_corpus() -> PathBuf {
    root().join("wake-corpus")
}

#[must_use]
pub fn asr_samples() -> PathBuf {
    root().join("asr-samples")
}

pub(crate) fn require_dir(dir: PathBuf, what: &str) -> Result<PathBuf> {
    if !dir.is_dir() {
        bail!("the {what} directory {} does not exist", dir.display());
    }
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn the_layout_is_the_installed_one() {
        #[cfg(target_os = "macos")]
        assert_eq!(ROOT, "/Users/Shared/MahBot/models");
        #[cfg(target_os = "linux")]
        assert_eq!(ROOT, "/var/lib/mahbot/models");
        #[cfg(target_os = "windows")]
        assert_eq!(ROOT, r"C:\ProgramData\MahBot\models");
        let suffix = |path: PathBuf| {
            path.strip_prefix(root())
                .expect("below the root")
                .to_path_buf()
        };
        assert_eq!(suffix(corpus()), Path::new("corpus/real-audio"));
        assert_eq!(suffix(music()), Path::new("corpus/music"));
        assert_eq!(suffix(wake_corpus()), Path::new("wake-corpus"));
        assert_eq!(suffix(asr_samples()), Path::new("asr-samples"));
    }

    #[test]
    fn an_absent_directory_is_named() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let absent = std::env::temp_dir().join(format!(
            "mahbot-inference-absent-input-{}-{nanos}",
            std::process::id()
        ));
        let error = format!("{:#}", require_dir(absent.clone(), "model").unwrap_err());
        assert!(error.contains(&absent.display().to_string()), "{error}");
    }
}
