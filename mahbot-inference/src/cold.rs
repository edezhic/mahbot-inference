// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Emptying the page cache so the cold arm measures a cold read; macOS only.

use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, bail};

#[cfg(not(target_os = "macos"))]
const UNSUPPORTED: &str = "the stand's cold column means a page cache that does not hold the models, and this platform \
     has no proven no-root way to empty it";

#[cfg(target_os = "macos")]
pub(crate) fn supported() -> Result<()> {
    Ok(())
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn supported() -> Result<()> {
    bail!("{UNSUPPORTED}")
}

struct Mapped {
    file: std::fs::File,
    map: memmap2::Mmap,
}

pub(crate) struct Cache {
    root: PathBuf,
    page: usize,
}

struct Share {
    resident: Vec<u8>,
}

impl Share {
    fn pages(&self) -> usize {
        self.resident.len()
    }

    fn count(&self) -> usize {
        self.resident.iter().filter(|byte| **byte & 1 != 0).count()
    }

    #[cfg(target_os = "macos")]
    fn read(map: &memmap2::Mmap, path: &Path, page: usize) -> Result<Self> {
        let mut scratch = vec![0u8; map.len().div_ceil(page)];
        let rc =
            unsafe { libc::mincore(map.as_ptr().cast(), map.len(), scratch.as_mut_ptr().cast()) };
        if rc != 0 {
            bail!(
                "`{}`: mincore: {}",
                path.display(),
                std::io::Error::last_os_error()
            );
        }
        Ok(Self { resident: scratch })
    }

    #[cfg(not(target_os = "macos"))]
    fn read(_: &memmap2::Mmap, _: &Path, _: usize) -> Result<Self> {
        bail!("{UNSUPPORTED}")
    }
}

pub(crate) struct Held {
    shares: Vec<(PathBuf, Share)>,
}

impl Held {
    pub(crate) fn pages(&self) -> usize {
        self.shares.iter().map(|(_, share)| share.pages()).sum()
    }
}

impl Cache {
    pub(crate) fn over_models_root() -> Result<Self> {
        Ok(Self {
            root: crate::loader::models_dir()?,
            page: page_size()?,
        })
    }

    pub(crate) fn evict(&self) -> Result<()> {
        let mut files = Vec::new();
        walk(&self.root, &mut files)?;
        let mut left_out = 0;
        for path in &files {
            let mapped = match Mapped::open(path) {
                Ok(mapped) => mapped,
                Err(_) => {
                    left_out += 1;
                    continue;
                }
            };
            invalidate(&mapped.map).with_context(|| format!("`{}`", path.display()))?;
            let share = Share::read(&mapped.remap()?, path, self.page)
                .with_context(|| format!("`{}`", path.display()))?;
            let resident = share.count();
            if resident != 0 {
                bail!(
                    "`{}`: {resident} of {} pages are still resident after the invalidation, so \
                     the cold column would be a warm one",
                    path.display(),
                    share.pages()
                );
            }
        }
        if left_out > 0 {
            eprintln!("stand: cold: {left_out} file(s) left out of the cold state");
        }
        Ok(())
    }

    pub(crate) fn reading(&self, opened: Vec<PathBuf>) -> Result<Held> {
        if opened.is_empty() {
            bail!("the cold arm opened no model file, so there is no warm state to check");
        }
        let mut shares = Vec::with_capacity(opened.len());
        for path in opened {
            if !path.starts_with(&self.root) {
                bail!(
                    "`{}` was read but is not under the models root, so the cold column was \
                     never established over it",
                    path.display()
                );
            }
            shares.push((path.clone(), self.settled(&path)?));
        }
        Ok(Held { shares })
    }

    pub(crate) fn grown_during_arm(&self, held: &Held) -> Result<Vec<(PathBuf, usize, usize)>> {
        let mut short = Vec::new();
        for (path, before) in &held.shares {
            let now = self.residency(path)?;
            let fresh = grown(before, &now);
            if fresh != 0 {
                short.push((path.clone(), fresh, now.pages()));
            }
        }
        Ok(short)
    }

    fn settled(&self, path: &Path) -> Result<Share> {
        const POLLS: usize = 120;
        let mut last = self.residency(path)?;
        for _ in 1..POLLS {
            std::thread::sleep(std::time::Duration::from_millis(10));
            let now = self.residency(path)?;
            if now.resident == last.resident {
                return Ok(now);
            }
            last = now;
        }
        Ok(last)
    }

    fn residency(&self, path: &Path) -> Result<Share> {
        Share::read(&Mapped::open(path)?.map, path, self.page)
    }
}

fn walk(dir: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
    walk_into(dir, files, &mut Vec::new())
}

fn walk_into(dir: &Path, files: &mut Vec<PathBuf>, seen: &mut Vec<PathBuf>) -> Result<()> {
    let real = dir
        .canonicalize()
        .with_context(|| format!("resolving `{}`", dir.display()))?;
    if seen.contains(&real) {
        return Ok(());
    }
    seen.push(real);
    let entries = std::fs::read_dir(dir).with_context(|| format!("reading `{}`", dir.display()))?;
    for entry in entries {
        let entry = entry.with_context(|| format!("reading `{}`", dir.display()))?;
        let path = entry.path();
        if path.is_dir() {
            walk_into(&path, files, seen)?;
        } else if path.is_file() {
            let empty = entry
                .metadata()
                .with_context(|| format!("`{}`", path.display()))?
                .len()
                == 0;
            if !empty {
                files.push(path);
            }
        }
    }
    Ok(())
}

fn grown(before: &Share, now: &Share) -> usize {
    now.resident
        .iter()
        .zip(&before.resident)
        .filter(|(now, before)| **now & 1 != 0 && **before & 1 == 0)
        .count()
}

impl Mapped {
    fn open(path: &Path) -> Result<Self> {
        let file =
            std::fs::File::open(path).with_context(|| format!("opening `{}`", path.display()))?;
        let map = map_of(&file).with_context(|| format!("mapping `{}`", path.display()))?;
        Ok(Self { file, map })
    }

    fn remap(&self) -> Result<memmap2::Mmap> {
        Ok(map_of(&self.file)?)
    }
}

fn map_of(file: &std::fs::File) -> std::io::Result<memmap2::Mmap> {
    unsafe { memmap2::MmapOptions::new().map(file) }
}

#[cfg(target_os = "macos")]
fn page_size() -> Result<usize> {
    match unsafe { libc::sysconf(libc::_SC_PAGESIZE) } {
        size if size > 0 => Ok(size as usize),
        _ => bail!("sysconf(_SC_PAGESIZE): {}", std::io::Error::last_os_error()),
    }
}

#[cfg(not(target_os = "macos"))]
fn page_size() -> Result<usize> {
    bail!("{UNSUPPORTED}")
}

#[cfg(target_os = "macos")]
fn invalidate(map: &memmap2::Mmap) -> Result<()> {
    let rc = unsafe {
        libc::msync(
            map.as_ptr() as *mut libc::c_void,
            map.len(),
            libc::MS_INVALIDATE,
        )
    };
    if rc != 0 {
        bail!("msync(MS_INVALIDATE): {}", std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn invalidate(_: &memmap2::Mmap) -> Result<()> {
    bail!("{UNSUPPORTED}")
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "mahbot-cold-{}-{}-{}",
            name,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ))
    }

    #[test]
    fn a_file_is_evicted_and_read_back() {
        let path = scratch("readback");
        std::fs::write(&path, vec![0x5au8; 8 << 20]).expect("a scratch file");
        let page = page_size().expect("a page size");
        let mapped = Mapped::open(&path).expect("a mapping of it");
        let written = Share::read(&mapped.map, &path, page).expect("the file's pages");
        assert_eq!(
            written.count(),
            written.pages(),
            "a file this test just wrote is resident"
        );
        invalidate(&mapped.map).expect("the invalidation empties it");
        let empty = Share::read(&mapped.map, &path, page).expect("the file's pages");
        assert_eq!(empty.count(), 0, "an invalidated file holds no page");

        let mut half = vec![0u8; 4 << 20];
        std::fs::File::open(&path)
            .and_then(|mut file| std::io::Read::read_exact(&mut file, &mut half))
            .expect("a read of half the file");
        let after_half = Share::read(&mapped.map, &path, page).expect("the file's pages");
        assert!(
            grown(&empty, &after_half) > 0,
            "half the file read back is growth"
        );
        std::fs::read(&path).expect("a read of the whole file");
        let after_all = Share::read(&mapped.map, &path, page).expect("the file's pages");
        assert!(
            grown(&empty, &after_all) > 0,
            "the whole file read back is growth"
        );
        assert_eq!(
            grown(&written, &after_all),
            0,
            "nothing is resident that was not when it was written"
        );
        drop(mapped);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn the_root_walk_collects_every_file() {
        let dir = scratch("tree");
        let outside = scratch("outside");
        std::fs::create_dir_all(dir.join("corpus/speech")).expect("a scratch tree");
        std::fs::create_dir_all(&outside).expect("a tree beside it, named by a link");
        std::fs::write(dir.join("body.gguf"), b"x").expect("a model");
        std::fs::write(dir.join("corpus/mmproj.gguf"), b"x").expect("a model below the root");
        std::fs::write(dir.join("corpus/speech/recording.wav"), b"x").expect("a recording");
        std::fs::write(dir.join("notes.txt"), b"").expect("an empty file");
        std::fs::write(outside.join("installed.gguf"), b"x").expect("a model behind a link");
        std::os::unix::fs::symlink(dir.join("body.gguf"), dir.join("alias.gguf"))
            .expect("a symlinked model");
        std::os::unix::fs::symlink(&outside, dir.join("installed")).expect("a symlinked directory");
        std::os::unix::fs::symlink(dir.join("corpus"), dir.join("linked"))
            .expect("a second link to a directory already below the root");
        let mut files = Vec::new();
        walk(&dir, &mut files).expect("the walk");
        assert_eq!(
            files.len(),
            5,
            "four files below the root plus the one only the link outside it names, with the \
             empty file and the second copy of `corpus` left out"
        );
        assert!(
            files
                .iter()
                .any(|path| path.ends_with("installed/installed.gguf")),
            "a directory a link outside the root names is followed"
        );
        assert_eq!(
            files
                .iter()
                .filter(|path| path.ends_with("mmproj.gguf"))
                .count(),
            1,
            "a directory two links name is walked once"
        );
        std::fs::remove_dir_all(&dir).expect("the tree goes");
        std::fs::remove_dir_all(&outside).expect("the linked tree goes");
    }

    #[test]
    fn an_empty_opened_set_is_refused() {
        let dir = scratch("empty");
        std::fs::create_dir_all(&dir).expect("a scratch tree");
        std::fs::write(dir.join("body.gguf"), b"x").expect("a model");
        let cache = Cache {
            root: dir.clone(),
            page: page_size().expect("a page size"),
        };
        cache.evict().expect("the eviction");
        assert!(
            cache.reading(Vec::new()).is_err(),
            "an empty set has no warm state to check"
        );
        std::fs::remove_dir_all(&dir).expect("the tree goes");
    }
}
