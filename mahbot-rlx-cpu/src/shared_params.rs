// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! One copy of a weight across CPU executables.
//!
//! A weight is keyed by scope, name and length. A scope owns one backing file, at one descriptor,
//! however many weights the pool holds from it, so the descriptors a process holds follow the model
//! files it pools from rather than the tensors inside them. Past the ceiling the pool takes no new
//! weight: it stays a private slot of its executable, uploaded like any other.

#![cfg_attr(not(unix), allow(dead_code))]

use std::cell::RefCell;
#[cfg(unix)]
use std::collections::HashMap;
#[cfg(unix)]
use std::collections::hash_map::Entry;
use std::sync::Arc;
#[cfg(unix)]
use std::sync::Mutex;
#[cfg(unix)]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicBool, Ordering};

thread_local! {
    static SCOPE: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Set the sharing scope for executables this thread compiles from now on (`None`, and the empty label,
/// turn sharing off).
pub fn set_scope(scope: Option<String>) {
    // An empty label is no label: it comes from a build that declares no scope, and treating it as one
    // would put every unscoped graph in a single pool keyed by name alone.
    let scope = scope.filter(|label| !label.is_empty());
    SCOPE.with(|current| *current.borrow_mut() = scope);
}

/// The scope this thread's compiles run under.
pub fn scope() -> Option<String> {
    SCOPE.with(|current| current.borrow().clone())
}

/// Whether this platform can share weight pages.
pub const SUPPORTED: bool = cfg!(unix);

/// The VM page size; slots shared through [`MappedArena::map_shared`] must start on one.
pub fn page_size() -> usize {
    #[cfg(unix)]
    {
        // SAFETY: sysconf has no preconditions.
        let p = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if p > 0 {
            return p as usize;
        }
    }
    16 * 1024
}

fn page_round(n: usize) -> usize {
    let p = page_size();
    n.div_ceil(p) * p
}

/// What one weight of a scope is identified by: the tensor's name and its storage length. One name inside
/// one model file has one dtype and one content, which is what lets a weight that comes back be written
/// into the place it already has.
type Key = (String, usize);

/// One weight's place in its scope's backing file, and whether its bytes are there.
struct Slot {
    /// Where in the file the weight starts: a page multiple, and the pool's to choose.
    offset: usize,
    /// Set once an executable has written the weight's bytes.
    written: AtomicBool,
}

/// A scope's backing file: every weight the pool holds from that scope lives in it, at the offset the
/// pool gave it, and one descriptor covers them all.
#[cfg(unix)]
struct Backing {
    fd: libc::c_int,
    /// The file's length, which is also the offset the next weight new to the scope takes.
    len: usize,
    slots: HashMap<Key, Arc<Slot>>,
}

#[cfg(unix)]
impl Backing {
    /// An unlinked empty file; the weights the scope pools are the holes it grows over.
    fn open() -> Option<Self> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "rlx-s-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .ok()?;
        let _ = std::fs::remove_file(&path);
        Some(Self {
            fd: std::os::fd::IntoRawFd::into_raw_fd(file),
            len: 0,
            slots: HashMap::new(),
        })
    }
}

#[cfg(unix)]
impl Drop for Backing {
    fn drop(&mut self) {
        // SAFETY: `fd` is owned by this value and closed exactly once; mappings of it that are still live
        // keep their pages.
        unsafe {
            libc::close(self.fd);
        }
    }
}

/// What the pool holds, and how many bytes of weight that is.
#[derive(Default)]
struct Pool {
    #[cfg(unix)]
    scopes: HashMap<String, Backing>,
    /// The weight bytes the pool's files hold, page-rounded: never above the ceiling.
    bytes: usize,
}

/// The ceiling on the weight bytes the pool's files hold: past it, the pool takes no new weight.
pub const POOL_BYTES: usize = 2560 << 20;

#[cfg(unix)]
static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// Give the pool's pages back: every backing file it holds is closed, and the mappings that are still live
/// keep their own pages until they drop.
pub fn clear() {
    #[cfg(unix)]
    let _ = POOL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
}

/// The weight bytes the pool's files hold: one copy of each weight it took, page-rounded.
pub fn pooled_bytes() -> usize {
    #[cfg(unix)]
    {
        let pool = POOL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pool.as_ref().map_or(0, |pool| pool.bytes)
    }
    #[cfg(not(unix))]
    {
        0
    }
}

/// How many descriptors the pool holds: one per scope's backing file, however many weights it holds.
#[doc(hidden)]
pub fn descriptors() -> usize {
    #[cfg(unix)]
    {
        let pool = POOL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pool.as_ref().map_or(0, |pool| pool.scopes.len())
    }
    #[cfg(not(unix))]
    {
        0
    }
}

#[cfg(unix)]
impl Pool {
    /// Back the page-aligned range `[at, at + page_round(nbytes))` of `base` with the shared copy of
    /// weight `name`, placing the weight in its scope's file first if this is the first ask for it:
    /// `Some(true)` when its bytes are already there, `Some(false)` when the caller must write them, and
    /// `None` when the range stays private.
    ///
    /// # Safety
    /// `at + page_round(nbytes)` must not exceed the length of the mapping `base` starts.
    unsafe fn map(
        &mut self,
        base: *mut u8,
        at: usize,
        scope: &str,
        name: &str,
        nbytes: usize,
    ) -> Option<(Arc<Slot>, bool)> {
        let size = page_round(nbytes);
        let key = (name.to_string(), nbytes);
        if let Some(backing) = self.scopes.get(scope) {
            if let Some(slot) = backing.slots.get(&key) {
                let slot = Arc::clone(slot);
                let written = slot.written.load(Ordering::Acquire);
                // SAFETY: the caller checked the range lies inside its own mapping.
                unsafe { map_into(base, at, size, backing.fd, slot.offset)? };
                return Some((slot, written));
            }
        }
        // A weight that would take the pool past its ceiling stays private.
        if self.bytes + size > POOL_BYTES {
            return None;
        }
        let (backing, fresh) = match self.scopes.entry(scope.to_string()) {
            Entry::Occupied(entry) => (entry.into_mut(), false),
            Entry::Vacant(entry) => (entry.insert(Backing::open()?), true),
        };
        // A weight new to the scope takes the file's next free offset, and keeps it: a weight that comes
        // back is written into the place it already has rather than another one.
        let offset = backing.len;
        // SAFETY: `fd` is open for writing and owned by the pool, the range lies inside the caller's own
        // mapping, and nothing is recorded until both steps succeed.
        let placed = unsafe {
            libc::ftruncate(backing.fd, (offset + size) as libc::off_t) == 0
                && map_into(base, at, size, backing.fd, offset).is_some()
        };
        if !placed {
            // A scope opened for a weight that could not be placed holds nothing: take its descriptor back.
            if fresh {
                self.scopes.remove(scope);
            }
            return None;
        }
        let slot = Arc::new(Slot {
            offset,
            written: AtomicBool::new(false),
        });
        backing.slots.insert(key, Arc::clone(&slot));
        backing.len = offset + size;
        self.bytes += size;
        Some((slot, false))
    }
}

/// Back the page-aligned range at `at` in `base` with `size` bytes of the file at `offset`: `Some(())`
/// when the range now maps the file, `None` when it was left alone.
///
/// # Safety
/// `at + size` must not exceed the length of the mapping `base` starts.
#[cfg(unix)]
unsafe fn map_into(
    base: *mut u8,
    at: usize,
    size: usize,
    fd: libc::c_int,
    offset: usize,
) -> Option<()> {
    // SAFETY: the caller guarantees the range lies inside its own mapping, so MAP_FIXED replaces only
    // pages it owns.
    let mapped = unsafe {
        libc::mmap(
            base.add(at).cast(),
            size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_FIXED,
            fd,
            offset as libc::off_t,
        )
    };
    (mapped != libc::MAP_FAILED).then_some(())
}

/// A page-aligned, zero-filled arena whose ranges can be backed by a shared weight file.
pub struct MappedArena {
    ptr: *mut u8,
    len: usize,
    mapped_len: usize,
    /// The shared slots this arena mapped, at the offsets they were mapped at, so residency is recorded
    /// against the slot that was mapped and never re-derived by key.
    held: Vec<(usize, Arc<Slot>)>,
}

// SAFETY: the mapping is owned by this value; access is through `&`/`&mut`.
unsafe impl Send for MappedArena {}
unsafe impl Sync for MappedArena {}

impl MappedArena {
    /// A zeroed anonymous mapping of at least `len` bytes.
    pub fn new(len: usize) -> Option<Self> {
        #[cfg(unix)]
        {
            let mapped_len = page_round(len.max(1));
            // SAFETY: an anonymous private mapping with no address hint.
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    mapped_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return None;
            }
            Some(Self {
                ptr: ptr.cast(),
                len,
                mapped_len,
                held: Vec::new(),
            })
        }
        #[cfg(not(unix))]
        {
            let _ = len;
            None
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` maps `mapped_len >= len` readable bytes for our lifetime.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as `as_slice`; `&mut self` makes the borrow exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// Back `[offset, offset + page_round(nbytes))` with the shared copy of weight `name`: `Some(true)`
    /// when its bytes are already there, `Some(false)` when the caller must write them, and `None` when
    /// the range stays private.
    pub fn map_shared(
        &mut self,
        scope: &str,
        name: &str,
        nbytes: usize,
        offset: usize,
    ) -> Option<bool> {
        #[cfg(unix)]
        {
            // No label, no sharing: two graphs that declare no scope are not known to be the same model, and a
            // weight matched by name and size alone would hand one model's bytes to another.
            if scope.is_empty() {
                return None;
            }
            if !offset.is_multiple_of(page_size()) || offset + page_round(nbytes) > self.mapped_len
            {
                return None;
            }
            let mut pool = POOL
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let pool = pool.get_or_insert_with(Pool::default);
            // SAFETY: the range was checked to lie inside this arena's mapping. A weight the pool cannot
            // place stays a private slot of this arena and is uploaded like any other, rather than failing
            // the compile that asked for it.
            let (slot, written) = unsafe { pool.map(self.ptr, offset, scope, name, nbytes)? };
            self.held.push((offset, slot));
            Some(written)
        }
        #[cfg(not(unix))]
        {
            let _ = (scope, name, nbytes, offset);
            None
        }
    }

    /// Record that the weight mapped at `offset` holds its bytes now.
    pub fn mark_written(&mut self, offset: usize) -> bool {
        let Some((_, slot)) = self.held.iter().find(|(at, _)| *at == offset) else {
            return false;
        };
        slot.written.store(true, Ordering::Release);
        true
    }
}

impl Drop for MappedArena {
    fn drop(&mut self) {
        #[cfg(unix)]
        // SAFETY: unmaps exactly the region `new` mapped (shared sub-ranges included); nothing borrows it past
        // `self`.
        unsafe {
            libc::munmap(self.ptr.cast(), self.mapped_len);
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// The pool is one static for the process: the subjects of this module take turns.
    fn solo() -> std::sync::MutexGuard<'static, ()> {
        static RUNNING: Mutex<()> = Mutex::new(());
        RUNNING
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[test]
    fn a_weight_mapped_twice_is_one_copy() {
        let _alone = solo();
        let page = page_size();
        let mut a = MappedArena::new(page * 4).unwrap();
        let mut b = MappedArena::new(page * 3).unwrap();
        assert_eq!(a.map_shared("t", "w", page + 8, page), Some(false));
        // Placed but not yet written: a second executable must be told to write its own bytes, or it would
        // skip the write and run on the zeros.
        assert_eq!(b.map_shared("t", "w", page + 8, 0), Some(false));
        a.as_mut_slice()[page..page + 4].copy_from_slice(&[1, 2, 3, 4]);
        assert!(a.mark_written(page));
        // An offset no shared slot backs cannot be marked: a private slot has nothing to record, and a later
        // executable must not be told to skip its write on its word.
        assert!(!a.mark_written(0));
        let mut d = MappedArena::new(page * 2).unwrap();
        assert_eq!(d.map_shared("t", "w", page + 8, 0), Some(true));
        assert_eq!(&d.as_slice()[..4], &[1, 2, 3, 4]);
        // A write through either is seen by both; private pages stay private.
        b.as_mut_slice()[1] = 9;
        assert_eq!(a.as_slice()[page + 1], 9);
        a.as_mut_slice()[0] = 7;
        assert_eq!(b.as_slice()[page * 2 + 1], 0);
        // Another scope or length is another weight, and one file holds them all: `w` has been written,
        // and the weight placed beside it in the same file still answers that it has not. Every range
        // below is its own pages, so no mapping replaces another.
        let mut c = MappedArena::new(page * 5).unwrap();
        assert_eq!(c.map_shared("u", "w", page + 8, 0), Some(false));
        assert_eq!(c.map_shared("t", "w", page, page * 2), Some(false));
        assert_eq!(c.map_shared("t", "v", page, page * 3), Some(false));
        assert_eq!(c.as_slice()[0], 0);
        // Misaligned or out-of-range requests stay private.
        assert_eq!(c.map_shared("t", "w", 8, 1), None);
        assert_eq!(c.map_shared("t", "w", page * 6, 0), None);
        // One descriptor per scope, however many weights it holds.
        assert_eq!(descriptors(), 2);
        clear();
        assert_eq!(descriptors(), 0);
    }

    #[test]
    fn a_weight_past_the_ceiling_stays_private() {
        let _alone = solo();
        let page = page_size();
        {
            let mut pool = POOL
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            pool.get_or_insert_with(Pool::default).bytes = POOL_BYTES - page;
        }
        let mut a = MappedArena::new(page * 2).unwrap();
        assert_eq!(a.map_shared("c", "w", page, 0), Some(false));
        // The ceiling is reached: the next weight is left to its own executable, and the pool's figure
        // stays where the ceiling put it rather than growing past it.
        assert_eq!(a.map_shared("c", "v", page, page), None);
        assert_eq!(descriptors(), 1);
        let bytes = POOL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .expect("the pool this weight is in")
            .bytes;
        assert_eq!(bytes, POOL_BYTES);
        clear();
    }
}
