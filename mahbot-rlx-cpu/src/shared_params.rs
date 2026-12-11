// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! One copy of a weight across CPU executables.
//!
//! A weight is keyed by scope and size: a write through either mapping is seen by both, and a misaligned
//! or out-of-range request stays private.

#![cfg_attr(not(unix), allow(dead_code))]

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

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

/// What one shared weight is identified by: the scope it belongs to, the tensor's name, and its storage
/// length.
type Key = (String, String, usize);

/// One file holding one weight; closed when the pool releases it, and the mappings that are still live
/// keep their pages until they drop.
struct SharedWeight {
    #[cfg(unix)]
    fd: libc::c_int,
    /// Set when an executable has written the weight's bytes into the file.
    written: std::sync::atomic::AtomicBool,
}

impl Drop for SharedWeight {
    fn drop(&mut self) {
        #[cfg(unix)]
        // SAFETY: `fd` is owned by this value and closed exactly once.
        unsafe {
            libc::close(self.fd);
        }
    }
}

/// What the pool holds, and how many bytes of weight that is.
#[derive(Default)]
struct Pool {
    objects: HashMap<Key, Arc<SharedWeight>>,
    bytes: usize,
}

/// The pool's ceiling: one model's weights and no more.
const POOL_BYTES: usize = 2560 << 20;

static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// Give the pool's pages back: every object it holds is closed, and the mappings that are still live
/// keep their own pages until they drop.
pub fn clear() {
    let _ = POOL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
}

/// A page-aligned, zero-filled arena whose ranges can be backed by a shared weight file.
pub struct MappedArena {
    ptr: *mut u8,
    len: usize,
    mapped_len: usize,
    /// The shared objects this arena mapped, at the offsets they were mapped at, so residency is recorded
    /// against the object that was mapped and never re-derived by key.
    held: Vec<(usize, Arc<SharedWeight>)>,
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

    /// Back `[offset, offset + page_round(nbytes))` with the shared copy of weight `name`.
    pub fn map_shared(
        &mut self,
        scope: &str,
        name: &str,
        nbytes: usize,
        offset: usize,
    ) -> Option<bool> {
        #[cfg(unix)]
        {
            let size = page_round(nbytes);
            // No label, no sharing: two graphs that declare no scope are not known to be the same model, and a
            // weight matched by name and size alone would hand one model's bytes to another.
            if scope.is_empty() {
                return None;
            }
            if !offset.is_multiple_of(page_size()) || offset + size > self.mapped_len {
                return None;
            }
            let key: Key = (scope.to_string(), name.to_string(), nbytes);
            let mut pool = POOL
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let pool = pool.get_or_insert_with(Pool::default);
            let (weight, created) = match pool.objects.get(&key) {
                Some(w) => (Arc::clone(w), false),
                None => (Arc::new(create_object(size)?), true),
            };
            // SAFETY: the target range lies inside our own mapping (checked above), so MAP_FIXED only replaces
            // pages this arena owns.
            let p = unsafe {
                libc::mmap(
                    self.ptr.add(offset).cast(),
                    size,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_FIXED,
                    weight.fd,
                    0,
                )
            };
            if p == libc::MAP_FAILED {
                return None;
            }
            // The object joins the pool only once a mapping of it has succeeded, and a weight answers "already
            // there" only once its bytes have been written: an entry made before either would let a later compile
            // skip the write and run on zeros.
            if created {
                // One model's weights and no more: a second model starts the pool over rather than growing it.
                if pool.bytes + size > POOL_BYTES {
                    pool.objects.clear();
                    pool.bytes = 0;
                }
                pool.objects.insert(key, Arc::clone(&weight));
                pool.bytes += size;
            }
            let written = weight.written.load(std::sync::atomic::Ordering::Acquire);
            self.held.push((offset, weight));
            Some(!created && written)
        }
        #[cfg(not(unix))]
        {
            let _ = (scope, name, nbytes, offset);
            None
        }
    }

    /// Record that the weight mapped at `offset` holds its bytes now.
    pub fn mark_written(&mut self, offset: usize) -> bool {
        let Some((_, weight)) = self.held.iter().find(|(at, _)| *at == offset) else {
            return false;
        };
        weight
            .written
            .store(true, std::sync::atomic::Ordering::Release);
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

#[cfg(unix)]
fn create_object(size: usize) -> Option<SharedWeight> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "rlx-w-{}-{}",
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
    // SAFETY: `file` is open read-write and owned by this function until the descriptor is handed over;
    // the size is the mapping's own extent.
    unsafe {
        let fd = std::os::fd::IntoRawFd::into_raw_fd(file);
        if libc::ftruncate(fd, size as libc::off_t) != 0 {
            libc::close(fd);
            return None;
        }
        Some(SharedWeight {
            fd,
            written: std::sync::atomic::AtomicBool::new(false),
        })
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn a_weight_mapped_twice_is_one_copy() {
        let page = page_size();
        let mut a = MappedArena::new(page * 4).unwrap();
        let mut b = MappedArena::new(page * 3).unwrap();
        assert_eq!(a.map_shared("t", "w", page + 8, page), Some(false));
        // Placed but not yet written: a second executable must be told to write its own bytes, or it would
        // skip the write and run on the zeros.
        assert_eq!(b.map_shared("t", "w", page + 8, 0), Some(false));
        a.as_mut_slice()[page..page + 4].copy_from_slice(&[1, 2, 3, 4]);
        assert!(a.mark_written(page));
        // An offset no shared object backs cannot be marked: a private slot has nothing to record, and a later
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
        // Another scope or size is another weight.
        let mut c = MappedArena::new(page * 2).unwrap();
        assert_eq!(c.map_shared("u", "w", page + 8, 0), Some(false));
        assert_eq!(c.as_slice()[0], 0);
        // Misaligned or out-of-range requests stay private.
        assert_eq!(c.map_shared("t", "w", 8, 1), None);
        assert_eq!(c.map_shared("t", "w", page * 4, 0), None);
    }
}
