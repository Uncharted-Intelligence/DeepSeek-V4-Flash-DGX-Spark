// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use dsv4_core::{EngineError, Result};
use std::collections::VecDeque;
use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex};

/// Alignment required for Linux `O_DIRECT` buffers, offsets, and read lengths.
pub const DIRECT_ALIGN: usize = 4096;

/// Default bounded per-worker bounce buffer size (4 MiB) for `O_DIRECT` weight streaming.
pub const DEFAULT_BOUNCE_BYTES: usize = 4 * 1024 * 1024;

/// Default total budget (128 MiB = `2 × 64 MiB` 4 KiB-aligned ping-pong slots) for
/// [`DoubleBufferedDirectReader`].
pub const DEFAULT_DOUBLE_BUFFER_BYTES: usize = 128 * 1024 * 1024;

/// Upper clamp (512 MiB) for `DSV4_LOADER_DIRECT_BUF_MB`.
pub const MAX_DOUBLE_BUFFER_BYTES: usize = 512 * 1024 * 1024;

/// Minimum contiguous tensor/slice read size (8 MiB) before `FileWeightLoader` spawns a
/// double-buffered producer thread (smaller reads stay on the per-thread `AlignedBuffer`).
pub const DOUBLE_BUFFER_MIN_READ_BYTES: usize = 8 * 1024 * 1024;

/// Chunk size for buffered fallback `pread` eviction (`POSIX_FADV_DONTNEED`) so fallback reads of
/// large tensors never bloat GB10 unified-memory page cache.
const BUFFERED_EVICT_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Minimum buffered read length before issuing incremental per-chunk `POSIX_FADV_DONTNEED`
/// (smaller reads are evicted on `DirectReadFile::drop` to avoid extra syscalls per marker).
const BUFFERED_INCREMENTAL_EVICT_THRESHOLD: usize = 256 * 1024;

/// Maximum forward gap between consecutive spans coalesced into a single `O_DIRECT` read inside
/// [`DoubleBufferedDirectReader::stream_spans`]. Larger gaps (e.g. TP=2 `lm_head` peer-rank rows)
/// stay split so peer-rank bytes are never read from NVMe.
const SPAN_COALESCE_GAP_BYTES: u64 = 64 * 1024;

fn parse_env_bool(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(raw) => {
            let v = raw.trim().to_ascii_lowercase();
            match v.as_str() {
                "0" | "false" | "no" | "off" => false,
                "1" | "true" | "yes" | "on" => true,
                _ => default,
            }
        }
        Err(_) => default,
    }
}

/// Returns whether `O_DIRECT` weight loading is enabled (`DSV4_LOADER_O_DIRECT`, default `true`).
pub fn env_direct_io_enabled() -> bool {
    parse_env_bool("DSV4_LOADER_O_DIRECT", true)
}

/// Returns whether double-buffered `O_DIRECT` streaming is enabled (`DSV4_LOADER_DOUBLE_BUFFER`,
/// default `true`).
pub fn env_double_buffer_enabled() -> bool {
    parse_env_bool("DSV4_LOADER_DOUBLE_BUFFER", true)
}

/// Returns the total byte budget for [`DoubleBufferedDirectReader`] from
/// `DSV4_LOADER_DIRECT_BUF_MB` (default `128` MiB = `2 × 64 MiB`, clamped to `1..=512` MiB).
pub fn env_double_buffer_bytes() -> usize {
    let mb = std::env::var("DSV4_LOADER_DIRECT_BUF_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|m| m.clamp(1, MAX_DOUBLE_BUFFER_BYTES / (1024 * 1024)))
        .unwrap_or(DEFAULT_DOUBLE_BUFFER_BYTES / (1024 * 1024));
    let bytes = mb * 1024 * 1024;
    let slot = (bytes / 2 / DIRECT_ALIGN).max(1) * DIRECT_ALIGN;
    slot * 2
}

/// 4 KiB-aligned owned byte buffer suitable for Linux `O_DIRECT` I/O.
///
/// Marks allocations `MADV_NOHUGEPAGE` on Linux (preventing transparent huge page promotion on
/// GB10 UMA) and releases backing pages with `MADV_DONTNEED` on drop.
pub struct AlignedBuffer {
    ptr: *mut u8,
    len: usize,
}

// Safety: `AlignedBuffer` exclusively owns its heap allocation and exposes no aliased pointers.
unsafe impl Send for AlignedBuffer {}
unsafe impl Sync for AlignedBuffer {}

impl AlignedBuffer {
    pub fn new(len: usize) -> Result<Self> {
        let aligned_len = len.max(DIRECT_ALIGN).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
        let mut ptr: *mut libc::c_void = std::ptr::null_mut();
        let rc = unsafe { libc::posix_memalign(&mut ptr, DIRECT_ALIGN, aligned_len) };
        if rc != 0 || ptr.is_null() {
            return Err(EngineError::Io {
                path: "<aligned_alloc>".to_owned(),
                reason: format!("posix_memalign({DIRECT_ALIGN}, {aligned_len}) failed: rc={rc}"),
            });
        }
        #[cfg(target_os = "linux")]
        unsafe {
            libc::madvise(ptr, aligned_len, libc::MADV_NOHUGEPAGE);
        }
        Ok(Self {
            ptr: ptr.cast::<u8>(),
            len: aligned_len,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

/// Shrinks `[addr, addr + len)` strictly inward to OS page boundaries (`page_size` must be a
/// non-zero power of two), returning `Some((start, aligned_len))` only when at least one full
/// OS page lies strictly inside the caller's allocation. Prevents `MADV_DONTNEED` from rounding up
/// past `addr + len` onto adjacent memory on 64 KiB-page kernels.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn inner_page_aligned_range(addr: usize, len: usize, page_size: usize) -> Option<(usize, usize)> {
    if len == 0 || page_size == 0 || !page_size.is_power_of_two() {
        return None;
    }
    let end_raw = addr.checked_add(len)?;
    let mask = page_size - 1;
    let start = addr.checked_add(mask)? & !mask;
    let end = end_raw & !mask;
    (end > start).then_some((start, end - start))
}

#[cfg(target_os = "linux")]
fn os_page_size() -> Option<usize> {
    use std::sync::OnceLock;
    static PAGE_SIZE: OnceLock<Option<usize>> = OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if ps <= 0 {
            None
        } else {
            let ps = ps as usize;
            ps.is_power_of_two().then_some(ps)
        }
    })
}

#[cfg(target_os = "linux")]
unsafe fn madvise_dontneed_inward(ptr: *mut libc::c_void, len: usize) {
    if ptr.is_null() {
        return;
    }
    if let Some(ps) = os_page_size() {
        if let Some((start, aligned_len)) = inner_page_aligned_range(ptr as usize, len, ps) {
            let _ = libc::madvise(start as *mut libc::c_void, aligned_len, libc::MADV_DONTNEED);
        }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            #[cfg(target_os = "linux")]
            unsafe {
                madvise_dontneed_inward(self.ptr.cast::<libc::c_void>(), self.len);
            }
            unsafe {
                libc::free(self.ptr.cast::<libc::c_void>());
            }
        }
    }
}

/// Direct / cache-dropping file reader for GB10 unified memory (prevents page-cache & swap thrash).
pub struct DirectReadFile {
    path: PathBuf,
    fd: libc::c_int,
    direct: bool,
    strict_direct: bool,
    file_size: u64,
}

impl DirectReadFile {
    /// Opens `path` read-only. When `prefer_direct` is true, opens with `O_DIRECT` on Linux; if
    /// `strict_direct` is false and the filesystem rejects `O_DIRECT` (`EINVAL`/`EOPNOTSUPP`, e.g.
    /// tmpfs or overlayfs), falls back cleanly to buffered `pread` with `POSIX_FADV_RANDOM` +
    /// `POSIX_FADV_DONTNEED`.
    pub fn open(path: &Path, prefer_direct: bool, strict_direct: bool) -> Result<Self> {
        let c_path = CString::new(path.as_os_str().as_bytes()).map_err(|e| EngineError::Io {
            path: path.display().to_string(),
            reason: format!("invalid NUL in path: {e}"),
        })?;

        let (fd, direct) = open_fd_platform(&c_path, path, prefer_direct, strict_direct)?;

        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd, &mut st) } != 0 {
            let err = std::io::Error::last_os_error();
            unsafe { libc::close(fd) };
            return Err(EngineError::Io {
                path: path.display().to_string(),
                reason: format!("fstat failed: {err}"),
            });
        }
        let file_size = u64::try_from(st.st_size).unwrap_or(0);

        // Disable OS speculative readahead so TP-sharded reads never drag the peer rank's bytes
        // into unified RAM.
        #[cfg(target_os = "linux")]
        if !direct {
            unsafe {
                libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_RANDOM);
            }
        }

        Ok(Self {
            path: path.to_path_buf(),
            fd,
            direct,
            strict_direct,
            file_size,
        })
    }

    pub fn is_direct(&self) -> bool {
        self.direct
    }

    pub fn strict_direct(&self) -> bool {
        self.strict_direct
    }

    pub fn file_size(&self) -> u64 {
        self.file_size
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Reads one 4 KiB-aligned window starting at `aligned_off` into `dst[dst_off..]` (where
    /// `dst_off` is 4 KiB-aligned) and returns the number of valid bytes read (stopping cleanly at
    /// EOF). Uses `O_DIRECT` when enabled, with automatic buffered + `POSIX_FADV_DONTNEED`
    /// fallback if `!strict_direct` and the filesystem rejects an unaligned EOF tail with `EINVAL`.
    pub fn read_aligned_window_at(
        &self,
        aligned_off: u64,
        dst: &mut AlignedBuffer,
        dst_off: usize,
        want_len: usize,
    ) -> Result<usize> {
        if want_len == 0 {
            return Ok(0);
        }
        if aligned_off % (DIRECT_ALIGN as u64) != 0 || dst_off % DIRECT_ALIGN != 0 {
            return Err(EngineError::Io {
                path: self.path.display().to_string(),
                reason: format!(
                    "read_aligned_window_at requires {DIRECT_ALIGN}-aligned offsets (file={aligned_off}, buf={dst_off})"
                ),
            });
        }
        let aligned_len = want_len.div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
        if dst_off.saturating_add(aligned_len) > dst.len() {
            return Err(EngineError::Capacity(format!(
                "read_aligned_window_at [{dst_off}..+{aligned_len}) exceeds buffer len {}",
                dst.len()
            )));
        }
        if aligned_off >= self.file_size {
            return Ok(0);
        }
        if !self.direct {
            let avail = self
                .file_size
                .saturating_sub(aligned_off)
                .min(aligned_len as u64) as usize;
            self.pread_buffered_exact(
                aligned_off,
                &mut dst.as_mut_slice()[dst_off..dst_off + avail],
            )?;
            return Ok(avail);
        }
        let ptr = unsafe { dst.as_mut_ptr().add(dst_off) };
        self.pread_once_loop(aligned_off, ptr, aligned_len)
    }

    /// Reads exact byte range `[offset, offset + dst.len())` into `dst` using `bounce` for
    /// `O_DIRECT` alignment without populating the kernel page cache.
    pub fn read_exact_at(
        &self,
        offset: u64,
        dst: &mut [u8],
        bounce: &mut AlignedBuffer,
    ) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let end_off = offset
            .checked_add(dst.len() as u64)
            .ok_or_else(|| EngineError::Io {
                path: self.path.display().to_string(),
                reason: "read offset overflow".to_owned(),
            })?;
        if end_off > self.file_size {
            return Err(EngineError::Io {
                path: self.path.display().to_string(),
                reason: format!(
                    "read range [{offset}, {end_off}) exceeds file size {}",
                    self.file_size
                ),
            });
        }

        if !self.direct {
            return self.pread_buffered_exact(offset, dst);
        }

        let align = DIRECT_ALIGN as u64;
        let max_chunk = (bounce.len() / DIRECT_ALIGN) * DIRECT_ALIGN;
        debug_assert!(max_chunk >= DIRECT_ALIGN);

        let mut remaining_dst = dst;
        let mut cur_off = offset;
        while !remaining_dst.is_empty() {
            let aligned_off = cur_off & !(align - 1);
            let head_skip = (cur_off - aligned_off) as usize;
            let want_end = cur_off + remaining_dst.len() as u64;
            let aligned_want = ((want_end - aligned_off) as usize)
                .div_ceil(DIRECT_ALIGN)
                * DIRECT_ALIGN;
            let to_read = aligned_want.min(max_chunk);

            let got = self.pread_once_loop(aligned_off, bounce.as_mut_ptr(), to_read)?;
            let avail = got.saturating_sub(head_skip);
            let copy_len = avail.min(remaining_dst.len());
            if copy_len == 0 {
                return Err(EngineError::Io {
                    path: self.path.display().to_string(),
                    reason: format!("unexpected EOF reading O_DIRECT at offset {cur_off}"),
                });
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bounce.as_ptr().add(head_skip),
                    remaining_dst.as_mut_ptr(),
                    copy_len,
                );
            }
            cur_off += copy_len as u64;
            remaining_dst = &mut remaining_dst[copy_len..];
        }
        Ok(())
    }

    /// Reads byte range `[offset, offset + len)` directly into `bounce` in a single aligned
    /// `O_DIRECT` (or buffered) read sequence, returning the exact `&[u8]` subslice without an
    /// intermediate heap copy. Caller must ensure `len + 2 * DIRECT_ALIGN <= bounce.len()`.
    pub fn read_into_bounce<'b>(
        &self,
        offset: u64,
        len: usize,
        bounce: &'b mut AlignedBuffer,
    ) -> Result<&'b [u8]> {
        if len == 0 {
            return Ok(&bounce.as_slice()[..0]);
        }
        let end_off = offset
            .checked_add(len as u64)
            .ok_or_else(|| EngineError::Io {
                path: self.path.display().to_string(),
                reason: "read offset overflow".to_owned(),
            })?;
        if end_off > self.file_size {
            return Err(EngineError::Io {
                path: self.path.display().to_string(),
                reason: format!(
                    "read range [{offset}, {end_off}) exceeds file size {}",
                    self.file_size
                ),
            });
        }
        if !self.direct {
            if len > bounce.len() {
                return Err(EngineError::Capacity(format!(
                    "read_into_bounce len {len} exceeds bounce capacity {}",
                    bounce.len()
                )));
            }
            self.pread_buffered_exact(offset, &mut bounce.as_mut_slice()[..len])?;
            return Ok(&bounce.as_slice()[..len]);
        }

        let align = DIRECT_ALIGN as u64;
        let aligned_off = offset & !(align - 1);
        let head_skip = (offset - aligned_off) as usize;
        let aligned_len = (head_skip + len).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
        if aligned_len > bounce.len() {
            return Err(EngineError::Capacity(format!(
                "read_into_bounce aligned len {aligned_len} exceeds bounce capacity {}",
                bounce.len()
            )));
        }

        let got = self.pread_once_loop(aligned_off, bounce.as_mut_ptr(), aligned_len)?;
        if got < head_skip + len {
            return Err(EngineError::Io {
                path: self.path.display().to_string(),
                reason: format!(
                    "unexpected EOF reading O_DIRECT at offset {offset} (got {got}, need {})",
                    head_skip + len
                ),
            });
        }
        Ok(&bounce.as_slice()[head_skip..head_skip + len])
    }

    fn pread_buffered_exact(&self, mut offset: u64, mut dst: &mut [u8]) -> Result<()> {
        let evict_incremental = dst.len() >= BUFFERED_INCREMENTAL_EVICT_THRESHOLD;
        while !dst.is_empty() {
            let want = dst.len().min(BUFFERED_EVICT_CHUNK_BYTES);
            let chunk_start = offset;
            let mut chunk_done = 0usize;
            while chunk_done < want {
                let rc = unsafe {
                    libc::pread(
                        self.fd,
                        dst.as_mut_ptr().add(chunk_done).cast::<libc::c_void>(),
                        want - chunk_done,
                        offset as libc::off_t,
                    )
                };
                if rc < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.raw_os_error() == Some(libc::EINTR) {
                        continue;
                    }
                    return Err(EngineError::Io {
                        path: self.path.display().to_string(),
                        reason: format!("pread at {offset} failed: {err}"),
                    });
                }
                if rc == 0 {
                    return Err(EngineError::Io {
                        path: self.path.display().to_string(),
                        reason: format!("unexpected EOF at offset {offset}"),
                    });
                }
                let n = rc as usize;
                offset += n as u64;
                chunk_done += n;
            }
            if evict_incremental {
                self.advise_dontneed_range(chunk_start, chunk_done as u64);
            }
            dst = &mut dst[chunk_done..];
        }
        Ok(())
    }

    fn pread_buffered_fallback_range(
        &self,
        offset: u64,
        dst: *mut u8,
        max_len: usize,
    ) -> Result<usize> {
        let want_bytes = self
            .file_size
            .saturating_sub(offset)
            .min(max_len as u64) as usize;
        if want_bytes == 0 {
            return Ok(0);
        }
        let fallback = Self::open(&self.path, false, false)?;
        let out_slice = unsafe { std::slice::from_raw_parts_mut(dst, want_bytes) };
        fallback.pread_buffered_exact(offset, out_slice)?;
        Ok(want_bytes)
    }

    fn pread_once_loop(&self, mut offset: u64, dst: *mut u8, len: usize) -> Result<usize> {
        let mut total = 0usize;
        while total < len {
            let rc = unsafe {
                libc::pread(
                    self.fd,
                    dst.add(total).cast::<libc::c_void>(),
                    len - total,
                    offset as libc::off_t,
                )
            };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                // Automatic safe fallback when `!strict_direct` and an `O_DIRECT` filesystem
                // rejects an unaligned EOF tail or read alignment with `EINVAL`/`EOPNOTSUPP`.
                if !self.strict_direct
                    && matches!(
                        err.raw_os_error(),
                        Some(libc::EINVAL) | Some(libc::EOPNOTSUPP)
                    )
                {
                    let tail = self.pread_buffered_fallback_range(
                        offset,
                        unsafe { dst.add(total) },
                        len - total,
                    )?;
                    total += tail;
                    break;
                }
                return Err(EngineError::Io {
                    path: self.path.display().to_string(),
                    reason: format!("O_DIRECT pread at {offset} (len {}) failed: {err}", len - total),
                });
            }
            if rc == 0 {
                break;
            }
            let n = rc as usize;
            total += n;
            offset += n as u64;
            // On EOF of a file whose size is not 4 KiB-aligned, O_DIRECT returns the trailing
            // partial block cleanly; stop rather than issuing an unaligned retry.
            if offset >= self.file_size {
                break;
            }
        }
        Ok(total)
    }

    /// Asks the OS to evict cached pages for `[offset, offset + len)` (`POSIX_FADV_DONTNEED`).
    pub fn advise_dontneed_range(&self, offset: u64, len: u64) {
        #[cfg(target_os = "linux")]
        if len > 0 {
            let align = DIRECT_ALIGN as u64;
            let aligned_off = offset & !(align - 1);
            let end = offset.saturating_add(len);
            let aligned_len = end.saturating_sub(aligned_off).div_ceil(align) * align;
            unsafe {
                libc::posix_fadvise(
                    self.fd,
                    aligned_off as libc::off_t,
                    aligned_len as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (offset, len);
        }
    }

    /// Asks the OS to evict cached pages for this file descriptor (`POSIX_FADV_DONTNEED`).
    pub fn drop_page_cache(&self) {
        #[cfg(target_os = "linux")]
        unsafe {
            libc::posix_fadvise(self.fd, 0, 0, libc::POSIX_FADV_DONTNEED);
        }
    }
}

impl Drop for DirectReadFile {
    fn drop(&mut self) {
        if self.fd >= 0 {
            self.drop_page_cache();
            unsafe {
                libc::close(self.fd);
            }
        }
    }
}

/// Double-buffered `O_DIRECT` streaming reader (`2 × 64 MiB = 128 MiB` default total budget).
///
/// Overlaps NVMe `O_DIRECT` DMA into slot `k + 1` with CPU copy / scatter / TMA strip transpose on
/// slot `k` using a lock-free-ownership 2-slot ping-pong ring (flat 1P/1C `Mutex` + `Condvar`, no
/// CV tree). Both staging buffers are 4 KiB-aligned, marked `MADV_NOHUGEPAGE`, and reclaimed via
/// `MADV_DONTNEED` on drop so multi-GiB safetensors loads incur zero page-cache bloat on GB10 UMA.
pub struct DoubleBufferedDirectReader {
    slots: Vec<AlignedBuffer>,
    slot_bytes: usize,
    chunks_streamed: u64,
}

impl DoubleBufferedDirectReader {
    /// Allocates two 4 KiB-aligned ping-pong slots splitting `total_budget_bytes` evenly
    /// (minimum `2 × DIRECT_ALIGN`).
    pub fn new(total_budget_bytes: usize) -> Result<Self> {
        let half = (total_budget_bytes / 2).max(DIRECT_ALIGN);
        let slot_bytes = (half / DIRECT_ALIGN) * DIRECT_ALIGN;
        let slots = vec![AlignedBuffer::new(slot_bytes)?, AlignedBuffer::new(slot_bytes)?];
        Ok(Self {
            slots,
            slot_bytes,
            chunks_streamed: 0,
        })
    }

    /// Allocates the default 128 MiB (`2 × 64 MiB`) double-buffered `O_DIRECT` reader.
    pub fn default_128mb() -> Result<Self> {
        Self::new(DEFAULT_DOUBLE_BUFFER_BYTES)
    }

    /// Allocates a double-buffered reader sized from `DSV4_LOADER_DIRECT_BUF_MB` (default 128 MiB).
    pub fn from_env() -> Result<Self> {
        Self::new(env_double_buffer_bytes())
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn total_bytes(&self) -> usize {
        self.slot_bytes * 2
    }

    pub fn chunks_streamed(&self) -> u64 {
        self.chunks_streamed
    }

    fn ensure_slots(&mut self) -> Result<()> {
        while self.slots.len() < 2 {
            self.slots.push(AlignedBuffer::new(self.slot_bytes)?);
        }
        Ok(())
    }

    /// Streams `[offset, offset + len)` from `file`, invoking `on_chunk(rel_offset, bytes)` in
    /// exact sequential order. Single-chunk ranges execute synchronously without spawning a thread;
    /// multi-chunk ranges overlap producer `O_DIRECT` reads with `on_chunk` across the two slots.
    pub fn stream_range<F>(
        &mut self,
        file: &DirectReadFile,
        offset: u64,
        len: usize,
        mut on_chunk: F,
    ) -> Result<()>
    where
        F: FnMut(usize, &[u8]) -> Result<()>,
    {
        if len == 0 {
            return Ok(());
        }
        let end_off = offset
            .checked_add(len as u64)
            .ok_or_else(|| EngineError::Io {
                path: file.path().display().to_string(),
                reason: "double-buffered read offset overflow".to_owned(),
            })?;
        if end_off > file.file_size() {
            return Err(EngineError::Io {
                path: file.path().display().to_string(),
                reason: format!(
                    "read range [{offset}, {end_off}) exceeds file size {}",
                    file.file_size()
                ),
            });
        }

        self.ensure_slots()?;

        struct RangeChunk {
            aligned_off: u64,
            aligned_read_len: usize,
            rel_off: usize,
            head_skip: usize,
            payload_len: usize,
        }

        let align = DIRECT_ALIGN as u64;
        let mut chunks = Vec::new();
        let mut cur_off = offset;
        let mut rel_off = 0usize;
        let mut remaining = len;
        while remaining > 0 {
            let aligned_off = cur_off & !(align - 1);
            let head_skip = (cur_off - aligned_off) as usize;
            let max_payload = self.slot_bytes - head_skip;
            let payload_len = remaining.min(max_payload);
            let aligned_read_len = (head_skip + payload_len).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
            chunks.push(RangeChunk {
                aligned_off,
                aligned_read_len,
                rel_off,
                head_skip,
                payload_len,
            });
            cur_off += payload_len as u64;
            rel_off += payload_len;
            remaining -= payload_len;
        }

        // Single-chunk fast path: zero thread-spawn overhead.
        if chunks.len() == 1 {
            let c = &chunks[0];
            let got = file.read_aligned_window_at(
                c.aligned_off,
                &mut self.slots[0],
                0,
                c.aligned_read_len,
            )?;
            if got < c.head_skip + c.payload_len {
                return Err(EngineError::Io {
                    path: file.path().display().to_string(),
                    reason: format!(
                        "unexpected EOF reading double-buffered chunk at offset {} (got {got}, need {})",
                        c.aligned_off,
                        c.head_skip + c.payload_len
                    ),
                });
            }
            on_chunk(
                c.rel_off,
                &self.slots[0].as_slice()[c.head_skip..c.head_skip + c.payload_len],
            )?;
            self.chunks_streamed += 1;
            return Ok(());
        }

        struct FilledChunk {
            buf: AlignedBuffer,
            rel_off: usize,
            head_skip: usize,
            payload_len: usize,
        }

        struct RingState {
            empty: Vec<AlignedBuffer>,
            filled: VecDeque<FilledChunk>,
            producer_err: Option<EngineError>,
            producer_done: bool,
            consumer_aborted: bool,
        }

        struct AbortOnDrop<'a> {
            pair: &'a (Mutex<RingState>, Condvar),
        }
        impl Drop for AbortOnDrop<'_> {
            fn drop(&mut self) {
                let mut guard = self.pair.0.lock().unwrap_or_else(|p| p.into_inner());
                guard.consumer_aborted = true;
                self.pair.1.notify_all();
            }
        }
        struct ProducerDoneOnDrop<'a> {
            pair: &'a (Mutex<RingState>, Condvar),
        }
        impl Drop for ProducerDoneOnDrop<'_> {
            fn drop(&mut self) {
                let mut guard = self.pair.0.lock().unwrap_or_else(|p| p.into_inner());
                guard.producer_done = true;
                self.pair.1.notify_all();
            }
        }

        let initial_slots = std::mem::take(&mut self.slots);
        let pair = (
            Mutex::new(RingState {
                empty: initial_slots,
                filled: VecDeque::with_capacity(2),
                producer_err: None,
                producer_done: false,
                consumer_aborted: false,
            }),
            Condvar::new(),
        );

        let mut consumer_err: Option<EngineError> = None;
        let mut streamed_now = 0u64;

        std::thread::scope(|s| {
            let pair_ref = &pair;
            let chunks_ref = &chunks;
            s.spawn(move || {
                let _done_guard = ProducerDoneOnDrop { pair: pair_ref };
                for c in chunks_ref {
                    let mut buf = {
                        let mut guard = pair_ref.0.lock().unwrap_or_else(|p| p.into_inner());
                        while guard.empty.is_empty() && !guard.consumer_aborted {
                            guard = pair_ref.1.wait(guard).unwrap_or_else(|p| p.into_inner());
                        }
                        if guard.consumer_aborted {
                            return;
                        }
                        guard.empty.pop().unwrap()
                    };

                    let read_res = file
                        .read_aligned_window_at(c.aligned_off, &mut buf, 0, c.aligned_read_len)
                        .and_then(|got| {
                            if got < c.head_skip + c.payload_len {
                                Err(EngineError::Io {
                                    path: file.path().display().to_string(),
                                    reason: format!(
                                        "unexpected EOF reading double-buffered chunk at offset {} (got {got}, need {})",
                                        c.aligned_off,
                                        c.head_skip + c.payload_len
                                    ),
                                })
                            } else {
                                Ok(())
                            }
                        });

                    let mut guard = pair_ref.0.lock().unwrap_or_else(|p| p.into_inner());
                    match read_res {
                        Ok(()) => {
                            guard.filled.push_back(FilledChunk {
                                buf,
                                rel_off: c.rel_off,
                                head_skip: c.head_skip,
                                payload_len: c.payload_len,
                            });
                            pair_ref.1.notify_one();
                        }
                        Err(err) => {
                            guard.empty.push(buf);
                            guard.producer_err = Some(err);
                            guard.producer_done = true;
                            pair_ref.1.notify_one();
                            return;
                        }
                    }
                }
                let mut guard = pair_ref.0.lock().unwrap_or_else(|p| p.into_inner());
                guard.producer_done = true;
                pair_ref.1.notify_one();
            });

            let _abort_guard = AbortOnDrop { pair: pair_ref };
            loop {
                let chunk = {
                    let mut guard = pair_ref.0.lock().unwrap_or_else(|p| p.into_inner());
                    while guard.filled.is_empty() && !guard.producer_done {
                        guard = pair_ref.1.wait(guard).unwrap_or_else(|p| p.into_inner());
                    }
                    guard.filled.pop_front()
                };
                let Some(chunk) = chunk else {
                    break;
                };
                let res = on_chunk(
                    chunk.rel_off,
                    &chunk.buf.as_slice()[chunk.head_skip..chunk.head_skip + chunk.payload_len],
                );
                let mut guard = pair_ref.0.lock().unwrap_or_else(|p| p.into_inner());
                guard.empty.push(chunk.buf);
                if let Err(err) = res {
                    consumer_err = Some(err);
                    guard.consumer_aborted = true;
                    pair_ref.1.notify_one();
                    break;
                }
                streamed_now += 1;
                pair_ref.1.notify_one();
            }
        });

        let state = pair.0.into_inner().unwrap_or_else(|p| p.into_inner());
        self.slots = state.empty;
        for rem in state.filled {
            self.slots.push(rem.buf);
        }
        self.chunks_streamed += streamed_now;

        if let Some(err) = consumer_err {
            return Err(err);
        }
        if let Some(err) = state.producer_err {
            return Err(err);
        }
        Ok(())
    }

    /// Reads exact byte range `[offset, offset + dst.len())` from `file` into `dst` using
    /// double-buffered `O_DIRECT` streaming.
    pub fn read_exact_at(
        &mut self,
        file: &DirectReadFile,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<()> {
        self.stream_range(file, offset, dst.len(), |rel_off, chunk| {
            dst[rel_off..rel_off + chunk.len()].copy_from_slice(chunk);
            Ok(())
        })
    }

    /// Streams a sequence of `(file_offset, byte_len)` spans from `file`, invoking
    /// `on_span(span_idx, bytes)` in exact input order while double-buffering `O_DIRECT` reads
    /// across the two aligned slots.
    ///
    /// Consecutive forward spans separated by `<= 64 KiB` are coalesced into a single `O_DIRECT`
    /// read; larger gaps (such as skipped peer-rank rows in TP-sharded `lm_head`) remain separate
    /// reads packed into the same aligned slot so peer-rank bytes are never pulled from NVMe.
    /// Each individual span's aligned footprint must fit in `self.slot_bytes()`.
    pub fn stream_spans<F>(
        &mut self,
        file: &DirectReadFile,
        spans: &[(u64, usize)],
        mut on_span: F,
    ) -> Result<()>
    where
        F: FnMut(usize, &[u8]) -> Result<()>,
    {
        if spans.is_empty() {
            return Ok(());
        }
        self.ensure_slots()?;

        struct SpanReadOp {
            aligned_file_off: u64,
            buf_off: usize,
            aligned_read_len: usize,
            min_valid_bytes: usize,
        }
        struct SpanSlice {
            span_idx: usize,
            buf_off: usize,
            len: usize,
        }
        struct SpanBatch {
            ops: Vec<SpanReadOp>,
            slices: Vec<SpanSlice>,
        }

        let align = DIRECT_ALIGN as u64;
        let mut batches: Vec<SpanBatch> = Vec::new();
        let mut cur_ops: Vec<SpanReadOp> = Vec::new();
        let mut cur_slices: Vec<SpanSlice> = Vec::new();
        let mut buf_cursor = 0usize;
        let mut last_span_end = 0u64;

        for (span_idx, &(off, len)) in spans.iter().enumerate() {
            if len == 0 {
                cur_slices.push(SpanSlice {
                    span_idx,
                    buf_off: 0,
                    len: 0,
                });
                continue;
            }
            let end_off = off
                .checked_add(len as u64)
                .ok_or_else(|| EngineError::Io {
                    path: file.path().display().to_string(),
                    reason: format!("span {span_idx} offset overflow"),
                })?;
            if end_off > file.file_size() {
                return Err(EngineError::Io {
                    path: file.path().display().to_string(),
                    reason: format!(
                        "span {span_idx} range [{off}, {end_off}) exceeds file size {}",
                        file.file_size()
                    ),
                });
            }

            let aligned_off = off & !(align - 1);
            let head_skip = (off - aligned_off) as usize;
            let aligned_len = (head_skip + len).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
            if aligned_len > self.slot_bytes {
                return Err(EngineError::Capacity(format!(
                    "span {span_idx} aligned len {aligned_len} exceeds double-buffer slot {}",
                    self.slot_bytes
                )));
            }

            // Coalesce forward spans with small gaps into the current read op if still in slot.
            let mut coalesced = false;
            if let Some(last_op) = cur_ops.last_mut() {
                if off >= last_span_end && (off - last_span_end) <= SPAN_COALESCE_GAP_BYTES {
                    let new_end_aligned = end_off.div_ceil(align) * align;
                    let new_aligned_len = (new_end_aligned - last_op.aligned_file_off) as usize;
                    if last_op.buf_off + new_aligned_len <= self.slot_bytes {
                        last_op.aligned_read_len = new_aligned_len;
                        last_op.min_valid_bytes = (end_off - last_op.aligned_file_off) as usize;
                        buf_cursor = last_op.buf_off + new_aligned_len;
                        let slice_buf_off =
                            last_op.buf_off + (off - last_op.aligned_file_off) as usize;
                        cur_slices.push(SpanSlice {
                            span_idx,
                            buf_off: slice_buf_off,
                            len,
                        });
                        last_span_end = end_off;
                        coalesced = true;
                    }
                }
            }
            if coalesced {
                continue;
            }

            if buf_cursor + aligned_len > self.slot_bytes && !cur_slices.is_empty() {
                batches.push(SpanBatch {
                    ops: std::mem::take(&mut cur_ops),
                    slices: std::mem::take(&mut cur_slices),
                });
                buf_cursor = 0;
            }

            cur_ops.push(SpanReadOp {
                aligned_file_off: aligned_off,
                buf_off: buf_cursor,
                aligned_read_len: aligned_len,
                min_valid_bytes: head_skip + len,
            });
            cur_slices.push(SpanSlice {
                span_idx,
                buf_off: buf_cursor + head_skip,
                len,
            });
            buf_cursor += aligned_len;
            last_span_end = end_off;
        }
        if !cur_slices.is_empty() {
            batches.push(SpanBatch {
                ops: cur_ops,
                slices: cur_slices,
            });
        }

        let exec_batch_reads = |batch: &SpanBatch, buf: &mut AlignedBuffer| -> Result<()> {
            for op in &batch.ops {
                let got = file.read_aligned_window_at(
                    op.aligned_file_off,
                    buf,
                    op.buf_off,
                    op.aligned_read_len,
                )?;
                if got < op.min_valid_bytes {
                    return Err(EngineError::Io {
                        path: file.path().display().to_string(),
                        reason: format!(
                            "unexpected EOF reading span op at offset {} (got {got}, need {})",
                            op.aligned_file_off, op.min_valid_bytes
                        ),
                    });
                }
            }
            Ok(())
        };

        // Single-batch fast path: zero thread-spawn overhead.
        if batches.len() == 1 {
            let batch = &batches[0];
            exec_batch_reads(batch, &mut self.slots[0])?;
            let raw = self.slots[0].as_slice();
            for sl in &batch.slices {
                on_span(sl.span_idx, &raw[sl.buf_off..sl.buf_off + sl.len])?;
            }
            self.chunks_streamed += 1;
            return Ok(());
        }

        struct FilledBatch {
            buf: AlignedBuffer,
            batch_idx: usize,
        }
        struct RingState {
            empty: Vec<AlignedBuffer>,
            filled: VecDeque<FilledBatch>,
            producer_err: Option<EngineError>,
            producer_done: bool,
            consumer_aborted: bool,
        }
        struct AbortOnDrop<'a> {
            pair: &'a (Mutex<RingState>, Condvar),
        }
        impl Drop for AbortOnDrop<'_> {
            fn drop(&mut self) {
                let mut guard = self.pair.0.lock().unwrap_or_else(|p| p.into_inner());
                guard.consumer_aborted = true;
                self.pair.1.notify_all();
            }
        }
        struct ProducerDoneOnDrop<'a> {
            pair: &'a (Mutex<RingState>, Condvar),
        }
        impl Drop for ProducerDoneOnDrop<'_> {
            fn drop(&mut self) {
                let mut guard = self.pair.0.lock().unwrap_or_else(|p| p.into_inner());
                guard.producer_done = true;
                self.pair.1.notify_all();
            }
        }

        let initial_slots = std::mem::take(&mut self.slots);
        let pair = (
            Mutex::new(RingState {
                empty: initial_slots,
                filled: VecDeque::with_capacity(2),
                producer_err: None,
                producer_done: false,
                consumer_aborted: false,
            }),
            Condvar::new(),
        );

        let mut consumer_err: Option<EngineError> = None;
        let mut streamed_now = 0u64;

        std::thread::scope(|s| {
            let pair_ref = &pair;
            let batches_ref = &batches;
            s.spawn(move || {
                let _done_guard = ProducerDoneOnDrop { pair: pair_ref };
                for (batch_idx, batch) in batches_ref.iter().enumerate() {
                    let mut buf = {
                        let mut guard = pair_ref.0.lock().unwrap_or_else(|p| p.into_inner());
                        while guard.empty.is_empty() && !guard.consumer_aborted {
                            guard = pair_ref.1.wait(guard).unwrap_or_else(|p| p.into_inner());
                        }
                        if guard.consumer_aborted {
                            return;
                        }
                        guard.empty.pop().unwrap()
                    };

                    let read_res = exec_batch_reads(batch, &mut buf);
                    let mut guard = pair_ref.0.lock().unwrap_or_else(|p| p.into_inner());
                    match read_res {
                        Ok(()) => {
                            guard.filled.push_back(FilledBatch { buf, batch_idx });
                            pair_ref.1.notify_one();
                        }
                        Err(err) => {
                            guard.empty.push(buf);
                            guard.producer_err = Some(err);
                            guard.producer_done = true;
                            pair_ref.1.notify_one();
                            return;
                        }
                    }
                }
                let mut guard = pair_ref.0.lock().unwrap_or_else(|p| p.into_inner());
                guard.producer_done = true;
                pair_ref.1.notify_one();
            });

            let _abort_guard = AbortOnDrop { pair: pair_ref };
            loop {
                let item = {
                    let mut guard = pair_ref.0.lock().unwrap_or_else(|p| p.into_inner());
                    while guard.filled.is_empty() && !guard.producer_done {
                        guard = pair_ref.1.wait(guard).unwrap_or_else(|p| p.into_inner());
                    }
                    guard.filled.pop_front()
                };
                let Some(item) = item else {
                    break;
                };
                let raw = item.buf.as_slice();
                let mut res = Ok(());
                for sl in &batches_ref[item.batch_idx].slices {
                    if let Err(err) = on_span(sl.span_idx, &raw[sl.buf_off..sl.buf_off + sl.len]) {
                        res = Err(err);
                        break;
                    }
                }
                let mut guard = pair_ref.0.lock().unwrap_or_else(|p| p.into_inner());
                guard.empty.push(item.buf);
                if let Err(err) = res {
                    consumer_err = Some(err);
                    guard.consumer_aborted = true;
                    pair_ref.1.notify_one();
                    break;
                }
                streamed_now += 1;
                pair_ref.1.notify_one();
            }
        });

        let state = pair.0.into_inner().unwrap_or_else(|p| p.into_inner());
        self.slots = state.empty;
        for rem in state.filled {
            self.slots.push(rem.buf);
        }
        self.chunks_streamed += streamed_now;

        if let Some(err) = consumer_err {
            return Err(err);
        }
        if let Some(err) = state.producer_err {
            return Err(err);
        }
        Ok(())
    }
}

/// Advises the kernel to reclaim physical pages backing a page-aligned region (`MADV_DONTNEED`).
/// Safe no-op on non-page-aligned or empty slices; used to release temporary staging memory on GB10.
pub fn advise_madv_dontneed(buf: &[u8]) {
    if buf.len() < DIRECT_ALIGN {
        return;
    }
    let addr = buf.as_ptr() as usize;
    let aligned_start = addr.div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
    let end = addr.saturating_add(buf.len());
    let aligned_end = end & !(DIRECT_ALIGN - 1);
    if aligned_end > aligned_start {
        unsafe {
            libc::madvise(
                aligned_start as *mut libc::c_void,
                aligned_end - aligned_start,
                libc::MADV_DONTNEED,
            );
        }
    }
}

/// Drops kernel page cache for `path` (useful after finishing a shard during weight load).
pub fn drop_file_page_cache(path: &Path) {
    if let Ok(f) = DirectReadFile::open(path, false, false) {
        f.drop_page_cache();
    }
}

#[cfg(target_os = "linux")]
fn open_fd_platform(
    c_path: &CString,
    path: &Path,
    prefer_direct: bool,
    strict_direct: bool,
) -> Result<(libc::c_int, bool)> {
    if prefer_direct {
        let fd = unsafe {
            libc::open(
                c_path.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECT | libc::O_CLOEXEC,
            )
        };
        if fd >= 0 {
            return Ok((fd, true));
        }
        let err = std::io::Error::last_os_error();
        if strict_direct
            || !matches!(
                err.raw_os_error(),
                Some(libc::EINVAL) | Some(libc::EOPNOTSUPP)
            )
        {
            return Err(EngineError::Io {
                path: path.display().to_string(),
                reason: format!("open(O_DIRECT) failed: {err}"),
            });
        }
    }
    let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
    if fd < 0 {
        let err = std::io::Error::last_os_error();
        return Err(EngineError::Io {
            path: path.display().to_string(),
            reason: format!("open failed: {err}"),
        });
    }
    Ok((fd, false))
}

#[cfg(not(target_os = "linux"))]
fn open_fd_platform(
    c_path: &CString,
    path: &Path,
    prefer_direct: bool,
    strict_direct: bool,
) -> Result<(libc::c_int, bool)> {
    if strict_direct {
        return Err(EngineError::Io {
            path: path.display().to_string(),
            reason: "strict O_DIRECT is only supported on Linux".to_owned(),
        });
    }
    let _ = prefer_direct;
    let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
    if fd < 0 {
        let err = std::io::Error::last_os_error();
        return Err(EngineError::Io {
            path: path.display().to_string(),
            reason: format!("open failed: {err}"),
        });
    }
    Ok((fd, false))
}

#[cfg(test)]
mod madvise_tests {
    use super::inner_page_aligned_range;

    #[test]
    fn io_direct_inner_page_aligned_range_safe_for_4k_and_64k_pages() {
        assert_eq!(inner_page_aligned_range(0x1000, 4096, 4096), Some((0x1000, 4096)));
        assert_eq!(inner_page_aligned_range(0x1200, 8192, 4096), Some((0x2000, 4096)));
        assert_eq!(inner_page_aligned_range(0x1_0000, 4096, 65_536), None);
        assert_eq!(inner_page_aligned_range(0x1_0000, 8192, 65_536), None);
        assert_eq!(
            inner_page_aligned_range(0x1_1000, 131_072, 65_536),
            Some((0x2_0000, 65_536))
        );
        assert_eq!(inner_page_aligned_range(0x1_0000, 65_536, 0), None);
        assert_eq!(inner_page_aligned_range(0x1_0000, 65_536, 12_288), None);
        assert_eq!(inner_page_aligned_range(usize::MAX - 8, 4096, 4096), None);
    }
}
