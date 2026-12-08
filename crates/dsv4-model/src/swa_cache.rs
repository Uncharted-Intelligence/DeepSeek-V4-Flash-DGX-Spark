// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Bounded, recycled, async-stream SWA prefix page cache.
//!
//! Stores per-page SWA KV snapshots inside a single contiguous preallocated device slab
//! bounded strictly by `DSV4_SWA_PAGE_CACHE_MB` (default `256 MiB`), allocated once at boot
//! before `mem_info()` KV sizing:
//! - **Zero post-boot host RSS growth / zero swap**: fixed slot pool recycled on LRU eviction,
//!   zero pageable `Vec<u8>` allocations or glibc fragmentation.
//! - **Zero decode-hot-path GPU sync stalls**: captures run via `memcpy_d2d_async` on a dedicated
//!   non-blocking `swa_copy_stream`, never calling `main_stream.sync()`.
//! - **Race-free GPU event DAG**:
//!   1. *RAW (capture after forward)*: `main_stream.record(ready) -> copy_stream.wait(ready)`
//!      before copying `ring_page -> slab_slot`, then `copy_stream.record(slot.done)`.
//!   2. *WAR/WAW (slab slot reuse after prior restore)*: the same `main_stream -> ready -> copy_stream`
//!      fence guarantees all prior restores on `main_stream` have completed before `copy_stream`
//!      overwrites any recycled slot; FIFO `copy_stream` orders consecutive writes to the same slot.
//!   3. *RAW (restore after capture)*: `restore_pages` issues GPU-only `main_stream.wait(slot.done)`
//!      once before `memcpy_d2d_async(slab_slot -> ring_page)`.
//!   4. *WAR (ring overwrite after capture)*: `ring_page_pending_read[rp]` tracks the latest slab slot
//!      reading `rp` on `copy_stream`. Before `main_stream` overwrites `rp` (restore, forward, or
//!      draft `swa_slot_mapping`, including immediate `swa_ring_slot` reuse after `Finished`),
//!      `wait_before_ring_write(rp)` issues GPU-only `main_stream.wait(slot.done)`. If a slot is
//!      recycled while `ring_page_pending_read[rp]` still points to it, `slot.done` moves strictly
//!      forward on FIFO `copy_stream`, remaining conservatively sound and deadlock-free (all
//!      dependencies flow `main(t_cap) -> copy(t_cap) -> main(t_use)` with `t_cap < t_use`).

use crate::tp::SwaPageCapture;
use dsv4_core::{EngineError, Result};
use std::collections::HashMap;

/// Environment variable overriding the per-rank SWA prefix page cache byte budget in MiB.
/// Set to `0` to disable SWA page caching cleanly (zero slab allocation).
pub const SWA_PAGE_CACHE_ENV_VAR: &str = "DSV4_SWA_PAGE_CACHE_MB";

/// Default per-rank SWA prefix page cache budget (`256 MiB`).
pub const DEFAULT_SWA_PAGE_CACHE_MB: usize = 256;

/// Given radix-matched consecutive full blocks `[(phys_blk, block_hash, cached_tokens_end), ...]`,
/// return the longest prefix boundary `cached_tokens_end` whose full `min(sliding_window, cached_tokens)`
/// SWA tail pages (`b - 128 .. b`) are ALL present in `has_page(phys_blk, block_hash)`.
pub fn verify_swa_page_chain<F>(
    matched_blocks: &[(u32, u64, usize)],
    sliding_window: usize,
    block_size: usize,
    mut has_page: F,
) -> usize
where
    F: FnMut(u32, u64) -> bool,
{
    if matched_blocks.is_empty() {
        return 0;
    }
    let bs = block_size.max(1);
    let max_need_pages = sliding_window.div_ceil(bs).max(1);
    for idx in (0..matched_blocks.len()).rev() {
        let need_pages = max_need_pages.min(idx + 1);
        let start = idx + 1 - need_pages;
        if matched_blocks[start..=idx]
            .iter()
            .all(|&(phys, hash, _)| has_page(phys, hash))
        {
            return matched_blocks[idx].2;
        }
    }
    0
}

/// Parse an optional `DSV4_SWA_PAGE_CACHE_MB` string into MiB (default `256`, `0` disables).
pub fn parse_swa_page_cache_mb_str(raw: Option<&str>) -> usize {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => DEFAULT_SWA_PAGE_CACHE_MB,
        Some(val) => match val.parse::<usize>() {
            Ok(mb) => mb,
            Err(_) => {
                tracing::warn!(
                    env = SWA_PAGE_CACHE_ENV_VAR,
                    value = val,
                    default_mb = DEFAULT_SWA_PAGE_CACHE_MB,
                    "invalid SWA page cache budget env value; falling back to default"
                );
                DEFAULT_SWA_PAGE_CACHE_MB
            }
        },
    }
}

/// Read `DSV4_SWA_PAGE_CACHE_MB` from the process environment.
pub fn parse_swa_page_cache_mb_env() -> usize {
    parse_swa_page_cache_mb_str(std::env::var(SWA_PAGE_CACHE_ENV_VAR).ok().as_deref())
}

/// Compute `(capacity_pages, slab_bytes)` strictly bounded by `budget_mb * 1 MiB`.
pub fn compute_swa_page_cache_capacity(
    budget_mb: usize,
    num_swa_caches: usize,
    page_stride_bytes: usize,
) -> (usize, usize) {
    let bytes_per_page = num_swa_caches.saturating_mul(page_stride_bytes);
    if budget_mb == 0 || bytes_per_page == 0 {
        return (0, 0);
    }
    let budget_bytes = budget_mb.saturating_mul(1024 * 1024);
    let cap_pages = budget_bytes / bytes_per_page;
    let slab_bytes = cap_pages.saturating_mul(bytes_per_page);
    (cap_pages, slab_bytes)
}

/// Telemetry snapshot for `SwaPageCache` (unit tests and diagnostics).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SwaPageCacheStats {
    pub capacity_pages: usize,
    pub live_pages: usize,
    pub peak_live_pages: usize,
    pub captures_issued: u64,
    pub capture_dedup_hits: u64,
    pub slot_evictions: u64,
    pub restores_issued: u64,
    pub raw_wait_events: u64,
    pub war_wait_events: u64,
}

/// Low-level async GPU stream/event operations used by `SwaPageCache`.
/// Notice there is intentionally NO `main_stream.sync()` method: all synchronization is GPU-side.
pub trait SwaCopyOps<E: Copy> {
    /// Record `main_stream` readiness and make `copy_stream` wait on it before capturing pages.
    fn fence_copy_after_main(&mut self) -> Result<()>;

    /// Queue async D2D copy of all SWA layers from `ring_page` -> `slab_slot` on `copy_stream`.
    fn copy_ring_to_slab_async(&mut self, ring_page: usize, slab_slot: usize) -> Result<()>;

    /// Record `done_event` on `copy_stream` after copying into `slab_slot`.
    fn record_slot_done_on_copy(&mut self, done_event: E) -> Result<()>;

    /// Issue GPU-only `main_stream.wait_event(done_event)` (zero host CPU synchronization).
    fn wait_main_on_slot_done(&mut self, done_event: E) -> Result<()>;

    /// Queue async D2D copy of all SWA layers from `slab_slot` -> `ring_page` on `main_stream`.
    fn copy_slab_to_ring_async(&mut self, slab_slot: usize, ring_page: usize) -> Result<()>;
}

struct SwaCacheSlot<E: Copy> {
    done_event: E,
    capture_pending: bool,
}

/// Fixed-capacity recycled slab + deterministic sequential LRU + async hazard tracker.
pub struct SwaPageCache<E: Copy> {
    slots: Vec<SwaCacheSlot<E>>,
    free_slots: Vec<usize>,
    key_to_slot: HashMap<(u32, u64), usize>,
    lru_order: Vec<(u32, u64)>,
    ring_page_pending_read: Vec<Option<usize>>,
    swa_ring_pages_per_seq: usize,
    captures_issued: u64,
    capture_dedup_hits: u64,
    slot_evictions: u64,
    restores_issued: u64,
    raw_wait_events: u64,
    war_wait_events: u64,
    peak_live_pages: usize,
}

impl<E: Copy> SwaPageCache<E> {
    /// Construct a fixed-capacity cache backed by `slot_events.len()` preallocated slab slots.
    pub fn new(
        slot_events: Vec<E>,
        total_ring_pages: usize,
        swa_ring_pages_per_seq: usize,
    ) -> Self {
        let cap_pages = slot_events.len();
        let slots = slot_events
            .into_iter()
            .map(|done_event| SwaCacheSlot {
                done_event,
                capture_pending: false,
            })
            .collect();
        let free_slots = (0..cap_pages).rev().collect();
        Self {
            slots,
            free_slots,
            key_to_slot: HashMap::with_capacity(cap_pages),
            lru_order: Vec::with_capacity(cap_pages),
            ring_page_pending_read: vec![None; total_ring_pages],
            swa_ring_pages_per_seq,
            captures_issued: 0,
            capture_dedup_hits: 0,
            slot_evictions: 0,
            restores_issued: 0,
            raw_wait_events: 0,
            war_wait_events: 0,
            peak_live_pages: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn len(&self) -> usize {
        self.key_to_slot.len()
    }

    pub fn is_empty(&self) -> bool {
        self.key_to_slot.is_empty()
    }

    pub fn contains(&self, key: (u32, u64)) -> bool {
        self.key_to_slot.contains_key(&key)
    }

    pub fn slot_for_key(&self, key: (u32, u64)) -> Option<usize> {
        self.key_to_slot.get(&key).copied()
    }

    pub fn lru_keys(&self) -> &[(u32, u64)] {
        &self.lru_order
    }

    pub fn stats(&self) -> SwaPageCacheStats {
        SwaPageCacheStats {
            capacity_pages: self.slots.len(),
            live_pages: self.key_to_slot.len(),
            peak_live_pages: self.peak_live_pages,
            captures_issued: self.captures_issued,
            capture_dedup_hits: self.capture_dedup_hits,
            slot_evictions: self.slot_evictions,
            restores_issued: self.restores_issued,
            raw_wait_events: self.raw_wait_events,
            war_wait_events: self.war_wait_events,
        }
    }

    /// Drain all slot events during teardown (`Drop`) so callers can call `CudaEvent::destroy()`.
    pub fn drain_slot_events(&mut self) -> Vec<E> {
        self.key_to_slot.clear();
        self.lru_order.clear();
        self.free_slots.clear();
        self.ring_page_pending_read.fill(None);
        self.slots.drain(..).map(|s| s.done_event).collect()
    }

    fn promote_lru(&mut self, key: (u32, u64)) {
        if let Some(pos) = self.lru_order.iter().position(|&k| k == key) {
            if pos + 1 < self.lru_order.len() {
                self.lru_order.remove(pos);
                self.lru_order.push(key);
            }
        }
    }

    /// Asynchronously capture `captures` onto `copy_stream` in exact sequential input order
    /// (guaranteeing TP-rank lockstep equivalence between split and batched calls).
    pub fn capture_batch<O: SwaCopyOps<E>>(
        &mut self,
        captures: &[SwaPageCapture],
        ops: &mut O,
    ) -> Result<usize> {
        if self.slots.is_empty() || captures.is_empty() || self.swa_ring_pages_per_seq == 0 {
            return Ok(0);
        }

        let mut fenced = false;
        let mut copied = 0usize;
        for &cap in captures {
            let key = (cap.phys_block, cap.block_hash);
            if self.key_to_slot.contains_key(&key) {
                self.promote_lru(key);
                self.capture_dedup_hits += 1;
                continue;
            }

            let ring_page = cap
                .swa_ring_slot
                .saturating_mul(self.swa_ring_pages_per_seq)
                .saturating_add(cap.logical_block % self.swa_ring_pages_per_seq);
            if ring_page >= self.ring_page_pending_read.len() {
                return Err(EngineError::Capacity(format!(
                    "SWA capture ring_page {ring_page} out of bounds (total={})",
                    self.ring_page_pending_read.len()
                )));
            }

            if !fenced {
                ops.fence_copy_after_main()?;
                fenced = true;
            }

            let slot_idx = if let Some(free_slot) = self.free_slots.pop() {
                free_slot
            } else {
                let evicted_key = self.lru_order.remove(0);
                let evicted_slot = self
                    .key_to_slot
                    .remove(&evicted_key)
                    .expect("SwaPageCache LRU key must exist in key_to_slot");
                self.slot_evictions += 1;
                evicted_slot
            };

            let done_event = self.slots[slot_idx].done_event;
            if let Err(err) = ops
                .copy_ring_to_slab_async(ring_page, slot_idx)
                .and_then(|_| ops.record_slot_done_on_copy(done_event))
            {
                self.free_slots.push(slot_idx);
                return Err(err);
            }

            self.slots[slot_idx].capture_pending = true;
            self.key_to_slot.insert(key, slot_idx);
            self.lru_order.push(key);
            self.ring_page_pending_read[ring_page] = Some(slot_idx);
            self.captures_issued += 1;
            self.peak_live_pages = self.peak_live_pages.max(self.key_to_slot.len());
            copied += 1;
        }
        Ok(copied)
    }

    /// Close WAR hazard before `main_stream` overwrites `ring_page` (restore, forward, or draft).
    /// Fast path on untouched decode pages is a single `Option` check with zero GPU/CPU overhead.
    pub fn wait_before_ring_write<O: SwaCopyOps<E>>(
        &mut self,
        ring_page: usize,
        ops: &mut O,
    ) -> Result<()> {
        if let Some(slot_idx) = self.ring_page_pending_read.get(ring_page).copied().flatten() {
            let done_event = self.slots[slot_idx].done_event;
            ops.wait_main_on_slot_done(done_event)?;
            self.ring_page_pending_read[ring_page] = None;
            self.slots[slot_idx].capture_pending = false;
            self.war_wait_events += 1;
        }
        Ok(())
    }

    /// Atomically validate and restore `(key, ring_page)` entries onto `main_stream`, inserting
    /// GPU-only WAR/RAW event waits where needed and promoting restored keys in LRU.
    pub fn restore_pages<O: SwaCopyOps<E>>(
        &mut self,
        pages: &[((u32, u64), usize)],
        ops: &mut O,
    ) -> Result<()> {
        // Validate every page before mutating GPU state so partial restores cannot happen.
        for &(key, ring_page) in pages {
            if !self.key_to_slot.contains_key(&key) {
                return Err(EngineError::Capacity(format!(
                    "missing verified SWA page for cached prefix block ({}, {:#x}); refusing stale SWA read",
                    key.0, key.1
                )));
            }
            if ring_page >= self.ring_page_pending_read.len() {
                return Err(EngineError::Capacity(format!(
                    "SWA restore ring_page {ring_page} out of bounds (total={})",
                    self.ring_page_pending_read.len()
                )));
            }
        }

        for &(key, ring_page) in pages {
            self.wait_before_ring_write(ring_page, ops)?;
            let slot_idx = self.key_to_slot[&key];
            if self.slots[slot_idx].capture_pending {
                let done_event = self.slots[slot_idx].done_event;
                ops.wait_main_on_slot_done(done_event)?;
                self.slots[slot_idx].capture_pending = false;
                self.raw_wait_events += 1;
            }
            ops.copy_slab_to_ring_async(slot_idx, ring_page)?;
            self.restores_issued += 1;
            self.promote_lru(key);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swa_env_and_chain_verification() {
        assert_eq!(SWA_PAGE_CACHE_ENV_VAR, "DSV4_SWA_PAGE_CACHE_MB");
        assert_eq!(parse_swa_page_cache_mb_str(None), DEFAULT_SWA_PAGE_CACHE_MB);
        assert_eq!(parse_swa_page_cache_mb_str(Some("0")), 0);
        assert_eq!(parse_swa_page_cache_mb_str(Some("512")), 512);

        let matched = [(10u32, 0x11u64, 64usize), (11, 0x22, 128), (12, 0x33, 192)];
        assert_eq!(
            verify_swa_page_chain(&matched, 128, 64, |p, h| matches!(
                (p, h),
                (10, 0x11) | (11, 0x22)
            )),
            128
        );
        assert_eq!(
            verify_swa_page_chain(&matched, 128, 64, |p, h| (p, h) == (12, 0x33)),
            0
        );
    }
}
