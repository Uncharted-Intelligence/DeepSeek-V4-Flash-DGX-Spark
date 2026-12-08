// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Explicit byte-budgeted paged KV cache and radix prefix cache manager.
//!
//! Geometry is derived entirely from `ModelConfig` and `EngineConfig`:
//! - `block_size = SWA_PAGE_TOKENS` (64 tokens per logical page)
//! - Compressed KV + FP8 indexer K pages allocated across `cfg.kv_source_layer_ids`
//!   (V4 Flash `compress_ratio == 4` and `compress_ratio == 128` layers)
//! - Per-sequence SWA ring buffers across all layers (`sliding_window + verify_margin`)
//! - `CircularBufferSpec` for `compress_ratio > 1` layers (`capacity_states >= 8`)
//! - `cache_salt` isolation at radix root hash + deterministic leaf-first LRU eviction
//! - Exact `vllm:prefix_cache_{queries,hits}_total` Prometheus accounting

use dsv4_core::{
    EngineConfig, EngineError, MetricsRegistry, ModelConfig, Result, INDEXER_K_BYTES_PER_ROW,
    SWA_KV_BYTES_PER_TOKEN, SWA_PAGE_TOKENS,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::Ordering;

pub const MIN_CIRCULAR_BUFFER_STATES: usize = 8;
pub const MAX_SPEC_VERIFY_MARGIN: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockHash(pub u64);

/// Open-group circular buffer specification for compressed KV source layers (`compress_ratio > 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CircularBufferSpec {
    pub layer_id: usize,
    pub compress_ratio: usize,
    pub capacity_states: usize,
    pub bytes_per_state: usize,
}

impl CircularBufferSpec {
    pub fn for_layer(
        layer_id: usize,
        compress_ratio: usize,
        kv_bytes_per_token: usize,
    ) -> Result<Self> {
        if compress_ratio <= 1 {
            return Err(EngineError::Config {
                field: format!("layer_{layer_id}.compress_ratio"),
                reason: format!(
                    "CircularBufferSpec requires compress_ratio > 1, got {compress_ratio}"
                ),
            });
        }
        // Hold in-flight draft/verify open compression groups without aliasing.
        let capacity_states = MIN_CIRCULAR_BUFFER_STATES.max(compress_ratio * 4);
        let bytes_per_state = kv_bytes_per_token + 4; // latent KV + FP32 softmax gate state
        Ok(Self {
            layer_id,
            compress_ratio,
            capacity_states,
            bytes_per_state,
        })
    }

    pub const fn total_bytes_per_seq(&self) -> usize {
        self.capacity_states * self.bytes_per_state
    }
}

/// Per-sequence open-group ring cursor for a `cr > 1` compressor layer.
#[derive(Debug, Clone)]
pub struct CircularBufferState {
    pub spec: CircularBufferSpec,
    pub write_pos: usize,
    pub live_tokens: usize,
}

impl CircularBufferState {
    pub fn new(spec: CircularBufferSpec) -> Self {
        Self {
            spec,
            write_pos: 0,
            live_tokens: 0,
        }
    }

    pub fn advance(&mut self, added_tokens: usize) {
        self.live_tokens += added_tokens;
        self.write_pos = self.live_tokens % self.spec.capacity_states;
    }

    pub fn truncate(&mut self, new_len: usize) {
        self.live_tokens = new_len;
        self.write_pos = new_len % self.spec.capacity_states;
    }
}

/// Per-source-layer layout inside one physical paged KV block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvSourceLayerGeometry {
    pub layer_id: usize,
    pub compress_ratio: usize,
    pub states_per_block: usize,
    pub compressed_kv_bytes: usize,
    pub indexer_k_bytes: usize,
}

/// Exact byte-budget breakdown guaranteeing zero dynamic allocation and zero swap thrash.
#[derive(Debug, Clone)]
pub struct KvPoolGeometry {
    pub block_size: usize,
    pub max_model_len: usize,
    pub max_num_seqs: usize,
    pub kv_bytes_per_token: usize,
    pub source_layers: Vec<KvSourceLayerGeometry>,
    pub circular_specs: Vec<CircularBufferSpec>,
    pub bytes_per_block: usize,
    pub swa_ring_tokens_per_seq: usize,
    pub swa_ring_total_bytes: usize,
    pub drafter_swa_total_bytes: usize,
    pub circular_total_bytes: usize,
    pub candidate_blocks_total_bytes: usize,
    pub fixed_reserved_bytes: usize,
    pub paged_pool_bytes: usize,
    pub num_blocks: usize,
}

impl KvPoolGeometry {
    pub fn from_configs(model: &ModelConfig, engine: &EngineConfig) -> Result<Self> {
        model.validate()?;
        let block_size = SWA_PAGE_TOKENS;
        let kv_bytes_per_token = SWA_KV_BYTES_PER_TOKEN;

        let mut source_layers = Vec::with_capacity(model.kv_source_layer_ids.len());
        let mut circular_specs = Vec::new();
        let mut bytes_per_block = 0usize;

        for &layer_id in &model.kv_source_layer_ids {
            let cr = model.compress_ratio(layer_id).max(1);
            let states_per_block = block_size.div_ceil(cr);
            let compressed_kv_bytes = states_per_block * kv_bytes_per_token;
            let indexer_k_bytes = if model.is_index_source(layer_id) {
                states_per_block * INDEXER_K_BYTES_PER_ROW
            } else {
                0
            };
            bytes_per_block = bytes_per_block
                .checked_add(compressed_kv_bytes + indexer_k_bytes)
                .ok_or_else(|| EngineError::Capacity("KV bytes_per_block overflow".to_owned()))?;
            source_layers.push(KvSourceLayerGeometry {
                layer_id,
                compress_ratio: cr,
                states_per_block,
                compressed_kv_bytes,
                indexer_k_bytes,
            });
            if cr > 1 {
                circular_specs.push(CircularBufferSpec::for_layer(
                    layer_id,
                    cr,
                    kv_bytes_per_token,
                )?);
            }
        }

        // If a test model has zero kv_source_layer_ids, still budget 1 SWA page per block.
        if bytes_per_block == 0 {
            bytes_per_block = block_size * kv_bytes_per_token;
        }

        let swa_ring_tokens_per_seq =
            (model.sliding_window + MAX_SPEC_VERIFY_MARGIN).div_ceil(block_size) * block_size;
        let swa_ring_total_bytes = engine
            .max_num_seqs
            .saturating_mul(model.num_hidden_layers)
            .saturating_mul(swa_ring_tokens_per_seq)
            .saturating_mul(kv_bytes_per_token);

        let drafter_layers = model.num_nextn_predict_layers;
        let drafter_swa_total_bytes = engine
            .max_num_seqs
            .saturating_mul(drafter_layers)
            .saturating_mul(swa_ring_tokens_per_seq)
            .saturating_mul(kv_bytes_per_token);

        let circular_per_seq: usize = circular_specs.iter().map(|s| s.total_bytes_per_seq()).sum();
        let circular_total_bytes = engine.max_num_seqs.saturating_mul(circular_per_seq);

        let candidate_blocks_total_bytes = engine
            .max_num_seqs
            .saturating_mul(model.candidate_topk_blocks)
            .saturating_mul(std::mem::size_of::<i32>());

        let fixed_reserved_bytes = swa_ring_total_bytes
            .saturating_add(drafter_swa_total_bytes)
            .saturating_add(circular_total_bytes)
            .saturating_add(candidate_blocks_total_bytes);

        if engine.kv_cache_budget_bytes <= fixed_reserved_bytes {
            return Err(EngineError::Capacity(format!(
                "kv_cache_budget_bytes ({}) <= fixed SWA/circular/candidate reservation ({})",
                engine.kv_cache_budget_bytes, fixed_reserved_bytes
            )));
        }
        let paged_pool_bytes = engine.kv_cache_budget_bytes - fixed_reserved_bytes;
        let num_blocks = paged_pool_bytes / bytes_per_block;
        if num_blocks == 0 {
            return Err(EngineError::Capacity(format!(
                "paged KV pool ({paged_pool_bytes} B) cannot hold even 1 block ({bytes_per_block} B)"
            )));
        }

        Ok(Self {
            block_size,
            max_model_len: engine.max_model_len,
            max_num_seqs: engine.max_num_seqs,
            kv_bytes_per_token,
            source_layers,
            circular_specs,
            bytes_per_block,
            swa_ring_tokens_per_seq,
            swa_ring_total_bytes,
            drafter_swa_total_bytes,
            circular_total_bytes,
            candidate_blocks_total_bytes,
            fixed_reserved_bytes,
            paged_pool_bytes,
            num_blocks,
        })
    }

    pub const fn max_cached_tokens(&self) -> usize {
        self.num_blocks * self.block_size
    }

    pub const fn blocks_for_tokens(&self, num_tokens: usize) -> usize {
        num_tokens.div_ceil(self.block_size)
    }

    pub fn is_v4_c128(&self) -> bool {
        self.source_layers.iter().any(|l| l.compress_ratio == 128)
    }

    /// Startup guard against GB10 unified-RAM swap thrash.
    pub fn verify_device_headroom(&self, free_mem_bytes: usize, scratch_bytes: usize) -> Result<()> {
        let required = self
            .fixed_reserved_bytes
            .saturating_add(self.num_blocks * self.bytes_per_block)
            .saturating_add(scratch_bytes);
        if required > free_mem_bytes {
            return Err(EngineError::Capacity(format!(
                "KV + scratch allocation ({required} B) exceeds free device/unified memory ({free_mem_bytes} B); refusing to risk swap thrash"
            )));
        }
        Ok(())
    }
}

/// Deterministic 64-bit SplitMix64 mixing (Sebastiano Vigna, 2015, CC0-1.0 Public Domain)
/// used for radix prefix-block hashing (no hash randomization). Also uses FxHash constant
/// `0x517cc1b727220a95` (`rust-lang/rustc-hash`, MIT OR Apache-2.0) in `salt_root_hash`.
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

pub fn salt_root_hash(cache_salt: Option<&str>) -> BlockHash {
    let mut h = 0xD541_F1A5_4001_0001u64;
    match cache_salt {
        None => h = splitmix64(h ^ 0x00FF_00FF_00FF_00FF),
        Some(salt) => {
            h = splitmix64(h ^ (salt.len() as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            for &b in salt.as_bytes() {
                h = splitmix64(h ^ u64::from(b));
            }
        }
    }
    BlockHash(h)
}

pub fn chain_block_hash(parent: BlockHash, tokens: &[u32]) -> BlockHash {
    let mut h = splitmix64(parent.0 ^ (tokens.len() as u64));
    for &tok in tokens {
        h = splitmix64(h ^ u64::from(tok));
    }
    BlockHash(h)
}

#[derive(Debug, Clone)]
struct PhysicalBlock {
    ref_count: u32,
    hash: Option<BlockHash>,
    parent_hash: Option<BlockHash>,
    children_count: u32,
    last_used_tick: u64,
}

/// Per-sequence KV allocation state.
#[derive(Debug, Clone)]
pub struct SeqKvState {
    pub seq_id: u64,
    pub swa_ring_slot: usize,
    pub block_table: Vec<BlockId>,
    pub hashed_blocks: usize,
    pub last_block_hash: BlockHash,
    pub num_tokens: usize,
    pub cached_tokens: usize,
    pub cache_salt: Option<String>,
    pub circular_buffers: BTreeMap<usize, CircularBufferState>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCacheStats {
    pub total_blocks: usize,
    pub free_unhashed_blocks: usize,
    pub evictable_cached_blocks: usize,
    pub active_pinned_blocks: usize,
    pub total_evictions: u64,
}

/// GPU copy-on-write descriptor returned by `KvCacheManager::truncate_sequence` when truncating
/// strictly inside an already-hashed physical block.
///
/// The caller MUST copy GPU KV slots `[0..valid_tokens)` from `src_block` into `dst_block` and
/// then call `KvCacheManager::complete_cow_copy(copy)` to release the temporary pin on `src_block`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCowBlockCopy {
    pub src_block: BlockId,
    pub dst_block: BlockId,
    pub valid_tokens: usize,
}

/// Byte-budgeted paged KV allocator and deterministic radix prefix cache.
#[derive(Debug)]
pub struct KvCacheManager {
    geometry: KvPoolGeometry,
    blocks: Vec<PhysicalBlock>,
    /// Unhashed free blocks (lowest BlockId popped first for determinism).
    free_unhashed: BTreeSet<BlockId>,
    /// Evictable leaf cached blocks (`ref_count == 0 && children_count == 0`), ordered by `(last_used_tick, BlockId)`.
    evictable_leaves: BTreeSet<(u64, BlockId)>,
    /// Hash -> physical BlockId for cached prefix blocks (both active and refcount-0 resident).
    prefix_index: HashMap<BlockHash, BlockId>,
    /// Available SWA ring slots `0..max_num_seqs`.
    free_swa_slots: BTreeSet<usize>,
    /// Active sequences by `seq_id`.
    sequences: HashMap<u64, SeqKvState>,
    tick: u64,
    total_evictions: u64,
}

impl KvCacheManager {
    pub fn new(geometry: KvPoolGeometry) -> Self {
        let mut blocks = Vec::with_capacity(geometry.num_blocks);
        let mut free_unhashed = BTreeSet::new();
        for i in 0..geometry.num_blocks {
            let id = BlockId(i as u32);
            blocks.push(PhysicalBlock {
                ref_count: 0,
                hash: None,
                parent_hash: None,
                children_count: 0,
                last_used_tick: 0,
            });
            free_unhashed.insert(id);
        }
        let free_swa_slots: BTreeSet<usize> = (0..geometry.max_num_seqs).collect();
        Self {
            geometry,
            blocks,
            free_unhashed,
            evictable_leaves: BTreeSet::new(),
            prefix_index: HashMap::new(),
            free_swa_slots,
            sequences: HashMap::new(),
            tick: 0,
            total_evictions: 0,
        }
    }

    pub fn from_configs(model: &ModelConfig, engine: &EngineConfig) -> Result<Self> {
        Ok(Self::new(KvPoolGeometry::from_configs(model, engine)?))
    }

    pub fn geometry(&self) -> &KvPoolGeometry {
        &self.geometry
    }

    pub fn block_size(&self) -> usize {
        self.geometry.block_size
    }

    pub fn stats(&self) -> KvCacheStats {
        let active_pinned_blocks = self.blocks.iter().filter(|b| b.ref_count > 0).count();
        let evictable_cached_blocks = self
            .blocks
            .iter()
            .filter(|b| b.ref_count == 0 && b.hash.is_some())
            .count();
        KvCacheStats {
            total_blocks: self.blocks.len(),
            free_unhashed_blocks: self.free_unhashed.len(),
            evictable_cached_blocks,
            active_pinned_blocks,
            total_evictions: self.total_evictions,
        }
    }

    pub fn available_blocks(&self) -> usize {
        self.free_unhashed.len()
            + self
                .blocks
                .iter()
                .filter(|b| b.ref_count == 0 && b.hash.is_some())
                .count()
    }

    pub fn seq_state(&self, seq_id: u64) -> Option<&SeqKvState> {
        self.sequences.get(&seq_id)
    }

    /// Look up the canonical cached physical block ID currently indexed for `hash`, if any.
    pub fn canonical_block_for_hash(&self, hash: BlockHash) -> Option<BlockId> {
        self.prefix_index.get(&hash).copied()
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    fn pin_existing_block(&mut self, id: BlockId) {
        let tick = self.next_tick();
        let blk = &mut self.blocks[id.0 as usize];
        if blk.ref_count == 0 && blk.hash.is_some() {
            self.evictable_leaves.remove(&(blk.last_used_tick, id));
        }
        blk.ref_count += 1;
        blk.last_used_tick = tick;
    }

    fn alloc_fresh_block(&mut self) -> Result<BlockId> {
        let tick = self.next_tick();
        if let Some(id) = self.free_unhashed.pop_first() {
            let blk = &mut self.blocks[id.0 as usize];
            blk.ref_count = 1;
            blk.hash = None;
            blk.parent_hash = None;
            blk.children_count = 0;
            blk.last_used_tick = tick;
            return Ok(id);
        }

        // Deterministic leaf-first LRU eviction: pop oldest unreferenced leaf.
        let (_, id) = self.evictable_leaves.pop_first().ok_or_else(|| {
            EngineError::Capacity(format!(
                "KV cache exhausted: all {} blocks pinned by active sequences",
                self.blocks.len()
            ))
        })?;

        self.evict_leaf_block(id, tick);
        Ok(id)
    }

    fn evict_leaf_block(&mut self, id: BlockId, tick: u64) {
        let (old_hash, old_parent) = {
            let blk = &mut self.blocks[id.0 as usize];
            debug_assert_eq!(blk.ref_count, 0);
            debug_assert_eq!(blk.children_count, 0);
            let h = blk.hash.take();
            let p = blk.parent_hash.take();
            blk.ref_count = 1;
            blk.last_used_tick = tick;
            (h, p)
        };
        if let Some(h) = old_hash {
            self.prefix_index.remove(&h);
        }
        self.total_evictions += 1;

        // If the evicted leaf's parent now has 0 children and 0 refs, it becomes an evictable leaf.
        if let Some(parent_hash) = old_parent {
            if let Some(&parent_id) = self.prefix_index.get(&parent_hash) {
                let pblk = &mut self.blocks[parent_id.0 as usize];
                pblk.children_count = pblk.children_count.saturating_sub(1);
                if pblk.ref_count == 0 && pblk.children_count == 0 {
                    self.evictable_leaves.insert((pblk.last_used_tick, parent_id));
                }
            }
        }
    }

    fn release_block(&mut self, id: BlockId) {
        let tick = self.next_tick();
        let blk = &mut self.blocks[id.0 as usize];
        debug_assert!(blk.ref_count > 0);
        blk.ref_count -= 1;
        blk.last_used_tick = tick;
        if blk.ref_count == 0 {
            if blk.hash.is_some() {
                if blk.children_count == 0 {
                    self.evictable_leaves.insert((tick, id));
                }
            } else {
                self.free_unhashed.insert(id);
            }
        }
    }

    /// Read-only radix prefix probe returning `[(phys_block_id, cached_tokens_end), ...]` for
    /// every consecutive cached full block up to `prompt_tokens.len().saturating_sub(1)`.
    pub fn peek_prefix_matches(
        &self,
        prompt_tokens: &[u32],
        cache_salt: Option<&str>,
    ) -> Vec<(u32, usize)> {
        self.peek_prefix_matches_with_hash(prompt_tokens, cache_salt)
            .into_iter()
            .map(|(blk, _hash, toks)| (blk, toks))
            .collect()
    }

    fn match_prefix_blocks(
        &self,
        prompt_tokens: &[u32],
        cache_salt: Option<&str>,
        max_blocks: usize,
    ) -> (Vec<(BlockId, BlockHash)>, BlockHash) {
        let bs = self.geometry.block_size;
        let mut matched = Vec::with_capacity(max_blocks);
        let mut cur_hash = salt_root_hash(cache_salt);
        let mut prev_hash = cur_hash;

        for blk_idx in 0..max_blocks {
            let slice = &prompt_tokens[blk_idx * bs..(blk_idx + 1) * bs];
            let next_hash = chain_block_hash(cur_hash, slice);
            let Some(&phys_id) = self.prefix_index.get(&next_hash) else {
                break;
            };
            matched.push((phys_id, next_hash));
            prev_hash = cur_hash;
            cur_hash = next_hash;
        }
        if self.geometry.is_v4_c128() && matched.len() % 2 == 1 {
            matched.pop();
            cur_hash = prev_hash;
        }
        (matched, cur_hash)
    }

    fn allocate_fresh_blocks(&mut self, count: usize) -> Result<Vec<BlockId>> {
        let mut added = Vec::with_capacity(count);
        for _ in 0..count {
            match self.alloc_fresh_block() {
                Ok(id) => added.push(id),
                Err(e) => {
                    for id in added {
                        self.release_block(id);
                    }
                    return Err(e);
                }
            }
        }
        Ok(added)
    }

    fn init_circular_buffers(&self, cached_tokens: usize) -> BTreeMap<usize, CircularBufferState> {
        self.geometry
            .circular_specs
            .iter()
            .map(|&spec| {
                let mut cb = CircularBufferState::new(spec);
                cb.advance(cached_tokens);
                (spec.layer_id, cb)
            })
            .collect()
    }

    /// Read-only radix prefix probe returning `[(phys_block_id, block_hash, cached_tokens_end), ...]`
    /// so callers can verify `(phys_blk, block_hash)` SWA snapshots without stale physical-block aliasing.
    pub fn peek_prefix_matches_with_hash(
        &self,
        prompt_tokens: &[u32],
        cache_salt: Option<&str>,
    ) -> Vec<(u32, u64, usize)> {
        let bs = self.geometry.block_size;
        let max_hit_blocks = prompt_tokens.len().saturating_sub(1) / bs;
        let (matched, _) = self.match_prefix_blocks(prompt_tokens, cache_salt, max_hit_blocks);
        matched
            .into_iter()
            .enumerate()
            .map(|(i, (phys_id, hash))| (phys_id.0, hash.0, (i + 1) * bs))
            .collect()
    }

    /// Deterministically compute the chained radix block hash at `num_blocks` full blocks
    /// (`num_blocks >= 1`, `num_blocks * block_size <= prompt_tokens.len()`).
    pub fn compute_prefix_block_hash(
        &self,
        prompt_tokens: &[u32],
        cache_salt: Option<&str>,
        num_blocks: usize,
    ) -> Option<u64> {
        let bs = self.geometry.block_size;
        if num_blocks == 0 || num_blocks.saturating_mul(bs) > prompt_tokens.len() {
            return None;
        }
        let mut cur_hash = salt_root_hash(cache_salt);
        for blk_idx in 0..num_blocks {
            let slice = &prompt_tokens[blk_idx * bs..(blk_idx + 1) * bs];
            cur_hash = chain_block_hash(cur_hash, slice);
        }
        Some(cur_hash.0)
    }

    /// Admit a sequence: probes the radix prefix cache (respecting `cache_salt` and `skip_prefix_read`),
    /// pins hit blocks, allocates blocks for remaining prompt tokens, and updates Prometheus counters.
    pub fn allocate_sequence(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[u32],
        cache_salt: Option<&str>,
        skip_prefix_read: bool,
        metrics: &MetricsRegistry,
    ) -> Result<&SeqKvState> {
        self.allocate_sequence_capped(
            seq_id,
            prompt_tokens,
            cache_salt,
            skip_prefix_read,
            None,
            metrics,
        )
    }

    /// Admit a sequence with an optional `max_cached_tokens` cap (e.g. verified SWA snapshot
    /// boundary on live GPU so uncached SWA rings are never read over stale data).
    pub fn allocate_sequence_capped(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[u32],
        cache_salt: Option<&str>,
        skip_prefix_read: bool,
        max_cached_tokens: Option<usize>,
        metrics: &MetricsRegistry,
    ) -> Result<&SeqKvState> {
        if prompt_tokens.is_empty() {
            return Err(EngineError::Config {
                field: "prompt_tokens".to_owned(),
                reason: "prompt must contain at least 1 token".to_owned(),
            });
        }
        if prompt_tokens.len() > self.geometry.max_model_len {
            return Err(EngineError::Capacity(format!(
                "prompt length {} exceeds max_model_len {}",
                prompt_tokens.len(),
                self.geometry.max_model_len
            )));
        }
        if self.sequences.contains_key(&seq_id) {
            return Err(EngineError::Capacity(format!(
                "sequence {seq_id} already allocated in KV cache"
            )));
        }
        if self.free_swa_slots.is_empty() {
            return Err(EngineError::Capacity(format!(
                "no free SWA ring slot (max_num_seqs={})",
                self.geometry.max_num_seqs
            )));
        }

        let bs = self.geometry.block_size;
        let total_blocks_needed = self.geometry.blocks_for_tokens(prompt_tokens.len());
        // Never cache-hit the very last token so target forward always computes logits for the prompt's end.
        let mut max_hit_blocks = prompt_tokens.len().saturating_sub(1) / bs;
        if let Some(cap_tokens) = max_cached_tokens {
            max_hit_blocks = max_hit_blocks.min(cap_tokens / bs);
        }

        let (matched, cur_hash) = if skip_prefix_read {
            (Vec::new(), salt_root_hash(cache_salt))
        } else {
            self.match_prefix_blocks(prompt_tokens, cache_salt, max_hit_blocks)
        };
        let matched_blocks: Vec<BlockId> = matched.into_iter().map(|(id, _)| id).collect();
        let hit_blocks = matched_blocks.len();
        let new_blocks_needed = total_blocks_needed - hit_blocks;

        // Check block availability BEFORE mutating any state (all-or-nothing admission).
        let unpinned_in_matched = matched_blocks
            .iter()
            .filter(|id| self.blocks[id.0 as usize].ref_count == 0)
            .count();
        if self.available_blocks().saturating_sub(unpinned_in_matched) < new_blocks_needed {
            return Err(EngineError::Capacity(format!(
                "insufficient KV blocks for seq {seq_id}: need {new_blocks_needed} fresh blocks"
            )));
        }

        let mut block_table = Vec::with_capacity(total_blocks_needed);
        for &phys_id in &matched_blocks {
            self.pin_existing_block(phys_id);
            block_table.push(phys_id);
        }
        match self.allocate_fresh_blocks(new_blocks_needed) {
            Ok(fresh) => block_table.extend(fresh),
            Err(e) => {
                for id in block_table {
                    self.release_block(id);
                }
                return Err(e);
            }
        }
        let swa_ring_slot = self.free_swa_slots.pop_first().expect("checked non-empty");

        let cached_tokens = hit_blocks * bs;
        if !skip_prefix_read {
            metrics
                .prefix_cache_queries_total
                .fetch_add(prompt_tokens.len() as u64, Ordering::Relaxed);
            metrics
                .prefix_cache_hits_total
                .fetch_add(cached_tokens as u64, Ordering::Relaxed);
        }

        let state = SeqKvState {
            seq_id,
            swa_ring_slot,
            block_table,
            hashed_blocks: hit_blocks,
            last_block_hash: cur_hash,
            num_tokens: cached_tokens,
            cached_tokens,
            cache_salt: cache_salt.map(ToOwned::to_owned),
            circular_buffers: self.init_circular_buffers(cached_tokens),
        };
        self.sequences.insert(seq_id, state);
        Ok(self.sequences.get(&seq_id).expect("inserted seq"))
    }

    /// Ensure capacity for appending `extra_tokens` to an active sequence (e.g. decode + draft verify rows).
    pub fn ensure_capacity(&mut self, seq_id: u64, target_total_tokens: usize) -> Result<()> {
        if target_total_tokens > self.geometry.max_model_len {
            return Err(EngineError::Capacity(format!(
                "sequence {seq_id} length {target_total_tokens} exceeds max_model_len {}",
                self.geometry.max_model_len
            )));
        }
        let needed_blocks = self.geometry.blocks_for_tokens(target_total_tokens);
        let cur_blocks = self
            .sequences
            .get(&seq_id)
            .ok_or_else(|| EngineError::Capacity(format!("unknown sequence {seq_id}")))?
            .block_table
            .len();

        if needed_blocks <= cur_blocks {
            return Ok(());
        }
        let extra = needed_blocks - cur_blocks;
        if self.available_blocks() < extra {
            return Err(EngineError::Capacity(format!(
                "cannot grow seq {seq_id} by {extra} KV blocks"
            )));
        }
        let mut added = Vec::with_capacity(extra);
        for _ in 0..extra {
            added.push(self.alloc_fresh_block()?);
        }
        let seq = self.sequences.get_mut(&seq_id).expect("checked seq");
        seq.block_table.extend(added);
        Ok(())
    }

    /// Record newly computed tokens and seal any newly completed full `block_size` blocks into the radix cache.
    pub fn commit_computed_tokens(&mut self, seq_id: u64, all_tokens: &[u32]) -> Result<()> {
        let _ = self.commit_computed_tokens_with_sealed(seq_id, all_tokens)?;
        Ok(())
    }

    /// Record newly computed tokens, seal any newly completed full `block_size` blocks into the
    /// radix cache, and return `(logical_block_idx, canonical_phys_block, block_hash)` for each
    /// newly sealed block (used to retain decode-filled SWA pages for multi-turn reply follow-ups).
    pub fn commit_computed_tokens_with_sealed(
        &mut self,
        seq_id: u64,
        all_tokens: &[u32],
    ) -> Result<Vec<(usize, BlockId, BlockHash)>> {
        let bs = self.geometry.block_size;
        let (prev_hashed, prev_num, mut cur_hash, block_table_len) = {
            let seq = self
                .sequences
                .get(&seq_id)
                .ok_or_else(|| EngineError::Capacity(format!("unknown sequence {seq_id}")))?;
            (
                seq.hashed_blocks,
                seq.num_tokens,
                seq.last_block_hash,
                seq.block_table.len(),
            )
        };

        let new_len = all_tokens.len();
        if new_len > block_table_len * bs {
            self.ensure_capacity(seq_id, new_len)?;
        }
        let full_blocks = new_len / bs;

        let mut sealed = prev_hashed;
        let mut replaced: Vec<(usize, BlockId)> = Vec::new();
        let mut newly_sealed: Vec<(usize, BlockId, BlockHash)> =
            Vec::with_capacity(full_blocks.saturating_sub(prev_hashed));
        for blk_idx in prev_hashed..full_blocks {
            let slice = &all_tokens[blk_idx * bs..(blk_idx + 1) * bs];
            let next_hash = chain_block_hash(cur_hash, slice);
            let phys_id = self.sequences[&seq_id].block_table[blk_idx];
            let canonical_id;

            if let Some(&existing_id) = self.prefix_index.get(&next_hash) {
                canonical_id = existing_id;
                if existing_id != phys_id {
                    // Deduplicate into the already-cached physical block and free the private copy.
                    self.pin_existing_block(existing_id);
                    self.release_block(phys_id);
                    replaced.push((blk_idx, existing_id));
                }
            } else {
                canonical_id = phys_id;
                let parent_opt = if blk_idx > 0 { Some(cur_hash) } else { None };
                if let Some(ph) = parent_opt {
                    if let Some(&parent_id) = self.prefix_index.get(&ph) {
                        let pblk = &mut self.blocks[parent_id.0 as usize];
                        if pblk.ref_count == 0 && pblk.children_count == 0 {
                            self.evictable_leaves.remove(&(pblk.last_used_tick, parent_id));
                        }
                        pblk.children_count += 1;
                    }
                }
                let blk = &mut self.blocks[phys_id.0 as usize];
                if let Some(existing_h) = blk.hash {
                    if existing_h != next_hash {
                        return Err(EngineError::Capacity(format!(
                            "physical block {:?} already hashed ({:?}) != {:?}",
                            phys_id, existing_h, next_hash
                        )));
                    }
                } else {
                    blk.hash = Some(next_hash);
                    blk.parent_hash = parent_opt;
                    self.prefix_index.insert(next_hash, phys_id);
                }
            }

            newly_sealed.push((blk_idx, canonical_id, next_hash));
            cur_hash = next_hash;
            sealed = blk_idx + 1;
        }

        let seq = self.sequences.get_mut(&seq_id).expect("checked seq");
        for (idx, existing_id) in replaced {
            seq.block_table[idx] = existing_id;
        }
        seq.hashed_blocks = sealed;
        seq.last_block_hash = cur_hash;
        let added = new_len.saturating_sub(prev_num);
        seq.num_tokens = new_len;
        for cb in seq.circular_buffers.values_mut() {
            cb.advance(added);
        }
        Ok(newly_sealed)
    }

    /// Roll back speculative tail slots beyond `new_len` after rejection sampling.
    ///
    /// If `new_len` falls strictly inside an already-hashed block, copy-on-write allocates a fresh
    /// unhashed tail block so shared/cached `prefix_index` blocks are never mutated in place, keeps
    /// the original hashed block pinned, and returns `Some(KvCowBlockCopy)` describing the
    /// `[0..new_len % block_size)` GPU KV copy to perform before calling `complete_cow_copy`.
    pub fn truncate_sequence(
        &mut self,
        seq_id: u64,
        new_len: usize,
    ) -> Result<Option<KvCowBlockCopy>> {
        let bs = self.geometry.block_size;
        let (to_release, partial_tail_to_cow, keep_hashed_block_id, cache_salt) = {
            let seq = self
                .sequences
                .get_mut(&seq_id)
                .ok_or_else(|| EngineError::Capacity(format!("unknown sequence {seq_id}")))?;
            let keep_blocks = new_len.div_ceil(bs).max(1);
            let mut dropped = Vec::new();
            while seq.block_table.len() > keep_blocks {
                if let Some(id) = seq.block_table.pop() {
                    dropped.push(id);
                }
            }
            let new_full_blocks = new_len / bs;
            let partial_tail = if new_len % bs != 0 && new_full_blocks < seq.block_table.len() {
                let tail_id = seq.block_table[new_full_blocks];
                self.blocks[tail_id.0 as usize]
                    .hash
                    .map(|_| (new_full_blocks, tail_id))
            } else {
                None
            };
            seq.hashed_blocks = seq.hashed_blocks.min(new_full_blocks);
            seq.num_tokens = new_len;
            for cb in seq.circular_buffers.values_mut() {
                cb.truncate(new_len);
            }
            let last_hashed_id = if seq.hashed_blocks > 0 {
                Some(seq.block_table[seq.hashed_blocks - 1])
            } else {
                None
            };
            (dropped, partial_tail, last_hashed_id, seq.cache_salt.clone())
        };

        // Release dropped tail blocks first so freed capacity is available if CoW needs 1 block.
        for id in to_release {
            self.release_block(id);
        }

        let mut cow_copy = None;
        if let Some((tail_idx, old_hashed_id)) = partial_tail_to_cow {
            let fresh_id = self.alloc_fresh_block()?;
            if let Some(seq) = self.sequences.get_mut(&seq_id) {
                seq.block_table[tail_idx] = fresh_id;
            }
            // Keep `old_hashed_id` pinned until the caller copies `[0..valid_tokens)` on GPU and
            // invokes `complete_cow_copy(copy)`.
            cow_copy = Some(KvCowBlockCopy {
                src_block: old_hashed_id,
                dst_block: fresh_id,
                valid_tokens: new_len % bs,
            });
        }

        let rewound_hash = keep_hashed_block_id
            .and_then(|id| self.blocks[id.0 as usize].hash)
            .unwrap_or_else(|| salt_root_hash(cache_salt.as_deref()));
        if let Some(seq) = self.sequences.get_mut(&seq_id) {
            seq.last_block_hash = rewound_hash;
        }
        Ok(cow_copy)
    }

    /// Release the temporary pin on `copy.src_block` after copying GPU KV slots
    /// `[0..copy.valid_tokens)` into `copy.dst_block`.
    pub fn complete_cow_copy(&mut self, copy: KvCowBlockCopy) {
        self.release_block(copy.src_block);
    }

    /// Free a completed or aborted sequence; its hashed full blocks remain resident for prefix hits.
    pub fn release_sequence(&mut self, seq_id: u64) -> bool {
        let Some(seq) = self.sequences.remove(&seq_id) else {
            return false;
        };
        self.free_swa_slots.insert(seq.swa_ring_slot);
        // Release tail-to-head so leaves enter `evictable_leaves` in leaf-first order.
        for id in seq.block_table.into_iter().rev() {
            self.release_block(id);
        }
        true
    }

    fn slot_mapping_inner(
        &self,
        seq_id: u64,
        start_pos: usize,
        count: usize,
        compress_ratio: usize,
        label: &str,
    ) -> Result<Vec<i64>> {
        let seq = self
            .sequences
            .get(&seq_id)
            .ok_or_else(|| EngineError::Capacity(format!("unknown sequence {seq_id}")))?;
        let bs = self.geometry.block_size;
        let cr = compress_ratio.max(1);
        let states_per_block = bs.div_ceil(cr);
        let mut slots = Vec::with_capacity(count);
        for offset in 0..count {
            let pos = start_pos + offset;
            let blk_idx = pos / bs;
            let in_blk = (pos % bs) / cr;
            let phys = seq.block_table.get(blk_idx).ok_or_else(|| {
                EngineError::Capacity(format!(
                    "seq {seq_id} {label} {pos} exceeds allocated blocks {}",
                    seq.block_table.len()
                ))
            })?;
            slots.push((phys.0 as usize * states_per_block + in_blk) as i64);
        }
        Ok(slots)
    }

    /// Compute physical `I64` slot mapping `[start_pos..start_pos + count)` for attention kernels.
    pub fn slot_mapping_for_range(
        &self,
        seq_id: u64,
        start_pos: usize,
        count: usize,
    ) -> Result<Vec<i64>> {
        self.slot_mapping_inner(seq_id, start_pos, count, 1, "slot")
    }

    /// Compute compressed physical `I64` slot mapping `[start_pos..start_pos + count)` for a
    /// `compress_ratio`-compressed KV/indexer pool (`page_tokens = block_size / compress_ratio`).
    pub fn compressed_slot_mapping_for_range(
        &self,
        seq_id: u64,
        start_pos: usize,
        count: usize,
        compress_ratio: usize,
    ) -> Result<Vec<i64>> {
        let cr = compress_ratio.max(1);
        if cr == 1 {
            return self.slot_mapping_for_range(seq_id, start_pos, count);
        }
        self.slot_mapping_inner(seq_id, start_pos, count, cr, "compressed slot")
    }
}
