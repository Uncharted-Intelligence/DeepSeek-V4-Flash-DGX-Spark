// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Tensor-parallel step-plan, draft-trigger, and confgate cap coordinator (`tp_size >= 1`).
//!
//! At `tp_size == 1`, `LocalTpChannel` is a zero-cost pass-through.
//! At `tp_size >= 2`, rank 0 broadcasts tagged `TpFrame` messages (`StepPlan`, `DraftReqs`, `Caps`)
//! over `TcpRendezvousChannel` (`--rendezvous`) or `InMemoryTpChannel` (tests) so all ranks
//! execute every target and drafter collective in strict lockstep without frame desync.

mod channel;
mod in_memory;
mod tcp;
mod wire;

pub use channel::{LocalTpChannel, TpControlChannel};
pub use in_memory::{InMemoryTpChannel, InMemoryTpHub};
pub use tcp::{MAX_TP_FRAME_BYTES, TP_FRAME_MAGIC, TcpRendezvousChannel};
#[cfg(test)]
pub(crate) use wire::{
    decode_tp_frame_binary, encode_tp_frame_binary, BlockTableDeltaCache, TpFrame,
};

use serde::{Deserialize, Serialize};

/// One verified 64-token SWA page capture across all backbone + drafter SWA ring caches,
/// keyed by `(phys_block, block_hash)` so recycled physical blocks can never alias.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwaPageCapture {
    pub swa_ring_slot: usize,
    /// Logical 64-token block index (`0, 1, 2, ...`, covering `[logical_block*64 .. (logical_block+1)*64)`).
    pub logical_block: usize,
    /// Physical KV block ID at `block_table[logical_block]`.
    pub phys_block: u32,
    /// Chained radix block hash at `(logical_block + 1)` full blocks.
    pub block_hash: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StepKind {
    PrefillChunk,
    DecodeVerify,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepSeqEntry {
    pub seq_id: u64,
    pub prompt_len: usize,
    pub cached_tokens: usize,
    pub start_pos: usize,
    pub token_ids: Vec<u32>,
    pub positions: Vec<i64>,
    /// Total sequence length including this step's query tokens (`start_pos + token_ids.len()`).
    #[serde(default)]
    pub seq_len: usize,
    /// Persistent per-sequence SWA ring / compressor state-ring slot (`0..max_num_seqs`).
    #[serde(default)]
    pub swa_ring_slot: usize,
    /// Physical KV block IDs for this sequence (broadcast so TP worker ranks share exact pages).
    #[serde(default)]
    pub block_table: Vec<u32>,
    /// Compressed `cr == 128` paged KV/indexer slot mapping.
    #[serde(default)]
    pub cr1_slot_mapping: Vec<i64>,
    /// Compressed `cr == 4` paged KV/indexer slot mapping (`page_tokens = 16`).
    #[serde(default)]
    pub compressed_slot_mapping: Vec<i64>,
    /// Radix block hash of `block_table[cached_blocks - 1]` when `cached_tokens > 0`,
    /// keying SWA snapshots by `(phys_blk, block_hash)` so recycled blocks never collide.
    #[serde(default)]
    pub cached_block_hash: Option<u64>,
    /// Ordered radix block hashes for the `<= 2` consecutive SWA tail pages covering
    /// `[cached_tokens - min(sliding_window, cached_tokens) .. cached_tokens)` (`b - 128 .. b`).
    #[serde(default)]
    pub cached_swa_block_hashes: Vec<u64>,
    /// Radix block hash of `block_table[(prompt_len - 1) / 64 - 1]` on final prefill chunk.
    #[serde(default)]
    pub repeat_block_hash: Option<u64>,
    /// Radix block hash of `block_table[prompt_len / 64 - 1]` when `prompt_len % 64 == 0` on final prefill chunk.
    #[serde(default)]
    pub full_block_hash: Option<u64>,
    /// Exact per-page SWA captures to perform on all TP ranks when this prefill chunk completes
    /// (covers `b - 128 .. b` final prefill tail retention and shared-prefix junction anchors `J`).
    #[serde(default)]
    pub prefill_swa_captures: Vec<SwaPageCapture>,
    pub is_prefill_final: bool,
    pub draft_tokens: Vec<u32>,
    pub verify_cap: usize,
    pub temperature: f32,
    pub seed: Option<u64>,
    pub logprobs: bool,
    pub top_logprobs: usize,
    pub prompt_logprobs: Option<usize>,
    pub ignore_eos: bool,
    #[serde(default)]
    pub min_tokens: usize,
    pub max_tokens: usize,
    pub generated_so_far: usize,
}

/// Rank-synchronized per-sequence metadata for one lockstep DSpark drafter step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DraftSeqInput {
    pub seq_id: u64,
    pub swa_ring_slot: usize,
    pub anchor_token: u32,
    pub anchor_pos: usize,
    pub temperature: f32,
    pub seed: Option<u64>,
    /// Per-request pre-draft width `k_i in 1..=n_spec` (`0` => uniform `n_spec`) for `EdgeAgent`
    /// heterogeneous `24`-row graph packing (`sum_i (1 + k_i) <= max_verify_rows`).
    #[serde(default)]
    pub draft_width: usize,
}

/// Rank-synchronized step execution plan broadcast from TP rank 0 to ranks `1..tp_size`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepPlan {
    pub step_id: u64,
    pub kind: StepKind,
    pub entries: Vec<StepSeqEntry>,
    pub padding_mask: Vec<u8>,
    pub graph_bucket_rows: Option<usize>,
    pub yielded_long_prefill: bool,
    /// Pending GPU CoW block copies `(src_block, dst_block, valid_tokens)` executed in lockstep before forward.
    #[serde(default)]
    pub pending_cow_copies: Vec<(u32, u32, usize)>,
    /// Decode-filled SWA pages sealed by Rank 0 on the preceding step, captured by worker ranks
    /// (`tp_rank > 0`) BEFORE `stage_forward_inputs` overwrites any `swa_ring_slot` so multi-turn
    /// follow-ups hit decode-generated reply blocks in lockstep across all TP ranks.
    #[serde(default)]
    pub pending_swa_captures: Vec<SwaPageCapture>,
}

impl StepPlan {
    pub fn total_active_tokens(&self) -> usize {
        self.entries.iter().map(|e| e.token_ids.len()).sum()
    }
}
