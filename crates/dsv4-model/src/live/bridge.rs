// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use super::control_slab::{
    diff_block_table_range, diff_swa_block_table_range, CudaSwaCopyOps, HostStagingScratch,
};
use super::gpu_memory::{KvSourcePoolInfo, OwnedGpuMemory};
use super::profiler::StepTimingProfiler;
use crate::arena::{ScratchArena, MARKOV_RANK, MARKOV_REDUCE_SLOT_BYTES};
use crate::drafter::{
    combine_tp_markov_reduce, sample_categorical, softmax_with_temperature_and_log_q_max,
    ConfGateConfig, MarkovShardReduce, StepRng,
};
use crate::pipeline::LM_HEAD_AG_CHUNK_ROWS;
use crate::runtime::{DraftProposal, LiveGpuBridge};
use crate::swa_cache::verify_swa_page_chain;
use crate::tp::{DraftSeqInput, StepKind, StepPlan, StepSeqEntry, SwaPageCapture};
use crate::weights::LinearWeight;
use dsv4_comm::{CommBackend, RoceOneshotComm};
use dsv4_core::{DevicePtr, DType, EngineError, ModelConfig, Result, SWA_PAGE_TOKENS};
use dsv4_cuda::{CudaEvent, CudaStream};
use dsv4_exl3::{CudaExl3Kernels, Exl3Kernels};
use half::bf16;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Live GPU step bridge implementing `LiveGpuBridge` for `Dsv4Engine`.
pub(super) struct GpuStepBridge {
    pub _owned_mem: OwnedGpuMemory,
    pub model_cfg: ModelConfig,
    pub arena: ScratchArena,
    pub main_stream: CudaStream,
    pub swa_copy_stream: CudaStream,
    pub swa_cap_ready_event: CudaEvent,
    pub swa_cache_slab: DevicePtr,
    pub swa_page_stride: usize,
    pub swa_slab_slot_bytes: usize,
    pub exl3_main: Arc<CudaExl3Kernels>,
    pub lm_head: LinearWeight,
    pub comm: Arc<dyn CommBackend>,
    pub roce_comm: Option<Arc<RoceOneshotComm>>,
    pub tp_size: usize,
    pub tp_rank: usize,
    pub vocab_size: usize,
    pub local_vocab: usize,
    pub kv_num_blocks: usize,
    pub max_blocks_per_seq: usize,
    pub swa_ring_pages_per_seq: usize,
    pub swa_ring_tokens_per_seq: usize,
    pub swa_caches: Vec<DevicePtr>,
    pub kv_source_pools: Vec<KvSourcePoolInfo>,
    /// Host copy of DSpark `markov_head.embed.weight` (`[vocab_size, 256]` BF16) for O(1) staging.
    pub markov_embed_host: Vec<u16>,
    pub markov_head_dev: DevicePtr,
    pub staging: Mutex<HostStagingScratch>,
    pub profiler: Option<Mutex<StepTimingProfiler>>,
}

impl Drop for GpuStepBridge {
    fn drop(&mut self) {
        // Synchronize both streams and destroy SWA copy stream/events + pinned control slab events
        // strictly BEFORE `_owned_mem` and `staging` free device/pinned memory.
        let _ = self.main_stream.sync();
        let _ = self.swa_copy_stream.sync();
        let _ = self.swa_cap_ready_event.destroy();
        if let Ok(mut st) = self.staging.lock() {
            for ev in st.swa_cache.drain_slot_events() {
                let _ = ev.destroy();
            }
            st.slab.destroy_events();
        }
        let _ = self.swa_copy_stream.destroy();
    }
}

impl GpuStepBridge {
    fn swa_copy_ops(&self) -> CudaSwaCopyOps<'_> {
        CudaSwaCopyOps {
            main_stream: self.main_stream,
            copy_stream: self.swa_copy_stream,
            cap_ready_event: self.swa_cap_ready_event,
            swa_caches: &self.swa_caches,
            slab_base: self.swa_cache_slab,
            page_stride: self.swa_page_stride,
            slab_slot_bytes: self.swa_slab_slot_bytes,
        }
    }

    fn stage_swa_block_table_range(
        &self,
        bt_out: &mut [i32],
        req_idx: usize,
        swa_ring_slot: usize,
        lo: usize,
        hi: usize,
    ) {
        let base = req_idx * self.max_blocks_per_seq;
        let end = hi.min(self.max_blocks_per_seq);
        let ring_base = swa_ring_slot * self.swa_ring_pages_per_seq;
        for b in lo..end {
            bt_out[base + b] = (ring_base + (b % self.swa_ring_pages_per_seq)) as i32;
        }
    }

    fn maybe_restore_swa_snapshot(
        &self,
        st: &mut HostStagingScratch,
        entry: &StepSeqEntry,
    ) -> Result<()> {
        if entry.cached_tokens == 0 || entry.start_pos != entry.cached_tokens {
            return Ok(());
        }
        let cached_blocks = entry.cached_tokens / SWA_PAGE_TOKENS;
        if cached_blocks == 0 || cached_blocks > entry.block_table.len() {
            return Err(EngineError::Capacity(format!(
                "invalid cached_tokens={} for block_table len {}",
                entry.cached_tokens,
                entry.block_table.len()
            )));
        }
        let win_tokens = self.model_cfg.sliding_window.min(entry.cached_tokens);
        let win_start = entry.cached_tokens - win_tokens;
        let first_blk = win_start / SWA_PAGE_TOKENS;
        let last_blk = (entry.cached_tokens - 1) / SWA_PAGE_TOKENS;
        let need_pages = last_blk - first_blk + 1;

        let hashes: Vec<u64> = if entry.cached_swa_block_hashes.len() == need_pages {
            entry.cached_swa_block_hashes.clone()
        } else if need_pages == 1 {
            match entry.cached_block_hash {
                Some(h) => vec![h],
                None => {
                    return Err(EngineError::Capacity(format!(
                        "missing cached_block_hash for cached prefix block {} ({} tokens); refusing stale SWA read",
                        entry.block_table[last_blk], entry.cached_tokens
                    )));
                }
            }
        } else {
            return Err(EngineError::Capacity(format!(
                "missing cached_swa_block_hashes (got {}, need {need_pages}) for {} cached tokens; refusing stale SWA read",
                entry.cached_swa_block_hashes.len(),
                entry.cached_tokens
            )));
        };

        let ring_page_base = entry.swa_ring_slot * self.swa_ring_pages_per_seq;
        let mut restore_plan = Vec::with_capacity(need_pages);
        for (offset, b) in (first_blk..=last_blk).enumerate() {
            let key = (entry.block_table[b], hashes[offset]);
            let ring_page = ring_page_base + (b % self.swa_ring_pages_per_seq);
            restore_plan.push((key, ring_page));
        }
        let mut swa_ops = self.swa_copy_ops();
        st.swa_cache.restore_pages(&restore_plan, &mut swa_ops)
    }

    fn capture_swa_page_batch(&self, captures: &[SwaPageCapture]) -> Result<()> {
        if captures.is_empty() || self.swa_cache_slab.is_null() {
            return Ok(());
        }
        let mut st = self.staging.lock().map_err(|_| EngineError::Cuda {
            op: "capture_swa_page_batch".to_owned(),
            code: -1,
            message: "staging mutex poisoned".to_owned(),
        })?;
        let mut swa_ops = self.swa_copy_ops();
        let _ = st.swa_cache.capture_batch(captures, &mut swa_ops)?;
        Ok(())
    }

    fn bf16_buf_to_f32(raw_u16: &[u16], out: &mut Vec<f32>) {
        out.clear();
        out.reserve(raw_u16.len());
        for &bits in raw_u16 {
            out.push(bf16::from_bits(bits).to_f32());
        }
    }

    fn check_comm_health(&self) -> Result<()> {
        if let Some(ref roce) = self.roce_comm {
            roce.check_health()?;
        }
        Ok(())
    }
}

impl LiveGpuBridge for GpuStepBridge {
    fn execute_cow_copies(&self, copies: &[(u32, u32, usize)]) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        for &(src_blk, dst_blk, _valid_tokens) in copies {
            let s = src_blk as usize;
            let d = dst_blk as usize;
            if s >= self.kv_num_blocks || d >= self.kv_num_blocks {
                return Err(EngineError::Capacity(format!(
                    "CoW block id out of bounds (src={s}, dst={d}, kv_num_blocks={})",
                    self.kv_num_blocks
                )));
            }
            for pool in &self.kv_source_pools {
                // Copying the full physical page preserves both segregated FP8 data and scale sections.
                dsv4_cuda::memcpy_d2d_async(
                    pool.compressed_kv_base.offset_bytes(d * pool.kv_page_bytes),
                    pool.compressed_kv_base.offset_bytes(s * pool.kv_page_bytes),
                    pool.kv_page_bytes,
                    self.main_stream,
                )?;
                dsv4_cuda::memcpy_d2d_async(
                    pool.indexer_k_base.offset_bytes(d * pool.idx_page_bytes),
                    pool.indexer_k_base.offset_bytes(s * pool.idx_page_bytes),
                    pool.idx_page_bytes,
                    self.main_stream,
                )?;
            }
        }
        Ok(())
    }

    fn stage_forward_inputs(&self, plan: &StepPlan, bucket_rows: usize) -> Result<()> {
        let active_rows = plan.total_active_tokens();
        let rows = bucket_rows.max(active_rows);
        if rows > self.arena.dims.max_rows {
            return Err(EngineError::Capacity(format!(
                "stage_forward_inputs rows ({rows}) exceeds ScratchArena max_rows ({})",
                self.arena.dims.max_rows
            )));
        }
        let num_reqs = plan.entries.len();
        if num_reqs > self.arena.dims.max_reqs {
            return Err(EngineError::Capacity(format!(
                "stage_forward_inputs num_reqs ({num_reqs}) exceeds ScratchArena max_reqs ({})",
                self.arena.dims.max_reqs
            )));
        }
        // Validate all physical KV block IDs upfront before mutating pinned ring or GPU shadow state.
        for entry in &plan.entries {
            for (b_idx, &phys) in entry
                .block_table
                .iter()
                .take(self.max_blocks_per_seq)
                .enumerate()
            {
                if (phys as usize) >= self.kv_num_blocks {
                    return Err(EngineError::Capacity(format!(
                        "block_table[{b_idx}] physical block {phys} >= kv_num_blocks {}",
                        self.kv_num_blocks
                    )));
                }
            }
        }

        let mut st = self.staging.lock().map_err(|_| EngineError::Cuda {
            op: "stage_forward_inputs".to_owned(),
            code: -1,
            message: "staging mutex poisoned".to_owned(),
        })?;

        // Restore SWA ring snapshots on prefix cache hits before launching forward kernels.
        if plan.kind == StepKind::PrefillChunk {
            for entry in &plan.entries {
                self.maybe_restore_swa_snapshot(&mut st, entry)?;
            }
        }

        let slot = st.slab.acquire_h2d_slot()?;
        let mut swa_bt_copies: Vec<(usize, usize, usize)> = Vec::new();
        let mut cmp_bt_copies: Vec<(usize, usize, usize)> = Vec::new();
        {
            let HostStagingScratch {
                slab,
                swa_cache,
                gpu_swa_bt_slot,
                gpu_swa_bt_valid,
                gpu_cmp_bt,
                c128_bt_pinned,
                c128_dense_lens_pinned,
                c128_bt_stride,
                ..
            } = &mut *st;
            let views = slab.slot_views_mut(slot);
            views.cu_seqlens_q[0] = 0;
            let c128_bt_slice: Option<&mut [i32]> = c128_bt_pinned
                .as_mut()
                .map(|b| bytemuck::cast_slice_mut(b.as_mut_slice()));
            let mut c128_bt_slice = c128_bt_slice;
            let mut c128_lens_slice: Option<&mut [i32]> = c128_dense_lens_pinned
                .as_mut()
                .map(|b| bytemuck::cast_slice_mut(b.as_mut_slice()));
            let c128_stride = *c128_bt_stride;

            let mut cursor = 0usize;
            for (req_idx, entry) in plan.entries.iter().enumerate() {
                let q_len = entry.token_ids.len();
                let seq_len = if entry.seq_len > 0 {
                    entry.seq_len
                } else {
                    entry.start_pos + q_len
                };
                views.seq_lens[req_idx] = seq_len as i32;

                let num_logical_blocks = seq_len
                    .div_ceil(SWA_PAGE_TOKENS)
                    .max(entry.block_table.len())
                    .min(self.max_blocks_per_seq);
                if let Some((lo, hi)) = diff_swa_block_table_range(
                    gpu_swa_bt_slot[req_idx],
                    gpu_swa_bt_valid[req_idx],
                    entry.swa_ring_slot,
                    num_logical_blocks,
                ) {
                    self.stage_swa_block_table_range(
                        views.swa_bt,
                        req_idx,
                        entry.swa_ring_slot,
                        lo,
                        hi,
                    );
                    swa_bt_copies.push((req_idx, lo, hi));
                }
                if let Some((lo, hi)) = diff_block_table_range(
                    &gpu_cmp_bt[req_idx],
                    &entry.block_table,
                    self.max_blocks_per_seq,
                ) {
                    let bt_base = req_idx * self.max_blocks_per_seq;
                    for b in lo..hi {
                        views.cmp_bt[bt_base + b] = entry.block_table[b] as i32;
                    }
                    cmp_bt_copies.push((req_idx, lo, hi));
                }

                if let Some(ref mut c128_bt) = c128_bt_slice {
                    let cbase = req_idx * c128_stride;
                    for s in 0..c128_stride {
                        let odd_idx = 2 * s + 1;
                        c128_bt[cbase + s] = entry
                            .block_table
                            .get(odd_idx)
                            .map(|&b| b as i32)
                            .unwrap_or(0);
                    }
                }

                let ring_tok_base = entry.swa_ring_slot * self.swa_ring_tokens_per_seq;
                let mut swa_ops = self.swa_copy_ops();
                let mut last_checked_rp = usize::MAX;
                for local in 0..q_len {
                    let row = cursor + local;
                    let mask_val = plan.padding_mask.get(row).copied().unwrap_or(0);
                    let pos = entry.positions[local];
                    views.input_ids[row] = i64::from(entry.token_ids[local]);
                    views.positions[row] = pos;
                    views.padding_mask[row] = mask_val;
                    let emitted_before_row = if plan.kind == StepKind::DecodeVerify {
                        entry.generated_so_far + local
                    } else {
                        entry.generated_so_far
                    };
                    views.suppress_eos[row] =
                        u8::from(mask_val == 0 && emitted_before_row < entry.min_tokens);
                    // Persistent `swa_ring_slot` isolates per-sequence compressor `state_ring` across batch changes!
                    views.token_to_req[row] = entry.swa_ring_slot as i32;
                    if mask_val != 0 || pos < 0 {
                        views.slot_mapping[row] = -1;
                        views.cr1_slot_mapping[row] = -1;
                        views.cmp_slot_mapping[row] = -1;
                        if let Some(ref mut lens) = c128_lens_slice {
                            lens[row] = 0;
                        }
                    } else {
                        if let Some(ref mut lens) = c128_lens_slice {
                            lens[row] = ((pos + 1) / 128) as i32;
                        }
                        let p_usize = pos as usize;
                        let ring_tok = ring_tok_base + (p_usize % self.swa_ring_tokens_per_seq);
                        let ring_page = ring_tok / SWA_PAGE_TOKENS;
                        if ring_page != last_checked_rp {
                            swa_cache.wait_before_ring_write(ring_page, &mut swa_ops)?;
                            last_checked_rp = ring_page;
                        }
                        views.slot_mapping[row] = ring_tok as i64;
                        views.cr1_slot_mapping[row] = entry
                            .cr1_slot_mapping
                            .get(local)
                            .copied()
                            .unwrap_or(-1);
                        views.cmp_slot_mapping[row] = entry
                            .compressed_slot_mapping
                            .get(local)
                            .copied()
                            .unwrap_or(-1);
                    }
                }
                cursor += q_len;
                views.cu_seqlens_q[req_idx + 1] = cursor as i32;
            }

            // Fill trailing CUDA-graph padding rows with safe sentinel values (`slot_mapping = -1`, `padding_mask = 1`).
            for row in cursor..rows {
                views.input_ids[row] = 0;
                views.positions[row] = 0;
                views.padding_mask[row] = 1;
                views.suppress_eos[row] = 0;
                views.token_to_req[row] = 0;
                views.slot_mapping[row] = -1;
                views.cr1_slot_mapping[row] = -1;
                views.cmp_slot_mapping[row] = -1;
                if let Some(ref mut lens) = c128_lens_slice {
                    lens[row] = 0;
                }
            }
            // Pad `cu_seqlens_q` to `max_reqs + 1` and `seq_lens` to `max_reqs` so one captured CUDA graph
            // handles any `num_reqs in 1..=max_reqs` cleanly without re-capture.
            for r in (num_reqs + 1)..=self.arena.dims.max_reqs {
                views.cu_seqlens_q[r] = cursor as i32;
            }
            for r in num_reqs..self.arena.dims.max_reqs {
                views.seq_lens[r] = 0;
            }
        }

        let stream = self.main_stream;
        // ONE coalesced pinned H2D memcpy covers all 9 forward control buffers
        // (`input_ids .. compressed_slot_mapping`).
        dsv4_cuda::memcpy_h2d_async(
            self.arena.inputs.input_ids,
            st.slab.fwd_control_bytes(slot, rows),
            stream,
        )?;
        let i32_b = DType::I32.byte_size();
        for &(req_idx, lo, hi) in &swa_bt_copies {
            let elem_start = req_idx * self.max_blocks_per_seq + lo;
            let elem_count = hi - lo;
            dsv4_cuda::memcpy_h2d_async(
                self.arena.inputs.block_tables.offset_bytes(elem_start * i32_b),
                st.slab.swa_bt_slice_bytes(slot, elem_start, elem_count),
                stream,
            )?;
        }
        for &(req_idx, lo, hi) in &cmp_bt_copies {
            let elem_start = req_idx * self.max_blocks_per_seq + lo;
            let elem_count = hi - lo;
            dsv4_cuda::memcpy_h2d_async(
                self.arena
                    .inputs.compressed_block_tables
                    .offset_bytes(elem_start * i32_b),
                st.slab.cmp_bt_slice_bytes(slot, elem_start, elem_count),
                stream,
            )?;
        }
        if let Some(ref c128_bt) = st.c128_bt_pinned {
            let bytes = (num_reqs.max(1) * st.c128_bt_stride * i32_b).min(c128_bt.len());
            dsv4_cuda::memcpy_h2d_async(
                self.arena.inputs.c128_block_tables,
                &c128_bt.as_slice()[..bytes],
                stream,
            )?;
        }
        if let Some(ref c128_lens) = st.c128_dense_lens_pinned {
            let bytes = (rows * i32_b).min(c128_lens.len());
            dsv4_cuda::memcpy_h2d_async(
                self.arena.inputs.c128_dense_lens,
                &c128_lens.as_slice()[..bytes],
                stream,
            )?;
        }
        st.slab.record_h2d_slot(slot, stream)?;

        // Commit GPU block-table shadows strictly AFTER all pinned H2D copies succeed.
        for (req_idx, entry) in plan.entries.iter().enumerate() {
            let q_len = entry.token_ids.len();
            let seq_len = if entry.seq_len > 0 {
                entry.seq_len
            } else {
                entry.start_pos + q_len
            };
            let num_logical_blocks = seq_len
                .div_ceil(SWA_PAGE_TOKENS)
                .max(entry.block_table.len())
                .min(self.max_blocks_per_seq);
            if st.gpu_swa_bt_slot[req_idx] == entry.swa_ring_slot {
                st.gpu_swa_bt_valid[req_idx] =
                    st.gpu_swa_bt_valid[req_idx].max(num_logical_blocks);
            } else {
                st.gpu_swa_bt_slot[req_idx] = entry.swa_ring_slot;
                st.gpu_swa_bt_valid[req_idx] = num_logical_blocks;
            }
            let new_len = entry.block_table.len().min(self.max_blocks_per_seq);
            let shadow = &mut st.gpu_cmp_bt[req_idx];
            if shadow.len() > new_len {
                shadow.truncate(new_len);
            }
        }
        for &(req_idx, lo, hi) in &cmp_bt_copies {
            let entry = &plan.entries[req_idx];
            let shadow = &mut st.gpu_cmp_bt[req_idx];
            if shadow.len() < hi {
                shadow.resize(hi, 0);
            }
            for b in lo..hi {
                shadow[b] = entry.block_table[b] as i32;
            }
        }
        Ok(())
    }

    fn read_target_argmax_slice(&self, start_row: usize, count: usize) -> Result<Vec<u32>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut st = self.staging.lock().map_err(|_| EngineError::Cuda {
            op: "read_target_argmax_slice".to_owned(),
            code: -1,
            message: "staging mutex poisoned".to_owned(),
        })?;
        let src = self
            .arena
            .head.argmax_out
            .offset_bytes(start_row * DType::I32.byte_size());
        dsv4_cuda::memcpy_d2h_async(st.slab.argmax_rb_bytes_mut(count)?, src, self.main_stream)?;
        self.main_stream.sync()?;
        st.slab.mark_all_slots_complete();
        self.check_comm_health()?;
        Ok(st
            .slab
            .argmax_rb_slice(count)
            .iter()
            .map(|&id| id.max(0) as u32)
            .collect())
    }

    fn read_target_logits_slice(
        &self,
        start_row: usize,
        count: usize,
        total_lm_rows: usize,
        all_gathered: bool,
    ) -> Result<Vec<Vec<f32>>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let bf16_b = DType::Bf16.byte_size();
        let mut st = self.staging.lock().map_err(|_| EngineError::Cuda {
            op: "read_target_logits_slice".to_owned(),
            code: -1,
            message: "staging mutex poisoned".to_owned(),
        })?;

        if !all_gathered || self.tp_size <= 1 {
            let elems = count * self.local_vocab;
            st.logits_bf16_readback.resize(elems, 0);
            let src = self
                .arena
                .head.lm_head_logits
                .offset_bytes(start_row * self.local_vocab * bf16_b);
            dsv4_cuda::memcpy_d2h_async(
                bytemuck::cast_slice_mut(&mut st.logits_bf16_readback[..elems]),
                src,
                self.main_stream,
            )?;
            self.main_stream.sync()?;
            st.slab.mark_all_slots_complete();
            self.check_comm_health()?;
            let mut out = Vec::with_capacity(count);
            for r in 0..count {
                let slice = &st.logits_bf16_readback
                    [r * self.local_vocab..r * self.local_vocab + self.vocab_size.min(self.local_vocab)];
                let mut row_f32 = Vec::with_capacity(slice.len());
                Self::bf16_buf_to_f32(slice, &mut row_f32);
                out.push(row_f32);
            }
            return Ok(out);
        }

        // De-interleave chunked TP all-gather output from `arena.head.lm_head_logits_full`:
        // each chunk `[c0 .. c0 + chunk_rows)` of up to `LM_HEAD_AG_CHUNK_ROWS` rows has layout
        // `[tp_size, chunk_rows, local_vocab]` at element offset `c0 * tp_size * local_vocab`.
        // Batch async D2H copies and synchronize ONCE per 64-row chunk (vs `tp_size * count` syncs).
        let mut out = Vec::with_capacity(count);
        let end_row = start_row + count;
        let mut cur = start_row;
        while cur < end_row {
            let chunk_start = (cur / LM_HEAD_AG_CHUNK_ROWS) * LM_HEAD_AG_CHUNK_ROWS;
            let chunk_rows = total_lm_rows
                .saturating_sub(chunk_start)
                .min(LM_HEAD_AG_CHUNK_ROWS)
                .max(1);
            let r_end = end_row.min(chunk_start + LM_HEAD_AG_CHUNK_ROWS);
            let cnt = r_end - cur;
            let in_chunk_start = cur - chunk_start;
            let chunk_base = chunk_start * self.tp_size * self.local_vocab;
            let rank_slice_elems = cnt * self.local_vocab;
            let total_elems = self.tp_size * rank_slice_elems;

            st.logits_bf16_readback.resize(total_elems, 0);
            if in_chunk_start == 0 && cnt == chunk_rows {
                let src = self
                    .arena
                    .head.lm_head_logits_full
                    .offset_bytes(chunk_base * bf16_b);
                dsv4_cuda::memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut st.logits_bf16_readback[..total_elems]),
                    src,
                    self.main_stream,
                )?;
            } else {
                for rank in 0..self.tp_size {
                    let elem_off =
                        chunk_base + (rank * chunk_rows + in_chunk_start) * self.local_vocab;
                    let src = self
                        .arena
                        .head.lm_head_logits_full
                        .offset_bytes(elem_off * bf16_b);
                    let dst_off = rank * rank_slice_elems;
                    dsv4_cuda::memcpy_d2h_async(
                        bytemuck::cast_slice_mut(
                            &mut st.logits_bf16_readback[dst_off..dst_off + rank_slice_elems],
                        ),
                        src,
                        self.main_stream,
                    )?;
                }
            }
            self.main_stream.sync()?;
            st.slab.mark_all_slots_complete();
            self.check_comm_health()?;

            for local_r in 0..cnt {
                let mut full_row = Vec::with_capacity(self.vocab_size);
                for rank in 0..self.tp_size {
                    let off = (rank * cnt + local_r) * self.local_vocab;
                    let take = self
                        .vocab_size
                        .saturating_sub(full_row.len())
                        .min(self.local_vocab);
                    for &bits in &st.logits_bf16_readback[off..off + take] {
                        full_row.push(bf16::from_bits(bits).to_f32());
                    }
                }
                out.push(full_row);
            }
            cur = r_end;
        }
        Ok(out)
    }

    fn eval_lm_head_chunk(
        &self,
        start_row: usize,
        count: usize,
        readback_host: bool,
    ) -> Result<Vec<Vec<f32>>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        if count > self.arena.dims.lm_head_max_rows {
            return Err(EngineError::Capacity(format!(
                "eval_lm_head_chunk count ({count}) exceeds arena lm_head_max_rows ({})",
                self.arena.dims.lm_head_max_rows
            )));
        }
        if start_row.saturating_add(count) > self.arena.dims.max_rows {
            return Err(EngineError::Capacity(format!(
                "eval_lm_head_chunk range {start_row}..{} exceeds arena max_rows ({})",
                start_row.saturating_add(count),
                self.arena.dims.max_rows
            )));
        }
        let bf16_b = DType::Bf16.byte_size();
        let hidden_ptr = self
            .arena
            .head.final_hidden
            .offset_bytes(start_row * self.model_cfg.hidden_size * bf16_b);
        crate::pipeline::run_dense_linear(
            self.exl3_main.as_ref(),
            self.main_stream,
            hidden_ptr,
            &self.lm_head,
            self.arena.head.lm_head_logits,
            count,
        )?;
        let all_gathered = self.tp_size > 1;
        if all_gathered {
            self.comm.all_gather_bytes(
                self.main_stream,
                self.arena.head.lm_head_logits,
                self.arena.head.lm_head_logits_full,
                count * self.local_vocab * bf16_b,
            )?;
        }
        if !readback_host {
            return Ok(Vec::new());
        }
        self.read_target_logits_slice(0, count, count, all_gathered)
    }

    fn capture_swa_pages(&self, captures: &[SwaPageCapture]) -> Result<()> {
        self.capture_swa_page_batch(captures)
    }

    fn on_prefill_final(&self, entry: &StepSeqEntry, last_block_hash: Option<u64>) -> Result<()> {
        // `entry.prefill_swa_captures` already captured all verified `b - 128 .. b` pages via
        // `capture_swa_pages`. If a direct caller omitted `prefill_swa_captures`, fall back to
        // capturing the terminal `repeat_block_hash`/`full_block_hash` page cleanly.
        if !entry.prefill_swa_captures.is_empty() {
            return Ok(());
        }
        let mut fallback = Vec::new();
        let repeat_blocks = entry.prompt_len.saturating_sub(1) / SWA_PAGE_TOKENS;
        let full_blocks = entry.prompt_len / SWA_PAGE_TOKENS;
        if repeat_blocks > 0 && repeat_blocks <= entry.block_table.len() {
            if let Some(h) = entry.repeat_block_hash.or_else(|| {
                if repeat_blocks == full_blocks {
                    last_block_hash
                } else {
                    None
                }
            }) {
                fallback.push(SwaPageCapture {
                    swa_ring_slot: entry.swa_ring_slot,
                    logical_block: repeat_blocks - 1,
                    phys_block: entry.block_table[repeat_blocks - 1],
                    block_hash: h,
                });
            }
        }
        if full_blocks > repeat_blocks && full_blocks <= entry.block_table.len() {
            if let Some(h) = entry.full_block_hash.or(last_block_hash) {
                fallback.push(SwaPageCapture {
                    swa_ring_slot: entry.swa_ring_slot,
                    logical_block: full_blocks - 1,
                    phys_block: entry.block_table[full_blocks - 1],
                    block_hash: h,
                });
            }
        }
        self.capture_swa_page_batch(&fallback)
    }

    fn verified_swa_prefix_tokens(&self, _matched_blocks: &[(u32, usize)]) -> Option<usize> {
        // Without a block hash, refuse unverified hits so recycled physical blocks cannot alias.
        Some(0)
    }

    fn verified_swa_prefix_tokens_hashed(
        &self,
        matched_blocks: &[(u32, u64, usize)],
    ) -> Option<usize> {
        let Ok(st) = self.staging.lock() else {
            return Some(0);
        };
        let best = verify_swa_page_chain(
            matched_blocks,
            self.model_cfg.sliding_window,
            SWA_PAGE_TOKENS,
            |phys, hash| st.swa_cache.contains((phys, hash)),
        );
        Some(best)
    }

    fn stage_draft_inputs(
        &self,
        draft_entries: &[DraftSeqInput],
        bucket_rows: usize,
        mask_token_id: u32,
        n_spec: usize,
    ) -> Result<()> {
        let num_reqs = draft_entries.len();
        if num_reqs > self.arena.dims.max_reqs {
            return Err(EngineError::Capacity(format!(
                "stage_draft_inputs num_reqs ({num_reqs}) exceeds ScratchArena max_reqs ({})",
                self.arena.dims.max_reqs
            )));
        }
        let eff_width = |e: &DraftSeqInput| -> usize {
            if e.draft_width > 0 {
                e.draft_width.min(n_spec)
            } else {
                n_spec
            }
        };
        let active_rows: usize = draft_entries.iter().map(eff_width).sum();
        let rows = bucket_rows.max(active_rows);
        if rows > self.arena.dims.draft_max_rows || rows > self.arena.dims.max_rows {
            return Err(EngineError::Capacity(format!(
                "stage_draft_inputs rows ({rows}) exceeds arena draft_max_rows ({})",
                self.arena.dims.draft_max_rows
            )));
        }

        let mut st = self.staging.lock().map_err(|_| EngineError::Cuda {
            op: "stage_draft_inputs".to_owned(),
            code: -1,
            message: "staging mutex poisoned".to_owned(),
        })?;

        let slot = st.slab.acquire_h2d_slot()?;
        let mut swa_bt_copies: Vec<(usize, usize, usize)> = Vec::new();
        {
            let HostStagingScratch {
                slab,
                swa_cache,
                gpu_swa_bt_slot,
                gpu_swa_bt_valid,
                ..
            } = &mut *st;
            let views = slab.slot_views_mut(slot);
            views.cu_seqlens_q[0] = 0;

            let mut cursor = 0usize;
            for (req_idx, entry) in draft_entries.iter().enumerate() {
                let k_r = eff_width(entry);
                views.draft_anchor_tokens[req_idx] = entry.anchor_token;
                views.draft_req_n_spec[req_idx] = k_r as i32;
                views.draft_req_row_offsets[req_idx] = cursor as i32;

                let seq_len = entry.anchor_pos + k_r;
                views.seq_lens[req_idx] = seq_len as i32;
                let num_logical_blocks =
                    seq_len.div_ceil(SWA_PAGE_TOKENS).min(self.max_blocks_per_seq);
                if let Some((lo, hi)) = diff_swa_block_table_range(
                    gpu_swa_bt_slot[req_idx],
                    gpu_swa_bt_valid[req_idx],
                    entry.swa_ring_slot,
                    num_logical_blocks,
                ) {
                    self.stage_swa_block_table_range(
                        views.swa_bt,
                        req_idx,
                        entry.swa_ring_slot,
                        lo,
                        hi,
                    );
                    swa_bt_copies.push((req_idx, lo, hi));
                }

                let ring_tok_base = entry.swa_ring_slot * self.swa_ring_tokens_per_seq;
                let mut swa_ops = self.swa_copy_ops();
                let mut last_checked_rp = usize::MAX;
                for step in 0..k_r {
                    let row = cursor + step;
                    let pos = entry.anchor_pos + step;
                    let ring_tok = ring_tok_base + (pos % self.swa_ring_tokens_per_seq);
                    let ring_page = ring_tok / SWA_PAGE_TOKENS;
                    if ring_page != last_checked_rp {
                        swa_cache.wait_before_ring_write(ring_page, &mut swa_ops)?;
                        last_checked_rp = ring_page;
                    }
                    views.input_ids[row] = if step == 0 {
                        i64::from(entry.anchor_token)
                    } else {
                        i64::from(mask_token_id)
                    };
                    views.positions[row] = pos as i64;
                    views.padding_mask[row] = 0;
                    views.slot_mapping[row] = ring_tok as i64;
                }
                // Stage step-0 Markov embed (`prev = anchor_token`).
                let tok = (entry.anchor_token as usize).min(self.vocab_size.saturating_sub(1));
                let emb_src = &self.markov_embed_host[tok * MARKOV_RANK..(tok + 1) * MARKOV_RANK];
                views.draft_markov_embed[req_idx * MARKOV_RANK..(req_idx + 1) * MARKOV_RANK]
                    .copy_from_slice(emb_src);

                cursor += k_r;
                views.cu_seqlens_q[req_idx + 1] = cursor as i32;
            }

            for row in cursor..rows {
                views.input_ids[row] = 0;
                views.positions[row] = 0;
                views.padding_mask[row] = 1;
                views.suppress_eos[row] = 0;
                views.slot_mapping[row] = -1;
            }
            for r in (num_reqs + 1)..=self.arena.dims.max_reqs {
                views.cu_seqlens_q[r] = cursor as i32;
            }
            for r in num_reqs..self.arena.dims.max_reqs {
                views.seq_lens[r] = 0;
            }
        }

        let stream = self.main_stream;
        // Call 1: ONE coalesced pinned H2D covering `input_ids .. slot_mapping`.
        dsv4_cuda::memcpy_h2d_async(
            self.arena.inputs.input_ids,
            st.slab.draft_step_control_bytes(slot, rows),
            stream,
        )?;
        // Call 2: ONE coalesced pinned H2D covering `draft_markov_embed .. draft_req_row_offsets`.
        if num_reqs > 0 {
            dsv4_cuda::memcpy_h2d_async(
                self.arena.draft.markov_embed,
                st.slab.draft_meta_bytes(slot, num_reqs),
                stream,
            )?;
        }
        // Incremental SWA block-table delta copies (0 calls when SWA block tables already resident).
        let i32_b = DType::I32.byte_size();
        for &(req_idx, lo, hi) in &swa_bt_copies {
            let elem_start = req_idx * self.max_blocks_per_seq + lo;
            let elem_count = hi - lo;
            dsv4_cuda::memcpy_h2d_async(
                self.arena.inputs.block_tables.offset_bytes(elem_start * i32_b),
                st.slab.swa_bt_slice_bytes(slot, elem_start, elem_count),
                stream,
            )?;
        }
        st.slab.record_h2d_slot(slot, stream)?;

        // Commit SWA block-table shadows strictly AFTER all pinned H2D copies succeed.
        for (req_idx, entry) in draft_entries.iter().enumerate() {
            let k_r = eff_width(entry);
            let seq_len = entry.anchor_pos + k_r;
            let num_logical_blocks =
                seq_len.div_ceil(SWA_PAGE_TOKENS).min(self.max_blocks_per_seq);
            if st.gpu_swa_bt_slot[req_idx] == entry.swa_ring_slot {
                st.gpu_swa_bt_valid[req_idx] =
                    st.gpu_swa_bt_valid[req_idx].max(num_logical_blocks);
            } else {
                st.gpu_swa_bt_slot[req_idx] = entry.swa_ring_slot;
                st.gpu_swa_bt_valid[req_idx] = num_logical_blocks;
            }
        }
        Ok(())
    }

    fn finish_draft_proposals(
        &self,
        draft_entries: &[DraftSeqInput],
        n_spec: usize,
        confgate: &ConfGateConfig,
    ) -> Result<Vec<(DraftProposal, i32)>> {
        self.finish_draft_proposals_budgeted(draft_entries, n_spec, confgate, usize::MAX)
    }

    fn finish_persistent_draft_proposals(
        &self,
        draft_entries: &[DraftSeqInput],
        max_n_spec: usize,
        confgate: &ConfGateConfig,
        max_verify_rows: usize,
    ) -> Result<Vec<(DraftProposal, i32)>> {
        let num_reqs = draft_entries.len();
        if num_reqs == 0 || max_n_spec == 0 {
            return Ok(Vec::new());
        }
        let eff_width = |e: &DraftSeqInput| -> usize {
            if e.draft_width > 0 {
                e.draft_width.min(max_n_spec)
            } else {
                max_n_spec
            }
        };
        let total_slots = num_reqs * max_n_spec;
        let stream = self.main_stream;
        let mut st = self.staging.lock().map_err(|_| EngineError::Cuda {
            op: "finish_persistent_draft_proposals".to_owned(),
            code: -1,
            message: "staging mutex poisoned".to_owned(),
        })?;
        // ONE coalesced pinned D2H covering contiguous `draft_out_tokens .. draft_out_log_q_max`
        // (`<= 416 B` total) + ONE stream sync (zero pageable driver staging!).
        dsv4_cuda::memcpy_d2h_async(
            st.slab.draft_out_rb_bytes_mut(total_slots)?,
            self.arena.draft.out_tokens,
            stream,
        )?;
        stream.sync()?;
        st.slab.mark_all_slots_complete();
        self.check_comm_health()?;

        let (out_tokens, out_logq) = st.slab.draft_out_rb_slices(total_slots);
        let mut proposals: Vec<DraftProposal> = Vec::with_capacity(num_reqs);
        for (r, entry) in draft_entries.iter().enumerate() {
            let k_r = eff_width(entry);
            let base = r * max_n_spec;
            proposals.push(DraftProposal {
                draft_tokens: out_tokens[base..base + k_r].to_vec(),
                draft_logits: Vec::new(),
                log_q_max: out_logq[base..base + k_r].to_vec(),
            });
        }
        let log_q_refs: Vec<&[f32]> = proposals.iter().map(|p| p.log_q_max.as_slice()).collect();
        let caps = confgate.compute_batch_caps_budgeted(&log_q_refs, max_verify_rows);
        Ok(proposals
            .into_iter()
            .zip(caps)
            .map(|(p, cap)| (p, cap as i32))
            .collect())
    }

    fn finish_draft_proposals_budgeted(
        &self,
        draft_entries: &[DraftSeqInput],
        n_spec: usize,
        confgate: &ConfGateConfig,
        max_verify_rows: usize,
    ) -> Result<Vec<(DraftProposal, i32)>> {
        let num_reqs = draft_entries.len();
        if num_reqs == 0 || n_spec == 0 {
            return Ok(Vec::new());
        }
        let eff_width = |e: &DraftSeqInput| -> usize {
            if e.draft_width > 0 {
                e.draft_width.min(n_spec)
            } else {
                n_spec
            }
        };
        let mut req_widths = Vec::with_capacity(num_reqs);
        let mut req_row_offsets = Vec::with_capacity(num_reqs);
        let mut cur_row = 0usize;
        for entry in draft_entries {
            let w = eff_width(entry);
            req_row_offsets.push(cur_row);
            req_widths.push(w);
            cur_row += w;
        }
        let bf16_b = DType::Bf16.byte_size();
        let stream = self.main_stream;
        let vocab_offset = self.comm.tp_rank() * self.local_vocab;
        let local_cols = self
            .vocab_size
            .saturating_sub(vocab_offset)
            .min(self.local_vocab);
        let all_greedy = draft_entries.iter().all(|e| e.temperature <= 0.0);
        let all_stochastic_batched = !all_greedy
            && num_reqs <= self.arena.dims.lm_head_max_rows
            && draft_entries.iter().all(|e| e.temperature > 0.0);

        let mut proposals: Vec<DraftProposal> = (0..num_reqs)
            .map(|r| DraftProposal {
                draft_tokens: Vec::with_capacity(req_widths[r]),
                draft_logits: Vec::with_capacity(req_widths[r]),
                log_q_max: Vec::with_capacity(req_widths[r]),
            })
            .collect();

        let mut st = self.staging.lock().map_err(|_| EngineError::Cuda {
            op: "finish_draft_proposals".to_owned(),
            code: -1,
            message: "staging mutex poisoned".to_owned(),
        })?;

        for step_idx in 0..n_spec {
            let h2d_slot = if step_idx + 1 < n_spec {
                let s = st.slab.acquire_h2d_slot()?;
                st.slab.draft_markov_embed_mut(s)[..num_reqs * MARKOV_RANK].fill(0);
                s
            } else {
                0
            };
            if all_greedy {
                // Single-pass GPU `bf16_add_row_reduce_lse` for greedy drafting: fuses
                // `base + bias -> (argmax_id + vocab_offset, max_logit, logsumexp)` directly
                // into 16 B/req packed slots (eliminating 129,280-vocab D2H + CPU scan!).
                for r in 0..num_reqs {
                    if step_idx >= req_widths[r] {
                        continue;
                    }
                    let base_row = self
                        .arena
                        .draft.base_logits
                        .offset_bytes((req_row_offsets[r] + step_idx) * self.local_vocab * bf16_b);
                    let bias_row = self
                        .arena
                        .draft.markov_bias
                        .offset_bytes(r * self.local_vocab * bf16_b);
                    let slot = self
                        .arena
                        .draft.markov_reduce_local
                        .offset_bytes(r * MARKOV_REDUCE_SLOT_BYTES);
                    if local_cols > 0 {
                        self.exl3_main.bf16_add_row_reduce_lse(
                            stream,
                            base_row,
                            bias_row,
                            slot,
                            slot.offset_bytes(4),
                            slot.offset_bytes(8),
                            1,
                            local_cols,
                            vocab_offset,
                        )?;
                    }
                }

                let send_bytes = num_reqs * MARKOV_REDUCE_SLOT_BYTES;
                let read_ptr = if self.tp_size > 1 {
                    self.comm.all_gather_bytes(
                        stream,
                        self.arena.draft.markov_reduce_local,
                        self.arena.draft.markov_reduce_gather,
                        send_bytes,
                    )?;
                    self.arena.draft.markov_reduce_gather
                } else {
                    self.arena.draft.markov_reduce_local
                };

                let words = self.tp_size * num_reqs * 4;
                dsv4_cuda::memcpy_d2h_async(
                    st.slab.markov_reduce_rb_bytes_mut(words)?,
                    read_ptr,
                    stream,
                )?;
                stream.sync()?;
                st.slab.mark_all_slots_complete();
                self.check_comm_health()?;

                let mut partials = Vec::with_capacity(self.tp_size);
                for r in 0..num_reqs {
                    if step_idx >= req_widths[r] {
                        continue;
                    }
                    partials.clear();
                    {
                        let rb = st.slab.markov_reduce_rb_slice(words);
                        for rank in 0..self.tp_size {
                            if rank * self.local_vocab >= self.vocab_size {
                                continue;
                            }
                            let off = (rank * num_reqs + r) * 4;
                            partials.push(MarkovShardReduce {
                                argmax_id: (rb[off] as i32).max(0) as u32,
                                max_logit: f32::from_bits(rb[off + 1]),
                                logsumexp: f32::from_bits(rb[off + 2]),
                            });
                        }
                    }
                    let reduced = combine_tp_markov_reduce(&partials)?;
                    let picked = reduced.argmax_id;
                    proposals[r].draft_tokens.push(picked);
                    proposals[r].log_q_max.push(reduced.log_q_max);

                    if step_idx + 1 < req_widths[r] {
                        let tok = (picked as usize).min(self.vocab_size.saturating_sub(1));
                        let emb_src =
                            &self.markov_embed_host[tok * MARKOV_RANK..(tok + 1) * MARKOV_RANK];
                        st.slab.draft_markov_embed_mut(h2d_slot)
                            [r * MARKOV_RANK..(r + 1) * MARKOV_RANK]
                            .copy_from_slice(emb_src);
                    }
                }
            } else if all_stochastic_batched {
                // Batched stochastic (`temperature > 0`) Markov step: accumulate `bias += base`
                // directly into contiguous `draft_markov_bias[num_reqs, local_vocab]`, perform ONE
                // RoCE all-gather + ONE D2H + ONE stream sync across all `num_reqs` (instead of
                // `num_reqs` separate AGs & syncs), and fuse `T=1` `log_q_max` with softmax.
                for r in 0..num_reqs {
                    if step_idx >= req_widths[r] {
                        continue;
                    }
                    let base_row = self
                        .arena
                        .draft.base_logits
                        .offset_bytes((req_row_offsets[r] + step_idx) * self.local_vocab * bf16_b);
                    let bias_row = self
                        .arena
                        .draft.markov_bias
                        .offset_bytes(r * self.local_vocab * bf16_b);
                    self.exl3_main
                        .bf16_add_inplace(stream, bias_row, base_row, self.local_vocab)?;
                }
                let read_ptr = if self.tp_size > 1 {
                    self.comm.all_gather_bytes(
                        stream,
                        self.arena.draft.markov_bias,
                        self.arena.head.lm_head_logits_full,
                        num_reqs * self.local_vocab * bf16_b,
                    )?;
                    self.arena.head.lm_head_logits_full
                } else {
                    self.arena.draft.markov_bias
                };
                let total_elems = self.tp_size * num_reqs * self.local_vocab;
                st.logits_bf16_readback.resize(total_elems, 0);
                dsv4_cuda::memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut st.logits_bf16_readback[..total_elems]),
                    read_ptr,
                    stream,
                )?;
                stream.sync()?;
                st.slab.mark_all_slots_complete();
                self.check_comm_health()?;

                for (r, entry) in draft_entries.iter().enumerate() {
                    if step_idx >= req_widths[r] {
                        continue;
                    }
                    let mut logits_f32 = Vec::with_capacity(self.vocab_size);
                    for rank in 0..self.tp_size {
                        let off = (rank * num_reqs + r) * self.local_vocab;
                        let take = self
                            .vocab_size
                            .saturating_sub(logits_f32.len())
                            .min(self.local_vocab);
                        for &bits in &st.logits_bf16_readback[off..off + take] {
                            logits_f32.push(bf16::from_bits(bits).to_f32());
                        }
                    }
                    let (probs, log_q_max) =
                        softmax_with_temperature_and_log_q_max(&logits_f32, entry.temperature)?;
                    let mut rng = StepRng::new(
                        entry.seed.unwrap_or(0),
                        entry.anchor_pos + 1 + step_idx,
                        0xD5A2F,
                    );
                    let tok = sample_categorical(&probs, rng.next_f64());
                    proposals[r].draft_tokens.push(tok);
                    proposals[r].log_q_max.push(log_q_max);
                    proposals[r].draft_logits.push(logits_f32);

                    if step_idx + 1 < req_widths[r] {
                        let t_idx = (tok as usize).min(self.vocab_size.saturating_sub(1));
                        let emb_src =
                            &self.markov_embed_host[t_idx * MARKOV_RANK..(t_idx + 1) * MARKOV_RANK];
                        st.slab.draft_markov_embed_mut(h2d_slot)
                            [r * MARKOV_RANK..(r + 1) * MARKOV_RANK]
                            .copy_from_slice(emb_src);
                    }
                }
            } else {
                // Mixed or stochastic (`temperature > 0`) batch: greedy entries still use the
                // 16 B/req GPU `bf16_add_row_reduce_lse` fast path, while stochastic entries keep
                // full-vocab `draft_logits` for exact lossless residual rejection sampling.
                let full_len = self.tp_size * self.local_vocab;
                let mut partials = Vec::with_capacity(self.tp_size);

                for (r, entry) in draft_entries.iter().enumerate() {
                    if step_idx >= req_widths[r] {
                        continue;
                    }
                    let base_row = self
                        .arena
                        .draft.base_logits
                        .offset_bytes((req_row_offsets[r] + step_idx) * self.local_vocab * bf16_b);
                    let bias_row = self
                        .arena
                        .draft.markov_bias
                        .offset_bytes(r * self.local_vocab * bf16_b);

                    let picked = if entry.temperature <= 0.0 {
                        let slot = self.arena.draft.markov_reduce_local;
                        if local_cols > 0 {
                            self.exl3_main.bf16_add_row_reduce_lse(
                                stream,
                                base_row,
                                bias_row,
                                slot,
                                slot.offset_bytes(4),
                                slot.offset_bytes(8),
                                1,
                                local_cols,
                                vocab_offset,
                            )?;
                        }
                        let read_ptr = if self.tp_size > 1 {
                            self.comm.all_gather_bytes(
                                stream,
                                slot,
                                self.arena.draft.markov_reduce_gather,
                                MARKOV_REDUCE_SLOT_BYTES,
                            )?;
                            self.arena.draft.markov_reduce_gather
                        } else {
                            slot
                        };
                        let words = self.tp_size * 4;
                        dsv4_cuda::memcpy_d2h_async(
                            st.slab.markov_reduce_rb_bytes_mut(words)?,
                            read_ptr,
                            stream,
                        )?;
                        stream.sync()?;
                        st.slab.mark_all_slots_complete();
                        self.check_comm_health()?;

                        partials.clear();
                        {
                            let rb = st.slab.markov_reduce_rb_slice(words);
                            for rank in 0..self.tp_size {
                                if rank * self.local_vocab >= self.vocab_size {
                                    continue;
                                }
                                let off = rank * 4;
                                partials.push(MarkovShardReduce {
                                    argmax_id: (rb[off] as i32).max(0) as u32,
                                    max_logit: f32::from_bits(rb[off + 1]),
                                    logsumexp: f32::from_bits(rb[off + 2]),
                                });
                            }
                        }
                        let reduced = combine_tp_markov_reduce(&partials)?;
                        proposals[r].draft_tokens.push(reduced.argmax_id);
                        proposals[r].log_q_max.push(reduced.log_q_max);
                        reduced.argmax_id
                    } else {
                        self.exl3_main
                            .bf16_add_inplace(stream, base_row, bias_row, self.local_vocab)?;
                        let read_ptr = if self.tp_size > 1 {
                            self.comm.all_gather_bytes(
                                stream,
                                base_row,
                                self.arena.head.lm_head_logits_full,
                                self.local_vocab * bf16_b,
                            )?;
                            self.arena.head.lm_head_logits_full
                        } else {
                            base_row
                        };
                        st.logits_bf16_readback.resize(full_len, 0);
                        dsv4_cuda::memcpy_d2h_async(
                            bytemuck::cast_slice_mut(&mut st.logits_bf16_readback[..full_len]),
                            read_ptr,
                            stream,
                        )?;
                        stream.sync()?;
                        st.slab.mark_all_slots_complete();
                        self.check_comm_health()?;

                        let mut logits_f32 = Vec::with_capacity(self.vocab_size);
                        for &bits in &st.logits_bf16_readback[..self.vocab_size.min(full_len)] {
                            logits_f32.push(bf16::from_bits(bits).to_f32());
                        }
                        let (probs, log_q_max) =
                            softmax_with_temperature_and_log_q_max(&logits_f32, entry.temperature)?;
                        let mut rng = StepRng::new(
                            entry.seed.unwrap_or(0),
                            entry.anchor_pos + 1 + step_idx,
                            0xD5A2F,
                        );
                        let tok = sample_categorical(&probs, rng.next_f64());
                        proposals[r].draft_tokens.push(tok);
                        proposals[r].log_q_max.push(log_q_max);
                        proposals[r].draft_logits.push(logits_f32);
                        tok
                    };

                    // Stage `markov_embed[picked]` for next sequential Markov step.
                    if step_idx + 1 < req_widths[r] {
                        let tok = (picked as usize).min(self.vocab_size.saturating_sub(1));
                        let emb_src =
                            &self.markov_embed_host[tok * MARKOV_RANK..(tok + 1) * MARKOV_RANK];
                        st.slab.draft_markov_embed_mut(h2d_slot)
                            [r * MARKOV_RANK..(r + 1) * MARKOV_RANK]
                            .copy_from_slice(emb_src);
                    }
                }
            }

            // Launch next Markov step bias projection `markov_head(markov_embed[picked])`.
            if step_idx + 1 < n_spec {
                dsv4_cuda::memcpy_h2d_async(
                    self.arena.draft.markov_embed,
                    st.slab.draft_markov_embed_bytes(h2d_slot, num_reqs),
                    stream,
                )?;
                st.slab.record_h2d_slot(h2d_slot, stream)?;
                self.exl3_main.bf16_row_gemv(
                    stream,
                    self.arena.draft.markov_embed,
                    self.markov_head_dev,
                    self.arena.draft.markov_bias,
                    num_reqs,
                    MARKOV_RANK,
                    self.local_vocab,
                    false,
                )?;
            }
        }

        let log_q_refs: Vec<&[f32]> = proposals.iter().map(|p| p.log_q_max.as_slice()).collect();
        let caps = confgate.compute_batch_caps_budgeted(&log_q_refs, max_verify_rows);
        let out = proposals
            .into_iter()
            .zip(caps)
            .map(|(p, cap)| (p, cap as i32))
            .collect();
        Ok(out)
    }

    fn synchronize(&self) -> Result<()> {
        self.main_stream.sync()?;
        if let Ok(mut st) = self.staging.lock() {
            st.slab.mark_all_slots_complete();
        }
        self.swa_copy_stream.sync()?;
        self.check_comm_health()
    }

    fn profile_step_begin(
        &self,
        step_id: u64,
        kind: StepKind,
        active_rows: usize,
        bucket_rows: usize,
        all_greedy: bool,
    ) {
        let Some(ref prof_mtx) = self.profiler else {
            return;
        };
        if let Ok(mut p) = prof_mtx.lock() {
            let now = Instant::now();
            p.step_id = step_id;
            p.kind = kind;
            p.active_rows = active_rows;
            p.bucket_rows = bucket_rows;
            p.verify_cap = None;
            p.all_greedy = all_greedy;
            p.graph_hit = false;
            p.draft_graph_hit = false;
            p.has_draft = false;
            p.t_step_start = now;
            p.t_after_fwd = now;
            p.t_after_sample = now;
            p.t_after_draft_fwd = now;
            p.stage_ms = 0.0;
            p.fwd_ms = 0.0;
            p.sample_ms = 0.0;
            p.draft_stage_ms = 0.0;
            p.draft_fwd_ms = 0.0;
        }
    }

    fn profile_set_verify_cap(&self, verify_cap: Option<usize>) {
        let Some(ref prof_mtx) = self.profiler else {
            return;
        };
        if let Ok(mut p) = prof_mtx.lock() {
            p.verify_cap = verify_cap;
        }
    }

    fn profile_mark_forward_start(&self) {
        let Some(ref prof_mtx) = self.profiler else {
            return;
        };
        if let Ok(mut p) = prof_mtx.lock() {
            p.stage_ms = p.t_step_start.elapsed().as_secs_f64() * 1e3;
            let _ = p.ev_fwd_start.record(self.main_stream);
        }
    }

    fn profile_mark_forward_end(&self, graph_hit: bool) {
        let Some(ref prof_mtx) = self.profiler else {
            return;
        };
        if let Ok(mut p) = prof_mtx.lock() {
            p.graph_hit = graph_hit;
            let _ = p.ev_fwd_end.record(self.main_stream);
            let _ = p.ev_fwd_end.sync();
            p.fwd_ms = p.ev_fwd_start.elapsed_ms(p.ev_fwd_end).unwrap_or(0.0) as f64;
            p.t_after_fwd = Instant::now();
        }
    }

    fn profile_mark_sample_end(&self) {
        let Some(ref prof_mtx) = self.profiler else {
            return;
        };
        if let Ok(mut p) = prof_mtx.lock() {
            p.sample_ms = p.t_after_fwd.elapsed().as_secs_f64() * 1e3;
            p.t_after_sample = Instant::now();
        }
    }

    fn profile_mark_draft_start(&self) {
        let Some(ref prof_mtx) = self.profiler else {
            return;
        };
        if let Ok(mut p) = prof_mtx.lock() {
            p.draft_stage_ms = p.t_after_sample.elapsed().as_secs_f64() * 1e3;
            p.has_draft = true;
            let _ = p.ev_draft_start.record(self.main_stream);
        }
    }

    fn profile_mark_draft_fwd_end(&self, draft_graph_hit: bool) {
        let Some(ref prof_mtx) = self.profiler else {
            return;
        };
        if let Ok(mut p) = prof_mtx.lock() {
            p.draft_graph_hit = draft_graph_hit;
            let _ = p.ev_draft_fwd_end.record(self.main_stream);
            let _ = p.ev_draft_fwd_end.sync();
            p.draft_fwd_ms = p
                .ev_draft_start
                .elapsed_ms(p.ev_draft_fwd_end)
                .unwrap_or(0.0) as f64;
            p.t_after_draft_fwd = Instant::now();
        }
    }

    fn profile_step_end(&self, draft_reqs: usize) {
        let Some(ref prof_mtx) = self.profiler else {
            return;
        };
        if let Ok(p) = prof_mtx.lock() {
            let draft_markov_ms = if p.has_draft {
                p.t_after_draft_fwd.elapsed().as_secs_f64() * 1e3
            } else {
                0.0
            };
            let draft_ms = p.draft_fwd_ms + draft_markov_ms;
            let step_total_ms = p.t_step_start.elapsed().as_secs_f64() * 1e3;
            let (kind_str, prefill_ms, verify_ms) = match p.kind {
                StepKind::PrefillChunk => ("prefill", p.fwd_ms, 0.0),
                StepKind::DecodeVerify => ("decode_verify", 0.0, p.fwd_ms),
            };
            tracing::info!(
                step_id = p.step_id,
                tp_rank = self.tp_rank,
                kind = kind_str,
                batch_rows = p.bucket_rows,
                active_rows = p.active_rows,
                verify_cap = p.verify_cap.map(|c| c as i32).unwrap_or(-1),
                graph_hit = p.graph_hit,
                all_greedy = p.all_greedy,
                stage_ms = format_args!("{:.3}", p.stage_ms),
                prefill_ms = format_args!("{:.3}", prefill_ms),
                verify_ms = format_args!("{:.3}", verify_ms),
                sample_ms = format_args!("{:.3}", p.sample_ms),
                draft_reqs,
                draft_graph_hit = p.draft_graph_hit,
                draft_stage_ms = format_args!("{:.3}", p.draft_stage_ms),
                draft_fwd_ms = format_args!("{:.3}", p.draft_fwd_ms),
                draft_markov_ms = format_args!("{:.3}", draft_markov_ms),
                draft_ms = format_args!("{:.3}", draft_ms),
                step_total_ms = format_args!("{:.3}", step_total_ms),
                "DSV4_PROFILE_STEP"
            );
        }
    }
}
