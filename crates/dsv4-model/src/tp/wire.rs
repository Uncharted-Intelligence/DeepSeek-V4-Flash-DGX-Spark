// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Compact little-endian binary wire framing and lockstep `block_table` delta cache.

use super::{DraftSeqInput, StepKind, StepPlan, StepSeqEntry, SwaPageCapture};
use dsv4_core::{EngineError, Result};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Explicitly tagged control-plane frame preventing any StepPlan/DraftReqs/DraftPlan/Caps/Sync stream desync.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) enum TpFrame {
    StepPlan(Option<StepPlan>),
    DraftReqs(usize),
    DraftPlan(Vec<DraftSeqInput>),
    Caps(Vec<i32>),
    /// Worker -> rank 0 scalar contribution (e.g. `local_num_blocks` or barrier arrival).
    SyncScalarUp(usize),
    /// Rank 0 -> workers reduced scalar (`min_r(local_val)`).
    SyncScalarDown(usize),
}

/// Borrowed mirror of `TpFrame` so rank 0 serializes directly onto the wire with zero extra clones.
pub(crate) enum TpFrameRef<'a> {
    StepPlan(Option<&'a StepPlan>),
    DraftReqs(usize),
    DraftPlan(&'a [DraftSeqInput]),
    Caps(&'a [i32]),
    SyncScalarUp(usize),
    SyncScalarDown(usize),
}

const TP_WIRE_VERSION: u8 = 1;
const TAG_STEP_PLAN: u8 = 0;
const TAG_DRAFT_REQS: u8 = 1;
const TAG_DRAFT_PLAN: u8 = 2;
const TAG_CAPS: u8 = 3;
const TAG_SYNC_SCALAR_UP: u8 = 4;
const TAG_SYNC_SCALAR_DOWN: u8 = 5;

const BT_MODE_FULL: u8 = 0;
const BT_MODE_UNCHANGED: u8 = 1;
const BT_MODE_APPEND: u8 = 2;
const BT_MODE_PATCH: u8 = 3;

const BLOCK_TABLE_CACHE_CAPACITY: usize = 64;

/// Deterministic lockstep `seq_id -> block_table` cache shared identically by rank 0 and worker
/// ranks over an ordered TCP stream so long-context decode (`244K` = `3,840` blocks/seq) sends
/// 1-byte `UNCHANGED` or 9-byte `APPEND` deltas instead of full block tables every step.
#[derive(Debug, Default, Clone)]
pub(crate) struct BlockTableDeltaCache {
    entries: VecDeque<(u64, Vec<u32>)>,
}

impl BlockTableDeltaCache {
    pub(crate) fn new() -> Self {
        Self {
            entries: VecDeque::with_capacity(BLOCK_TABLE_CACHE_CAPACITY),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    fn get(&self, seq_id: u64) -> Option<&[u32]> {
        self.entries
            .iter()
            .rev()
            .find(|(id, _)| *id == seq_id)
            .map(|(_, bt)| bt.as_slice())
    }

    fn upsert(&mut self, seq_id: u64, block_table: &[u32]) {
        if let Some(pos) = self.entries.iter().rposition(|(id, _)| *id == seq_id) {
            if pos + 1 == self.entries.len() && self.entries[pos].1.as_slice() == block_table {
                return;
            }
            let (id, mut buf) = self.entries.remove(pos).expect("valid index");
            if buf.as_slice() != block_table {
                buf.clear();
                buf.extend_from_slice(block_table);
            }
            self.entries.push_back((id, buf));
            return;
        }
        if self.entries.len() >= BLOCK_TABLE_CACHE_CAPACITY {
            let (_, mut recycled) = self.entries.pop_front().expect("non-empty cache");
            recycled.clear();
            recycled.extend_from_slice(block_table);
            self.entries.push_back((seq_id, recycled));
        } else {
            self.entries.push_back((seq_id, block_table.to_vec()));
        }
    }
}

struct BinWriter<'a> {
    out: &'a mut Vec<u8>,
}

impl<'a> BinWriter<'a> {
    #[inline]
    fn new(out: &'a mut Vec<u8>) -> Self {
        Self { out }
    }

    #[inline]
    fn push_u8(&mut self, v: u8) {
        self.out.push(v);
    }

    #[inline]
    fn push_bool(&mut self, v: bool) {
        self.out.push(u8::from(v));
    }

    #[inline]
    fn push_u32(&mut self, v: u32) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn push_f32(&mut self, v: f32) {
        self.push_u32(v.to_bits());
    }

    #[inline]
    fn push_u64(&mut self, v: u64) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn push_usize(&mut self, v: usize) {
        self.push_u64(v as u64);
    }

    #[inline]
    fn push_len(&mut self, len: usize) -> Result<()> {
        let len_u32 = u32::try_from(len).map_err(|_| EngineError::Comm {
            op: "encode_tp_frame".to_owned(),
            reason: format!("sequence length {len} exceeds u32::MAX"),
        })?;
        self.push_u32(len_u32);
        Ok(())
    }

    #[inline]
    fn push_opt_u64(&mut self, v: Option<u64>) {
        match v {
            None => self.push_u8(0),
            Some(x) => {
                self.push_u8(1);
                self.push_u64(x);
            }
        }
    }

    #[inline]
    fn push_opt_usize(&mut self, v: Option<usize>) {
        match v {
            None => self.push_u8(0),
            Some(x) => {
                self.push_u8(1);
                self.push_usize(x);
            }
        }
    }

    fn push_u8_slice(&mut self, s: &[u8]) -> Result<()> {
        self.push_len(s.len())?;
        self.out.extend_from_slice(s);
        Ok(())
    }

    fn push_u32_slice_raw(&mut self, s: &[u32]) {
        #[cfg(target_endian = "little")]
        {
            self.out.extend_from_slice(bytemuck::cast_slice(s));
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &x in s {
                self.push_u32(x);
            }
        }
    }

    fn push_u32_slice(&mut self, s: &[u32]) -> Result<()> {
        self.push_len(s.len())?;
        self.push_u32_slice_raw(s);
        Ok(())
    }

    fn push_i32_slice(&mut self, s: &[i32]) -> Result<()> {
        self.push_len(s.len())?;
        #[cfg(target_endian = "little")]
        {
            self.out.extend_from_slice(bytemuck::cast_slice(s));
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &x in s {
                self.out.extend_from_slice(&x.to_le_bytes());
            }
        }
        Ok(())
    }

    fn push_u64_slice(&mut self, s: &[u64]) -> Result<()> {
        self.push_len(s.len())?;
        #[cfg(target_endian = "little")]
        {
            self.out.extend_from_slice(bytemuck::cast_slice(s));
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &x in s {
                self.push_u64(x);
            }
        }
        Ok(())
    }

    fn push_i64_slice(&mut self, s: &[i64]) -> Result<()> {
        self.push_len(s.len())?;
        #[cfg(target_endian = "little")]
        {
            self.out.extend_from_slice(bytemuck::cast_slice(s));
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &x in s {
                self.out.extend_from_slice(&x.to_le_bytes());
            }
        }
        Ok(())
    }

    fn push_swa_capture(&mut self, cap: &SwaPageCapture) {
        let SwaPageCapture {
            swa_ring_slot,
            logical_block,
            phys_block,
            block_hash,
        } = *cap;
        self.push_usize(swa_ring_slot);
        self.push_usize(logical_block);
        self.push_u32(phys_block);
        self.push_u64(block_hash);
    }

    fn push_block_table_delta(
        &mut self,
        seq_id: u64,
        cur: &[u32],
        cache: &mut BlockTableDeltaCache,
    ) -> Result<()> {
        if let Some(cached) = cache.get(seq_id) {
            if cur == cached {
                self.push_u8(BT_MODE_UNCHANGED);
                cache.upsert(seq_id, cur);
                return Ok(());
            }
            if cur.len() > cached.len() && cur[..cached.len()] == *cached {
                let tail = &cur[cached.len()..];
                self.push_u8(BT_MODE_APPEND);
                self.push_len(tail.len())?;
                self.push_u32_slice_raw(tail);
                cache.upsert(seq_id, cur);
                return Ok(());
            }
            if self.try_push_block_table_patch(cur, cached)? {
                cache.upsert(seq_id, cur);
                return Ok(());
            }
        }
        self.push_u8(BT_MODE_FULL);
        self.push_u32_slice(cur)?;
        cache.upsert(seq_id, cur);
        Ok(())
    }

    fn try_push_block_table_patch(&mut self, cur: &[u32], cached: &[u32]) -> Result<bool> {
        let common = cur.len().min(cached.len());
        let tail_len = cur.len().saturating_sub(cached.len());
        // Patch wins over Full when `9 + 8*k + 4*tail_len < 5 + 4*cur.len()`.
        let max_patches = common / 3;
        let mut patches: Vec<(u32, u32)> = Vec::new();
        for i in 0..common {
            if cur[i] != cached[i] {
                if patches.len() >= max_patches {
                    return Ok(false);
                }
                patches.push((i as u32, cur[i]));
            }
        }
        let patch_bytes = 9usize
            .saturating_add(patches.len().saturating_mul(8))
            .saturating_add(tail_len.saturating_mul(4));
        let full_bytes = 5usize.saturating_add(cur.len().saturating_mul(4));
        if patch_bytes >= full_bytes {
            return Ok(false);
        }
        self.push_u8(BT_MODE_PATCH);
        self.push_len(cur.len())?;
        self.push_len(patches.len())?;
        for (idx, val) in patches {
            self.push_u32(idx);
            self.push_u32(val);
        }
        if tail_len > 0 {
            self.push_u32_slice_raw(&cur[cached.len()..]);
        }
        Ok(true)
    }

    fn push_step_seq_entry(
        &mut self,
        entry: &StepSeqEntry,
        cache: &mut BlockTableDeltaCache,
    ) -> Result<()> {
        let StepSeqEntry {
            seq_id,
            prompt_len,
            cached_tokens,
            start_pos,
            token_ids,
            positions,
            seq_len,
            swa_ring_slot,
            block_table,
            cr1_slot_mapping,
            compressed_slot_mapping,
            cached_block_hash,
            cached_swa_block_hashes,
            repeat_block_hash,
            full_block_hash,
            prefill_swa_captures,
            is_prefill_final,
            draft_tokens,
            verify_cap,
            temperature,
            seed,
            logprobs,
            top_logprobs,
            prompt_logprobs,
            ignore_eos,
            min_tokens,
            max_tokens,
            generated_so_far,
        } = entry;
        self.push_u64(*seq_id);
        self.push_usize(*prompt_len);
        self.push_usize(*cached_tokens);
        self.push_usize(*start_pos);
        self.push_u32_slice(token_ids)?;
        self.push_i64_slice(positions)?;
        self.push_usize(*seq_len);
        self.push_usize(*swa_ring_slot);
        self.push_block_table_delta(*seq_id, block_table, cache)?;
        self.push_i64_slice(cr1_slot_mapping)?;
        self.push_i64_slice(compressed_slot_mapping)?;
        self.push_opt_u64(*cached_block_hash);
        self.push_u64_slice(cached_swa_block_hashes)?;
        self.push_opt_u64(*repeat_block_hash);
        self.push_opt_u64(*full_block_hash);
        self.push_len(prefill_swa_captures.len())?;
        for cap in prefill_swa_captures {
            self.push_swa_capture(cap);
        }
        self.push_bool(*is_prefill_final);
        self.push_u32_slice(draft_tokens)?;
        self.push_usize(*verify_cap);
        self.push_f32(*temperature);
        self.push_opt_u64(*seed);
        self.push_bool(*logprobs);
        self.push_usize(*top_logprobs);
        self.push_opt_usize(*prompt_logprobs);
        self.push_bool(*ignore_eos);
        self.push_usize(*min_tokens);
        self.push_usize(*max_tokens);
        self.push_usize(*generated_so_far);
        Ok(())
    }

    fn push_step_plan(
        &mut self,
        plan: &StepPlan,
        cache: &mut BlockTableDeltaCache,
    ) -> Result<()> {
        let StepPlan {
            step_id,
            kind,
            entries,
            padding_mask,
            graph_bucket_rows,
            yielded_long_prefill,
            pending_cow_copies,
            pending_swa_captures,
        } = plan;
        self.push_u64(*step_id);
        self.push_u8(match *kind {
            StepKind::PrefillChunk => 0,
            StepKind::DecodeVerify => 1,
        });
        self.push_len(entries.len())?;
        for entry in entries {
            self.push_step_seq_entry(entry, cache)?;
        }
        self.push_u8_slice(padding_mask)?;
        self.push_opt_usize(*graph_bucket_rows);
        self.push_bool(*yielded_long_prefill);
        self.push_len(pending_cow_copies.len())?;
        for &(src, dst, valid) in pending_cow_copies {
            self.push_u32(src);
            self.push_u32(dst);
            self.push_usize(valid);
        }
        self.push_len(pending_swa_captures.len())?;
        for cap in pending_swa_captures {
            self.push_swa_capture(cap);
        }
        Ok(())
    }

    fn push_draft_seq_input(&mut self, d: &DraftSeqInput) {
        let DraftSeqInput {
            seq_id,
            swa_ring_slot,
            anchor_token,
            anchor_pos,
            temperature,
            seed,
            draft_width,
        } = *d;
        self.push_u64(seq_id);
        self.push_usize(swa_ring_slot);
        self.push_u32(anchor_token);
        self.push_usize(anchor_pos);
        self.push_f32(temperature);
        self.push_opt_u64(seed);
        self.push_usize(draft_width);
    }
}

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.remaining() {
            return Err(EngineError::Comm {
                op: "decode_tp_frame".to_owned(),
                reason: format!(
                    "truncated binary TP frame: need {n} bytes at offset {}, only {} remain",
                    self.pos,
                    self.remaining()
                ),
            });
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take_bytes(1)?[0])
    }

    #[inline]
    fn read_bool(&mut self) -> Result<bool> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(EngineError::Comm {
                op: "decode_tp_frame".to_owned(),
                reason: format!("invalid boolean tag {other}"),
            }),
        }
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32> {
        let b = self.take_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64> {
        let b = self.take_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn read_usize(&mut self) -> Result<usize> {
        let v = self.read_u64()?;
        usize::try_from(v).map_err(|_| EngineError::Comm {
            op: "decode_tp_frame".to_owned(),
            reason: format!("u64 value {v} overflows usize"),
        })
    }

    #[inline]
    fn read_len_checked(&mut self, min_elem_bytes: usize) -> Result<usize> {
        let count = self.read_u32()? as usize;
        let min_bytes = count
            .checked_mul(min_elem_bytes)
            .ok_or_else(|| EngineError::Comm {
                op: "decode_tp_frame".to_owned(),
                reason: format!("decoded vector length {count} overflows byte bound"),
            })?;
        if min_bytes > self.remaining() {
            return Err(EngineError::Comm {
                op: "decode_tp_frame".to_owned(),
                reason: format!(
                    "decoded vector length {count} requires >= {min_bytes} bytes, only {} remain",
                    self.remaining()
                ),
            });
        }
        Ok(count)
    }

    #[inline]
    fn read_opt_u64(&mut self) -> Result<Option<u64>> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_u64()?)),
            other => Err(EngineError::Comm {
                op: "decode_tp_frame".to_owned(),
                reason: format!("invalid Option<u64> tag {other}"),
            }),
        }
    }

    #[inline]
    fn read_opt_usize(&mut self) -> Result<Option<usize>> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_usize()?)),
            other => Err(EngineError::Comm {
                op: "decode_tp_frame".to_owned(),
                reason: format!("invalid Option<usize> tag {other}"),
            }),
        }
    }

    fn read_u8_vec(&mut self) -> Result<Vec<u8>> {
        let n = self.read_len_checked(1)?;
        Ok(self.take_bytes(n)?.to_vec())
    }

    fn read_u32_raw_into(&mut self, count: usize, dst: &mut Vec<u32>) -> Result<()> {
        let nbytes = count.checked_mul(4).ok_or_else(|| EngineError::Comm {
            op: "decode_tp_frame".to_owned(),
            reason: format!("u32 count {count} overflows"),
        })?;
        let raw = self.take_bytes(nbytes)?;
        let start = dst.len();
        dst.resize(start + count, 0);
        #[cfg(target_endian = "little")]
        {
            bytemuck::cast_slice_mut::<u32, u8>(&mut dst[start..]).copy_from_slice(raw);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for (i, chunk) in raw.chunks_exact(4).enumerate() {
                dst[start + i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        Ok(())
    }

    fn read_u32_vec(&mut self) -> Result<Vec<u32>> {
        let count = self.read_len_checked(4)?;
        let mut out = Vec::with_capacity(count);
        self.read_u32_raw_into(count, &mut out)?;
        Ok(out)
    }

    fn read_i32_vec(&mut self) -> Result<Vec<i32>> {
        let count = self.read_len_checked(4)?;
        let raw = self.take_bytes(count * 4)?;
        let mut out = vec![0i32; count];
        #[cfg(target_endian = "little")]
        {
            bytemuck::cast_slice_mut::<i32, u8>(&mut out).copy_from_slice(raw);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for (i, chunk) in raw.chunks_exact(4).enumerate() {
                out[i] = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        Ok(out)
    }

    fn read_u64_vec(&mut self) -> Result<Vec<u64>> {
        let count = self.read_len_checked(8)?;
        let raw = self.take_bytes(count * 8)?;
        let mut out = vec![0u64; count];
        #[cfg(target_endian = "little")]
        {
            bytemuck::cast_slice_mut::<u64, u8>(&mut out).copy_from_slice(raw);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for (i, chunk) in raw.chunks_exact(8).enumerate() {
                out[i] = u64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
            }
        }
        Ok(out)
    }

    fn read_i64_vec(&mut self) -> Result<Vec<i64>> {
        let count = self.read_len_checked(8)?;
        let raw = self.take_bytes(count * 8)?;
        let mut out = vec![0i64; count];
        #[cfg(target_endian = "little")]
        {
            bytemuck::cast_slice_mut::<i64, u8>(&mut out).copy_from_slice(raw);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for (i, chunk) in raw.chunks_exact(8).enumerate() {
                out[i] = i64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
            }
        }
        Ok(out)
    }

    fn read_swa_capture(&mut self) -> Result<SwaPageCapture> {
        Ok(SwaPageCapture {
            swa_ring_slot: self.read_usize()?,
            logical_block: self.read_usize()?,
            phys_block: self.read_u32()?,
            block_hash: self.read_u64()?,
        })
    }

    fn read_block_table_patch(&mut self, cached: &[u32]) -> Result<Vec<u32>> {
        let new_len = self.read_u32()? as usize;
        let num_patches = self.read_len_checked(8)?;
        let cached_len = cached.len();
        let tail_len = new_len.saturating_sub(cached_len);
        let needed_bytes = num_patches
            .checked_mul(8)
            .and_then(|b| tail_len.checked_mul(4).and_then(|t| b.checked_add(t)))
            .ok_or_else(|| EngineError::Comm {
                op: "decode_tp_frame".to_owned(),
                reason: format!(
                    "BT_MODE_PATCH byte count overflow (patches={num_patches}, tail={tail_len})"
                ),
            })?;
        if needed_bytes > self.remaining() {
            return Err(EngineError::Comm {
                op: "decode_tp_frame".to_owned(),
                reason: format!(
                    "BT_MODE_PATCH requires {needed_bytes} bytes, only {} remain",
                    self.remaining()
                ),
            });
        }
        let mut out = Vec::with_capacity(new_len);
        out.extend_from_slice(&cached[..cached_len.min(new_len)]);
        for _ in 0..num_patches {
            let idx = self.read_u32()? as usize;
            let val = self.read_u32()?;
            if idx >= out.len() {
                return Err(EngineError::Comm {
                    op: "decode_tp_frame".to_owned(),
                    reason: format!(
                        "BT_MODE_PATCH index {idx} out of bounds for len {}",
                        out.len()
                    ),
                });
            }
            out[idx] = val;
        }
        if tail_len > 0 {
            self.read_u32_raw_into(tail_len, &mut out)?;
        }
        Ok(out)
    }

    fn read_block_table_delta(
        &mut self,
        seq_id: u64,
        cache: &mut BlockTableDeltaCache,
    ) -> Result<Vec<u32>> {
        let mode = self.read_u8()?;
        let bt = match mode {
            BT_MODE_FULL => self.read_u32_vec()?,
            BT_MODE_UNCHANGED => {
                let cached = cache.get(seq_id).ok_or_else(|| EngineError::Comm {
                    op: "decode_tp_frame".to_owned(),
                    reason: format!("BT_MODE_UNCHANGED for uncached seq_id {seq_id}"),
                })?;
                cached.to_vec()
            }
            BT_MODE_APPEND => {
                let cached = cache.get(seq_id).ok_or_else(|| EngineError::Comm {
                    op: "decode_tp_frame".to_owned(),
                    reason: format!("BT_MODE_APPEND for uncached seq_id {seq_id}"),
                })?;
                let append_len = self.read_len_checked(4)?;
                let mut out = Vec::with_capacity(cached.len().saturating_add(append_len));
                out.extend_from_slice(cached);
                self.read_u32_raw_into(append_len, &mut out)?;
                out
            }
            BT_MODE_PATCH => {
                let cached = cache
                    .get(seq_id)
                    .ok_or_else(|| EngineError::Comm {
                        op: "decode_tp_frame".to_owned(),
                        reason: format!("BT_MODE_PATCH for uncached seq_id {seq_id}"),
                    })?
                    .to_vec();
                self.read_block_table_patch(&cached)?
            }
            other => {
                return Err(EngineError::Comm {
                    op: "decode_tp_frame".to_owned(),
                    reason: format!("invalid block_table delta mode {other}"),
                });
            }
        };
        cache.upsert(seq_id, &bt);
        Ok(bt)
    }

    fn read_step_seq_entry(&mut self, cache: &mut BlockTableDeltaCache) -> Result<StepSeqEntry> {
        let seq_id = self.read_u64()?;
        let prompt_len = self.read_usize()?;
        let cached_tokens = self.read_usize()?;
        let start_pos = self.read_usize()?;
        let token_ids = self.read_u32_vec()?;
        let positions = self.read_i64_vec()?;
        let seq_len = self.read_usize()?;
        let swa_ring_slot = self.read_usize()?;
        let block_table = self.read_block_table_delta(seq_id, cache)?;
        let cr1_slot_mapping = self.read_i64_vec()?;
        let compressed_slot_mapping = self.read_i64_vec()?;
        let cached_block_hash = self.read_opt_u64()?;
        let cached_swa_block_hashes = self.read_u64_vec()?;
        let repeat_block_hash = self.read_opt_u64()?;
        let full_block_hash = self.read_opt_u64()?;
        let num_caps = self.read_len_checked(28)?;
        let mut prefill_swa_captures = Vec::with_capacity(num_caps);
        for _ in 0..num_caps {
            prefill_swa_captures.push(self.read_swa_capture()?);
        }
        let is_prefill_final = self.read_bool()?;
        let draft_tokens = self.read_u32_vec()?;
        let verify_cap = self.read_usize()?;
        let temperature = self.read_f32()?;
        let seed = self.read_opt_u64()?;
        let logprobs = self.read_bool()?;
        let top_logprobs = self.read_usize()?;
        let prompt_logprobs = self.read_opt_usize()?;
        let ignore_eos = self.read_bool()?;
        let min_tokens = self.read_usize()?;
        let max_tokens = self.read_usize()?;
        let generated_so_far = self.read_usize()?;
        Ok(StepSeqEntry {
            seq_id,
            prompt_len,
            cached_tokens,
            start_pos,
            token_ids,
            positions,
            seq_len,
            swa_ring_slot,
            block_table,
            cr1_slot_mapping,
            compressed_slot_mapping,
            cached_block_hash,
            cached_swa_block_hashes,
            repeat_block_hash,
            full_block_hash,
            prefill_swa_captures,
            is_prefill_final,
            draft_tokens,
            verify_cap,
            temperature,
            seed,
            logprobs,
            top_logprobs,
            prompt_logprobs,
            ignore_eos,
            min_tokens,
            max_tokens,
            generated_so_far,
        })
    }

    fn read_step_plan(&mut self, cache: &mut BlockTableDeltaCache) -> Result<StepPlan> {
        let step_id = self.read_u64()?;
        let kind = match self.read_u8()? {
            0 => StepKind::PrefillChunk,
            1 => StepKind::DecodeVerify,
            other => {
                return Err(EngineError::Comm {
                    op: "decode_tp_frame".to_owned(),
                    reason: format!("invalid StepKind tag {other}"),
                });
            }
        };
        let num_entries = self.read_len_checked(64)?;
        let mut entries = Vec::with_capacity(num_entries);
        for _ in 0..num_entries {
            entries.push(self.read_step_seq_entry(cache)?);
        }
        let padding_mask = self.read_u8_vec()?;
        let graph_bucket_rows = self.read_opt_usize()?;
        let yielded_long_prefill = self.read_bool()?;
        let num_cow = self.read_len_checked(16)?;
        let mut pending_cow_copies = Vec::with_capacity(num_cow);
        for _ in 0..num_cow {
            let src = self.read_u32()?;
            let dst = self.read_u32()?;
            let valid = self.read_usize()?;
            pending_cow_copies.push((src, dst, valid));
        }
        let num_swa = self.read_len_checked(28)?;
        let mut pending_swa_captures = Vec::with_capacity(num_swa);
        for _ in 0..num_swa {
            pending_swa_captures.push(self.read_swa_capture()?);
        }
        Ok(StepPlan {
            step_id,
            kind,
            entries,
            padding_mask,
            graph_bucket_rows,
            yielded_long_prefill,
            pending_cow_copies,
            pending_swa_captures,
        })
    }

    fn read_draft_seq_input(&mut self) -> Result<DraftSeqInput> {
        Ok(DraftSeqInput {
            seq_id: self.read_u64()?,
            swa_ring_slot: self.read_usize()?,
            anchor_token: self.read_u32()?,
            anchor_pos: self.read_usize()?,
            temperature: self.read_f32()?,
            seed: self.read_opt_u64()?,
            draft_width: self.read_usize()?,
        })
    }
}

pub(crate) fn encode_tp_frame_ref(
    frame: TpFrameRef<'_>,
    cache: &mut BlockTableDeltaCache,
    out: &mut Vec<u8>,
) -> Result<()> {
    let mut w = BinWriter::new(out);
    w.push_u8(TP_WIRE_VERSION);
    match frame {
        TpFrameRef::StepPlan(plan_opt) => {
            w.push_u8(TAG_STEP_PLAN);
            match plan_opt {
                None => {
                    w.push_u8(0);
                    cache.clear();
                }
                Some(plan) => {
                    w.push_u8(1);
                    w.push_step_plan(plan, cache)?;
                }
            }
        }
        TpFrameRef::DraftReqs(n) => {
            w.push_u8(TAG_DRAFT_REQS);
            w.push_usize(n);
        }
        TpFrameRef::DraftPlan(entries) => {
            w.push_u8(TAG_DRAFT_PLAN);
            w.push_len(entries.len())?;
            for entry in entries {
                w.push_draft_seq_input(entry);
            }
        }
        TpFrameRef::Caps(caps) => {
            w.push_u8(TAG_CAPS);
            w.push_i32_slice(caps)?;
        }
        TpFrameRef::SyncScalarUp(v) => {
            w.push_u8(TAG_SYNC_SCALAR_UP);
            w.push_usize(v);
        }
        TpFrameRef::SyncScalarDown(v) => {
            w.push_u8(TAG_SYNC_SCALAR_DOWN);
            w.push_usize(v);
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn encode_tp_frame_binary(
    frame: &TpFrame,
    cache: &mut BlockTableDeltaCache,
    out: &mut Vec<u8>,
) -> Result<()> {
    let fref = match frame {
        TpFrame::StepPlan(p) => TpFrameRef::StepPlan(p.as_ref()),
        TpFrame::DraftReqs(n) => TpFrameRef::DraftReqs(*n),
        TpFrame::DraftPlan(d) => TpFrameRef::DraftPlan(d.as_slice()),
        TpFrame::Caps(c) => TpFrameRef::Caps(c.as_slice()),
        TpFrame::SyncScalarUp(v) => TpFrameRef::SyncScalarUp(*v),
        TpFrame::SyncScalarDown(v) => TpFrameRef::SyncScalarDown(*v),
    };
    encode_tp_frame_ref(fref, cache, out)
}

pub(crate) fn decode_tp_frame_binary(
    bytes: &[u8],
    cache: &mut BlockTableDeltaCache,
) -> Result<TpFrame> {
    let mut r = BinReader::new(bytes);
    let version = r.read_u8()?;
    if version != TP_WIRE_VERSION {
        return Err(EngineError::Comm {
            op: "decode_tp_frame".to_owned(),
            reason: format!(
                "unsupported TP binary wire version {version}, expected {TP_WIRE_VERSION}"
            ),
        });
    }
    let tag = r.read_u8()?;
    let frame = match tag {
        TAG_STEP_PLAN => match r.read_u8()? {
            0 => {
                cache.clear();
                TpFrame::StepPlan(None)
            }
            1 => TpFrame::StepPlan(Some(r.read_step_plan(cache)?)),
            other => {
                return Err(EngineError::Comm {
                    op: "decode_tp_frame".to_owned(),
                    reason: format!("invalid StepPlan Option tag {other}"),
                });
            }
        },
        TAG_DRAFT_REQS => TpFrame::DraftReqs(r.read_usize()?),
        TAG_DRAFT_PLAN => {
            let n = r.read_len_checked(41)?;
            let mut entries = Vec::with_capacity(n);
            for _ in 0..n {
                entries.push(r.read_draft_seq_input()?);
            }
            TpFrame::DraftPlan(entries)
        }
        TAG_CAPS => TpFrame::Caps(r.read_i32_vec()?),
        TAG_SYNC_SCALAR_UP => TpFrame::SyncScalarUp(r.read_usize()?),
        TAG_SYNC_SCALAR_DOWN => TpFrame::SyncScalarDown(r.read_usize()?),
        other => {
            return Err(EngineError::Comm {
                op: "decode_tp_frame".to_owned(),
                reason: format!("unknown TP frame tag {other}"),
            });
        }
    };
    if r.remaining() != 0 {
        return Err(EngineError::Comm {
            op: "decode_tp_frame".to_owned(),
            reason: format!(
                "trailing {} unexpected bytes in binary TP frame",
                r.remaining()
            ),
        });
    }
    Ok(frame)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_tp_frame_roundtrip_and_block_table_delta() {
        let mut tx_cache = BlockTableDeltaCache::new();
        let mut rx_cache = BlockTableDeltaCache::new();
        let mut entry = StepSeqEntry {
            seq_id: 7,
            prompt_len: 128,
            cached_tokens: 64,
            start_pos: 64,
            token_ids: vec![10, 11, 12],
            positions: vec![64, 65, 66],
            seq_len: 67,
            swa_ring_slot: 1,
            block_table: vec![3, 4],
            cr1_slot_mapping: vec![1, -1, -1],
            compressed_slot_mapping: vec![16, 16, 16],
            cached_block_hash: Some(0xDEAD_BEEF),
            cached_swa_block_hashes: vec![0xCAFE_BABE],
            repeat_block_hash: None,
            full_block_hash: None,
            prefill_swa_captures: vec![SwaPageCapture {
                swa_ring_slot: 1,
                logical_block: 1,
                phys_block: 4,
                block_hash: 0x1234,
            }],
            is_prefill_final: true,
            draft_tokens: vec![],
            verify_cap: 0,
            temperature: 0.0,
            seed: Some(42),
            logprobs: false,
            top_logprobs: 0,
            prompt_logprobs: None,
            ignore_eos: false,
            min_tokens: 0,
            max_tokens: 32,
            generated_so_far: 0,
        };
        let frame1 = TpFrame::StepPlan(Some(StepPlan {
            step_id: 1,
            kind: StepKind::PrefillChunk,
            entries: vec![entry.clone()],
            padding_mask: vec![1, 1, 1],
            graph_bucket_rows: None,
            yielded_long_prefill: false,
            pending_cow_copies: vec![],
            pending_swa_captures: vec![],
        }));
        let mut wire = Vec::new();
        encode_tp_frame_binary(&frame1, &mut tx_cache, &mut wire).unwrap();
        let decoded1 = decode_tp_frame_binary(&wire, &mut rx_cache).unwrap();
        assert_eq!(decoded1, frame1);

        // Append a block -> exercises BT_MODE_APPEND delta path.
        entry.block_table.push(5);
        let frame2 = TpFrame::StepPlan(Some(StepPlan {
            step_id: 2,
            kind: StepKind::DecodeVerify,
            entries: vec![entry],
            padding_mask: vec![1, 1, 1],
            graph_bucket_rows: Some(4),
            yielded_long_prefill: false,
            pending_cow_copies: vec![(4, 9, 12)],
            pending_swa_captures: vec![],
        }));
        wire.clear();
        encode_tp_frame_binary(&frame2, &mut tx_cache, &mut wire).unwrap();
        let decoded2 = decode_tp_frame_binary(&wire, &mut rx_cache).unwrap();
        assert_eq!(decoded2, frame2);

        let draft = TpFrame::DraftPlan(vec![DraftSeqInput {
            seq_id: 7,
            swa_ring_slot: 1,
            anchor_token: 99,
            anchor_pos: 67,
            temperature: 0.6,
            seed: None,
            draft_width: 4,
        }]);
        wire.clear();
        encode_tp_frame_binary(&draft, &mut tx_cache, &mut wire).unwrap();
        assert_eq!(decode_tp_frame_binary(&wire, &mut rx_cache).unwrap(), draft);
    }
}
