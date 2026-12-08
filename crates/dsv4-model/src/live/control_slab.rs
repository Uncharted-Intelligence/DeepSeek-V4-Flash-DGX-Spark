// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use crate::arena::{ScratchArena, MARKOV_RANK, MARKOV_REDUCE_SLOT_BYTES};
use crate::swa_cache::{SwaCopyOps, SwaPageCache};
use dsv4_core::{DevicePtr, EngineError, Result};
use dsv4_cuda::{CudaEvent, CudaStream, PinnedBuffer};

const CONTROL_SLAB_RING_SLOTS: usize = 4;
const CONTROL_SLAB_ALIGN: usize = 256;

#[inline]
const fn align_up_control(n: usize) -> usize {
    (n + CONTROL_SLAB_ALIGN - 1) / CONTROL_SLAB_ALIGN * CONTROL_SLAB_ALIGN
}

/// Computes the minimal contiguous changed block range `[lo..hi]` (`hi > lo`) to upload for one
/// request's `compressed_block_tables` row against the GPU-resident shadow `shadow`.
/// Returns `None` when every active block `0..new_len` already matches the GPU shadow.
pub(crate) fn diff_block_table_range(
    shadow: &[i32],
    current: &[u32],
    max_blocks: usize,
) -> Option<(usize, usize)> {
    let new_len = current.len().min(max_blocks);
    let mut first_diff = None;
    let mut last_diff = 0usize;
    for (b, &phys) in current.iter().take(new_len).enumerate() {
        let cur_i32 = phys as i32;
        if b >= shadow.len() || shadow[b] != cur_i32 {
            if first_diff.is_none() {
                first_diff = Some(b);
            }
            last_diff = b;
        }
    }
    first_diff.map(|lo| (lo, last_diff + 1))
}

/// Computes the minimal contiguous logical-block range `[lo..hi]` to upload for one request's
/// SWA ring block table row (`block_tables[req_idx, b] = ring_slot * ring_pages + b % ring_pages`).
/// Returns `None` when the GPU already holds identical entries for `0..num_logical_blocks`.
pub(crate) fn diff_swa_block_table_range(
    prev_slot: usize,
    prev_valid: usize,
    swa_ring_slot: usize,
    num_logical_blocks: usize,
) -> Option<(usize, usize)> {
    if num_logical_blocks == 0 {
        return None;
    }
    if prev_slot == swa_ring_slot {
        if prev_valid >= num_logical_blocks {
            None
        } else {
            Some((prev_valid, num_logical_blocks))
        }
    } else {
        Some((0, num_logical_blocks))
    }
}

fn take_control_subslice_mut<'a>(
    rest: &'a mut [u8],
    cursor: &mut usize,
    rel_off: usize,
    byte_len: usize,
) -> (&'a mut [u8], &'a mut [u8]) {
    let skip = rel_off
        .checked_sub(*cursor)
        .expect("PinnedControlSlab offsets must be strictly monotonic");
    let (_, after_skip) = rest.split_at_mut(skip);
    let (head, tail) = after_skip.split_at_mut(byte_len);
    *cursor = rel_off + byte_len;
    (head, tail)
}

/// Disjoint mutable typed views over one ring slot of `PinnedControlSlab` (zero `unsafe`).
pub(crate) struct ControlSlotViews<'a> {
    pub(crate) input_ids: &'a mut [i64],
    pub(crate) positions: &'a mut [i64],
    pub(crate) padding_mask: &'a mut [u8],
    pub(crate) suppress_eos: &'a mut [u8],
    pub(crate) cu_seqlens_q: &'a mut [i32],
    pub(crate) seq_lens: &'a mut [i32],
    pub(crate) token_to_req: &'a mut [i32],
    pub(crate) slot_mapping: &'a mut [i64],
    pub(crate) cr1_slot_mapping: &'a mut [i64],
    pub(crate) cmp_slot_mapping: &'a mut [i64],
    pub(crate) draft_markov_embed: &'a mut [u16],
    pub(crate) draft_anchor_tokens: &'a mut [u32],
    pub(crate) draft_req_n_spec: &'a mut [i32],
    pub(crate) draft_req_row_offsets: &'a mut [i32],
    pub(crate) swa_bt: &'a mut [i32],
    pub(crate) cmp_bt: &'a mut [i32],
}

/// Single contiguous pinned UVA host staging & readback slab with a 4-slot event-fenced H2D ring.
///
/// Mirrors the exact contiguous control layout of `ScratchArena` so `stage_forward_inputs` issues
/// ONE coalesced pinned H2D memcpy for all forward control arrays,
/// `stage_draft_inputs` issues TWO coalesced pinned H2D memcpys, block tables transfer ONLY
/// changed/appended ranges (zero bytes on steady-state decode), and D2H readbacks land directly in
/// pinned memory without pageable CUDA driver staging copies.
pub(crate) struct PinnedControlSlab {
    buf: PinnedBuffer,
    slot_events: [CudaEvent; CONTROL_SLAB_RING_SLOTS],
    slot_pending: [bool; CONTROL_SLAB_RING_SLOTS],
    events_alive: bool,
    cursor: usize,
    max_rows: usize,
    max_reqs: usize,
    max_spec_tokens: usize,
    max_blocks_per_seq: usize,
    tp_size: usize,
    slot_stride_bytes: usize,
    fwd_positions_off: usize,
    fwd_padding_mask_off: usize,
    fwd_suppress_eos_off: usize,
    fwd_cu_seqlens_q_off: usize,
    fwd_seq_lens_off: usize,
    fwd_token_to_req_off: usize,
    fwd_slot_mapping_off: usize,
    fwd_cr1_slot_mapping_off: usize,
    fwd_cmp_slot_mapping_off: usize,
    draft_base_off: usize,
    draft_anchor_tokens_rel: usize,
    draft_req_n_spec_rel: usize,
    draft_req_row_offsets_rel: usize,
    swa_bt_off: usize,
    cmp_bt_off: usize,
    argmax_rb_off: usize,
    draft_out_rb_off: usize,
    draft_out_logq_rel: usize,
    markov_reduce_rb_off: usize,
}

impl PinnedControlSlab {
    pub(crate) fn new(
        arena: &ScratchArena,
        tp_size: usize,
        max_blocks_per_seq: usize,
        _sliding_window: usize,
    ) -> Result<Self> {
        let rel_off = |base: DevicePtr, ptr: DevicePtr, name: &str| -> Result<usize> {
            let diff = ptr.0.checked_sub(base.0).ok_or_else(|| {
                EngineError::TensorMismatch {
                    tensor: format!("PinnedControlSlab::{name}"),
                    reason: format!(
                        "pointer 0x{:x} precedes slab base 0x{:x}",
                        ptr.0, base.0
                    ),
                }
            })? as usize;
            if diff % CONTROL_SLAB_ALIGN != 0 {
                return Err(EngineError::TensorMismatch {
                    tensor: format!("PinnedControlSlab::{name}"),
                    reason: format!(
                        "offset {diff} is not {CONTROL_SLAB_ALIGN}-byte aligned"
                    ),
                });
            }
            Ok(diff)
        };

        let max_rows = arena.dims.max_rows;
        let max_reqs = arena.dims.max_reqs;
        let max_spec_tokens = arena.dims.max_spec_tokens;
        let tp_size = tp_size.max(1);

        let fwd_base = arena.inputs.input_ids;
        let fwd_positions_off = rel_off(fwd_base, arena.inputs.positions, "positions")?;
        let fwd_padding_mask_off = rel_off(fwd_base, arena.inputs.padding_mask, "padding_mask")?;
        let fwd_suppress_eos_off = rel_off(fwd_base, arena.inputs.suppress_eos, "suppress_eos")?;
        let fwd_cu_seqlens_q_off = rel_off(fwd_base, arena.inputs.cu_seqlens_q, "cu_seqlens_q")?;
        let fwd_seq_lens_off = rel_off(fwd_base, arena.inputs.seq_lens, "seq_lens")?;
        let fwd_token_to_req_off = rel_off(fwd_base, arena.inputs.token_to_req, "token_to_req")?;
        let fwd_slot_mapping_off = rel_off(fwd_base, arena.inputs.slot_mapping, "slot_mapping")?;
        let fwd_cr1_slot_mapping_off =
            rel_off(fwd_base, arena.inputs.cr1_slot_mapping, "cr1_slot_mapping")?;
        let fwd_cmp_slot_mapping_off = rel_off(
            fwd_base,
            arena.inputs.compressed_slot_mapping,
            "compressed_slot_mapping",
        )?;

        let fwd_spans: &[(usize, usize, &str)] = &[
            (0, max_rows * 8, "input_ids"),
            (fwd_positions_off, max_rows * 8, "positions"),
            (fwd_padding_mask_off, max_rows, "padding_mask"),
            (fwd_suppress_eos_off, max_rows, "suppress_eos"),
            (fwd_cu_seqlens_q_off, (max_reqs + 1) * 4, "cu_seqlens_q"),
            (fwd_seq_lens_off, max_reqs * 4, "seq_lens"),
            (fwd_token_to_req_off, max_rows * 4, "token_to_req"),
            (fwd_slot_mapping_off, max_rows * 8, "slot_mapping"),
            (fwd_cr1_slot_mapping_off, max_rows * 8, "cr1_slot_mapping"),
            (fwd_cmp_slot_mapping_off, max_rows * 8, "compressed_slot_mapping"),
        ];
        for pair in fwd_spans.windows(2) {
            let (off_a, len_a, name_a) = pair[0];
            let (off_b, _, name_b) = pair[1];
            if off_a + len_a > off_b {
                return Err(EngineError::TensorMismatch {
                    tensor: format!("PinnedControlSlab::{name_a}->{name_b}"),
                    reason: format!(
                        "forward control layout not strictly monotonic: {off_a} + {len_a} > {off_b}"
                    ),
                });
            }
        }

        let draft_base = arena.draft.markov_embed;
        let draft_anchor_tokens_rel =
            rel_off(draft_base, arena.draft.anchor_tokens, "draft_anchor_tokens")?;
        let draft_req_n_spec_rel =
            rel_off(draft_base, arena.draft.req_n_spec, "draft_req_n_spec")?;
        let draft_req_row_offsets_rel = rel_off(
            draft_base,
            arena.draft.req_row_offsets,
            "draft_req_row_offsets",
        )?;
        if max_reqs * MARKOV_RANK * 2 > draft_anchor_tokens_rel
            || draft_anchor_tokens_rel + max_reqs * 4 > draft_req_n_spec_rel
            || draft_req_n_spec_rel + max_reqs * 4 > draft_req_row_offsets_rel
        {
            return Err(EngineError::TensorMismatch {
                tensor: "PinnedControlSlab::draft_ctrl".to_owned(),
                reason: "draft control layout not strictly monotonic".to_owned(),
            });
        }

        let draft_out_logq_rel = rel_off(
            arena.draft.out_tokens,
            arena.draft.out_log_q_max,
            "draft_out_log_q_max",
        )?;
        if max_reqs * max_spec_tokens * 4 > draft_out_logq_rel {
            return Err(EngineError::TensorMismatch {
                tensor: "PinnedControlSlab::draft_out".to_owned(),
                reason: "draft output readback layout overlaps".to_owned(),
            });
        }

        let fwd_slab_bytes = align_up_control(fwd_cmp_slot_mapping_off + max_rows * 8);
        let draft_base_off = fwd_slab_bytes;
        let draft_slab_bytes = align_up_control(draft_req_row_offsets_rel + max_reqs * 4);
        let swa_bt_off = draft_base_off + draft_slab_bytes;
        let bt_stride_bytes = align_up_control(max_reqs * max_blocks_per_seq * 4);
        let cmp_bt_off = swa_bt_off + bt_stride_bytes;
        let slot_stride_bytes = cmp_bt_off + bt_stride_bytes;

        let ring_total_bytes = CONTROL_SLAB_RING_SLOTS * slot_stride_bytes;
        let argmax_rb_off = ring_total_bytes;
        let argmax_rb_bytes = align_up_control(max_rows * 4);
        let draft_out_rb_off = argmax_rb_off + argmax_rb_bytes;
        let draft_out_rb_bytes =
            align_up_control(draft_out_logq_rel + max_reqs * max_spec_tokens * 4);
        let markov_reduce_rb_off = draft_out_rb_off + draft_out_rb_bytes;
        let markov_reduce_rb_bytes =
            align_up_control(tp_size * max_reqs * MARKOV_REDUCE_SLOT_BYTES);
        let total_bytes = (markov_reduce_rb_off + markov_reduce_rb_bytes).max(CONTROL_SLAB_ALIGN);

        let buf = PinnedBuffer::alloc_zeroed(total_bytes)?;
        let mut created = [CudaEvent(0); CONTROL_SLAB_RING_SLOTS];
        for (idx, slot_ev) in created.iter_mut().enumerate() {
            match CudaEvent::create() {
                Ok(ev) => *slot_ev = ev,
                Err(err) => {
                    for prev in &created[..idx] {
                        let _ = prev.destroy();
                    }
                    return Err(err);
                }
            }
        }
        Ok(Self {
            buf,
            slot_events: created,
            slot_pending: [false; CONTROL_SLAB_RING_SLOTS],
            events_alive: true,
            cursor: 0,
            max_rows,
            max_reqs,
            max_spec_tokens,
            max_blocks_per_seq,
            tp_size,
            slot_stride_bytes,
            fwd_positions_off,
            fwd_padding_mask_off,
            fwd_suppress_eos_off,
            fwd_cu_seqlens_q_off,
            fwd_seq_lens_off,
            fwd_token_to_req_off,
            fwd_slot_mapping_off,
            fwd_cr1_slot_mapping_off,
            fwd_cmp_slot_mapping_off,
            draft_base_off,
            draft_anchor_tokens_rel,
            draft_req_n_spec_rel,
            draft_req_row_offsets_rel,
            swa_bt_off,
            cmp_bt_off,
            argmax_rb_off,
            draft_out_rb_off,
            draft_out_logq_rel,
            markov_reduce_rb_off,
        })
    }

    pub(crate) fn acquire_h2d_slot(&mut self) -> Result<usize> {
        let slot = self.cursor;
        self.cursor = (self.cursor + 1) % CONTROL_SLAB_RING_SLOTS;
        if self.slot_pending[slot] {
            self.slot_events[slot].sync()?;
            self.slot_pending[slot] = false;
        }
        Ok(slot)
    }

    pub(crate) fn record_h2d_slot(&mut self, slot: usize, stream: CudaStream) -> Result<()> {
        self.slot_events[slot].record(stream)?;
        self.slot_pending[slot] = true;
        Ok(())
    }

    pub(crate) fn mark_all_slots_complete(&mut self) {
        self.slot_pending = [false; CONTROL_SLAB_RING_SLOTS];
    }

    pub(crate) fn destroy_events(&mut self) {
        if self.events_alive {
            for ev in self.slot_events {
                let _ = ev.destroy();
            }
            self.events_alive = false;
            self.slot_pending = [false; CONTROL_SLAB_RING_SLOTS];
        }
    }

    pub(crate) fn slot_views_mut(&mut self, slot: usize) -> ControlSlotViews<'_> {
        let base = slot * self.slot_stride_bytes;
        let max_rows = self.max_rows;
        let max_reqs = self.max_reqs;
        let bt_bytes = max_reqs * self.max_blocks_per_seq * 4;

        let mut cursor = 0usize;
        let rest = &mut self.buf.as_mut_slice()[base..base + self.slot_stride_bytes];

        let (input_ids_b, rest) = take_control_subslice_mut(rest, &mut cursor, 0, max_rows * 8);
        let (positions_b, rest) =
            take_control_subslice_mut(rest, &mut cursor, self.fwd_positions_off, max_rows * 8);
        let (padding_mask_b, rest) =
            take_control_subslice_mut(rest, &mut cursor, self.fwd_padding_mask_off, max_rows);
        let (suppress_eos_b, rest) =
            take_control_subslice_mut(rest, &mut cursor, self.fwd_suppress_eos_off, max_rows);
        let (cu_seqlens_q_b, rest) = take_control_subslice_mut(
            rest,
            &mut cursor,
            self.fwd_cu_seqlens_q_off,
            (max_reqs + 1) * 4,
        );
        let (seq_lens_b, rest) =
            take_control_subslice_mut(rest, &mut cursor, self.fwd_seq_lens_off, max_reqs * 4);
        let (token_to_req_b, rest) =
            take_control_subslice_mut(rest, &mut cursor, self.fwd_token_to_req_off, max_rows * 4);
        let (slot_mapping_b, rest) =
            take_control_subslice_mut(rest, &mut cursor, self.fwd_slot_mapping_off, max_rows * 8);
        let (cr1_slot_b, rest) = take_control_subslice_mut(
            rest,
            &mut cursor,
            self.fwd_cr1_slot_mapping_off,
            max_rows * 8,
        );
        let (cmp_slot_b, rest) = take_control_subslice_mut(
            rest,
            &mut cursor,
            self.fwd_cmp_slot_mapping_off,
            max_rows * 8,
        );
        let (markov_embed_b, rest) = take_control_subslice_mut(
            rest,
            &mut cursor,
            self.draft_base_off,
            max_reqs * MARKOV_RANK * 2,
        );
        let (anchor_b, rest) = take_control_subslice_mut(
            rest,
            &mut cursor,
            self.draft_base_off + self.draft_anchor_tokens_rel,
            max_reqs * 4,
        );
        let (req_n_spec_b, rest) = take_control_subslice_mut(
            rest,
            &mut cursor,
            self.draft_base_off + self.draft_req_n_spec_rel,
            max_reqs * 4,
        );
        let (req_row_off_b, rest) = take_control_subslice_mut(
            rest,
            &mut cursor,
            self.draft_base_off + self.draft_req_row_offsets_rel,
            max_reqs * 4,
        );
        let (swa_bt_b, rest) =
            take_control_subslice_mut(rest, &mut cursor, self.swa_bt_off, bt_bytes);
        let (cmp_bt_b, _rest) =
            take_control_subslice_mut(rest, &mut cursor, self.cmp_bt_off, bt_bytes);

        ControlSlotViews {
            input_ids: bytemuck::cast_slice_mut(input_ids_b),
            positions: bytemuck::cast_slice_mut(positions_b),
            padding_mask: padding_mask_b,
            suppress_eos: suppress_eos_b,
            cu_seqlens_q: bytemuck::cast_slice_mut(cu_seqlens_q_b),
            seq_lens: bytemuck::cast_slice_mut(seq_lens_b),
            token_to_req: bytemuck::cast_slice_mut(token_to_req_b),
            slot_mapping: bytemuck::cast_slice_mut(slot_mapping_b),
            cr1_slot_mapping: bytemuck::cast_slice_mut(cr1_slot_b),
            cmp_slot_mapping: bytemuck::cast_slice_mut(cmp_slot_b),
            draft_markov_embed: bytemuck::cast_slice_mut(markov_embed_b),
            draft_anchor_tokens: bytemuck::cast_slice_mut(anchor_b),
            draft_req_n_spec: bytemuck::cast_slice_mut(req_n_spec_b),
            draft_req_row_offsets: bytemuck::cast_slice_mut(req_row_off_b),
            swa_bt: bytemuck::cast_slice_mut(swa_bt_b),
            cmp_bt: bytemuck::cast_slice_mut(cmp_bt_b),
        }
    }

    pub(crate) fn fwd_control_bytes(&self, slot: usize, rows: usize) -> &[u8] {
        let base = slot * self.slot_stride_bytes;
        let len = self.fwd_cmp_slot_mapping_off + rows.min(self.max_rows) * 8;
        &self.buf.as_slice()[base..base + len]
    }

    pub(crate) fn draft_step_control_bytes(&self, slot: usize, rows: usize) -> &[u8] {
        let base = slot * self.slot_stride_bytes;
        let len = self.fwd_slot_mapping_off + rows.min(self.max_rows) * 8;
        &self.buf.as_slice()[base..base + len]
    }

    pub(crate) fn draft_meta_bytes(&self, slot: usize, num_reqs: usize) -> &[u8] {
        let base = slot * self.slot_stride_bytes + self.draft_base_off;
        let len = self.draft_req_row_offsets_rel + num_reqs.min(self.max_reqs) * 4;
        &self.buf.as_slice()[base..base + len]
    }

    pub(crate) fn draft_markov_embed_mut(&mut self, slot: usize) -> &mut [u16] {
        let base = slot * self.slot_stride_bytes + self.draft_base_off;
        let len = self.max_reqs * MARKOV_RANK * 2;
        bytemuck::cast_slice_mut(&mut self.buf.as_mut_slice()[base..base + len])
    }

    pub(crate) fn draft_markov_embed_bytes(&self, slot: usize, num_reqs: usize) -> &[u8] {
        let base = slot * self.slot_stride_bytes + self.draft_base_off;
        let len = num_reqs.min(self.max_reqs) * MARKOV_RANK * 2;
        &self.buf.as_slice()[base..base + len]
    }

    pub(crate) fn swa_bt_slice_bytes(
        &self,
        slot: usize,
        elem_start: usize,
        elem_count: usize,
    ) -> &[u8] {
        let base = slot * self.slot_stride_bytes + self.swa_bt_off + elem_start * 4;
        &self.buf.as_slice()[base..base + elem_count * 4]
    }

    pub(crate) fn cmp_bt_slice_bytes(
        &self,
        slot: usize,
        elem_start: usize,
        elem_count: usize,
    ) -> &[u8] {
        let base = slot * self.slot_stride_bytes + self.cmp_bt_off + elem_start * 4;
        &self.buf.as_slice()[base..base + elem_count * 4]
    }

    pub(crate) fn argmax_rb_bytes_mut(&mut self, count: usize) -> Result<&mut [u8]> {
        if count > self.max_rows {
            return Err(EngineError::Capacity(format!(
                "argmax readback count ({count}) exceeds PinnedControlSlab max_rows ({})",
                self.max_rows
            )));
        }
        let off = self.argmax_rb_off;
        Ok(&mut self.buf.as_mut_slice()[off..off + count * 4])
    }

    pub(crate) fn argmax_rb_slice(&self, count: usize) -> &[i32] {
        let off = self.argmax_rb_off;
        bytemuck::cast_slice(&self.buf.as_slice()[off..off + count * 4])
    }

    pub(crate) fn draft_out_rb_bytes_mut(&mut self, total_slots: usize) -> Result<&mut [u8]> {
        let cap = self.max_reqs * self.max_spec_tokens;
        if total_slots > cap {
            return Err(EngineError::Capacity(format!(
                "draft_out readback slots ({total_slots}) exceeds PinnedControlSlab cap ({cap})"
            )));
        }
        let off = self.draft_out_rb_off;
        let len = self.draft_out_logq_rel + total_slots * 4;
        Ok(&mut self.buf.as_mut_slice()[off..off + len])
    }

    pub(crate) fn draft_out_rb_slices(&self, total_slots: usize) -> (&[u32], &[f32]) {
        let base = self.draft_out_rb_off;
        let bytes = self.buf.as_slice();
        let toks = bytemuck::cast_slice(&bytes[base..base + total_slots * 4]);
        let logq_base = base + self.draft_out_logq_rel;
        let logq = bytemuck::cast_slice(&bytes[logq_base..logq_base + total_slots * 4]);
        (toks, logq)
    }

    pub(crate) fn markov_reduce_rb_bytes_mut(&mut self, words: usize) -> Result<&mut [u8]> {
        let max_words = self.tp_size * self.max_reqs * 4;
        if words > max_words {
            return Err(EngineError::Capacity(format!(
                "markov_reduce readback words ({words}) exceeds PinnedControlSlab cap ({max_words})"
            )));
        }
        let off = self.markov_reduce_rb_off;
        Ok(&mut self.buf.as_mut_slice()[off..off + words * 4])
    }

    pub(crate) fn markov_reduce_rb_slice(&self, words: usize) -> &[u32] {
        let off = self.markov_reduce_rb_off;
        bytemuck::cast_slice(&self.buf.as_slice()[off..off + words * 4])
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn total_bytes(&self) -> usize {
        self.buf.len()
    }
}

impl Drop for PinnedControlSlab {
    fn drop(&mut self) {
        self.destroy_events();
    }
}

/// Host staging scratch owned by `GpuStepBridge` (single pinned UVA control slab + GPU block-table shadows).
pub(super) struct HostStagingScratch {
    pub slab: PinnedControlSlab,
    /// GPU-resident `arena.inputs.block_tables` shadow: last uploaded `swa_ring_slot` per `req_idx`.
    pub gpu_swa_bt_slot: Vec<usize>,
    /// GPU-resident `arena.inputs.block_tables` shadow: valid logical block count per `req_idx`.
    pub gpu_swa_bt_valid: Vec<usize>,
    /// GPU-resident `arena.inputs.compressed_block_tables` shadow per `req_idx`.
    pub gpu_cmp_bt: Vec<Vec<i32>>,
    /// Lazily allocated full-vocab BF16 logits readback buffer (used only for stochastic / logprobs).
    pub logits_bf16_readback: Vec<u16>,
    /// Bounded, recycled, async-stream per-page 43-layer SWA prefix cache (`#6a`).
    pub swa_cache: SwaPageCache<CudaEvent>,
    pub c128_bt_pinned: Option<PinnedBuffer>,
    pub c128_dense_lens_pinned: Option<PinnedBuffer>,
    pub c128_bt_stride: usize,
}

pub(super) struct CudaSwaCopyOps<'a> {
    pub main_stream: CudaStream,
    pub copy_stream: CudaStream,
    pub cap_ready_event: CudaEvent,
    pub swa_caches: &'a [DevicePtr],
    pub slab_base: DevicePtr,
    pub page_stride: usize,
    pub slab_slot_bytes: usize,
}

impl<'a> SwaCopyOps<CudaEvent> for CudaSwaCopyOps<'a> {
    fn fence_copy_after_main(&mut self) -> Result<()> {
        self.main_stream.record_event(self.cap_ready_event)?;
        self.copy_stream.wait_event(self.cap_ready_event)
    }

    fn copy_ring_to_slab_async(&mut self, ring_page: usize, slab_slot: usize) -> Result<()> {
        let slot_base = self.slab_base.offset_bytes(slab_slot * self.slab_slot_bytes);
        let ring_off = ring_page * self.page_stride;
        for (layer_idx, &cache_base) in self.swa_caches.iter().enumerate() {
            let dst = slot_base.offset_bytes(layer_idx * self.page_stride);
            let src = cache_base.offset_bytes(ring_off);
            dsv4_cuda::memcpy_d2d_async(dst, src, self.page_stride, self.copy_stream)?;
        }
        Ok(())
    }

    fn record_slot_done_on_copy(&mut self, done_event: CudaEvent) -> Result<()> {
        self.copy_stream.record_event(done_event)
    }

    fn wait_main_on_slot_done(&mut self, done_event: CudaEvent) -> Result<()> {
        self.main_stream.wait_event(done_event)
    }

    fn copy_slab_to_ring_async(&mut self, slab_slot: usize, ring_page: usize) -> Result<()> {
        let slot_base = self.slab_base.offset_bytes(slab_slot * self.slab_slot_bytes);
        let ring_off = ring_page * self.page_stride;
        for (layer_idx, &cache_base) in self.swa_caches.iter().enumerate() {
            let dst = cache_base.offset_bytes(ring_off);
            let src = slot_base.offset_bytes(layer_idx * self.page_stride);
            dsv4_cuda::memcpy_d2d_async(dst, src, self.page_stride, self.main_stream)?;
        }
        Ok(())
    }
}

