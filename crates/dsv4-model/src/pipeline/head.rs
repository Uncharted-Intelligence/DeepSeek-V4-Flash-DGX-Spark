// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Drafter context precompute and `lm_head` projection stages for `ForwardStepCtx`.

use super::helpers::run_dense_linear;
use super::profiler::{PrefillPhase, StepProfiler};
use super::step::ForwardStepCtx;
use super::{LmHeadMode, LM_HEAD_AG_CHUNK_ROWS};
use crate::weights::DrafterWeights;
use dsv4_attn::StepAttnMetadata;
use dsv4_core::{DType, DevicePtr, EngineError, Result};
use dsv4_cuda::CudaStream;

impl<'a> ForwardStepCtx<'a> {
    fn run_drafter_main_proj(
        &self,
        main_stream: CudaStream,
        drafter: &DrafterWeights,
        draft_rows: usize,
    ) -> Result<()> {
        let bf16 = DType::Bf16.byte_size();
        let draft_aux_concat = self.arena.head.aux_hidden_concat;
        let main_proj_col_parallel = self.tp_size > 1
            && drafter.main_proj_out_dim_local > 0
            && drafter.main_proj_out_dim_local < self.mhc.hidden;

        if main_proj_col_parallel {
            if drafter.main_proj_out_dim_local.saturating_mul(self.tp_size) != self.mhc.hidden {
                return Err(EngineError::Topology {
                    tp_size: self.tp_size,
                    tp_rank: self.engine_cfg.tp_rank,
                    reason: format!(
                        "drafter main_proj_out_dim_local={} * tp_size={} != hidden_size={}",
                        drafter.main_proj_out_dim_local, self.tp_size, self.mhc.hidden
                    ),
                });
            }
            run_dense_linear(
                self.exl3,
                main_stream,
                draft_aux_concat,
                &drafter.main_proj_linear,
                self.arena.draft.main_normed,
                draft_rows,
            )?;
            let row_bytes = drafter.main_proj_out_dim_local * bf16;
            self.comm.all_gather_strided(
                main_stream,
                self.arena.draft.main_normed,
                self.arena.draft.main_x,
                draft_rows * row_bytes,
                row_bytes,
            )?;
        } else {
            run_dense_linear(
                self.exl3,
                main_stream,
                draft_aux_concat,
                &drafter.main_proj_linear,
                self.arena.draft.main_x,
                draft_rows,
            )?;
        }

        self.exl3.rms_norm(
            main_stream,
            self.arena.draft.main_x,
            drafter.main_norm_w,
            self.arena.draft.main_normed,
            draft_rows,
            self.mhc.hidden,
            self.mhc.eps,
        )
    }

    fn run_drafter_kv_precompute(
        &self,
        main_stream: CudaStream,
        drafter: &DrafterWeights,
        step_meta: &StepAttnMetadata,
        draft_rows: usize,
        draft_rel_off: usize,
    ) -> Result<()> {
        let bf16 = DType::Bf16.byte_size();
        let i64b = DType::I64.byte_size();
        let draft_ctx_meta = StepAttnMetadata {
            num_tokens: draft_rows,
            slot_mapping: self.arena.inputs.slot_mapping.offset_bytes(draft_rel_off * i64b),
            ..step_meta.clone()
        };
        let draft_positions = self.arena.inputs.positions.offset_bytes(draft_rel_off * i64b);
        let head_dim = self.model_cfg.head_dim;

        for d_layer in &drafter.layers {
            run_dense_linear(
                self.exl3,
                main_stream,
                self.arena.draft.main_normed,
                &d_layer.wkv,
                self.arena.attn.kv_latent,
                draft_rows,
            )?;
            self.exl3.rms_norm(
                main_stream,
                self.arena.attn.kv_latent,
                d_layer.kv_norm_w,
                self.arena.attn.kv_normed,
                draft_rows,
                head_dim,
                self.mhc.eps,
            )?;
            if !self.draft_slices.is_empty() {
                for &(src_off, dst_off, len) in &self.draft_slices {
                    let slice_meta = StepAttnMetadata {
                        num_tokens: len,
                        slot_mapping: self.arena.inputs.slot_mapping.offset_bytes(src_off * i64b),
                        ..step_meta.clone()
                    };
                    self.attn.rope_and_quant_swa_kv(
                        main_stream,
                        DevicePtr::NULL,
                        self.arena
                            .attn
                            .kv_normed
                            .offset_bytes(dst_off * head_dim * bf16),
                        self.arena.inputs.positions.offset_bytes(src_off * i64b),
                        d_layer.swa_kv_cache,
                        &slice_meta,
                        0,
                    )?;
                }
            } else {
                self.attn.rope_and_quant_swa_kv(
                    main_stream,
                    DevicePtr::NULL,
                    self.arena.attn.kv_normed,
                    draft_positions,
                    d_layer.swa_kv_cache,
                    &draft_ctx_meta,
                    0,
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn run_drafter_context_precompute(
        &self,
        main_stream: CudaStream,
        drafter: &DrafterWeights,
        step_meta: &StepAttnMetadata,
        final_rows: usize,
        prof: &mut StepProfiler<'_>,
    ) -> Result<()> {
        let draft_rows = if !self.draft_slices.is_empty() {
            self.draft_packed_rows
        } else {
            final_rows.min(self.arena.dims.aux_max_rows)
        };
        let draft_rel_off = final_rows - draft_rows;
        self.run_drafter_main_proj(main_stream, drafter, draft_rows)?;
        self.run_drafter_kv_precompute(main_stream, drafter, step_meta, draft_rows, draft_rel_off)?;
        prof.mark(PrefillPhase::DrafterCtx, main_stream)
    }

    fn mask_eos_logits(
        &self,
        main_stream: CudaStream,
        mask_ptr: DevicePtr,
        cnt: usize,
    ) -> Result<()> {
        if let Some(eos_id) = self.eos_token_id {
            if eos_id >= self.vocab_offset && eos_id < self.vocab_offset + self.local_vocab {
                self.exl3.bf16_mask_token_rows(
                    main_stream,
                    self.arena.head.lm_head_logits,
                    mask_ptr,
                    cnt,
                    self.local_vocab,
                    eos_id - self.vocab_offset,
                )?;
            }
        }
        Ok(())
    }

    fn run_lm_head_last_row(
        &self,
        main_stream: CudaStream,
        final_hidden: DevicePtr,
        final_rows: usize,
    ) -> Result<usize> {
        let bf16 = DType::Bf16.byte_size();
        let last_hidden = final_hidden.offset_bytes((final_rows - 1) * self.mhc.hidden * bf16);
        run_dense_linear(
            self.exl3,
            main_stream,
            last_hidden,
            &self.weights.lm_head,
            self.arena.head.lm_head_logits,
            1,
        )?;
        self.mask_eos_logits(
            main_stream,
            self.arena.inputs.suppress_eos.offset_bytes(final_rows - 1),
            1,
        )?;
        if self.step.use_rank_local_argmax {
            self.comm.greedy_argmax(
                main_stream,
                self.arena.head.lm_head_logits,
                self.vocab_offset,
                self.local_vocab,
                1,
                self.arena.head.argmax_out,
            )?;
        } else if self.tp_size > 1 {
            self.comm.all_gather_bytes(
                main_stream,
                self.arena.head.lm_head_logits,
                self.arena.head.lm_head_logits_full,
                self.local_vocab * bf16,
            )?;
        }
        Ok(1)
    }

    fn run_lm_head_all_rows_batched(
        &self,
        main_stream: CudaStream,
        final_hidden: DevicePtr,
        final_rows: usize,
    ) -> Result<()> {
        let bf16 = DType::Bf16.byte_size();
        run_dense_linear(
            self.exl3,
            main_stream,
            final_hidden,
            &self.weights.lm_head,
            self.arena.head.lm_head_logits,
            final_rows,
        )?;
        self.mask_eos_logits(main_stream, self.arena.inputs.suppress_eos, final_rows)?;
        if self.step.use_rank_local_argmax {
            self.comm.greedy_argmax(
                main_stream,
                self.arena.head.lm_head_logits,
                self.vocab_offset,
                self.local_vocab,
                final_rows,
                self.arena.head.argmax_out,
            )?;
        } else if self.tp_size > 1 {
            let mut r0 = 0usize;
            while r0 < final_rows {
                let cnt = (final_rows - r0).min(LM_HEAD_AG_CHUNK_ROWS);
                let src = self
                    .arena
                    .head
                    .lm_head_logits
                    .offset_bytes(r0 * self.local_vocab * bf16);
                let dst = self
                    .arena
                    .head
                    .lm_head_logits_full
                    .offset_bytes(r0 * self.tp_size * self.local_vocab * bf16);
                self.comm
                    .all_gather_bytes(main_stream, src, dst, cnt * self.local_vocab * bf16)?;
                r0 += cnt;
            }
        }
        Ok(())
    }

    fn run_lm_head_all_rows_chunked_argmax(
        &self,
        main_stream: CudaStream,
        final_hidden: DevicePtr,
        final_rows: usize,
    ) -> Result<()> {
        let bf16 = DType::Bf16.byte_size();
        let i32b = DType::I32.byte_size();
        let mut r0 = 0usize;
        while r0 < final_rows {
            let cnt = (final_rows - r0).min(self.arena.dims.lm_head_max_rows);
            let hidden_slice = final_hidden.offset_bytes(r0 * self.mhc.hidden * bf16);
            run_dense_linear(
                self.exl3,
                main_stream,
                hidden_slice,
                &self.weights.lm_head,
                self.arena.head.lm_head_logits,
                cnt,
            )?;
            self.mask_eos_logits(
                main_stream,
                self.arena.inputs.suppress_eos.offset_bytes(r0),
                cnt,
            )?;
            self.comm.greedy_argmax(
                main_stream,
                self.arena.head.lm_head_logits,
                self.vocab_offset,
                self.local_vocab,
                cnt,
                self.arena.head.argmax_out.offset_bytes(r0 * i32b),
            )?;
            r0 += cnt;
        }
        Ok(())
    }

    pub(super) fn run_lm_head(
        &self,
        main_stream: CudaStream,
        final_hidden: DevicePtr,
        final_rows: usize,
        prof: &mut StepProfiler<'_>,
    ) -> Result<usize> {
        let lm_head_rows_out = match self.lm_head_mode {
            LmHeadMode::Skip | LmHeadMode::DeferredChunked => 0,
            LmHeadMode::LastRowOnly => {
                self.run_lm_head_last_row(main_stream, final_hidden, final_rows)?
            }
            LmHeadMode::AllRows => {
                if final_rows <= self.arena.dims.lm_head_max_rows {
                    self.run_lm_head_all_rows_batched(main_stream, final_hidden, final_rows)?;
                } else if self.step.use_rank_local_argmax {
                    self.run_lm_head_all_rows_chunked_argmax(
                        main_stream,
                        final_hidden,
                        final_rows,
                    )?;
                } else {
                    return Err(EngineError::Capacity(format!(
                        "LmHeadMode::AllRows full-logits rows ({final_rows}) exceeds ScratchArena lm_head_max_rows ({}); use LmHeadMode::LastRowOnly or LmHeadMode::DeferredChunked",
                        self.arena.dims.lm_head_max_rows
                    )));
                }
                final_rows
            }
        };
        prof.mark(PrefillPhase::LmHead, main_stream)?;
        Ok(lm_head_rows_out)
    }
}
