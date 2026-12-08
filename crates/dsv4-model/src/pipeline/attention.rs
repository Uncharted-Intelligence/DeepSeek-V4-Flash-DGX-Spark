// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Attention, sparse indexer, and output projection stages for `ForwardStepCtx`.

use super::helpers::{run_dense_linear, run_grouped_wq_a_wkv_and_norms, run_wo_a_batched};
use super::profiler::{PrefillPhase, StepProfiler};
use super::step::ForwardStepCtx;
use crate::weights::{BackboneLayerWeights, IndexerWeights};
use dsv4_attn::StepAttnMetadata;
use dsv4_core::{DevicePtr, Result};
use dsv4_cuda::CudaStream;

impl<'a> ForwardStepCtx<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layer_attention(
        &self,
        main_stream: CudaStream,
        layer: &BackboneLayerWeights,
        cr: usize,
        cur_layer_in: DevicePtr,
        step_meta: &StepAttnMetadata,
        pending_side_attn_mhc: &mut bool,
        prof: &mut StepProfiler<'_>,
    ) -> Result<()> {
        let lid = layer.layer_id;
        let rows = step_meta.num_tokens;
        self.run_layer_qkv_proj(main_stream, layer, cur_layer_in, rows)?;

        let layer_meta = StepAttnMetadata {
            num_tokens: rows,
            slot_mapping: self.arena.inputs.slot_mapping,
            candidate_blocks: DevicePtr::NULL,
            ..step_meta.clone()
        };
        let (kv_page_tokens, active_kv_slot_mapping) =
            self.bind_layer_compressed_ctx(layer, cr)?;
        let pending_v4_comp_join = self.run_layer_compressor_and_wq_b(
            main_stream,
            layer,
            cr,
            cur_layer_in,
            &layer_meta,
            kv_page_tokens,
            active_kv_slot_mapping,
            pending_side_attn_mhc,
            prof,
        )?;
        self.run_layer_indexer(
            main_stream,
            layer,
            cr,
            cur_layer_in,
            &layer_meta,
            pending_v4_comp_join,
        )?;
        self.run_sparse_mla_and_wo(main_stream, layer, lid, cr, &layer_meta, rows, prof)
    }

    fn run_layer_qkv_proj(
        &self,
        main_stream: CudaStream,
        layer: &BackboneLayerWeights,
        cur_layer_in: DevicePtr,
        rows: usize,
    ) -> Result<()> {
        let (comp_tail_out, comp_tail_cols) = layer
            .compressor
            .as_ref()
            .filter(|c| c.fused_into_wq_a_wkv)
            .map(|c| (self.arena.attn.comp_tp_local_f32, c.fused_proj_out_dim))
            .unwrap_or((DevicePtr::NULL, 0));
        run_grouped_wq_a_wkv_and_norms(
            self.exl3,
            main_stream,
            cur_layer_in,
            &layer.wq_a,
            &layer.wkv,
            layer.wq_a_wkv.as_ref(),
            layer.q_norm_w,
            layer.kv_norm_w,
            self.arena,
            rows,
            self.model_cfg.q_lora_rank,
            self.model_cfg.head_dim,
            self.mhc.eps,
            comp_tail_out,
            comp_tail_cols,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_compressor_and_wq_b(
        &self,
        main_stream: CudaStream,
        layer: &BackboneLayerWeights,
        cr: usize,
        cur_layer_in: DevicePtr,
        layer_meta: &StepAttnMetadata,
        kv_page_tokens: usize,
        active_kv_slot_mapping: DevicePtr,
        pending_side_attn_mhc: &mut bool,
        prof: &mut StepProfiler<'_>,
    ) -> Result<bool> {
        let rows = layer_meta.num_tokens;
        let overlap_v4_comp = self.use_cosched
            && rows <= 32
            && self.tp_size == 2
            && layer
                .compressor
                .as_ref()
                .is_some_and(|c| c.tp2_kv_gate_split || c.fused_into_wq_a_wkv)
            && self.overlap_comp;
        let ran_wq_b_on_side = if overlap_v4_comp {
            if let Some(ref comp) = layer.compressor {
                self.run_compressor_overlapped(
                    main_stream,
                    layer,
                    comp,
                    cr,
                    cur_layer_in,
                    kv_page_tokens,
                    active_kv_slot_mapping,
                    rows,
                    pending_side_attn_mhc,
                )?
            } else {
                false
            }
        } else {
            false
        };

        if ran_wq_b_on_side {
            self.ops
                .stream_wait_event(main_stream, self.cosched_join_event)?;
            *pending_side_attn_mhc = false;
        } else {
            run_dense_linear(
                self.exl3,
                main_stream,
                self.arena.attn.qr_normed,
                &layer.wq_b,
                self.arena.attn.q,
                rows,
            )?;
            prof.mark(PrefillPhase::AttnProj, main_stream)?;
        }

        self.attn.rope_and_quant_swa_kv_with_q_norm(
            main_stream,
            self.arena.attn.q,
            self.arena.attn.kv_normed,
            self.arena.inputs.positions,
            layer.swa_kv_cache,
            layer_meta,
            cr,
            true,
            self.mhc.eps,
        )?;

        if overlap_v4_comp {
            if !ran_wq_b_on_side {
                *pending_side_attn_mhc = false;
                if layer.indexer.is_some() {
                    return Ok(true);
                }
                self.ops
                    .stream_wait_event(main_stream, self.cosched_join_event)?;
            }
        } else if let Some(ref comp) = layer.compressor {
            self.run_compressor_inline(
                main_stream,
                layer,
                comp,
                cr,
                cur_layer_in,
                kv_page_tokens,
                active_kv_slot_mapping,
                rows,
            )?;
        }
        Ok(false)
    }

    fn run_layer_indexer(
        &self,
        main_stream: CudaStream,
        layer: &BackboneLayerWeights,
        cr: usize,
        cur_layer_in: DevicePtr,
        layer_meta: &StepAttnMetadata,
        mut pending_v4_comp_join: bool,
    ) -> Result<()> {
        if let Some(ref idx) = layer.indexer {
            let short_ctx_skip_idx = (self.seq_bucket / cr.max(1)) <= self.model_cfg.index_topk;
            if pending_v4_comp_join && !short_ctx_skip_idx {
                self.ops
                    .stream_wait_event(main_stream, self.cosched_join_event)?;
                pending_v4_comp_join = false;
            }
            self.run_indexer_q_and_topk(
                main_stream,
                layer,
                idx,
                cur_layer_in,
                layer_meta,
                short_ctx_skip_idx,
            )?;
        }
        if pending_v4_comp_join {
            self.ops
                .stream_wait_event(main_stream, self.cosched_join_event)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_sparse_mla_and_wo(
        &self,
        main_stream: CudaStream,
        layer: &BackboneLayerWeights,
        lid: usize,
        cr: usize,
        layer_meta: &StepAttnMetadata,
        rows: usize,
        prof: &mut StepProfiler<'_>,
    ) -> Result<()> {
        let compressed_kv_ptr = self
            .model_cfg
            .kv_source_for(lid)
            .and_then(|src| self.weights.layers[src].compressor.as_ref())
            .map(|c| c.compressed_kv_cache)
            .unwrap_or(DevicePtr::NULL);
        let topk_ptr = if self.model_cfg.index_source_for(lid).is_some() {
            self.arena.attn.topk_indices
        } else {
            DevicePtr::NULL
        };
        self.attn.sparse_mla_decode_with_inv_rope(
            main_stream,
            self.arena.attn.q,
            layer.swa_kv_cache,
            compressed_kv_ptr,
            topk_ptr,
            layer.attn_sink,
            self.arena.attn.o,
            self.arena.attn.o_rot,
            self.arena.inputs.positions,
            layer_meta,
            self.local_heads,
            self.local_o_groups,
            self.heads_per_group,
            cr,
            false,
        )?;
        prof.mark(PrefillPhase::AttnCore, main_stream)?;

        run_wo_a_batched(
            self.exl3,
            main_stream,
            layer.wo_a_wfmt_batched,
            layer.wo_a_fp8_batched,
            self.arena.attn.o_rot,
            self.arena.attn.wo_a_out,
            rows,
            || format!("layer.{lid}.wo_a"),
            "missing batched wo_a weight for V4 Flash",
        )?;
        run_dense_linear(
            self.exl3,
            main_stream,
            self.arena.attn.wo_a_out,
            &layer.wo_b,
            self.arena.backbone.sublayer_out,
            rows,
        )?;
        prof.mark(PrefillPhase::AttnProj, main_stream)
    }

    fn run_indexer_q_col_parallel(
        &self,
        stream: CudaStream,
        idx: &IndexerWeights,
        layer_rows: usize,
        cr: usize,
    ) -> Result<()> {
        let global_n_heads = self.model_cfg.index_n_heads;
        let local_h = idx.wq_b_local_heads;
        let q_shard_bytes = layer_rows * local_h * self.model_cfg.index_head_dim;
        let w_local_ptr = self.arena.attn.idx_q_packed_local.offset_bytes(q_shard_bytes);
        self.attn.indexer_q_rope_quant_strided(
            stream,
            self.arena.attn.idx_q_bf16,
            self.arena.attn.idx_weights,
            self.arena.inputs.positions,
            self.arena.attn.idx_q_packed_local,
            w_local_ptr,
            layer_rows,
            local_h,
            global_n_heads,
            cr,
            true,
            global_n_heads,
            self.tp_rank * local_h,
            false,
        )?;
        let shard_stride_bytes = (q_shard_bytes + layer_rows * local_h * 4 + 15) & !15;
        self.comm.all_gather_bytes(
            stream,
            self.arena.attn.idx_q_packed_local,
            self.arena.attn.idx_q_packed_gathered,
            shard_stride_bytes,
        )?;
        self.attn.indexer_unpack_gathered_q_weights(
            stream,
            self.arena.attn.idx_q_packed_gathered,
            self.arena.attn.idx_q_fp8,
            self.arena.attn.idx_weights_f32,
            layer_rows,
            self.tp_size,
            local_h,
            shard_stride_bytes,
        )
    }

    fn run_indexer_q_and_topk(
        &self,
        stream: CudaStream,
        layer: &BackboneLayerWeights,
        idx: &IndexerWeights,
        cur_layer_in: DevicePtr,
        layer_meta: &StepAttnMetadata,
        short_ctx_bypass: bool,
    ) -> Result<()> {
        let lid = layer.layer_id;
        let cr = self.model_cfg.compress_ratio(lid);
        let layer_rows = layer_meta.num_tokens;
        let global_n_heads = self.model_cfg.index_n_heads;
        let col_par = self.tp_size > 1
            && idx.wq_b_local_heads > 0
            && idx.wq_b_local_heads < global_n_heads
            && idx.wq_b_local_heads * self.tp_size == global_n_heads;

        if !short_ctx_bypass {
            self.exl3.bf16_row_gemv(
                stream,
                cur_layer_in,
                idx.weights_proj_bf16,
                self.arena.attn.idx_weights,
                layer_rows,
                self.mhc.hidden,
                global_n_heads,
                false,
            )?;
            run_dense_linear(
                self.exl3,
                stream,
                self.arena.attn.qr_normed,
                &idx.wq_b_linear,
                self.arena.attn.idx_q_bf16,
                layer_rows,
            )?;
            if col_par {
                self.run_indexer_q_col_parallel(stream, idx, layer_rows, cr)?;
            } else {
                self.attn.indexer_q_rope_quant(
                    stream,
                    self.arena.attn.idx_q_bf16,
                    self.arena.attn.idx_weights,
                    self.arena.inputs.positions,
                    self.arena.attn.idx_q_fp8,
                    self.arena.attn.idx_weights_f32,
                    layer_rows,
                    cr,
                    true,
                )?;
            }
        }

        let k_cache = self
            .model_cfg
            .kv_source_for(lid)
            .and_then(|src| self.weights.layers[src].indexer.as_ref())
            .map(|w| w.k_cache_fp8)
            .unwrap_or(idx.k_cache_fp8);
        self.attn.sparse_indexer_topk(
            stream,
            self.arena.attn.idx_q_fp8,
            self.arena.attn.idx_weights_f32,
            k_cache,
            self.arena.attn.topk_indices,
            layer_meta,
            false,
            self.model_cfg.index_topk,
        )
    }
}
