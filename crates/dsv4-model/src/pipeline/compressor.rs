// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! KV and indexer compressor stages for `ForwardStepCtx`.

use super::helpers::{env_flag, run_dense_linear};
use super::step::ForwardStepCtx;
use crate::weights::{BackboneLayerWeights, CompressorWeights, IndexerWeights};
use dsv4_attn::{CompressedStepContext, V4CompressorStepParams};
use dsv4_core::{
    DevicePtr, Result, INDEXER_K_BYTES_PER_ROW, SWA_KV_BYTES_PER_TOKEN, SWA_PAGE_TOKENS,
};
use dsv4_cuda::CudaStream;
use std::sync::OnceLock;

impl<'a> ForwardStepCtx<'a> {
    pub(super) fn bind_layer_compressed_ctx(
        &self,
        layer: &BackboneLayerWeights,
        cr: usize,
    ) -> Result<(usize, DevicePtr)> {
        let kv_page_tokens = SWA_PAGE_TOKENS.div_ceil(cr.max(1));
        let active_kv_slot_mapping = if cr == 128 {
            self.arena.inputs.cr1_slot_mapping
        } else {
            self.arena.inputs.compressed_slot_mapping
        };
        let (block_tables, bt_stride, dense_lens) = if cr == 128 {
            (
                self.arena.inputs.c128_block_tables,
                self.c128_bt_stride,
                self.arena.inputs.c128_dense_lens,
            )
        } else {
            (self.arena.inputs.compressed_block_tables, 0, DevicePtr::NULL)
        };
        self.attn.bind_compressed_context(CompressedStepContext {
            positions: self.arena.inputs.positions,
            compressed_slot_mapping: active_kv_slot_mapping,
            compressed_block_tables: block_tables,
            compressed_block_table_stride: bt_stride,
            out_pre_rope_latent: DevicePtr::NULL,
            rms_norm_weight: layer
                .compressor
                .as_ref()
                .map(|c| c.norm_w)
                .unwrap_or(DevicePtr::NULL),
            rms_norm_weight_is_bf16: true,
            compressor_input_is_bf16: false,
            layer_compress_ratio: cr,
            indexer_max_seq_len: if self.will_use_graph {
                self.seq_bucket
            } else {
                self.max_step_seq_len
            },
            cmp_stride: if cr == 4 { self.model_cfg.index_topk } else { 0 },
            cmp_page_tokens: kv_page_tokens,
            cmp_page_stride_bytes: kv_page_tokens * SWA_KV_BYTES_PER_TOKEN,
            cmp_dense_lens: dense_lens,
        })?;
        Ok((kv_page_tokens, active_kv_slot_mapping))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_v4_compressor_params(
        &self,
        kv_latent: DevicePtr,
        gate_logits: DevicePtr,
        ape: DevicePtr,
        kv_slot_mapping: DevicePtr,
        state_ring: DevicePtr,
        rms_norm_weight: DevicePtr,
        compressed_kv_cache: DevicePtr,
        rows: usize,
        cr: usize,
        head_dim: usize,
        coff: usize,
        ring_capacity: usize,
        input_is_bf16: bool,
        page_tokens: usize,
        bytes_per_token: usize,
    ) -> V4CompressorStepParams {
        V4CompressorStepParams {
            kv_latent,
            gate_logits,
            ape,
            positions: self.arena.inputs.positions,
            token_to_req: self.arena.inputs.token_to_req,
            state_slot_mapping: self.arena.inputs.slot_mapping,
            kv_slot_mapping,
            state_ring,
            rms_norm_weight,
            out_pre_rope_latent: DevicePtr::NULL,
            compressed_kv_cache,
            num_tokens: rows,
            compress_ratio: cr,
            head_dim,
            coff,
            ring_capacity,
            input_is_bf16,
            weight_is_bf16: true,
            page_tokens,
            page_stride_bytes: page_tokens * bytes_per_token,
        }
    }

    fn run_compressor_fused_proj(
        &self,
        stream: CudaStream,
        comp: &CompressorWeights,
        cur_layer_in: DevicePtr,
        rows: usize,
    ) -> Result<(usize, bool)> {
        if comp.fused_into_wq_a_wkv {
            Ok((2, true))
        } else if let Some(ref lin_comp) = comp.fused_proj_linear {
            run_dense_linear(
                self.exl3,
                stream,
                cur_layer_in,
                lin_comp,
                self.arena.attn.comp_tp_local_f32,
                rows,
            )?;
            Ok((2, true))
        } else {
            self.exl3.bf16_row_gemv(
                stream,
                cur_layer_in,
                comp.fused_proj_bf16,
                self.arena.attn.comp_tp_local_f32,
                rows,
                self.mhc.hidden,
                comp.fused_proj_out_dim,
                true,
            )?;
            Ok((4, false))
        }
    }

    fn compressor_rank_ptrs(
        &self,
        comp: &CompressorWeights,
        rows: usize,
        elem_b: usize,
        comp_out_cols: usize,
    ) -> (DevicePtr, DevicePtr) {
        if comp.tp2_kv_gate_split {
            (
                self.arena.attn.comp_fused_f32,
                self.arena
                    .attn
                    .comp_fused_f32
                    .offset_bytes(rows * comp.fused_proj_out_dim * elem_b),
            )
        } else {
            (
                self.arena.attn.comp_tp_local_f32,
                self.arena
                    .attn
                    .comp_tp_local_f32
                    .offset_bytes(comp_out_cols * elem_b),
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn select_overlapped_comp_stream(
        &self,
        main_stream: CudaStream,
        side_stream: CudaStream,
        layer: &BackboneLayerWeights,
        comp: &CompressorWeights,
        rows: usize,
        elem_b: usize,
        pending_side_attn_mhc: &mut bool,
    ) -> Result<(CudaStream, bool)> {
        let ag_bytes = rows * comp.fused_proj_out_dim * elem_b;
        if self.overlap_comp_ag && comp.tp2_kv_gate_split {
            self.ops
                .record_event(self.cosched_fork_event, main_stream)?;
            self.ops
                .stream_wait_event(side_stream, self.cosched_fork_event)?;
            run_dense_linear(
                self.exl3,
                side_stream,
                self.arena.attn.qr_normed,
                &layer.wq_b,
                self.arena.attn.q,
                rows,
            )?;
            self.ops
                .record_event(self.cosched_join_event, side_stream)?;
            self.comm.all_gather_bytes(
                main_stream,
                self.arena.attn.comp_tp_local_f32,
                self.arena.attn.comp_fused_f32,
                ag_bytes,
            )?;
            return Ok((main_stream, true));
        }
        if self.side_comp_ag && comp.tp2_kv_gate_split {
            if *pending_side_attn_mhc {
                self.ops
                    .stream_wait_event(main_stream, self.cosched_join_event)?;
                *pending_side_attn_mhc = false;
            }
            self.ops
                .record_event(self.cosched_fork_event, main_stream)?;
            self.ops
                .stream_wait_event(side_stream, self.cosched_fork_event)?;
            self.comm.all_gather_bytes(
                side_stream,
                self.arena.attn.comp_tp_local_f32,
                self.arena.attn.comp_fused_f32,
                ag_bytes,
            )?;
            return Ok((side_stream, false));
        }
        if comp.tp2_kv_gate_split {
            self.comm.all_gather_bytes(
                main_stream,
                self.arena.attn.comp_tp_local_f32,
                self.arena.attn.comp_fused_f32,
                ag_bytes,
            )?;
        }
        self.ops
            .record_event(self.cosched_fork_event, main_stream)?;
        self.ops
            .stream_wait_event(side_stream, self.cosched_fork_event)?;
        Ok((side_stream, false))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_strided_kv_and_idx_compress(
        &self,
        stream: CudaStream,
        layer: &BackboneLayerWeights,
        comp: &CompressorWeights,
        cr: usize,
        kv_page_tokens: usize,
        active_kv_slot_mapping: DevicePtr,
        rows: usize,
        elem_b: usize,
        input_is_bf16: bool,
        allow_fused_cr128: bool,
    ) -> Result<()> {
        let coff = comp.compress_offset.max(1);
        let comp_out_cols = coff * self.model_cfg.head_dim;
        let local_cols = comp.fused_proj_out_dim;
        let (rank0_ptr, rank1_ptr) = self.compressor_rank_ptrs(comp, rows, elem_b, comp_out_cols);
        let kv_params = self.build_v4_compressor_params(
            rank0_ptr,
            rank1_ptr,
            comp.ape_bf16,
            active_kv_slot_mapping,
            comp.state_ring,
            comp.norm_w,
            comp.compressed_kv_cache,
            rows,
            cr,
            self.model_cfg.head_dim,
            coff,
            comp.state_ring_capacity,
            input_is_bf16,
            kv_page_tokens,
            SWA_KV_BYTES_PER_TOKEN,
        );
        let idx_comp_opt = layer
            .indexer
            .as_ref()
            .and_then(|idx| idx.idx_compressor.as_ref().map(|ic| (idx, ic)));
        let ran_fused_cr128 = allow_fused_cr128
            && cr == 128
            && coff == 1
            && self.model_cfg.head_dim == 512
            && self.model_cfg.index_head_dim == 128
            && idx_comp_opt.is_some_and(|(_, ic)| ic.compress_offset.max(1) == 1);

        if ran_fused_cr128 {
            let (idx, idx_comp) = idx_comp_opt.expect("checked is_some");
            let idx_params = self.build_idx_strided_params(
                rank0_ptr,
                rank1_ptr,
                comp_out_cols * elem_b,
                idx,
                idx_comp,
                cr,
                1,
                kv_page_tokens,
                active_kv_slot_mapping,
                rows,
                input_is_bf16,
            );
            return self.attn.compress_kv_idx_cr128_fused(
                stream,
                &kv_params,
                &idx_params,
                local_cols,
                local_cols,
            );
        }

        self.attn
            .compress_kv_step_v4_strided(stream, &kv_params, local_cols, local_cols)?;
        if let Some((idx, idx_comp)) = idx_comp_opt {
            let icoff = idx_comp.compress_offset.max(1);
            let idx_params = self.build_idx_strided_params(
                rank0_ptr,
                rank1_ptr,
                comp_out_cols * elem_b,
                idx,
                idx_comp,
                cr,
                icoff,
                kv_page_tokens,
                active_kv_slot_mapping,
                rows,
                input_is_bf16,
            );
            self.attn
                .compress_kv_step_v4_strided(stream, &idx_params, local_cols, local_cols)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_idx_strided_params(
        &self,
        rank0_ptr: DevicePtr,
        rank1_ptr: DevicePtr,
        icomp_off_b: usize,
        idx: &IndexerWeights,
        idx_comp: &CompressorWeights,
        cr: usize,
        icoff: usize,
        kv_page_tokens: usize,
        active_kv_slot_mapping: DevicePtr,
        rows: usize,
        input_is_bf16: bool,
    ) -> V4CompressorStepParams {
        self.build_v4_compressor_params(
            rank0_ptr.offset_bytes(icomp_off_b),
            rank1_ptr.offset_bytes(icomp_off_b),
            idx_comp.ape_bf16,
            active_kv_slot_mapping,
            idx_comp.state_ring,
            idx_comp.norm_w,
            idx.k_cache_fp8,
            rows,
            cr,
            self.model_cfg.index_head_dim,
            icoff,
            idx_comp.state_ring_capacity,
            input_is_bf16,
            kv_page_tokens,
            INDEXER_K_BYTES_PER_ROW,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_compressor_overlapped(
        &self,
        main_stream: CudaStream,
        layer: &BackboneLayerWeights,
        comp: &CompressorWeights,
        cr: usize,
        cur_layer_in: DevicePtr,
        kv_page_tokens: usize,
        active_kv_slot_mapping: DevicePtr,
        rows: usize,
        pending_side_attn_mhc: &mut bool,
    ) -> Result<bool> {
        let side_stream = self.ops.side_stream();
        let (elem_b, input_is_bf16) =
            self.run_compressor_fused_proj(main_stream, comp, cur_layer_in, rows)?;
        let (comp_stream, ran_wq_b_on_side) = self.select_overlapped_comp_stream(
            main_stream,
            side_stream,
            layer,
            comp,
            rows,
            elem_b,
            pending_side_attn_mhc,
        )?;
        static FUSE_CR128_COMP: OnceLock<bool> = OnceLock::new();
        let fuse_cr128_comp = *FUSE_CR128_COMP.get_or_init(|| env_flag("DSV4_FUSE_CR128_COMP", true));
        self.run_strided_kv_and_idx_compress(
            comp_stream,
            layer,
            comp,
            cr,
            kv_page_tokens,
            active_kv_slot_mapping,
            rows,
            elem_b,
            input_is_bf16,
            fuse_cr128_comp,
        )?;
        if !(self.overlap_comp_ag && comp.tp2_kv_gate_split) {
            self.ops
                .record_event(self.cosched_join_event, side_stream)?;
        }
        Ok(ran_wq_b_on_side)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_compressor_inline(
        &self,
        main_stream: CudaStream,
        layer: &BackboneLayerWeights,
        comp: &CompressorWeights,
        cr: usize,
        cur_layer_in: DevicePtr,
        kv_page_tokens: usize,
        active_kv_slot_mapping: DevicePtr,
        rows: usize,
    ) -> Result<()> {
        if (comp.tp2_kv_gate_split || comp.fused_into_wq_a_wkv) && self.tp_size == 2 {
            let (elem_b, input_is_bf16) =
                self.run_compressor_fused_proj(main_stream, comp, cur_layer_in, rows)?;
            if comp.tp2_kv_gate_split {
                self.comm.all_gather_bytes(
                    main_stream,
                    self.arena.attn.comp_tp_local_f32,
                    self.arena.attn.comp_fused_f32,
                    rows * comp.fused_proj_out_dim * elem_b,
                )?;
            }
            return self.run_strided_kv_and_idx_compress(
                main_stream,
                layer,
                comp,
                cr,
                kv_page_tokens,
                active_kv_slot_mapping,
                rows,
                elem_b,
                input_is_bf16,
                false,
            );
        }
        self.run_compressor_inline_standalone(
            main_stream,
            layer,
            comp,
            cr,
            cur_layer_in,
            kv_page_tokens,
            active_kv_slot_mapping,
            rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_compressor_inline_standalone(
        &self,
        main_stream: CudaStream,
        layer: &BackboneLayerWeights,
        comp: &CompressorWeights,
        cr: usize,
        cur_layer_in: DevicePtr,
        kv_page_tokens: usize,
        active_kv_slot_mapping: DevicePtr,
        rows: usize,
    ) -> Result<()> {
        let coff = comp.compress_offset.max(1);
        let comp_out_cols = coff * self.model_cfg.head_dim;
        let gate_buf = if coff > 1 {
            self.arena.attn.wo_a_out
        } else {
            self.arena.attn.comp_gate_f32
        };
        self.run_standalone_compress_step(
            main_stream,
            comp,
            cur_layer_in,
            self.arena.attn.comp_latent_f32,
            gate_buf,
            rows,
            cr,
            self.model_cfg.head_dim,
            coff,
            comp_out_cols,
            active_kv_slot_mapping,
            comp.compressed_kv_cache,
            kv_page_tokens,
            SWA_KV_BYTES_PER_TOKEN,
        )?;
        if let Some(ref idx) = layer.indexer {
            if let Some(ref idx_comp) = idx.idx_compressor {
                let icoff = idx_comp.compress_offset.max(1);
                let icomp_cols = icoff * self.model_cfg.index_head_dim;
                self.run_standalone_compress_step(
                    main_stream,
                    idx_comp,
                    cur_layer_in,
                    self.arena.attn.comp_fused_f32,
                    self.arena.attn.wo_a_out,
                    rows,
                    cr,
                    self.model_cfg.index_head_dim,
                    icoff,
                    icomp_cols,
                    active_kv_slot_mapping,
                    idx.k_cache_fp8,
                    kv_page_tokens,
                    INDEXER_K_BYTES_PER_ROW,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_standalone_compress_step(
        &self,
        stream: CudaStream,
        comp: &CompressorWeights,
        cur_layer_in: DevicePtr,
        latent_buf: DevicePtr,
        gate_buf: DevicePtr,
        rows: usize,
        cr: usize,
        head_dim: usize,
        coff: usize,
        out_cols: usize,
        kv_slot_mapping: DevicePtr,
        cache_ptr: DevicePtr,
        kv_page_tokens: usize,
        bytes_per_token: usize,
    ) -> Result<()> {
        self.exl3.bf16_row_gemv(
            stream,
            cur_layer_in,
            comp.wkv_bf16,
            latent_buf,
            rows,
            self.mhc.hidden,
            out_cols,
            true,
        )?;
        if let Some(wgate) = comp.wgate_bf16 {
            self.exl3.bf16_row_gemv(
                stream,
                cur_layer_in,
                wgate,
                gate_buf,
                rows,
                self.mhc.hidden,
                out_cols,
                true,
            )?;
        }
        let params = self.build_v4_compressor_params(
            latent_buf,
            if comp.wgate_bf16.is_some() {
                gate_buf
            } else {
                DevicePtr::NULL
            },
            comp.ape_bf16,
            kv_slot_mapping,
            comp.state_ring,
            comp.norm_w,
            cache_ptr,
            rows,
            cr,
            head_dim,
            coff,
            comp.state_ring_capacity,
            false,
            kv_page_tokens,
            bytes_per_token,
        );
        self.attn.compress_kv_step_v4(stream, &params)
    }
}
