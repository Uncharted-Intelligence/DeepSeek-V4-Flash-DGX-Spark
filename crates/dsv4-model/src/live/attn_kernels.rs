// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use dsv4_attn::{
    AttentionKernels, CompressedStepContext, CudaAttentionKernels, IndexerStepParams,
    SparseMlaParams, StepAttnMetadata, V4CompressorStepParams,
};
use dsv4_core::{
    DevicePtr, EngineError, Result, INDEXER_K_BYTES_PER_ROW, SWA_KV_BYTES_PER_TOKEN,
    SWA_PAGE_TOKENS,
};
use dsv4_cuda::CudaStream;
use std::sync::{Arc, Mutex};

/// all 4 compressed KV source layers with zero prefix-cache aliasing.
pub(super) struct LiveAttentionKernels {
    inner: Arc<CudaAttentionKernels>,
    ctx: Mutex<CompressedStepContext>,
}

impl LiveAttentionKernels {
    pub(super) fn new(inner: Arc<CudaAttentionKernels>) -> Self {
        Self {
            inner,
            ctx: Mutex::new(CompressedStepContext {
                rms_norm_weight_is_bf16: true,
                ..CompressedStepContext::default()
            }),
        }
    }
    fn current_ctx(&self) -> Result<CompressedStepContext> {
        self.ctx.lock().map(|g| *g).map_err(|_| EngineError::Cuda {
            op: "LiveAttentionKernels::ctx".to_owned(),
            code: -1,
            message: "mutex poisoned".to_owned(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_sparse_mla_params(
        &self,
        q: DevicePtr,
        swa_kv_cache: DevicePtr,
        compressed_kv_cache: DevicePtr,
        topk_indices: DevicePtr,
        attn_sink: DevicePtr,
        out_o: DevicePtr,
        meta: &StepAttnMetadata,
        local_heads: usize,
    ) -> Result<(SparseMlaParams, Option<DevicePtr>)> {
        let ctx = self.current_ctx()?;
        let cfg = self.inner.config();
        let is_dense_cmp =
            !compressed_kv_cache.is_null() && topk_indices.is_null() && !ctx.cmp_dense_lens.is_null();
        let has_cmp = (!compressed_kv_cache.is_null() && !topk_indices.is_null()) || is_dense_cmp;
        let cr = ctx.layer_compress_ratio.max(1);
        let cmp_page_tokens = if ctx.cmp_page_tokens > 0 {
            ctx.cmp_page_tokens
        } else if has_cmp {
            SWA_PAGE_TOKENS.div_ceil(cr)
        } else {
            cfg.page_tokens
        };
        let cmp_page_stride_bytes = if ctx.cmp_page_stride_bytes > 0 {
            ctx.cmp_page_stride_bytes
        } else {
            cmp_page_tokens * SWA_KV_BYTES_PER_TOKEN
        };
        let cmp_block_table = if !has_cmp {
            DevicePtr::NULL
        } else if !ctx.compressed_block_tables.is_null() {
            ctx.compressed_block_tables
        } else {
            meta.block_tables
        };
        let cmp_bt_stride = if ctx.compressed_block_table_stride > 0 {
            ctx.compressed_block_table_stride
        } else {
            cfg.block_table_stride
        };
        let cmp_stride = if is_dense_cmp {
            ctx.cmp_stride
        } else if has_cmp {
            if ctx.cmp_stride > 0 {
                ctx.cmp_stride
            } else {
                cfg.indexer_topk
            }
        } else {
            0
        };
        let num_splits = if meta.num_tokens <= 48 {
            self.inner
                .recommend_mla_splits(meta.num_tokens, local_heads, has_cmp)
        } else {
            1
        };
        let bmm1_scale = (cfg.head_dim as f32).powf(-0.5);
        Ok((
            SparseMlaParams {
                q,
                swa_kv_cache,
                swa_indices: self.inner.swa_indices_ptr(),
                swa_lens: self.inner.swa_lens_ptr(),
                swa_stride: cfg.swa_width(),
                swa_page_tokens: cfg.page_tokens,
                swa_page_stride_bytes: cfg.kv_page_stride_bytes,
                cmp_kv_cache: compressed_kv_cache,
                cmp_indices: topk_indices,
                cmp_block_table,
                token_to_req: self.inner.token_to_req_ptr(),
                cmp_stride,
                cmp_bt_stride,
                cmp_page_tokens,
                cmp_page_stride_bytes,
                cmp_indices_are_global: false,
                attn_sink,
                out_o,
                num_tokens: meta.num_tokens,
                local_heads,
                num_splits,
                bmm1_scale,
            },
            is_dense_cmp.then_some(ctx.cmp_dense_lens),
        ))
    }
}

impl AttentionKernels for LiveAttentionKernels {
    fn build_batched_swa_metadata(
        &self,
        stream: CudaStream,
        meta: &StepAttnMetadata,
    ) -> Result<()> {
        self.inner.build_batched_swa_metadata(stream, meta)
    }

    fn rope_and_quant_swa_kv(
        &self,
        stream: CudaStream,
        q: DevicePtr,
        kv: DevicePtr,
        positions: DevicePtr,
        kv_cache: DevicePtr,
        meta: &StepAttnMetadata,
        compress_ratio: usize,
    ) -> Result<()> {
        self.inner
            .rope_and_quant_swa_kv(stream, q, kv, positions, kv_cache, meta, compress_ratio)
    }

    fn compress_kv_step(
        &self,
        stream: CudaStream,
        kv_latent: DevicePtr,
        gate_logits: DevicePtr,
        compressed_kv_cache: DevicePtr,
        meta: &StepAttnMetadata,
        compress_ratio: usize,
    ) -> Result<()> {
        self.inner.compress_kv_step(
            stream,
            kv_latent,
            gate_logits,
            compressed_kv_cache,
            meta,
            compress_ratio,
        )
    }

    fn compress_kv_step_strided(
        &self,
        stream: CudaStream,
        kv_latent: DevicePtr,
        gate_logits: DevicePtr,
        compressed_kv_cache: DevicePtr,
        meta: &StepAttnMetadata,
        compress_ratio: usize,
        kv_row_stride: usize,
        gate_row_stride: usize,
    ) -> Result<()> {
        self.inner.compress_kv_step_strided(
            stream,
            kv_latent,
            gate_logits,
            compressed_kv_cache,
            meta,
            compress_ratio,
            kv_row_stride,
            gate_row_stride,
        )
    }

    fn sparse_indexer_topk(
        &self,
        stream: CudaStream,
        index_q_fp8: DevicePtr,
        index_weights: DevicePtr,
        index_k_cache: DevicePtr,
        out_topk_indices: DevicePtr,
        meta: &StepAttnMetadata,
        is_candidate_source: bool,
        topk: usize,
    ) -> Result<()> {
        let ctx = self.current_ctx()?;
        let cfg = self.inner.config();
        let cr = ctx.layer_compress_ratio.max(1);
        let k_page_tokens = SWA_PAGE_TOKENS.div_ceil(cr);
        let k_page_stride_bytes = k_page_tokens * INDEXER_K_BYTES_PER_ROW;
        let max_seq_len = if ctx.indexer_max_seq_len > 0 {
            ctx.indexer_max_seq_len
        } else {
            cfg.max_model_len
        };
        let block_tables = if !ctx.compressed_block_tables.is_null() {
            ctx.compressed_block_tables
        } else {
            meta.block_tables
        };
        let bt_stride = if ctx.compressed_block_table_stride > 0 {
            ctx.compressed_block_table_stride
        } else {
            cfg.block_table_stride
        };
        self.inner.sparse_indexer_topk_full(
            stream,
            &IndexerStepParams {
                index_q_fp8,
                index_weights,
                index_k_cache,
                out_topk_indices,
                candidate_blocks: meta.candidate_blocks,
                cu_seqlens_q: meta.cu_seqlens_q,
                seq_lens: meta.seq_lens,
                block_tables,
                slot_mapping: meta.slot_mapping,
                num_tokens: meta.num_tokens,
                num_reqs: meta.num_reqs,
                is_causal: meta.is_causal,
                compress_ratio: cr,
                max_seq_len,
                is_candidate_source,
                topk,
                block_table_stride: bt_stride,
                k_page_tokens,
                k_page_stride_bytes,
            },
        )
    }

    fn sparse_indexer_topk_full(&self, stream: CudaStream, p: &IndexerStepParams) -> Result<()> {
        self.inner.sparse_indexer_topk_full(stream, p)
    }

    fn sparse_mla_decode(
        &self,
        stream: CudaStream,
        q: DevicePtr,
        swa_kv_cache: DevicePtr,
        compressed_kv_cache: DevicePtr,
        topk_indices: DevicePtr,
        attn_sink: DevicePtr,
        out_o: DevicePtr,
        meta: &StepAttnMetadata,
        local_heads: usize,
    ) -> Result<()> {
        let (params, dense_lens) = self.build_sparse_mla_params(
            q,
            swa_kv_cache,
            compressed_kv_cache,
            topk_indices,
            attn_sink,
            out_o,
            meta,
            local_heads,
        )?;
        if let Some(cmp_dense_lens) = dense_lens {
            self.inner
                .sparse_mla_forward_dense_cmp(stream, &params, cmp_dense_lens)
        } else {
            self.inner.sparse_mla_forward(stream, &params)
        }
    }

    fn sparse_mla_forward(&self, stream: CudaStream, p: &SparseMlaParams) -> Result<()> {
        self.inner.sparse_mla_forward(stream, p)
    }

    fn sparse_mla_forward_dense_cmp(
        &self,
        stream: CudaStream,
        p: &SparseMlaParams,
        cmp_dense_lens: DevicePtr,
    ) -> Result<()> {
        self.inner
            .sparse_mla_forward_dense_cmp(stream, p, cmp_dense_lens)
    }

    fn sparse_mla_forward_dense_cmp_with_inv_rope(
        &self,
        stream: CudaStream,
        p: &SparseMlaParams,
        cmp_dense_lens: DevicePtr,
        out_o_rot: DevicePtr,
        positions: DevicePtr,
        local_groups: usize,
        heads_per_group: usize,
        compress_ratio: usize,
        group_major: bool,
    ) -> Result<()> {
        self.inner.sparse_mla_forward_dense_cmp_with_inv_rope(
            stream,
            p,
            cmp_dense_lens,
            out_o_rot,
            positions,
            local_groups,
            heads_per_group,
            compress_ratio,
            group_major,
        )
    }

    fn sparse_mla_decode_with_inv_rope(
        &self,
        stream: CudaStream,
        q: DevicePtr,
        swa_kv_cache: DevicePtr,
        compressed_kv_cache: DevicePtr,
        topk_indices: DevicePtr,
        attn_sink: DevicePtr,
        out_o: DevicePtr,
        out_o_rot: DevicePtr,
        positions: DevicePtr,
        meta: &StepAttnMetadata,
        local_heads: usize,
        local_groups: usize,
        heads_per_group: usize,
        compress_ratio: usize,
        group_major: bool,
    ) -> Result<()> {
        let (params, dense_lens) = self.build_sparse_mla_params(
            q,
            swa_kv_cache,
            compressed_kv_cache,
            topk_indices,
            attn_sink,
            out_o,
            meta,
            local_heads,
        )?;
        if let Some(cmp_dense_lens) = dense_lens {
            self.inner.sparse_mla_forward_dense_cmp_with_inv_rope(
                stream,
                &params,
                cmp_dense_lens,
                out_o_rot,
                positions,
                local_groups,
                heads_per_group,
                compress_ratio,
                group_major,
            )
        } else {
            self.inner.sparse_mla_forward_with_inv_rope(
                stream,
                &params,
                out_o_rot,
                positions,
                local_groups,
                heads_per_group,
                compress_ratio,
                group_major,
            )
        }
    }

    fn sparse_mla_forward_with_inv_rope(
        &self,
        stream: CudaStream,
        p: &SparseMlaParams,
        out_o_rot: DevicePtr,
        positions: DevicePtr,
        local_groups: usize,
        heads_per_group: usize,
        compress_ratio: usize,
        group_major: bool,
    ) -> Result<()> {
        self.inner.sparse_mla_forward_with_inv_rope(
            stream,
            p,
            out_o_rot,
            positions,
            local_groups,
            heads_per_group,
            compress_ratio,
            group_major,
        )
    }

    fn inv_rope(
        &self,
        stream: CudaStream,
        o: DevicePtr,
        positions: DevicePtr,
        out_o_rot: DevicePtr,
        rows: usize,
        local_groups: usize,
        heads_per_group: usize,
    ) -> Result<()> {
        self.inner
            .inv_rope(stream, o, positions, out_o_rot, rows, local_groups, heads_per_group)
    }

    fn inv_rope_with_ratio(
        &self,
        stream: CudaStream,
        o: DevicePtr,
        positions: DevicePtr,
        out_o_rot: DevicePtr,
        rows: usize,
        local_groups: usize,
        heads_per_group: usize,
        compress_ratio: usize,
        group_major: bool,
    ) -> Result<()> {
        self.inner.inv_rope_with_ratio(
            stream,
            o,
            positions,
            out_o_rot,
            rows,
            local_groups,
            heads_per_group,
            compress_ratio,
            group_major,
        )
    }

    fn bind_compressed_context(&self, ctx: CompressedStepContext) -> Result<()> {
        if let Ok(mut g) = self.ctx.lock() {
            *g = ctx;
        }
        self.inner.bind_compressed_context(ctx)
    }

    fn indexer_k_norm_rope_store(
        &self,
        stream: CudaStream,
        k_pre: DevicePtr,
        k_norm_weight: DevicePtr,
        positions: DevicePtr,
        k_slot_mapping: DevicePtr,
        index_k_cache: DevicePtr,
        num_tokens: usize,
        compress_ratio: usize,
        input_is_bf16: bool,
        weight_is_bf16: bool,
        page_tokens: usize,
        page_stride_bytes: usize,
    ) -> Result<()> {
        self.inner.indexer_k_norm_rope_store(
            stream,
            k_pre,
            k_norm_weight,
            positions,
            k_slot_mapping,
            index_k_cache,
            num_tokens,
            compress_ratio,
            input_is_bf16,
            weight_is_bf16,
            page_tokens,
            page_stride_bytes,
        )
    }

    fn indexer_q_rope_quant(
        &self,
        stream: CudaStream,
        q_raw: DevicePtr,
        weights_in: DevicePtr,
        positions: DevicePtr,
        out_q_fp8: DevicePtr,
        out_weights: DevicePtr,
        num_tokens: usize,
        compress_ratio: usize,
        weights_is_bf16: bool,
    ) -> Result<()> {
        self.inner.indexer_q_rope_quant(
            stream,
            q_raw,
            weights_in,
            positions,
            out_q_fp8,
            out_weights,
            num_tokens,
            compress_ratio,
            weights_is_bf16,
        )
    }

    fn indexer_q_rope_quant_strided(
        &self,
        stream: CudaStream,
        q_raw: DevicePtr,
        weights_in: DevicePtr,
        positions: DevicePtr,
        out_q_fp8: DevicePtr,
        out_weights: DevicePtr,
        num_tokens: usize,
        local_heads: usize,
        global_n_heads: usize,
        compress_ratio: usize,
        weights_is_bf16: bool,
        weights_row_stride: usize,
        weights_col_offset: usize,
        weights_round_bf16: bool,
    ) -> Result<()> {
        self.inner.indexer_q_rope_quant_strided(
            stream,
            q_raw,
            weights_in,
            positions,
            out_q_fp8,
            out_weights,
            num_tokens,
            local_heads,
            global_n_heads,
            compress_ratio,
            weights_is_bf16,
            weights_row_stride,
            weights_col_offset,
            weights_round_bf16,
        )
    }

    fn indexer_unpack_gathered_q_weights(
        &self,
        stream: CudaStream,
        gathered: DevicePtr,
        out_q_fp8: DevicePtr,
        out_weights: DevicePtr,
        num_tokens: usize,
        tp_size: usize,
        local_heads: usize,
        shard_stride_bytes: usize,
    ) -> Result<()> {
        self.inner.indexer_unpack_gathered_q_weights(
            stream,
            gathered,
            out_q_fp8,
            out_weights,
            num_tokens,
            tp_size,
            local_heads,
            shard_stride_bytes,
        )
    }

    fn rope_and_quant_swa_kv_with_q_norm(
        &self,
        stream: CudaStream,
        q: DevicePtr,
        kv: DevicePtr,
        positions: DevicePtr,
        kv_cache: DevicePtr,
        meta: &StepAttnMetadata,
        compress_ratio: usize,
        apply_q_norm: bool,
        q_norm_eps: f32,
    ) -> Result<()> {
        self.inner.rope_and_quant_swa_kv_with_q_norm(
            stream,
            q,
            kv,
            positions,
            kv_cache,
            meta,
            compress_ratio,
            apply_q_norm,
            q_norm_eps,
        )
    }

    fn compress_kv_step_v4(&self, stream: CudaStream, p: &V4CompressorStepParams) -> Result<()> {
        self.inner.compress_kv_step_v4(stream, p)
    }

    fn compress_kv_step_v4_strided(
        &self,
        stream: CudaStream,
        p: &V4CompressorStepParams,
        kv_row_stride: usize,
        gate_row_stride: usize,
    ) -> Result<()> {
        self.inner
            .compress_kv_step_v4_strided(stream, p, kv_row_stride, gate_row_stride)
    }

    fn compress_kv_idx_cr128_fused(
        &self,
        stream: CudaStream,
        kv: &V4CompressorStepParams,
        idx: &V4CompressorStepParams,
        kv_row_stride: usize,
        gate_row_stride: usize,
    ) -> Result<()> {
        self.inner
            .compress_kv_idx_cr128_fused(stream, kv, idx, kv_row_stride, gate_row_stride)
    }
}
