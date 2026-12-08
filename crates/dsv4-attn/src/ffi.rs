// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use dsv4_core::{EngineError, Result};
use std::ffi::{c_char, c_int, CStr};
#[cfg(test)]
use std::ffi::c_void;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SwaGroupDescFfi {
    pub slot_mapping: u64,
    pub is_valid_tok: u64,
    pub block_table: u64,
    pub block_table_stride: i32,
    pub _pad0: i32,
    pub swa_indices: u64,
    pub swa_indices_stride: i32,
    pub _pad1: i32,
    pub swa_lens: u64,
}

extern "C" {
    pub fn dsv4_attn_build_token_to_req(
        cu_seqlens_q: u64,
        num_reqs: i32,
        num_tokens: i32,
        token_to_req: u64,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_build_batched_swa_metadata(
        groups_host: *const SwaGroupDescFfi,
        num_groups: i32,
        cu_seqlens_q: u64,
        seq_lens: u64,
        token_to_req: u64,
        replay_start: u64,
        num_tokens: i32,
        num_lens: i32,
        window_size: i32,
        swa_width: i32,
        block_size: i32,
        is_causal: i32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_rope_and_quant_swa_kv(
        q: u64,
        kv: u64,
        positions: u64,
        slot_mapping: u64,
        kv_cache: u64,
        num_tokens: i32,
        local_heads: i32,
        page_tokens: i32,
        page_stride_bytes: i64,
        inv_freq_32: *const f64,
        apply_q_norm: i32,
        q_norm_eps: f32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_inv_rope(
        o: u64,
        positions: u64,
        out_o_rot: u64,
        rows: i32,
        local_groups: i32,
        heads_per_group: i32,
        group_major: i32,
        inv_freq_32: *const f64,
        stream_raw: u64,
    ) -> c_int;

    #[cfg(test)]
    pub fn dsv4_attn_dequant_528b_kv_rows(
        kv_cache: u64,
        slot_ids: u64,
        out_f32: u64,
        num_rows: i32,
        page_tokens: i32,
        page_stride_bytes: i64,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_save_compressor_state_v4(
        kv_latent: u64,
        gate_logits: u64,
        ape: u64,
        positions: u64,
        token_to_req: u64,
        slot_mapping: u64,
        state_ring: u64,
        num_tokens: i32,
        compress_ratio: i32,
        head_dim: i32,
        coff: i32,
        ring_capacity: i32,
        input_is_bf16: i32,
        kv_row_stride: i32,
        gate_row_stride: i32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_compress_norm_rope_quant_v4(
        kv_latent: u64,
        state_ring: u64,
        positions: u64,
        token_to_req: u64,
        kv_slot_mapping: u64,
        rms_norm_weight: u64,
        out_pre_rope_latent: u64,
        compressed_kv_cache: u64,
        num_tokens: i32,
        compress_ratio: i32,
        head_dim: i32,
        coff: i32,
        ring_capacity: i32,
        input_is_bf16: i32,
        weight_is_bf16: i32,
        rms_norm_eps: f32,
        page_tokens: i32,
        page_stride_bytes: i64,
        kv_row_stride: i32,
        inv_freq_32: *const f64,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_compress_kv_idx_cr128_fused(
        kv_latent: u64,
        kv_gate_logits: u64,
        kv_ape: u64,
        kv_state_ring: u64,
        kv_rms_norm_weight: u64,
        kv_compressed_cache: u64,
        kv_ring_capacity: i32,
        kv_page_stride_bytes: i64,
        idx_latent: u64,
        idx_gate_logits: u64,
        idx_ape: u64,
        idx_state_ring: u64,
        idx_rms_norm_weight: u64,
        idx_compressed_cache: u64,
        idx_ring_capacity: i32,
        idx_page_stride_bytes: i64,
        positions: u64,
        token_to_req: u64,
        state_slot_mapping: u64,
        kv_slot_mapping: u64,
        num_tokens: i32,
        input_is_bf16: i32,
        weight_is_bf16: i32,
        rms_norm_eps: f32,
        page_tokens: i32,
        kv_row_stride: i32,
        gate_row_stride: i32,
        inv_freq_32: *const f64,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_indexer_k_norm_rope_store(
        k_pre: u64,
        k_norm_weight: u64,
        positions: u64,
        k_slot_mapping: u64,
        index_k_cache: u64,
        num_tokens: i32,
        compress_ratio: i32,
        input_is_bf16: i32,
        weight_is_bf16: i32,
        rms_norm_eps: f32,
        page_tokens: i32,
        page_stride_bytes: i64,
        inv_freq_32: *const f64,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_indexer_q_rope_quant(
        q_raw: u64,
        weights_in: u64,
        positions: u64,
        out_q_fp8: u64,
        out_weights: u64,
        num_tokens: i32,
        n_heads: i32,
        weights_is_bf16: i32,
        softmax_head_scale: f32,
        inv_freq_32: *const f64,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_indexer_q_rope_quant_strided(
        q_raw: u64,
        weights_in: u64,
        positions: u64,
        out_q_fp8: u64,
        out_weights: u64,
        num_tokens: i32,
        n_heads: i32,
        weights_is_bf16: i32,
        weights_row_stride: i32,
        weights_col_offset: i32,
        weights_round_bf16: i32,
        softmax_head_scale: f32,
        inv_freq_32: *const f64,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_indexer_unpack_gathered_q_weights(
        gathered: u64,
        out_q_fp8: u64,
        out_weights: u64,
        num_tokens: i32,
        tp_size: i32,
        local_heads: i32,
        shard_stride_bytes: i64,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_init_kernels() -> c_int;

    pub fn dsv4_attn_indexer_compute_vis_lens(
        cu_seqlens_q: u64,
        seq_lens: u64,
        token_to_req: u64,
        slot_mapping: u64,
        num_tokens: i32,
        num_reqs: i32,
        compress_ratio: i32,
        is_causal: i32,
        cand_block_size: i32,
        out_vis_lens: u64,
        out_num_blocks: u64,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_indexer_short_context_bypass(
        vis_lens: u64,
        out_topk: u64,
        candidate_blocks: u64,
        num_tokens: i32,
        topk: i32,
        is_candidate_source: i32,
        cand_topk_blocks: i32,
        cand_block_size: i32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_indexer_paged_mqa_logits_dense(
        q_fp8: u64,
        weights: u64,
        k_cache: u64,
        block_table: u64,
        cu_seqlens_q: u64,
        vis_lens: u64,
        out_logits: u64,
        out_block_scores: u64,
        out_num_blocks: u64,
        num_tokens: i32,
        num_reqs: i32,
        n_heads: i32,
        bt_stride: i32,
        k_page_tokens: i32,
        k_page_stride: i64,
        max_vis_keys: i32,
        max_blocks: i32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_indexer_paged_mqa_logits_dense_range(
        q_fp8: u64,
        weights: u64,
        k_cache: u64,
        block_table: u64,
        cu_seqlens_q: u64,
        vis_lens: u64,
        out_logits: u64,
        out_block_scores: u64,
        tok_start: i32,
        tok_end: i32,
        num_reqs: i32,
        n_heads: i32,
        bt_stride: i32,
        k_page_tokens: i32,
        k_page_stride: i64,
        max_vis_keys: i32,
        max_blocks: i32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_indexer_paged_mqa_logits_candidates(
        q_fp8: u64,
        weights: u64,
        k_cache: u64,
        block_table: u64,
        token_to_req: u64,
        vis_lens: u64,
        candidate_blocks: u64,
        out_cand_scores: u64,
        out_cand_key_ids: u64,
        out_cand_row_lens: u64,
        num_tokens: i32,
        n_heads: i32,
        bt_stride: i32,
        k_page_tokens: i32,
        k_page_stride: i64,
        cand_row_stride: i32,
        cand_active_cap: i32,
        cand_block_size: i32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_indexer_reduce_candidate_blocks(
        logits: u64,
        vis_lens: u64,
        out_block_scores: u64,
        out_num_blocks: u64,
        num_tokens: i32,
        max_vis_keys: i32,
        cand_block_size: i32,
        max_blocks: i32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_indexer_radix_topk(
        scores: u64,
        key_ids: u64,
        row_lens: u64,
        out_indices: u64,
        num_tokens: i32,
        stride_n: i32,
        topk: i32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_sparse_mla_forward_dense_cmp(
        q: u64,
        swa_kv_cache: u64,
        swa_indices: u64,
        swa_lens: u64,
        cmp_kv_cache: u64,
        cmp_dense_lens: u64,
        cmp_block_tbl: u64,
        token_to_req: u64,
        attn_sink: u64,
        partial_m: u64,
        partial_l: u64,
        partial_o: u64,
        out_o: u64,
        num_tokens: i32,
        local_heads: i32,
        num_splits: i32,
        swa_stride: i32,
        swa_page_tokens: i32,
        swa_page_stride: i64,
        cmp_stride: i32,
        cmp_bt_stride: i32,
        cmp_page_tokens: i32,
        cmp_page_stride: i64,
        cmp_indices_are_global: i32,
        bmm1_scale: f32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_sparse_mla_forward_dense_cmp_with_inv_rope(
        q: u64,
        swa_kv_cache: u64,
        swa_indices: u64,
        swa_lens: u64,
        cmp_kv_cache: u64,
        cmp_dense_lens: u64,
        cmp_block_tbl: u64,
        token_to_req: u64,
        attn_sink: u64,
        partial_m: u64,
        partial_l: u64,
        partial_o: u64,
        out_o_rot: u64,
        positions: u64,
        num_tokens: i32,
        local_heads: i32,
        heads_per_group: i32,
        group_major: i32,
        num_splits: i32,
        swa_stride: i32,
        swa_page_tokens: i32,
        swa_page_stride: i64,
        cmp_stride: i32,
        cmp_bt_stride: i32,
        cmp_page_tokens: i32,
        cmp_page_stride: i64,
        cmp_indices_are_global: i32,
        bmm1_scale: f32,
        inv_freq_32: *const f64,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_sparse_mla_forward(
        q: u64,
        swa_kv_cache: u64,
        swa_indices: u64,
        swa_lens: u64,
        cmp_kv_cache: u64,
        cmp_indices: u64,
        cmp_block_tbl: u64,
        token_to_req: u64,
        attn_sink: u64,
        partial_m: u64,
        partial_l: u64,
        partial_o: u64,
        out_o: u64,
        num_tokens: i32,
        local_heads: i32,
        num_splits: i32,
        swa_stride: i32,
        swa_page_tokens: i32,
        swa_page_stride: i64,
        cmp_stride: i32,
        cmp_bt_stride: i32,
        cmp_page_tokens: i32,
        cmp_page_stride: i64,
        cmp_indices_are_global: i32,
        bmm1_scale: f32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_sparse_mla_forward_with_inv_rope(
        q: u64,
        swa_kv_cache: u64,
        swa_indices: u64,
        swa_lens: u64,
        cmp_kv_cache: u64,
        cmp_indices: u64,
        cmp_block_tbl: u64,
        token_to_req: u64,
        attn_sink: u64,
        partial_m: u64,
        partial_l: u64,
        partial_o: u64,
        out_o_rot: u64,
        positions: u64,
        num_tokens: i32,
        local_heads: i32,
        heads_per_group: i32,
        group_major: i32,
        num_splits: i32,
        swa_stride: i32,
        swa_page_tokens: i32,
        swa_page_stride: i64,
        cmp_stride: i32,
        cmp_bt_stride: i32,
        cmp_page_tokens: i32,
        cmp_page_stride: i64,
        cmp_indices_are_global: i32,
        bmm1_scale: f32,
        inv_freq_32: *const f64,
        stream_raw: u64,
    ) -> c_int;

    #[cfg(test)]
    pub fn dsv4_attn_sparse_mla_bench_variant_with_inv_rope(
        q: u64,
        swa_kv_cache: u64,
        swa_indices: u64,
        swa_lens: u64,
        cmp_kv_cache: u64,
        cmp_indices: u64,
        cmp_block_tbl: u64,
        token_to_req: u64,
        attn_sink: u64,
        partial_m: u64,
        partial_l: u64,
        partial_o: u64,
        out_o_rot: u64,
        positions: u64,
        num_tokens: i32,
        local_heads: i32,
        heads_per_group: i32,
        group_major: i32,
        num_splits: i32,
        swa_stride: i32,
        swa_page_tokens: i32,
        swa_page_stride: i64,
        cmp_stride: i32,
        cmp_bt_stride: i32,
        cmp_page_tokens: i32,
        cmp_page_stride: i64,
        cmp_indices_are_global: i32,
        bmm1_scale: f32,
        inv_freq_32: *const f64,
        multi_split_32h_min_tokens: i32,
        prefetch_kv: i32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_attn_device_malloc_zero(bytes: usize, out_dev: *mut u64) -> c_int;
    pub fn dsv4_attn_device_free(dev: u64) -> c_int;
    pub fn dsv4_attn_stream_is_capturing(stream_raw: u64, out_capturing: *mut i32) -> c_int;
    #[cfg(test)]
    pub fn dsv4_attn_memcpy_h2d(dst: u64, src: *const c_void, bytes: usize) -> c_int;
    #[cfg(test)]
    pub fn dsv4_attn_memcpy_d2h(dst: *mut c_void, src: u64, bytes: usize) -> c_int;
    #[cfg(test)]
    pub fn dsv4_attn_stream_create(out_stream: *mut u64) -> c_int;
    #[cfg(test)]
    pub fn dsv4_attn_stream_destroy(stream_raw: u64) -> c_int;
    #[cfg(test)]
    pub fn dsv4_attn_stream_sync(stream_raw: u64) -> c_int;
    #[cfg(test)]
    pub fn dsv4_attn_stream_begin_capture(stream_raw: u64) -> c_int;
    #[cfg(test)]
    pub fn dsv4_attn_stream_end_capture_instantiate(stream_raw: u64, out_exec: *mut u64) -> c_int;
    #[cfg(test)]
    pub fn dsv4_attn_graph_launch(exec_raw: u64, stream_raw: u64) -> c_int;
    #[cfg(test)]
    pub fn dsv4_attn_graph_destroy(exec_raw: u64) -> c_int;
    #[cfg(test)]
    pub fn dsv4_attn_event_create_timed(out_event: *mut u64) -> c_int;
    #[cfg(test)]
    pub fn dsv4_attn_event_destroy(event_raw: u64) -> c_int;
    #[cfg(test)]
    pub fn dsv4_attn_event_record(event_raw: u64, stream_raw: u64) -> c_int;
    #[cfg(test)]
    pub fn dsv4_attn_event_sync(event_raw: u64) -> c_int;
    #[cfg(test)]
    pub fn dsv4_attn_event_elapsed_ms(start_raw: u64, stop_raw: u64, out_ms: *mut f32) -> c_int;
    #[cfg(test)]
    pub fn dsv4_attn_memset_async(dst: u64, value: c_int, bytes: usize, stream_raw: u64) -> c_int;
    pub fn dsv4_attn_cuda_err_str(code: c_int) -> *const c_char;
}

pub fn cuda_check(code: c_int, op: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let msg = unsafe {
        let p = dsv4_attn_cuda_err_str(code);
        if p.is_null() {
            "unknown CUDA error".to_owned()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    Err(EngineError::Cuda {
        op: op.to_owned(),
        code,
        message: msg,
    })
}
