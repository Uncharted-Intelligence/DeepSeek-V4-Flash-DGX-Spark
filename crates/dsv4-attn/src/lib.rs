// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

mod ffi;
pub mod kernels;
pub mod rope;

pub use kernels::{
    indexer_prefill_subbatch_rows, indexer_subbatch_scratch_elems, recommend_mla_splits_for,
    AttnWorkspaceConfig, CompressedStepContext, CudaAttentionKernels, IndexerStepParams,
    SparseMlaParams, SwaGroupTarget, V4CompressorStepParams, DEFAULT_COMPRESSOR_RING_CAP,
    DEFAULT_MLA_DECODE_SPLITS, DEFAULT_MLA_SPLIT_MAX_TOKENS, DEFAULT_NUM_SPEC_TOKENS,
    INDEXER_L2_SUBBATCH_BYTES, INDEXER_L2_SUBBATCH_CAND_ELEMS, INDEXER_L2_SUBBATCH_LOGITS_ELEMS,
    INDEXER_L2_SUBBATCH_MAX_ROWS, INDEXER_SUBBATCH_MIN_TOKENS,
};
pub use rope::{compute_yarn_inv_freqs, RopeConfig, HALF_ROPE_DIM, ROPE_HEAD_DIM};

use dsv4_core::{DevicePtr, EngineError, Result};
use dsv4_cuda::CudaStream;

/// Per-step batched SWA + sparse MLA metadata passed to attention/indexer kernels.
#[derive(Debug, Clone)]
pub struct StepAttnMetadata {
    pub num_tokens: usize,
    pub num_reqs: usize,
    pub is_causal: bool,
    pub cu_seqlens_q: DevicePtr,
    pub seq_lens: DevicePtr,
    pub block_tables: DevicePtr,
    pub slot_mapping: DevicePtr,
    pub candidate_blocks: DevicePtr,
}

/// Attention, KV compression, FP8 sparse indexer (`132 B/row`), and 4-split sparse MLA kernels.
/// NOTE: Indexer MUST use FP8 E4M3 + FP32 scale (MXFP4 indexer is SM10x-only and fails on SM121).
pub trait AttentionKernels: Send + Sync {
    fn build_batched_swa_metadata(
        &self,
        stream: CudaStream,
        meta: &StepAttnMetadata,
    ) -> Result<()>;

    fn rope_and_quant_swa_kv(
        &self,
        stream: CudaStream,
        q: DevicePtr,
        kv: DevicePtr,
        positions: DevicePtr,
        kv_cache: DevicePtr,
        meta: &StepAttnMetadata,
        compress_ratio: usize,
    ) -> Result<()>;

    /// `rope_and_quant_swa_kv` with optional weightless per-head 512-dim Q RMSNorm before RoPE.
    #[allow(clippy::too_many_arguments)]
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
        _q_norm_eps: f32,
    ) -> Result<()> {
        if !apply_q_norm {
            self.rope_and_quant_swa_kv(stream, q, kv, positions, kv_cache, meta, compress_ratio)
        } else {
            Err(EngineError::Unimplemented(
                "AttentionKernels::rope_and_quant_swa_kv_with_q_norm",
            ))
        }
    }

    fn compress_kv_step(
        &self,
        stream: CudaStream,
        kv_latent: DevicePtr,
        gate_logits: DevicePtr,
        compressed_kv_cache: DevicePtr,
        meta: &StepAttnMetadata,
        compress_ratio: usize,
    ) -> Result<()>;

    /// Strided `compress_kv_step` reading `kv_latent` / `gate_logits` directly from a horizontally
    /// fused `[T, stride]` projection buffer (`kv_row_stride`, `gate_row_stride` in elements).
    #[allow(clippy::too_many_arguments)]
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
        if kv_row_stride == 512 && (compress_ratio <= 1 || gate_row_stride == 512) {
            self.compress_kv_step(
                stream,
                kv_latent,
                gate_logits,
                compressed_kv_cache,
                meta,
                compress_ratio,
            )
        } else {
            Err(EngineError::Unimplemented("AttentionKernels::compress_kv_step_strided"))
        }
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
    ) -> Result<()>;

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
    ) -> Result<()>;

    fn inv_rope(
        &self,
        stream: CudaStream,
        o: DevicePtr,
        positions: DevicePtr,
        out_o_rot: DevicePtr,
        rows: usize,
        local_groups: usize,
        heads_per_group: usize,
    ) -> Result<()>;

    /// Inverse GPT-J/YaRN RoPE with explicit layer `compress_ratio` (`0` = plain non-YaRN
    /// `rope_theta = 10000`, `> 0` = YaRN `compress_rope_theta = 160000`) and optional
    /// group-major transpose (`[local_groups, rows, heads_per_group * 512]`) for grouped `wo_a`.
    #[allow(clippy::too_many_arguments)]
    fn inv_rope_with_ratio(
        &self,
        stream: CudaStream,
        o: DevicePtr,
        positions: DevicePtr,
        out_o_rot: DevicePtr,
        rows: usize,
        local_groups: usize,
        heads_per_group: usize,
        _compress_ratio: usize,
        _group_major: bool,
    ) -> Result<()> {
        self.inv_rope(stream, o, positions, out_o_rot, rows, local_groups, heads_per_group)
    }

    /// Bind per-layer compressed KV/indexer slot mapping, block tables, and optional
    /// pre-RoPE latent output (required for `compress_ratio > 1` and `owns_k` layers).
    fn bind_compressed_context(&self, _ctx: CompressedStepContext) -> Result<()> {
        Ok(())
    }

    /// `owns_k` FP8 indexer K-cache store (`132 B/row` = 128 FP8 E4M3 + 4 FP32 scale).
    #[allow(clippy::too_many_arguments)]
    fn indexer_k_norm_rope_store(
        &self,
        _stream: CudaStream,
        _k_pre: DevicePtr,
        _k_norm_weight: DevicePtr,
        _positions: DevicePtr,
        _k_slot_mapping: DevicePtr,
        _index_k_cache: DevicePtr,
        _num_tokens: usize,
        _compress_ratio: usize,
        _input_is_bf16: bool,
        _weight_is_bf16: bool,
        _page_tokens: usize,
        _page_stride_bytes: usize,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("AttentionKernels::indexer_k_norm_rope_store"))
    }

    /// Fused indexer Q RoPE (last 64 dims) + FP8 E4M3 quant + weight-fold.
    #[allow(clippy::too_many_arguments)]
    fn indexer_q_rope_quant(
        &self,
        _stream: CudaStream,
        _q_raw: DevicePtr,
        _weights_in: DevicePtr,
        _positions: DevicePtr,
        _out_q_fp8: DevicePtr,
        _out_weights: DevicePtr,
        _num_tokens: usize,
        _compress_ratio: usize,
        _weights_is_bf16: bool,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("AttentionKernels::indexer_q_rope_quant"))
    }

    /// Strided / ColumnParallel indexer Q RoPE + FP8 E4M3 quant + weight-fold.
    /// `global_n_heads` is ALWAYS used for `softmax_head_scale = 128^-0.5 * global_n_heads^-0.5`.
    #[allow(clippy::too_many_arguments)]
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
        if local_heads == global_n_heads
            && weights_row_stride == global_n_heads
            && weights_col_offset == 0
            && !weights_round_bf16
        {
            self.indexer_q_rope_quant(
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
        } else {
            Err(EngineError::Unimplemented("AttentionKernels::indexer_q_rope_quant_strided"))
        }
    }

    /// Unpack all-gathered per-rank `[q_fp8 | w_f32]` shards (`[tp_size, shard_stride_bytes]`)
    /// into contiguous `[T, tp_size * local_heads, 128]` FP8 and `[T, tp_size * local_heads]` F32.
    #[allow(clippy::too_many_arguments)]
    fn indexer_unpack_gathered_q_weights(
        &self,
        _stream: CudaStream,
        _gathered: DevicePtr,
        _out_q_fp8: DevicePtr,
        _out_weights: DevicePtr,
        _num_tokens: usize,
        _tp_size: usize,
        _local_heads: usize,
        _shard_stride_bytes: usize,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("AttentionKernels::indexer_unpack_gathered_q_weights"))
    }

    /// V4 Flash (`0731`) KV / indexer compressor (C4 overlap `coff=2`, `ape`, `head_dim=128/512`, C128).
    fn compress_kv_step_v4(
        &self,
        _stream: CudaStream,
        _p: &V4CompressorStepParams,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("AttentionKernels::compress_kv_step_v4"))
    }

    /// Strided V4 Flash (`0731`) KV / indexer compressor.
    fn compress_kv_step_v4_strided(
        &self,
        stream: CudaStream,
        p: &V4CompressorStepParams,
        kv_row_stride: usize,
        gate_row_stride: usize,
    ) -> Result<()> {
        if kv_row_stride == p.coff * p.head_dim
            && (p.compress_ratio <= 1 || gate_row_stride == p.coff * p.head_dim)
        {
            self.compress_kv_step_v4(stream, p)
        } else {
            Err(EngineError::Unimplemented("AttentionKernels::compress_kv_step_v4_strided"))
        }
    }

    /// Single-launch 2-CTA fused V4 `cr=128` (`coff=1`) KV + IDX compressor step.
    fn compress_kv_idx_cr128_fused(
        &self,
        stream: CudaStream,
        kv: &V4CompressorStepParams,
        idx: &V4CompressorStepParams,
        kv_row_stride: usize,
        gate_row_stride: usize,
    ) -> Result<()> {
        self.compress_kv_step_v4_strided(stream, kv, kv_row_stride, gate_row_stride)?;
        self.compress_kv_step_v4_strided(stream, idx, kv_row_stride, gate_row_stride)
    }

    /// Full FP8 sparse indexer (`132 B/row`) with explicit compressed block table & dense/cand mode.
    fn sparse_indexer_topk_full(
        &self,
        _stream: CudaStream,
        _p: &IndexerStepParams,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("AttentionKernels::sparse_indexer_topk_full"))
    }

    /// Full 4-split decode/verify and 1-split prefill sparse MLA forward with explicit SWA + compressed tables.
    fn sparse_mla_forward(
        &self,
        _stream: CudaStream,
        _p: &SparseMlaParams,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("AttentionKernels::sparse_mla_forward"))
    }

    /// Contiguous dense C128 MLA forward (`cmp_indices == NULL`, iterating `0..cmp_dense_lens[t]`).
    fn sparse_mla_forward_dense_cmp(
        &self,
        _stream: CudaStream,
        _p: &SparseMlaParams,
        _cmp_dense_lens: DevicePtr,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("AttentionKernels::sparse_mla_forward_dense_cmp"))
    }

    /// Contiguous dense C128 MLA forward with fused inverse GPT-J/YaRN RoPE epilogue.
    #[allow(clippy::too_many_arguments)]
    fn sparse_mla_forward_dense_cmp_with_inv_rope(
        &self,
        _stream: CudaStream,
        _p: &SparseMlaParams,
        _cmp_dense_lens: DevicePtr,
        _out_o_rot: DevicePtr,
        _positions: DevicePtr,
        _local_groups: usize,
        _heads_per_group: usize,
        _compress_ratio: usize,
        _group_major: bool,
    ) -> Result<()> {
        Err(EngineError::Unimplemented(
            "AttentionKernels::sparse_mla_forward_dense_cmp_with_inv_rope",
        ))
    }

    /// Fused `sparse_mla_decode` + inverse GPT-J/YaRN RoPE epilogue (eliminates 43 standalone `inv_rope`
    /// launches and BF16 `o` round-trips). Default delegates cleanly to `sparse_mla_decode` + `inv_rope_with_ratio`.
    #[allow(clippy::too_many_arguments)]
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
        self.sparse_mla_decode(
            stream,
            q,
            swa_kv_cache,
            compressed_kv_cache,
            topk_indices,
            attn_sink,
            out_o,
            meta,
            local_heads,
        )?;
        self.inv_rope_with_ratio(
            stream,
            out_o,
            positions,
            out_o_rot,
            meta.num_tokens,
            local_groups,
            heads_per_group,
            compress_ratio,
            group_major,
        )
    }

    /// Fused `sparse_mla_forward` + inverse GPT-J/YaRN RoPE epilogue. Default delegates cleanly
    /// to `sparse_mla_forward` + `inv_rope_with_ratio`.
    #[allow(clippy::too_many_arguments)]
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
        self.sparse_mla_forward(stream, p)?;
        self.inv_rope_with_ratio(
            stream,
            p.out_o,
            positions,
            out_o_rot,
            p.num_tokens,
            local_groups,
            heads_per_group,
            compress_ratio,
            group_major,
        )
    }
}

pub fn stub_unimplemented() -> EngineError {
    EngineError::Unimplemented("dsv4-attn")
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsv4_core::{INDEXER_K_BYTES_PER_ROW, SWA_KV_BYTES_PER_TOKEN, SWA_PAGE_TOKENS};
    use half::bf16;
    use std::collections::BTreeSet;
    use std::ffi::c_void;

    struct DevBuf {
        ptr: DevicePtr,
        bytes: usize,
    }

    impl DevBuf {
        fn new(bytes: usize) -> Self {
            let mut ptr = 0u64;
            ffi::cuda_check(
                unsafe { ffi::dsv4_attn_device_malloc_zero(bytes.max(16), &mut ptr) },
                "test_malloc",
            )
            .unwrap();
            // `cudaMemset(0)` runs on the legacy default stream (0), which does not synchronize
            // with `cudaStreamNonBlocking`; sync stream 0 so zeroing never races test kernels.
            ffi::cuda_check(unsafe { ffi::dsv4_attn_stream_sync(0) }, "test_malloc_sync").unwrap();
            Self {
                ptr: DevicePtr(ptr),
                bytes,
            }
        }

        fn upload<T: Copy>(&self, data: &[T]) {
            let nbytes = std::mem::size_of_val(data);
            assert!(nbytes <= self.bytes);
            ffi::cuda_check(
                unsafe { ffi::dsv4_attn_memcpy_h2d(self.ptr.0, data.as_ptr() as *const c_void, nbytes) },
                "test_h2d",
            )
            .unwrap();
            // Small (<= 64 KiB) pageable `cudaMemcpy(H2D)` can execute asynchronously on stream 0;
            // sync stream 0 before any `cudaStreamNonBlocking` kernel consumes this buffer.
            ffi::cuda_check(unsafe { ffi::dsv4_attn_stream_sync(0) }, "test_h2d_sync").unwrap();
        }

        fn download<T: Copy + Default>(&self, len: usize) -> Vec<T> {
            let mut out = vec![T::default(); len];
            let nbytes = std::mem::size_of_val(out.as_slice());
            assert!(nbytes <= self.bytes);
            ffi::cuda_check(
                unsafe { ffi::dsv4_attn_memcpy_d2h(out.as_mut_ptr() as *mut c_void, self.ptr.0, nbytes) },
                "test_d2h",
            )
            .unwrap();
            out
        }
    }

    impl Drop for DevBuf {
        fn drop(&mut self) {
            unsafe {
                let _ = ffi::dsv4_attn_device_free(self.ptr.0);
            }
        }
    }

    struct OwnedStream(CudaStream);

    impl OwnedStream {
        fn new() -> Self {
            let mut raw = 0u64;
            ffi::cuda_check(unsafe { ffi::dsv4_attn_stream_create(&mut raw) }, "stream_create")
                .unwrap();
            Self(CudaStream(raw))
        }

        fn sync(&self) {
            ffi::cuda_check(unsafe { ffi::dsv4_attn_stream_sync(self.0 .0) }, "stream_sync")
                .unwrap();
        }
    }

    impl Drop for OwnedStream {
        fn drop(&mut self) {
            unsafe {
                let _ = ffi::dsv4_attn_stream_destroy(self.0 .0);
            }
        }
    }

    fn test_workspace_cfg(local_heads: usize, max_model_len: usize) -> AttnWorkspaceConfig {
        let page_tokens = SWA_PAGE_TOKENS;
        AttnWorkspaceConfig {
            head_dim: 512,
            local_heads,
            window_size: 128,
            num_spec_tokens: DEFAULT_NUM_SPEC_TOKENS,
            page_tokens,
            kv_page_stride_bytes: page_tokens * SWA_KV_BYTES_PER_TOKEN,
            indexer_n_heads: 32,
            indexer_topk: 512,
            indexer_page_tokens: page_tokens,
            indexer_page_stride_bytes: page_tokens * INDEXER_K_BYTES_PER_ROW,
            candidate_topk_blocks: 2048,
            candidate_block_size: 8,
            rms_norm_eps: 1e-20,
            max_tokens: 64,
            max_reqs: 8,
            max_model_len,
            block_table_stride: (max_model_len + page_tokens - 1) / page_tokens,
            compressor_ring_capacity: 8,
            mla_decode_splits: 4,
            rope: RopeConfig::default(),
        }
    }

    /// Exact FP8 E4M3FN byte -> f32 decoder for CPU reference verification.
    fn fp8_e4m3_to_f32_cpu(b: u8) -> f32 {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = ((b >> 3) & 0x0F) as i32;
        let mant = (b & 0x07) as f32;
        if exp == 0x0F && (b & 0x07) == 0x07 {
            return f32::NAN;
        }
        if exp == 0 {
            sign * (mant / 8.0) * 2.0f32.powi(-6)
        } else {
            sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
        }
    }

    fn ue8m0_to_f32_cpu(u: u8) -> f32 {
        if u == 0 {
            2.0f32.powi(-127)
        } else {
            f32::from_bits((u as u32) << 23)
        }
    }

    fn decode_528b_row_cpu(cache: &[u8], slot: usize, page_tokens: usize) -> [f32; 512] {
        let page = slot / page_tokens;
        let row = slot % page_tokens;
        let page_stride = page_tokens * SWA_KV_BYTES_PER_TOKEN;
        let pbase = page * page_stride;
        let dbase = pbase + row * 512;
        let sbase = pbase + page_tokens * 512 + row * 16;
        let mut out = [0.0f32; 512];
        for d in 0..512 {
            out[d] = fp8_e4m3_to_f32_cpu(cache[dbase + d]) * ue8m0_to_f32_cpu(cache[sbase + (d / 32)]);
        }
        out
    }

    fn decode_132b_idx_row_cpu(cache: &[u8], slot: usize, page_tokens: usize) -> ([f32; 128], f32) {
        let page = slot / page_tokens;
        let row = slot % page_tokens;
        let page_stride = page_tokens * INDEXER_K_BYTES_PER_ROW;
        let pbase = page * page_stride;
        let dbase = pbase + row * 128;
        let sbase = pbase + page_tokens * 128 + row * 4;
        let scale = f32::from_le_bytes([
            cache[sbase],
            cache[sbase + 1],
            cache[sbase + 2],
            cache[sbase + 3],
        ]);
        let mut k = [0.0f32; 128];
        for d in 0..128 {
            k[d] = fp8_e4m3_to_f32_cpu(cache[dbase + d]);
        }
        (k, scale)
    }

    fn det_val(seed: usize) -> f32 {
        // Deterministic pseudo-random float in [-1.5, 1.5].
        let mut x = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
        (u - 0.5) * 3.0
    }

    #[test]
    fn rope_and_inv_rope_roundtrip_and_kv_528b_pack_unpack() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            eprintln!("skipping rope_and_inv_rope_roundtrip_and_kv_528b_pack_unpack (no CUDA device)");
            return;
        }
        let kernels = CudaAttentionKernels::new(test_workspace_cfg(32, 4096)).unwrap();
        let attn: &dyn AttentionKernels = &kernels;
        let stream = OwnedStream::new();

        // Verify rotary schedule gating:
        // - cr == 0 (SWA-only, MTP): base rope_theta = 10000
        // - cr > 0 (compressed/sparse): YaRN compress_rope_theta = 160000
        let f0 = kernels.inv_freq_for(0);
        let f4 = kernels.inv_freq_for(4);
        let f128 = kernels.inv_freq_for(128);
        assert_eq!(f4, f128, "cr=4 and cr=128 must share YaRN compress_rope_theta=160000");
        assert_ne!(f0, f4, "cr=0 must use base rope_theta=10000");
        for i in 0..HALF_ROPE_DIM {
            let expected_plain = 1.0f64 / 10_000.0f64.powf((2 * i) as f64 / 64.0);
            assert!(
                (f0[i] - expected_plain).abs() < 1e-12,
                "cr=0 pair {i} must have NO YaRN scaling"
            );
        }

        for &cr in &[0usize, 4usize, 128usize] {
            let num_tokens = 4usize;
            let local_heads = 32usize;
            let positions: Vec<i64> = vec![0, 127, 65_536, 262_143];
            let slot_mapping: Vec<i64> = vec![0, 63, 64, 129]; // spans 3 pages!

            let q_orig: Vec<bf16> = (0..num_tokens * local_heads * 512)
                .map(|i| bf16::from_f32(det_val(i + cr * 1000)))
                .collect();
            let kv_orig: Vec<bf16> = (0..num_tokens * 512)
                .map(|i| bf16::from_f32(det_val(i + 77_777 + cr * 1000)))
                .collect();

            let d_q = DevBuf::new(q_orig.len() * 2);
            let d_kv = DevBuf::new(kv_orig.len() * 2);
            let d_pos = DevBuf::new(positions.len() * 8);
            let d_slots = DevBuf::new(slot_mapping.len() * 8);
            let d_cache = DevBuf::new(4 * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
            let d_q_unrot = DevBuf::new(q_orig.len() * 2);
            let d_q_unrot_auto = DevBuf::new(q_orig.len() * 2);

            d_q.upload(&q_orig);
            d_kv.upload(&kv_orig);
            d_pos.upload(&positions);
            d_slots.upload(&slot_mapping);

            let meta = StepAttnMetadata {
                num_tokens,
                num_reqs: 1,
                is_causal: true,
                cu_seqlens_q: DevicePtr::NULL,
                seq_lens: DevicePtr::NULL,
                block_tables: DevicePtr::NULL,
                slot_mapping: d_slots.ptr,
                candidate_blocks: DevicePtr::NULL,
            };

            attn.rope_and_quant_swa_kv(stream.0, d_q.ptr, d_kv.ptr, d_pos.ptr, d_cache.ptr, &meta, cr)
                .unwrap();

            // Inverse RoPE both via explicit trait `inv_rope_with_ratio` AND auto-tracked `inv_rope`.
            attn.inv_rope_with_ratio(
                stream.0,
                d_q.ptr,
                d_pos.ptr,
                d_q_unrot.ptr,
                num_tokens,
                4,
                8,
                cr,
                false,
            )
            .unwrap();
            attn.inv_rope(stream.0, d_q.ptr, d_pos.ptr, d_q_unrot_auto.ptr, num_tokens, 4, 8)
                .unwrap();
            stream.sync();

            let q_rt = d_q_unrot.download::<bf16>(q_orig.len());
            let q_rt_auto = d_q_unrot_auto.download::<bf16>(q_orig.len());
            let mut max_err = 0.0f32;
            for i in 0..q_orig.len() {
                assert_eq!(
                    q_rt[i].to_bits(),
                    q_rt_auto[i].to_bits(),
                    "auto inv_rope diverged from inv_rope_with_ratio for cr={cr}"
                );
                let d = i % 512;
                if d < 448 {
                    assert_eq!(q_rt[i].to_bits(), q_orig[i].to_bits(), "NoPE dim modified");
                } else {
                    max_err = max_err.max((q_rt[i].to_f32() - q_orig[i].to_f32()).abs());
                }
            }
            // BF16 round-trip has ~0.02 max error for magnitudes ~1.5.
            assert!(
                max_err < 0.03,
                "cr={cr} RoPE -> inv_rope max error {max_err} too high"
            );

            // Verify 528 B/tok SWA KV pack/unpack against CPU FP8+UE8M0 decode & rotated KV,
            // and verify KV-only `q = DevicePtr::NULL` produces bit-identical SWA KV bytes.
            let cache_bytes = d_cache.download::<u8>(4 * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
            let d_cache_kv_only = DevBuf::new(4 * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
            attn.rope_and_quant_swa_kv(
                stream.0,
                DevicePtr::NULL,
                d_kv.ptr,
                d_pos.ptr,
                d_cache_kv_only.ptr,
                &meta,
                cr,
            )
            .unwrap();
            stream.sync();
            let cache_bytes_kv_only =
                d_cache_kv_only.download::<u8>(4 * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
            assert_eq!(
                cache_bytes_kv_only, cache_bytes,
                "cr={cr} KV-only q=NULL rope_and_quant_swa_kv diverged from Q+KV path"
            );
            let d_deq = DevBuf::new(num_tokens * 512 * 4);
            ffi::cuda_check(
                unsafe {
                    ffi::dsv4_attn_dequant_528b_kv_rows(
                        d_cache.ptr.0,
                        d_slots.ptr.0,
                        d_deq.ptr.0,
                        num_tokens as i32,
                        SWA_PAGE_TOKENS as i32,
                        (SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN) as i64,
                        stream.0 .0,
                    )
                },
                "dequant_528b",
            )
            .unwrap();
            stream.sync();
            let gpu_deq = d_deq.download::<f32>(num_tokens * 512);

            let inv_freq = kernels.inv_freq_for(cr);
            for t in 0..num_tokens {
                let cpu_deq = decode_528b_row_cpu(&cache_bytes, slot_mapping[t] as usize, SWA_PAGE_TOKENS);
                for d in 0..512 {
                    assert_eq!(
                        gpu_deq[t * 512 + d].to_bits(),
                        cpu_deq[d].to_bits(),
                        "GPU vs CPU 528B unpack bit mismatch at t={t} d={d}"
                    );
                }
                // Check numerical closeness to exact rotated KV (FP8 E4M3 has ~6% relative step).
                let mut ref_kv = [0.0f32; 512];
                for d in 0..448 {
                    ref_kv[d] = kv_orig[t * 512 + d].to_f32();
                }
                for p in 0..32 {
                    let x0 = kv_orig[t * 512 + 448 + 2 * p].to_f32();
                    let x1 = kv_orig[t * 512 + 448 + 2 * p + 1].to_f32();
                    let ang = (positions[t] as f64) * inv_freq[p];
                    let (s, c) = (ang.sin() as f32, ang.cos() as f32);
                    ref_kv[448 + 2 * p] = x0 * c - x1 * s;
                    ref_kv[448 + 2 * p + 1] = x1 * c + x0 * s;
                }
                let mut sq_err = 0.0f64;
                let mut sq_ref = 0.0f64;
                for d in 0..512 {
                    let e = (cpu_deq[d] - ref_kv[d]) as f64;
                    sq_err += e * e;
                    sq_ref += (ref_kv[d] as f64) * (ref_kv[d] as f64);
                }
                let rel_rmse = (sq_err / sq_ref).sqrt();
                assert!(
                    rel_rmse < 0.05,
                    "528B KV FP8 quantization RMSE {rel_rmse} too high for cr={cr} t={t}"
                );
            }
        }
    }

    #[test]
    fn batched_swa_metadata_causal_and_noncausal_verify() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            eprintln!("skipping batched_swa_metadata_causal_and_noncausal_verify (no CUDA device)");
            return;
        }
        let kernels = CudaAttentionKernels::new(test_workspace_cfg(32, 1024)).unwrap();
        let stream = OwnedStream::new();

        // 2 requests: req0 has seq_len=140, q_len=6 (draft_block_size=5 verify: 1+5 tokens);
        // req1 has seq_len=10, q_len=1.
        let cu_q: Vec<i32> = vec![0, 6, 7];
        let seq_lens: Vec<i32> = vec![140, 10];
        let bt_stride = kernels.config().block_table_stride;
        let mut bt = vec![0i32; 2 * bt_stride];
        // Req 0 pages: [10, 11, 12]; Req 1 page: [20].
        bt[0] = 10;
        bt[1] = 11;
        bt[2] = 12;
        bt[bt_stride] = 20;
        let slots: Vec<i64> = vec![0, 1, 2, 3, 4, -1, 6]; // token 5 is padded (-1)!

        let d_cu = DevBuf::new(cu_q.len() * 4);
        let d_seq = DevBuf::new(seq_lens.len() * 4);
        let d_bt = DevBuf::new(bt.len() * 4);
        let d_slots = DevBuf::new(slots.len() * 8);
        d_cu.upload(&cu_q);
        d_seq.upload(&seq_lens);
        d_bt.upload(&bt);
        d_slots.upload(&slots);

        // 1. Causal mode.
        let meta_causal = StepAttnMetadata {
            num_tokens: 7,
            num_reqs: 2,
            is_causal: true,
            cu_seqlens_q: d_cu.ptr,
            seq_lens: d_seq.ptr,
            block_tables: d_bt.ptr,
            slot_mapping: d_slots.ptr,
            candidate_blocks: DevicePtr::NULL,
        };
        kernels.build_batched_swa_metadata(stream.0, &meta_causal).unwrap();
        stream.sync();

        let swa_w = kernels.config().swa_width();
        assert_eq!(swa_w, 133, "draft_block_size=5 requires swa_width = 128 + 5 = 133");
        let mut lens = vec![0i32; 7];
        let mut valid = vec![0u8; 7];
        let mut idxs = vec![0i32; 7 * swa_w];
        unsafe {
            ffi::cuda_check(
                ffi::dsv4_attn_memcpy_d2h(lens.as_mut_ptr() as *mut c_void, kernels.swa_lens_ptr().0, 28),
                "d2h(lens)",
            )
            .unwrap();
            ffi::cuda_check(
                ffi::dsv4_attn_memcpy_d2h(valid.as_mut_ptr() as *mut c_void, kernels.is_valid_ptr().0, 7),
                "d2h(valid)",
            )
            .unwrap();
            ffi::cuda_check(
                ffi::dsv4_attn_memcpy_d2h(
                    idxs.as_mut_ptr() as *mut c_void,
                    kernels.swa_indices_ptr().0,
                    idxs.len() * 4,
                ),
                "d2h(idxs)",
            )
            .unwrap();
        }
        assert_eq!(valid, vec![1, 1, 1, 1, 1, 0, 1]);
        assert_eq!(lens, vec![128, 128, 128, 128, 128, 0, 10]);
        // Token 0 is pos = 140 - 6 + 0 = 134 -> window [7..=134], pos 7 is page 0 (blk 10) slot 7 = 647.
        assert_eq!(idxs[0], 10 * 64 + 7);
        assert_eq!(idxs[127], 12 * 64 + (134 - 128));
        assert_eq!(idxs[128], -1);
        // Token 5 is invalid -> all -1.
        assert!(idxs[5 * swa_w..6 * swa_w].iter().all(|&v| v == -1));
        // Token 6 is req 1 pos 9 -> [0..=9] on blk 20.
        assert_eq!(idxs[6 * swa_w], 20 * 64);
        assert_eq!(idxs[6 * swa_w + 9], 20 * 64 + 9);

        // 2. Non-causal DSV4 draft block (`draft_block_size = 5`, `q_len = 5`):
        //    `start_pos = max(prefix_len - window_size, 0)`, `end_pos = seq_len`.
        //    - req0: prefix_len=134, q_len=5, seq_len=139 -> [6..=138], exact 128+5 = 133 keys!
        //    - req1: prefix_len=128, q_len=5, seq_len=133 -> [0..=132], exact 128+5 = 133 boundary
        //      (must NOT drop pos 0!).
        //    - req2: prefix_len=10,  q_len=5, seq_len=15  -> [0..=14], 15 keys (last token padded -1).
        let cu_q_draft: Vec<i32> = vec![0, 5, 10, 15];
        let seq_lens_draft: Vec<i32> = vec![139, 133, 15];
        let mut bt_draft = vec![0i32; 3 * bt_stride];
        // Req 0 pages: [10, 11, 12]; Req 1 pages: [30, 31, 32]; Req 2 page: [40].
        bt_draft[0] = 10;
        bt_draft[1] = 11;
        bt_draft[2] = 12;
        bt_draft[bt_stride] = 30;
        bt_draft[bt_stride + 1] = 31;
        bt_draft[bt_stride + 2] = 32;
        bt_draft[2 * bt_stride] = 40;
        let slots_draft: Vec<i64> = vec![
            0, 1, 2, 3, 4, // req0: 5 valid draft tokens
            5, 6, 7, 8, 9, // req1: 5 valid draft tokens
            10, 11, 12, 13, -1, // req2: 4 valid + 1 padded token
        ];
        let d_cu_d = DevBuf::new(cu_q_draft.len() * 4);
        let d_seq_d = DevBuf::new(seq_lens_draft.len() * 4);
        let d_bt_d = DevBuf::new(bt_draft.len() * 4);
        let d_slots_d = DevBuf::new(slots_draft.len() * 8);
        d_cu_d.upload(&cu_q_draft);
        d_seq_d.upload(&seq_lens_draft);
        d_bt_d.upload(&bt_draft);
        d_slots_d.upload(&slots_draft);

        let meta_draft = StepAttnMetadata {
            num_tokens: 15,
            num_reqs: 3,
            is_causal: false,
            cu_seqlens_q: d_cu_d.ptr,
            seq_lens: d_seq_d.ptr,
            block_tables: d_bt_d.ptr,
            slot_mapping: d_slots_d.ptr,
            candidate_blocks: DevicePtr::NULL,
        };
        kernels.build_batched_swa_metadata(stream.0, &meta_draft).unwrap();
        stream.sync();
        let mut lens_d = vec![0i32; 15];
        let mut idxs_d = vec![0i32; 15 * swa_w];
        unsafe {
            ffi::cuda_check(
                ffi::dsv4_attn_memcpy_d2h(lens_d.as_mut_ptr() as *mut c_void, kernels.swa_lens_ptr().0, 15 * 4),
                "d2h(lens_draft)",
            )
            .unwrap();
            ffi::cuda_check(
                ffi::dsv4_attn_memcpy_d2h(
                    idxs_d.as_mut_ptr() as *mut c_void,
                    kernels.swa_indices_ptr().0,
                    idxs_d.len() * 4,
                ),
                "d2h(idxs_draft)",
            )
            .unwrap();
        }
        assert_eq!(
            lens_d,
            vec![133, 133, 133, 133, 133, 133, 133, 133, 133, 133, 15, 15, 15, 15, 0]
        );
        // Req 0 (prefix_len=134, q_len=5, seq_len=139): every query token attends to [6..=138].
        for t in 0..5 {
            let row = &idxs_d[t * swa_w..(t + 1) * swa_w];
            assert_eq!(row[0], 10 * 64 + 6, "req0 tok {t}: oldest key must be pos 6 (128 context + 5 draft)");
            assert_eq!(row[127], 12 * 64 + (133 - 128), "req0 tok {t}: 128th context key pos 133");
            assert_eq!(row[128], 12 * 64 + (134 - 128), "req0 tok {t}: draft anchor key pos 134");
            assert_eq!(row[132], 12 * 64 + (138 - 128), "req0 tok {t}: last draft key pos 138");
        }
        // Req 1 (exact 128-context boundary: prefix_len=128, q_len=5, seq_len=133): [0..=132].
        for t in 5..10 {
            let row = &idxs_d[t * swa_w..(t + 1) * swa_w];
            assert_eq!(row[0], 30 * 64, "req1 tok {t}: exact 128-context boundary must include pos 0");
            assert_eq!(row[127], 31 * 64 + 63, "req1 tok {t}: pos 127");
            assert_eq!(row[132], 32 * 64 + (132 - 128), "req1 tok {t}: pos 132");
        }
        // Req 2 (short prefix_len=10, q_len=5, seq_len=15): [0..=14], padded token 14 all -1.
        assert_eq!(idxs_d[10 * swa_w], 40 * 64);
        assert_eq!(idxs_d[10 * swa_w + 14], 40 * 64 + 14);
        assert_eq!(idxs_d[10 * swa_w + 15], -1);
        assert!(idxs_d[14 * swa_w..15 * swa_w].iter().all(|&v| v == -1));

        // 3. Non-causal clamp safety: if a caller ever passes q_len=6 with swa_width=133,
        //    raw len 134 clamps safely to the most recent 133 keys [7..=139] with no OOB write.
        let mut meta_nc = meta_causal.clone();
        meta_nc.is_causal = false;
        kernels.build_batched_swa_metadata(stream.0, &meta_nc).unwrap();
        stream.sync();
        unsafe {
            ffi::cuda_check(
                ffi::dsv4_attn_memcpy_d2h(lens.as_mut_ptr() as *mut c_void, kernels.swa_lens_ptr().0, 28),
                "d2h(lens_nc)",
            )
            .unwrap();
            ffi::cuda_check(
                ffi::dsv4_attn_memcpy_d2h(
                    idxs.as_mut_ptr() as *mut c_void,
                    kernels.swa_indices_ptr().0,
                    idxs.len() * 4,
                ),
                "d2h(idxs_nc)",
            )
            .unwrap();
        }
        assert_eq!(lens, vec![133, 133, 133, 133, 133, 0, 10]);
        assert_eq!(idxs[0], 10 * 64 + 7);
        assert_eq!(idxs[132], 12 * 64 + (139 - 128));
    }

    #[test]
    fn cr4_softmax_compressor_and_ratio1_parity() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            eprintln!("skipping cr4_softmax_compressor_and_ratio1_parity (no CUDA device)");
            return;
        }
        let kernels = CudaAttentionKernels::new(test_workspace_cfg(32, 1024)).unwrap();
        let stream = OwnedStream::new();

        // Feed 8 tokens of 1 request at positions 0..8 (in two steps: [0..7] then [7])
        // to test BOTH within-batch pooling (0..4) and cross-step ring-buffer pooling (4..8)!
        let rms_w: Vec<f32> = (0..512).map(|d| 0.75 + 0.5 * ((d % 13) as f32 / 12.0)).collect();
        let kv_all: Vec<f32> = (0..8 * 512).map(|i| det_val(i + 123)).collect();
        let gate_all: Vec<f32> = (0..8 * 512).map(|i| det_val(i + 9999)).collect();

        let d_rms = DevBuf::new(512 * 4);
        let d_cache = DevBuf::new(2 * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
        let d_latent = DevBuf::new(7 * 512 * 2);
        d_rms.upload(&rms_w);

        // Step 1: tokens 0..7 (boundary at pos 3 -> compressed state slot 0).
        let d_kv1 = DevBuf::new(7 * 512 * 4);
        let d_g1 = DevBuf::new(7 * 512 * 4);
        let d_pos1 = DevBuf::new(7 * 8);
        let d_t2r1 = DevBuf::new(7 * 4);
        let d_s1 = DevBuf::new(7 * 8);
        let d_kvs1 = DevBuf::new(7 * 8);
        d_kv1.upload(&kv_all[..7 * 512]);
        d_g1.upload(&gate_all[..7 * 512]);
        d_pos1.upload(&[0i64, 1, 2, 3, 4, 5, 6]);
        d_t2r1.upload(&[0i32; 7]);
        d_s1.upload(&[0i64, 1, 2, 3, 4, 5, 6]);
        d_kvs1.upload(&[0i64, 0, 0, 0, 1, 1, 1]);

        kernels
            .compress_kv_step_v4(
                stream.0,
                &V4CompressorStepParams {
                    kv_latent: d_kv1.ptr,
                    gate_logits: d_g1.ptr,
                    ape: DevicePtr::NULL,
                    positions: d_pos1.ptr,
                    token_to_req: d_t2r1.ptr,
                    state_slot_mapping: d_s1.ptr,
                    kv_slot_mapping: d_kvs1.ptr,
                    state_ring: kernels.compressor_ring_ptr(),
                    rms_norm_weight: d_rms.ptr,
                    out_pre_rope_latent: d_latent.ptr,
                    compressed_kv_cache: d_cache.ptr,
                    num_tokens: 7,
                    compress_ratio: 4,
                    head_dim: 512,
                    coff: 1,
                    ring_capacity: 8,
                    input_is_bf16: false,
                    weight_is_bf16: false,
                    page_tokens: SWA_PAGE_TOKENS,
                    page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
                },
            )
            .unwrap();

        // Step 2: token 7 (pairs with saved tokens 4..6 in ring buffer -> compressed state slot 1).
        let d_kv2 = DevBuf::new(512 * 4);
        let d_g2 = DevBuf::new(512 * 4);
        let d_pos2 = DevBuf::new(8);
        let d_t2r2 = DevBuf::new(4);
        let d_s2 = DevBuf::new(8);
        let d_kvs2 = DevBuf::new(8);
        let d_lat2 = DevBuf::new(512 * 2);
        d_kv2.upload(&kv_all[7 * 512..]);
        d_g2.upload(&gate_all[7 * 512..]);
        d_pos2.upload(&[7i64]);
        d_t2r2.upload(&[0i32]);
        d_s2.upload(&[7i64]);
        d_kvs2.upload(&[1i64]);

        kernels
            .compress_kv_step_v4(
                stream.0,
                &V4CompressorStepParams {
                    kv_latent: d_kv2.ptr,
                    gate_logits: d_g2.ptr,
                    ape: DevicePtr::NULL,
                    positions: d_pos2.ptr,
                    token_to_req: d_t2r2.ptr,
                    state_slot_mapping: d_s2.ptr,
                    kv_slot_mapping: d_kvs2.ptr,
                    state_ring: kernels.compressor_ring_ptr(),
                    rms_norm_weight: d_rms.ptr,
                    out_pre_rope_latent: d_lat2.ptr,
                    compressed_kv_cache: d_cache.ptr,
                    num_tokens: 1,
                    compress_ratio: 4,
                    head_dim: 512,
                    coff: 1,
                    ring_capacity: 8,
                    input_is_bf16: false,
                    weight_is_bf16: false,
                    page_tokens: SWA_PAGE_TOKENS,
                    page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
                },
            )
            .unwrap();
        stream.sync();

        let lat1 = d_latent.download::<bf16>(7 * 512);
        let lat2 = d_lat2.download::<bf16>(512);
        let cache_bytes = d_cache.download::<u8>(2 * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
        let inv_freq = kernels.compress_inv_freq();

        for group_idx in 0..2usize {
            let t0 = group_idx * 4;
            let mut pooled = [0.0f32; 512];
            for d in 0..512 {
                let mut m = f32::NEG_INFINITY;
                for j in 0..4 {
                    m = m.max(gate_all[(t0 + j) * 512 + d]);
                }
                let mut w_sum = 0.0f32;
                let mut acc = 0.0f32;
                for j in 0..4 {
                    let w = (gate_all[(t0 + j) * 512 + d] - m).exp();
                    w_sum += w;
                    acc += w * kv_all[(t0 + j) * 512 + d];
                }
                pooled[d] = acc / w_sum;
            }
            let var: f32 = pooled.iter().map(|v| v * v).sum::<f32>() / 512.0;
            let rrms = (var + 1e-20).sqrt().recip();
            let mut normed = [0.0f32; 512];
            for d in 0..512 {
                normed[d] = pooled[d] * rrms * rms_w[d];
            }

            // Check pre-RoPE BF16 latent exactness.
            let gpu_lat = if group_idx == 0 {
                &lat1[3 * 512..4 * 512]
            } else {
                &lat2[..512]
            };
            for d in 0..512 {
                let err = (gpu_lat[d].to_f32() - normed[d]).abs();
                assert!(err < 0.02, "pre-RoPE latent mismatch g={group_idx} d={d} err={err}");
            }

            // Check rotated 528 B/state compressed KV cache entry at compressed_pos = 4 * group_idx.
            let cpos = (group_idx * 4) as f64;
            let mut expected = normed;
            for p in 0..32 {
                let x0 = normed[448 + 2 * p];
                let x1 = normed[448 + 2 * p + 1];
                let ang = cpos * inv_freq[p];
                let (s, c) = (ang.sin() as f32, ang.cos() as f32);
                expected[448 + 2 * p] = x0 * c - x1 * s;
                expected[448 + 2 * p + 1] = x1 * c + x0 * s;
            }
            let decoded = decode_528b_row_cpu(&cache_bytes, group_idx, SWA_PAGE_TOKENS);
            let mut sq_err = 0.0f64;
            let mut sq_ref = 0.0f64;
            for d in 0..512 {
                let e = (decoded[d] - expected[d]) as f64;
                sq_err += e * e;
                sq_ref += (expected[d] as f64) * (expected[d] as f64);
            }
            assert!((sq_err / sq_ref).sqrt() < 0.05);
        }

        // Ratio-1 direct save check (single token -> slot 10).
        let d_lat_r1 = DevBuf::new(512 * 2);
        let d_pos_r1 = DevBuf::new(8);
        let d_slot_r1 = DevBuf::new(8);
        d_pos_r1.upload(&[10i64]);
        d_slot_r1.upload(&[10i64]);
        kernels
            .compress_kv_step_v4(
                stream.0,
                &V4CompressorStepParams {
                    kv_latent: d_kv2.ptr,
                    gate_logits: DevicePtr::NULL,
                    ape: DevicePtr::NULL,
                    positions: d_pos_r1.ptr,
                    token_to_req: d_t2r2.ptr,
                    state_slot_mapping: d_slot_r1.ptr,
                    kv_slot_mapping: d_slot_r1.ptr,
                    state_ring: DevicePtr::NULL,
                    rms_norm_weight: d_rms.ptr,
                    out_pre_rope_latent: d_lat_r1.ptr,
                    compressed_kv_cache: d_cache.ptr,
                    num_tokens: 1,
                    compress_ratio: 1,
                    head_dim: 512,
                    coff: 1,
                    ring_capacity: 8,
                    input_is_bf16: false,
                    weight_is_bf16: false,
                    page_tokens: SWA_PAGE_TOKENS,
                    page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
                },
            )
            .unwrap();
        stream.sync();
        let lat_r1 = d_lat_r1.download::<bf16>(512);
        let var: f32 = kv_all[7 * 512..].iter().map(|v| v * v).sum::<f32>() / 512.0;
        let rrms = (var + 1e-20).sqrt().recip();
        for d in 0..512 {
            let exp = kv_all[7 * 512 + d] * rrms * rms_w[d];
            assert!((lat_r1[d].to_f32() - exp).abs() < 0.02);
        }
    }

    #[test]
    fn fp8_sparse_indexer_topk_l20_candidates_and_short_bypass() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            eprintln!("skipping fp8_sparse_indexer_topk_l20_candidates_and_short_bypass (no CUDA device)");
            return;
        }
        let mut cfg = test_workspace_cfg(32, 4096);
        // Use compact candidate geometry for sharp testing of block filtering & top-K:
        // 1024 keys -> 128 blocks of 8 -> L20 selects top-32 blocks (= 256 candidate keys),
        // L24 masks to those 32 blocks and selects top-64 keys!
        cfg.candidate_topk_blocks = 32;
        cfg.candidate_block_size = 8;
        cfg.indexer_topk = 64;
        let kernels = CudaAttentionKernels::new(cfg.clone()).unwrap();
        let stream = OwnedStream::new();

        let num_keys = 1024usize;
        let num_pages = num_keys / SWA_PAGE_TOKENS; // 16 pages
        let d_k_cache = DevBuf::new(num_pages * SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW);
        let d_k_norm = DevBuf::new(128 * 4);
        d_k_norm.upload(&vec![1.0f32; 128]);

        // Populate 1024 paged FP8 132 B/row indexer K entries via owns_k kernel (non-trivial page permutation).
        let page_perm: Vec<i32> = (0..num_pages as i32).rev().collect();
        let k_pre: Vec<f32> = (0..num_keys * 128).map(|i| det_val(i + 5000)).collect();
        let k_pos: Vec<i64> = (0..num_keys as i64).collect();
        let k_slots: Vec<i64> = (0..num_keys)
            .map(|s| (page_perm[s / SWA_PAGE_TOKENS] as i64) * (SWA_PAGE_TOKENS as i64) + (s % SWA_PAGE_TOKENS) as i64)
            .collect();
        let d_k_pre = DevBuf::new(k_pre.len() * 4);
        let d_k_pos = DevBuf::new(k_pos.len() * 8);
        let d_k_slots = DevBuf::new(k_slots.len() * 8);
        d_k_pre.upload(&k_pre);
        d_k_pos.upload(&k_pos);
        d_k_slots.upload(&k_slots);

        kernels
            .indexer_k_norm_rope_store(
                stream.0,
                d_k_pre.ptr,
                d_k_norm.ptr,
                d_k_pos.ptr,
                d_k_slots.ptr,
                d_k_cache.ptr,
                num_keys,
                1,
                false,
                false,
                SWA_PAGE_TOKENS,
                SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
            )
            .unwrap();

        // Prepare 2 query tokens via fused indexer Q RoPE + FP8 + weight fold.
        let num_q = 2usize;
        let q_raw: Vec<bf16> = (0..num_q * 32 * 128)
            .map(|i| bf16::from_f32(det_val(i + 42_000)))
            .collect();
        let w_raw: Vec<f32> = (0..num_q * 32).map(|i| det_val(i + 90_000).abs() + 0.1).collect();
        let q_pos: Vec<i64> = vec![1022, 1023];
        let d_q_raw = DevBuf::new(q_raw.len() * 2);
        let d_w_raw = DevBuf::new(w_raw.len() * 4);
        let d_q_pos = DevBuf::new(q_pos.len() * 8);
        let d_q_fp8 = DevBuf::new(num_q * 32 * 128);
        let d_w_out = DevBuf::new(num_q * 32 * 4);
        d_q_raw.upload(&q_raw);
        d_w_raw.upload(&w_raw);
        d_q_pos.upload(&q_pos);

        kernels
            .indexer_q_rope_quant(
                stream.0,
                d_q_raw.ptr,
                d_w_raw.ptr,
                d_q_pos.ptr,
                d_q_fp8.ptr,
                d_w_out.ptr,
                num_q,
                1,
                false,
            )
            .unwrap();

        let d_cu = DevBuf::new(8);
        let d_seq = DevBuf::new(4);
        let d_bt = DevBuf::new(cfg.block_table_stride * 4);
        let d_q_slots = DevBuf::new(16);
        let d_cand_blocks = DevBuf::new(num_q * cfg.candidate_topk_blocks * 4);
        let d_topk_l20 = DevBuf::new(num_q * cfg.indexer_topk * 4);
        let d_topk_l24 = DevBuf::new(num_q * cfg.indexer_topk * 4);
        d_cu.upload(&[0i32, 2]);
        d_seq.upload(&[1024i32]);
        let mut bt = vec![0i32; cfg.block_table_stride];
        bt[..num_pages].copy_from_slice(&page_perm);
        d_bt.upload(&bt);
        d_q_slots.upload(&[0i64, 1]);

        // Run L20 candidate source indexer (writes top-32 candidate blocks + top-64 keys).
        kernels
            .sparse_indexer_topk_full(
                stream.0,
                &IndexerStepParams {
                    index_q_fp8: d_q_fp8.ptr,
                    index_weights: d_w_out.ptr,
                    index_k_cache: d_k_cache.ptr,
                    out_topk_indices: d_topk_l20.ptr,
                    candidate_blocks: d_cand_blocks.ptr,
                    cu_seqlens_q: d_cu.ptr,
                    seq_lens: d_seq.ptr,
                    block_tables: d_bt.ptr,
                    slot_mapping: d_q_slots.ptr,
                    num_tokens: num_q,
                    num_reqs: 1,
                    is_causal: true,
                    compress_ratio: 1,
                    max_seq_len: 1024,
                    is_candidate_source: true,
                    topk: cfg.indexer_topk,
                    block_table_stride: cfg.block_table_stride,
                    k_page_tokens: SWA_PAGE_TOKENS,
                    k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
                },
            )
            .unwrap();

        // Run L24 consumer indexer masked to L20's candidate blocks (using a distinct query).
        let q_raw2: Vec<bf16> = (0..num_q * 32 * 128)
            .map(|i| bf16::from_f32(det_val(i + 88_888)))
            .collect();
        d_q_raw.upload(&q_raw2);
        let d_q_fp8_2 = DevBuf::new(num_q * 32 * 128);
        let d_w_out_2 = DevBuf::new(num_q * 32 * 4);
        kernels
            .indexer_q_rope_quant(
                stream.0,
                d_q_raw.ptr,
                d_w_raw.ptr,
                d_q_pos.ptr,
                d_q_fp8_2.ptr,
                d_w_out_2.ptr,
                num_q,
                1,
                false,
            )
            .unwrap();
        kernels
            .sparse_indexer_topk_full(
                stream.0,
                &IndexerStepParams {
                    index_q_fp8: d_q_fp8_2.ptr,
                    index_weights: d_w_out_2.ptr,
                    index_k_cache: d_k_cache.ptr,
                    out_topk_indices: d_topk_l24.ptr,
                    candidate_blocks: d_cand_blocks.ptr,
                    cu_seqlens_q: d_cu.ptr,
                    seq_lens: d_seq.ptr,
                    block_tables: d_bt.ptr,
                    slot_mapping: d_q_slots.ptr,
                    num_tokens: num_q,
                    num_reqs: 1,
                    is_causal: true,
                    compress_ratio: 1,
                    max_seq_len: 1024,
                    is_candidate_source: false,
                    topk: cfg.indexer_topk,
                    block_table_stride: cfg.block_table_stride,
                    k_page_tokens: SWA_PAGE_TOKENS,
                    k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
                },
            )
            .unwrap();
        stream.sync();

        // Exact FP32 CPU reference on the quantized FP8 Q/K tensors.
        let k_cache_bytes = d_k_cache.download::<u8>(num_pages * SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW);
        let q1_fp8 = d_q_fp8.download::<u8>(num_q * 32 * 128);
        let w1 = d_w_out.download::<f32>(num_q * 32);
        let q2_fp8 = d_q_fp8_2.download::<u8>(num_q * 32 * 128);
        let w2 = d_w_out_2.download::<f32>(num_q * 32);
        let gpu_cands = d_cand_blocks.download::<i32>(num_q * cfg.candidate_topk_blocks);
        let gpu_l20 = d_topk_l20.download::<i32>(num_q * cfg.indexer_topk);
        let gpu_l24 = d_topk_l24.download::<i32>(num_q * cfg.indexer_topk);

        let score_cpu = |q_bytes: &[u8], w_slice: &[f32], t: usize, nkeys: usize| -> Vec<f32> {
            let mut scores = vec![0.0f32; nkeys];
            for s in 0..nkeys {
                let slot = (page_perm[s / SWA_PAGE_TOKENS] as usize) * SWA_PAGE_TOKENS
                    + (s % SWA_PAGE_TOKENS);
                let (k_vec, k_sc) = decode_132b_idx_row_cpu(&k_cache_bytes, slot, SWA_PAGE_TOKENS);
                let mut acc = 0.0f32;
                for h in 0..32 {
                    let qbase = (t * 32 + h) * 128;
                    let mut dot = 0.0f32;
                    for d in 0..128 {
                        dot += fp8_e4m3_to_f32_cpu(q_bytes[qbase + d]) * k_vec[d];
                    }
                    acc += w_slice[t * 32 + h] * (dot * k_sc).max(0.0);
                }
                scores[s] = acc;
            }
            scores
        };

        for t in 0..num_q {
            let vis = 1023 + t;
            let s1 = score_cpu(&q1_fp8, &w1, t, vis);
            let mut order1: Vec<usize> = (0..vis).collect();
            order1.sort_by(|&a, &b| s1[b].total_cmp(&s1[a]).then(a.cmp(&b)));
            let ref_l20_set: BTreeSet<i32> = order1[..cfg.indexer_topk].iter().map(|&i| i as i32).collect();
            let got_l20_set: BTreeSet<i32> = gpu_l20[t * cfg.indexer_topk..(t + 1) * cfg.indexer_topk]
                .iter()
                .copied()
                .collect();
            assert_eq!(got_l20_set, ref_l20_set, "L20 top-k mismatch at token {t}");

            // Check L20 candidate blocks.
            let nblocks = (vis + 7) / 8;
            let mut bscores = vec![f32::NEG_INFINITY; nblocks];
            for b in 0..nblocks {
                for s in (b * 8)..((b + 1) * 8).min(vis) {
                    bscores[b] = bscores[b].max(s1[s]);
                }
            }
            let mut border: Vec<usize> = (0..nblocks).collect();
            border.sort_by(|&a, &b| bscores[b].total_cmp(&bscores[a]).then(a.cmp(&b)));
            let ref_cand_set: BTreeSet<i32> = border[..cfg.candidate_topk_blocks]
                .iter()
                .map(|&b| b as i32)
                .collect();
            let got_cand_set: BTreeSet<i32> = gpu_cands
                [t * cfg.candidate_topk_blocks..(t + 1) * cfg.candidate_topk_blocks]
                .iter()
                .copied()
                .collect();
            assert_eq!(got_cand_set, ref_cand_set, "L20 candidate blocks mismatch at token {t}");

            // Check L24 candidate-masked top-K.
            let s2 = score_cpu(&q2_fp8, &w2, t, vis);
            let mut allowed_keys: Vec<usize> = Vec::new();
            for &b in &got_cand_set {
                let bu = b as usize;
                for s in (bu * 8)..((bu + 1) * 8).min(vis) {
                    allowed_keys.push(s);
                }
            }
            allowed_keys.sort_by(|&a, &b| s2[b].total_cmp(&s2[a]).then(a.cmp(&b)));
            let ref_l24_set: BTreeSet<i32> = allowed_keys[..cfg.indexer_topk]
                .iter()
                .map(|&i| i as i32)
                .collect();
            let got_l24_set: BTreeSet<i32> = gpu_l24[t * cfg.indexer_topk..(t + 1) * cfg.indexer_topk]
                .iter()
                .copied()
                .collect();
            assert_eq!(got_l24_set, ref_l24_set, "L24 candidate-masked top-k mismatch at token {t}");
        }

        // Direct short-context bypass check (`max_seq_len // cr <= topk`):
        let d_seq_short = DevBuf::new(4);
        d_seq_short.upload(&[20i32]); // 20 // 1 <= 64
        let d_topk_short = DevBuf::new(num_q * cfg.indexer_topk * 4);
        kernels
            .sparse_indexer_topk_full(
                stream.0,
                &IndexerStepParams {
                    index_q_fp8: DevicePtr::NULL,
                    index_weights: DevicePtr::NULL,
                    index_k_cache: DevicePtr::NULL,
                    out_topk_indices: d_topk_short.ptr,
                    candidate_blocks: DevicePtr::NULL,
                    cu_seqlens_q: d_cu.ptr,
                    seq_lens: d_seq_short.ptr,
                    block_tables: d_bt.ptr,
                    slot_mapping: d_q_slots.ptr,
                    num_tokens: num_q,
                    num_reqs: 1,
                    is_causal: true,
                    compress_ratio: 1,
                    max_seq_len: 20,
                    is_candidate_source: false,
                    topk: cfg.indexer_topk,
                    block_table_stride: cfg.block_table_stride,
                    k_page_tokens: SWA_PAGE_TOKENS,
                    k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
                },
            )
            .unwrap();
        stream.sync();
        let short_out = d_topk_short.download::<i32>(num_q * cfg.indexer_topk);
        // Token 0 sees 19 keys (0..19), token 1 sees 20 keys (0..20).
        for j in 0..cfg.indexer_topk {
            assert_eq!(short_out[j], if j < 19 { j as i32 } else { -1 });
            assert_eq!(
                short_out[cfg.indexer_topk + j],
                if j < 20 { j as i32 } else { -1 }
            );
        }
    }

    #[test]
    fn sparse_mla_4split_decode_and_1split_prefill_parity() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            eprintln!("skipping sparse_mla_4split_decode_and_1split_prefill_parity (no CUDA device)");
            return;
        }
        let local_heads = 32usize;
        let cfg = test_workspace_cfg(local_heads, 2048);
        let kernels = CudaAttentionKernels::new(cfg.clone()).unwrap();
        let stream = OwnedStream::new();

        // Populate 3 pages of SWA KV (192 rows) and 4 pages of compressed KV (256 rows)
        // via our real 528 B/tok quantization kernel!
        let swa_rows = 160usize;
        let cmp_rows = 220usize;
        let d_swa_cache = DevBuf::new(3 * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
        let d_cmp_cache = DevBuf::new(4 * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);

        let dummy_q = DevBuf::new(cmp_rows * local_heads * 512 * 2);
        let swa_kv_in: Vec<bf16> = (0..swa_rows * 512)
            .map(|i| bf16::from_f32(det_val(i + 1111)))
            .collect();
        let cmp_kv_in: Vec<bf16> = (0..cmp_rows * 512)
            .map(|i| bf16::from_f32(det_val(i + 22222)))
            .collect();
        let d_swa_in = DevBuf::new(swa_kv_in.len() * 2);
        let d_cmp_in = DevBuf::new(cmp_kv_in.len() * 2);
        let d_pos_swa = DevBuf::new(swa_rows * 8);
        let d_pos_cmp = DevBuf::new(cmp_rows * 8);
        let d_slots_swa = DevBuf::new(swa_rows * 8);
        let d_slots_cmp = DevBuf::new(cmp_rows * 8);
        d_swa_in.upload(&swa_kv_in);
        d_cmp_in.upload(&cmp_kv_in);
        let pos_swa: Vec<i64> = (0..swa_rows as i64).collect();
        let pos_cmp: Vec<i64> = (0..cmp_rows as i64).collect();
        d_pos_swa.upload(&pos_swa);
        d_pos_cmp.upload(&pos_cmp);
        d_slots_swa.upload(&pos_swa);
        d_slots_cmp.upload(&pos_cmp);

        let mk_meta = |n: usize, slot: DevicePtr| StepAttnMetadata {
            num_tokens: n,
            num_reqs: 1,
            is_causal: true,
            cu_seqlens_q: DevicePtr::NULL,
            seq_lens: DevicePtr::NULL,
            block_tables: DevicePtr::NULL,
            slot_mapping: slot,
            candidate_blocks: DevicePtr::NULL,
        };
        kernels
            .rope_and_quant_swa_kv(
                stream.0,
                dummy_q.ptr,
                d_swa_in.ptr,
                d_pos_swa.ptr,
                d_swa_cache.ptr,
                &mk_meta(swa_rows, d_slots_swa.ptr),
                1,
            )
            .unwrap();
        kernels
            .rope_and_quant_swa_kv(
                stream.0,
                dummy_q.ptr,
                d_cmp_in.ptr,
                d_pos_cmp.ptr,
                d_cmp_cache.ptr,
                &mk_meta(cmp_rows, d_slots_cmp.ptr),
                2,
            )
            .unwrap();

        // Prepare 4 query tokens attending to both SWA (variable lengths up to 128)
        // and compressed sparse keys (up to 96 selected indices via non-trivial page table).
        let num_tokens = 4usize;
        let q_host: Vec<bf16> = (0..num_tokens * local_heads * 512)
            .map(|i| bf16::from_f32(det_val(i + 555_555)))
            .collect();
        let sink_host: Vec<f32> = (0..local_heads).map(|h| -1.5 + 0.1 * h as f32).collect();

        let swa_w = 133usize;
        let swa_lens = vec![128i32, 95, 133, 0]; // includes non-causal 133 & empty SWA (0)!
        let mut swa_idx = vec![-1i32; num_tokens * swa_w];
        for t in 0..num_tokens {
            for j in 0..swa_lens[t] as usize {
                swa_idx[t * swa_w + j] = ((j + t * 5) % swa_rows) as i32;
            }
        }

        let cmp_w = 96usize;
        let mut cmp_idx = vec![-1i32; num_tokens * cmp_w];
        for t in 0..num_tokens {
            let cnt = if t == 3 { 40 } else { 73 + t * 7 };
            for j in 0..cnt {
                cmp_idx[t * cmp_w + j] = ((j * 3 + t) % cmp_rows) as i32;
            }
        }

        let d_q = DevBuf::new(q_host.len() * 2);
        let d_sink = DevBuf::new(sink_host.len() * 4);
        let d_swa_idx = DevBuf::new(swa_idx.len() * 4);
        let d_swa_lens = DevBuf::new(swa_lens.len() * 4);
        let d_cmp_idx = DevBuf::new(cmp_idx.len() * 4);
        let d_out_4sp = DevBuf::new(q_host.len() * 2);
        let d_out_4sp_repeat = DevBuf::new(q_host.len() * 2);
        let d_out_1sp = DevBuf::new(q_host.len() * 2);

        d_q.upload(&q_host);
        d_sink.upload(&sink_host);
        d_swa_idx.upload(&swa_idx);
        d_swa_lens.upload(&swa_lens);
        d_cmp_idx.upload(&cmp_idx);

        let scale = (512.0f32).powf(-0.5);
        let mk_params = |out: DevicePtr, splits: usize| SparseMlaParams {
            q: d_q.ptr,
            swa_kv_cache: d_swa_cache.ptr,
            swa_indices: d_swa_idx.ptr,
            swa_lens: d_swa_lens.ptr,
            swa_stride: swa_w,
            swa_page_tokens: SWA_PAGE_TOKENS,
            swa_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
            cmp_kv_cache: d_cmp_cache.ptr,
            cmp_indices: d_cmp_idx.ptr,
            cmp_block_table: DevicePtr::NULL,
            token_to_req: DevicePtr::NULL,
            cmp_stride: cmp_w,
            cmp_bt_stride: 0,
            cmp_page_tokens: SWA_PAGE_TOKENS,
            cmp_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
            cmp_indices_are_global: true,
            attn_sink: d_sink.ptr,
            out_o: out,
            num_tokens,
            local_heads,
            num_splits: splits,
            bmm1_scale: scale,
        };

        kernels.sparse_mla_forward(stream.0, &mk_params(d_out_4sp.ptr, 4)).unwrap();
        kernels
            .sparse_mla_forward(stream.0, &mk_params(d_out_4sp_repeat.ptr, 4))
            .unwrap();
        kernels.sparse_mla_forward(stream.0, &mk_params(d_out_1sp.ptr, 1)).unwrap();
        stream.sync();

        let out_4sp = d_out_4sp.download::<bf16>(q_host.len());
        let out_4sp_rep = d_out_4sp_repeat.download::<bf16>(q_host.len());
        let out_1sp = d_out_1sp.download::<bf16>(q_host.len());

        // Exact bit-for-bit determinism across repeated 4-split runs.
        for i in 0..out_4sp.len() {
            assert_eq!(out_4sp[i].to_bits(), out_4sp_rep[i].to_bits());
        }

        // Exact FP32 CPU reference on the exact quantized 528 B/tok cache bytes.
        let swa_bytes = d_swa_cache.download::<u8>(3 * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
        let cmp_bytes = d_cmp_cache.download::<u8>(4 * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);

        let mut max_err_4sp = 0.0f32;
        let mut max_err_1sp = 0.0f32;
        for t in 0..num_tokens {
            let mut keys: Vec<[f32; 512]> = Vec::new();
            for j in 0..swa_lens[t] as usize {
                let s = swa_idx[t * swa_w + j];
                if s >= 0 {
                    keys.push(decode_528b_row_cpu(&swa_bytes, s as usize, SWA_PAGE_TOKENS));
                }
            }
            for j in 0..cmp_w {
                let s = cmp_idx[t * cmp_w + j];
                if s >= 0 {
                    keys.push(decode_528b_row_cpu(&cmp_bytes, s as usize, SWA_PAGE_TOKENS));
                }
            }
            for h in 0..local_heads {
                let qbase = (t * local_heads + h) * 512;
                let mut logits = Vec::with_capacity(keys.len());
                let mut m = sink_host[h];
                for k in &keys {
                    let mut dot = 0.0f32;
                    for d in 0..512 {
                        dot += q_host[qbase + d].to_f32() * k[d];
                    }
                    let s = dot * scale;
                    m = m.max(s);
                    logits.push(s);
                }
                let mut denom = (sink_host[h] - m).exp();
                let mut probs = Vec::with_capacity(keys.len());
                for &s in &logits {
                    let p = (s - m).exp();
                    denom += p;
                    probs.push(p);
                }
                for d in 0..512 {
                    let mut acc = 0.0f32;
                    for (ki, k) in keys.iter().enumerate() {
                        acc += probs[ki] * k[d];
                    }
                    let ref_v = acc / denom;
                    let e4 = (out_4sp[qbase + d].to_f32() - ref_v).abs();
                    let e1 = (out_1sp[qbase + d].to_f32() - ref_v).abs();
                    max_err_4sp = max_err_4sp.max(e4);
                    max_err_1sp = max_err_1sp.max(e1);
                }
            }
        }
        assert!(
            max_err_4sp < 1e-2,
            "4-split sparse MLA max abs error vs FP32 CPU ref: {max_err_4sp}"
        );
        assert!(
            max_err_1sp < 1e-2,
            "1-split prefill sparse MLA max abs error vs FP32 CPU ref: {max_err_1sp}"
        );
    }

    #[test]
    fn cuda_graph_capture_and_replay_attention_pipeline() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            eprintln!("skipping cuda_graph_capture_and_replay_attention_pipeline (no CUDA device)");
            return;
        }
        let mut cfg = test_workspace_cfg(32, 2048);
        cfg.candidate_topk_blocks = 16;
        cfg.candidate_block_size = 8;
        cfg.indexer_topk = 64;
        let kernels = CudaAttentionKernels::new(cfg.clone()).unwrap();
        let stream = OwnedStream::new();

        let num_tokens = 2usize;
        let local_heads = 32usize;
        let num_pages = 8usize;
        let d_cu = DevBuf::new(8);
        let d_seq = DevBuf::new(4);
        let d_bt = DevBuf::new(cfg.block_table_stride * 4);
        let d_slots = DevBuf::new(num_tokens * 8);
        let d_pos = DevBuf::new(num_tokens * 8);
        let d_q_work = DevBuf::new(num_tokens * local_heads * 512 * 2);
        let d_kv = DevBuf::new(num_tokens * 512 * 2);
        let d_swa_cache = DevBuf::new(num_pages * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
        let d_idx_k_cache = DevBuf::new(num_pages * SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW);
        let d_idx_q_fp8 = DevBuf::new(num_tokens * 32 * 128);
        let d_idx_w = DevBuf::new(num_tokens * 32 * 4);
        let d_cand_blocks = DevBuf::new(num_tokens * cfg.candidate_topk_blocks * 4);
        let d_topk = DevBuf::new(num_tokens * cfg.indexer_topk * 4);
        let d_sink = DevBuf::new(local_heads * 4);
        let d_out_o = DevBuf::new(num_tokens * local_heads * 512 * 2);
        let d_out_rot = DevBuf::new(num_tokens * local_heads * 512 * 2);

        d_cu.upload(&[0i32, 2]);
        d_seq.upload(&[256i32]);
        let mut bt = vec![0i32; cfg.block_table_stride];
        for i in 0..num_pages {
            bt[i] = i as i32;
        }
        d_bt.upload(&bt);
        d_slots.upload(&[254i64, 255]);
        d_pos.upload(&[254i64, 255]);
        let q_host: Vec<bf16> = (0..num_tokens * local_heads * 512)
            .map(|i| bf16::from_f32(det_val(i + 111)))
            .collect();
        let kv_host: Vec<bf16> = (0..num_tokens * 512)
            .map(|i| bf16::from_f32(det_val(i + 222)))
            .collect();
        d_kv.upload(&kv_host);
        let cands: Vec<i32> = (0..num_tokens * cfg.candidate_topk_blocks)
            .map(|i| (i % cfg.candidate_topk_blocks) as i32)
            .collect();
        d_cand_blocks.upload(&cands);
        d_idx_w.upload(&vec![0.1f32; num_tokens * 32]);
        d_sink.upload(&vec![-1.0f32; local_heads]);

        kernels
            .bind_step_context(d_pos.ptr, DevicePtr::NULL, true, false, 1, 256)
            .unwrap();
        kernels.reserve_indexer_scratch(num_tokens, 256, 1).unwrap();

        let meta = StepAttnMetadata {
            num_tokens,
            num_reqs: 1,
            is_causal: true,
            cu_seqlens_q: d_cu.ptr,
            seq_lens: d_seq.ptr,
            block_tables: d_bt.ptr,
            slot_mapping: d_slots.ptr,
            candidate_blocks: d_cand_blocks.ptr,
        };

        let run_step = || {
            kernels.build_batched_swa_metadata(stream.0, &meta).unwrap();
            kernels
                .rope_and_quant_swa_kv(stream.0, d_q_work.ptr, d_kv.ptr, d_pos.ptr, d_swa_cache.ptr, &meta, 1)
                .unwrap();
            kernels
                .sparse_indexer_topk(
                    stream.0,
                    d_idx_q_fp8.ptr,
                    d_idx_w.ptr,
                    d_idx_k_cache.ptr,
                    d_topk.ptr,
                    &meta,
                    false,
                    cfg.indexer_topk,
                )
                .unwrap();
            kernels
                .sparse_mla_decode(
                    stream.0,
                    d_q_work.ptr,
                    d_swa_cache.ptr,
                    d_swa_cache.ptr,
                    d_topk.ptr,
                    d_sink.ptr,
                    d_out_o.ptr,
                    &meta,
                    local_heads,
                )
                .unwrap();
            kernels
                .inv_rope(stream.0, d_out_o.ptr, d_pos.ptr, d_out_rot.ptr, num_tokens, 4, 8)
                .unwrap();
        };

        // Eager reference run.
        d_q_work.upload(&q_host);
        run_step();
        stream.sync();
        let eager_out = d_out_rot.download::<bf16>(q_host.len());

        // Capture full attention pipeline into a CUDA graph (zero H2D temp pointers, zero allocs).
        ffi::cuda_check(
            unsafe { ffi::dsv4_attn_stream_begin_capture(stream.0 .0) },
            "attn_graph_begin",
        )
        .unwrap();
        run_step();
        let mut graph_exec = 0u64;
        ffi::cuda_check(
            unsafe { ffi::dsv4_attn_stream_end_capture_instantiate(stream.0 .0, &mut graph_exec) },
            "attn_graph_end",
        )
        .unwrap();

        // Replay 2x and verify bit-exact parity with eager execution.
        for _ in 0..2 {
            d_q_work.upload(&q_host);
            ffi::cuda_check(
                unsafe { ffi::dsv4_attn_graph_launch(graph_exec, stream.0 .0) },
                "attn_graph_launch",
            )
            .unwrap();
            stream.sync();
            let graph_out = d_out_rot.download::<bf16>(q_host.len());
            for i in 0..eager_out.len() {
                assert_eq!(graph_out[i].to_bits(), eager_out[i].to_bits());
            }
        }
        ffi::cuda_check(
            unsafe { ffi::dsv4_attn_graph_destroy(graph_exec) },
            "attn_graph_destroy",
        )
        .unwrap();

        // Verify unreserved scratch growth fails loudly with Capacity during active capture
        // (never calling cudaMalloc/cudaFree inside a capturing stream).
        ffi::cuda_check(
            unsafe { ffi::dsv4_attn_stream_begin_capture(stream.0 .0) },
            "attn_graph_begin_cap_check",
        )
        .unwrap();
        let unreserved_err = kernels
            .sparse_indexer_topk_full(
                stream.0,
                &IndexerStepParams {
                    index_q_fp8: d_idx_q_fp8.ptr,
                    index_weights: d_idx_w.ptr,
                    index_k_cache: d_idx_k_cache.ptr,
                    out_topk_indices: d_topk.ptr,
                    candidate_blocks: DevicePtr::NULL,
                    cu_seqlens_q: d_cu.ptr,
                    seq_lens: d_seq.ptr,
                    block_tables: d_bt.ptr,
                    slot_mapping: d_slots.ptr,
                    num_tokens,
                    num_reqs: 1,
                    is_causal: true,
                    compress_ratio: 1,
                    max_seq_len: 1024, // exceeds reserved 256 -> must fail with Capacity!
                    is_candidate_source: false,
                    topk: cfg.indexer_topk,
                    block_table_stride: cfg.block_table_stride,
                    k_page_tokens: SWA_PAGE_TOKENS,
                    k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
                },
            )
            .unwrap_err();
        assert!(
            matches!(unreserved_err, EngineError::Capacity(_)),
            "expected Capacity error on unreserved scratch during graph capture, got {unreserved_err:?}"
        );
        let mut dummy_exec = 0u64;
        let _ = unsafe { ffi::dsv4_attn_stream_end_capture_instantiate(stream.0 .0, &mut dummy_exec) };
        if dummy_exec != 0 {
            let _ = unsafe { ffi::dsv4_attn_graph_destroy(dummy_exec) };
        }
    }

    #[test]
    fn trait_cr4_compressed_kv_indexer_and_mla_end_to_end() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            eprintln!("skipping trait_cr4_compressed_kv_indexer_and_mla_end_to_end (no CUDA device)");
            return;
        }
        let mut cfg = test_workspace_cfg(32, 1024);
        cfg.indexer_topk = 4;
        let kernels = CudaAttentionKernels::new(cfg.clone()).unwrap();
        let attn: &dyn AttentionKernels = &kernels;
        let stream = OwnedStream::new();

        // 4 tokens at pos 0..3 -> 1 compressed state at contiguous compressed slot 64
        // on compressed page 1 (while SWA lives on page 0 -> strictly distinct tables!).
        let num_tokens = 4usize;
        let d_cu = DevBuf::new(8);
        let d_seq = DevBuf::new(4);
        let d_pos = DevBuf::new(num_tokens * 8);
        let d_swa_slots = DevBuf::new(num_tokens * 8);
        let d_cmp_slots = DevBuf::new(num_tokens * 8);
        let d_swa_bt = DevBuf::new(cfg.block_table_stride * 4);
        let d_cmp_bt = DevBuf::new(cfg.block_table_stride * 4);
        let d_kv_lat = DevBuf::new(num_tokens * 512 * 4);
        let d_gate = DevBuf::new(num_tokens * 512 * 4);
        let d_rms = DevBuf::new(512 * 4);
        let d_pre_rope = DevBuf::new(num_tokens * 512 * 2);
        let d_swa_cache = DevBuf::new(2 * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
        let d_cmp_cache = DevBuf::new(2 * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
        let d_idx_k_pre = DevBuf::new(num_tokens * 128 * 4);
        let d_idx_k_norm = DevBuf::new(128 * 4);
        let d_idx_k_cache = DevBuf::new(2 * SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW);
        let d_idx_q_raw = DevBuf::new(num_tokens * 32 * 128 * 2);
        let d_idx_w_in = DevBuf::new(num_tokens * 32 * 4);
        let d_idx_q_fp8 = DevBuf::new(num_tokens * 32 * 128);
        let d_idx_w_out = DevBuf::new(num_tokens * 32 * 4);
        let d_topk = DevBuf::new(num_tokens * cfg.indexer_topk * 4);
        let d_q = DevBuf::new(num_tokens * 32 * 512 * 2);
        let d_kv_swa = DevBuf::new(num_tokens * 512 * 2);
        let d_sink = DevBuf::new(32 * 4);
        let d_out_o = DevBuf::new(num_tokens * 32 * 512 * 2);
        let d_out_rot = DevBuf::new(num_tokens * 32 * 512 * 2);

        d_cu.upload(&[0i32, 4]);
        d_seq.upload(&[4i32]);
        d_pos.upload(&[0i64, 1, 2, 3]);
        // SWA slots on page 0: [0, 1, 2, 3]. Compressed slots on page 1: [64, 64, 64, 64].
        d_swa_slots.upload(&[0i64, 1, 2, 3]);
        d_cmp_slots.upload(&[64i64, 64, 64, 64]);
        let mut swa_bt = vec![0i32; cfg.block_table_stride];
        swa_bt[0] = 0;
        let mut cmp_bt = vec![0i32; cfg.block_table_stride];
        cmp_bt[0] = 1; // strictly separate physical page from SWA!
        d_swa_bt.upload(&swa_bt);
        d_cmp_bt.upload(&cmp_bt);

        let kv_lat_h: Vec<f32> = (0..num_tokens * 512).map(|i| det_val(i + 300)).collect();
        let gate_h: Vec<f32> = (0..num_tokens * 512).map(|i| det_val(i + 400)).collect();
        d_kv_lat.upload(&kv_lat_h);
        d_gate.upload(&gate_h);
        d_rms.upload(&vec![1.0f32; 512]);
        d_idx_k_pre.upload(&(0..num_tokens * 128).map(|i| det_val(i + 500)).collect::<Vec<_>>());
        d_idx_k_norm.upload(&vec![1.0f32; 128]);
        d_idx_q_raw.upload(
            &(0..num_tokens * 32 * 128)
                .map(|i| bf16::from_f32(det_val(i + 600)))
                .collect::<Vec<_>>(),
        );
        d_idx_w_in.upload(&vec![0.25f32; num_tokens * 32]);
        d_q.upload(
            &(0..num_tokens * 32 * 512)
                .map(|i| bf16::from_f32(det_val(i + 700)))
                .collect::<Vec<_>>(),
        );
        d_kv_swa.upload(
            &(0..num_tokens * 512)
                .map(|i| bf16::from_f32(det_val(i + 800)))
                .collect::<Vec<_>>(),
        );
        d_sink.upload(&vec![-1.0f32; 32]);

        let meta = StepAttnMetadata {
            num_tokens,
            num_reqs: 1,
            is_causal: true,
            cu_seqlens_q: d_cu.ptr,
            seq_lens: d_seq.ptr,
            block_tables: d_swa_bt.ptr,
            slot_mapping: d_swa_slots.ptr,
            candidate_blocks: DevicePtr::NULL,
        };

        // 1. Fail loudly when cr == 4 lacks compressed_slot_mapping / compressed_block_tables!
        attn.bind_compressed_context(CompressedStepContext {
            positions: d_pos.ptr,
            layer_compress_ratio: 4,
            indexer_max_seq_len: 4,
            ..CompressedStepContext::default()
        })
        .unwrap();
        assert!(matches!(
            attn.compress_kv_step(stream.0, d_kv_lat.ptr, d_gate.ptr, d_cmp_cache.ptr, &meta, 4),
            Err(EngineError::MissingField { .. })
        ));
        assert!(matches!(
            attn.sparse_indexer_topk(
                stream.0,
                d_idx_q_fp8.ptr,
                d_idx_w_out.ptr,
                d_idx_k_cache.ptr,
                d_topk.ptr,
                &meta,
                false,
                cfg.indexer_topk,
            ),
            Err(EngineError::MissingField { .. })
        ));
        assert!(matches!(
            attn.sparse_mla_decode(
                stream.0,
                d_q.ptr,
                d_swa_cache.ptr,
                d_cmp_cache.ptr,
                d_topk.ptr,
                d_sink.ptr,
                d_out_o.ptr,
                &meta,
                32,
            ),
            Err(EngineError::MissingField { .. })
        ));

        // 2. Bind complete cr == 4 compressed context and run full trait pipeline.
        attn.bind_compressed_context(CompressedStepContext {
            positions: d_pos.ptr,
            compressed_slot_mapping: d_cmp_slots.ptr,
            compressed_block_tables: d_cmp_bt.ptr,
            compressed_block_table_stride: cfg.block_table_stride,
            out_pre_rope_latent: d_pre_rope.ptr,
            rms_norm_weight: d_rms.ptr,
            rms_norm_weight_is_bf16: false,
            compressor_input_is_bf16: false,
            layer_compress_ratio: 4,
            indexer_max_seq_len: 4,
            cmp_stride: 0,
            cmp_page_tokens: 0,
            cmp_page_stride_bytes: 0,
            cmp_dense_lens: DevicePtr::NULL,
        })
        .unwrap();

        attn.build_batched_swa_metadata(stream.0, &meta).unwrap();
        attn.rope_and_quant_swa_kv(stream.0, d_q.ptr, d_kv_swa.ptr, d_pos.ptr, d_swa_cache.ptr, &meta, 4)
            .unwrap();
        attn.compress_kv_step(stream.0, d_kv_lat.ptr, d_gate.ptr, d_cmp_cache.ptr, &meta, 4)
            .unwrap();
        attn.indexer_k_norm_rope_store(
            stream.0,
            d_idx_k_pre.ptr,
            d_idx_k_norm.ptr,
            d_pos.ptr,
            d_cmp_slots.ptr,
            d_idx_k_cache.ptr,
            num_tokens,
            4,
            false,
            false,
            SWA_PAGE_TOKENS,
            SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
        )
        .unwrap();
        attn.indexer_q_rope_quant(
            stream.0,
            d_idx_q_raw.ptr,
            d_idx_w_in.ptr,
            d_pos.ptr,
            d_idx_q_fp8.ptr,
            d_idx_w_out.ptr,
            num_tokens,
            4,
            false,
        )
        .unwrap();
        attn.sparse_indexer_topk(
            stream.0,
            d_idx_q_fp8.ptr,
            d_idx_w_out.ptr,
            d_idx_k_cache.ptr,
            d_topk.ptr,
            &meta,
            false,
            cfg.indexer_topk,
        )
        .unwrap();
        attn.sparse_mla_decode(
            stream.0,
            d_q.ptr,
            d_swa_cache.ptr,
            d_cmp_cache.ptr,
            d_topk.ptr,
            d_sink.ptr,
            d_out_o.ptr,
            &meta,
            32,
        )
        .unwrap();
        attn.inv_rope_with_ratio(stream.0, d_out_o.ptr, d_pos.ptr, d_out_rot.ptr, num_tokens, 4, 8, 4, false)
            .unwrap();
        stream.sync();

        // Verify out_pre_rope_latent emitted non-zero boundary row (pos 3) and compressed KV
        // landed on contiguous page-1 slot 64 (leaving page-0 untouched!).
        let pre_rope = d_pre_rope.download::<bf16>(num_tokens * 512);
        let energy_t3: f32 = pre_rope[3 * 512..4 * 512].iter().map(|v| v.to_f32().powi(2)).sum();
        assert!(energy_t3 > 100.0, "owns_k pre_rope latent must be emitted");

        let cmp_bytes = d_cmp_cache.download::<u8>(2 * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
        assert!(
            cmp_bytes[..SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN].iter().all(|&b| b == 0),
            "page 0 of compressed cache must remain untouched"
        );
        let row64 = decode_528b_row_cpu(&cmp_bytes, 64, SWA_PAGE_TOKENS);
        assert!(row64.iter().map(|v| v * v).sum::<f32>() > 100.0);

        let topk = d_topk.download::<i32>(num_tokens * cfg.indexer_topk);
        // Causal visible compressed keys for pos 0,1,2,3 at cr=4: 0, 0, 0, 1!
        assert_eq!(&topk[0..4], &[-1, -1, -1, -1]);
        assert_eq!(&topk[4..8], &[-1, -1, -1, -1]);
        assert_eq!(&topk[8..12], &[-1, -1, -1, -1]);
        assert_eq!(&topk[12..16], &[0, -1, -1, -1]);

        let out_rot = d_out_rot.download::<bf16>(num_tokens * 32 * 512);
        assert!(out_rot.iter().all(|v| v.to_f32().is_finite()));

        // 3. Also verify `compress_kv_step_v4` / `sparse_mla_forward` methods dispatch via `&dyn AttentionKernels`.
        attn.compress_kv_step_v4(
            stream.0,
            &V4CompressorStepParams {
                kv_latent: d_kv_lat.ptr,
                gate_logits: d_gate.ptr,
                ape: DevicePtr::NULL,
                positions: d_pos.ptr,
                token_to_req: kernels.token_to_req_ptr(),
                state_slot_mapping: d_swa_slots.ptr,
                kv_slot_mapping: d_cmp_slots.ptr,
                state_ring: kernels.compressor_ring_ptr(),
                rms_norm_weight: d_rms.ptr,
                out_pre_rope_latent: d_pre_rope.ptr,
                compressed_kv_cache: d_cmp_cache.ptr,
                num_tokens,
                compress_ratio: 4,
                head_dim: 512,
                coff: 1,
                ring_capacity: 8,
                input_is_bf16: false,
                weight_is_bf16: false,
                page_tokens: SWA_PAGE_TOKENS,
                page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
            },
        )
        .unwrap();
        attn.sparse_indexer_topk_full(
            stream.0,
            &IndexerStepParams {
                index_q_fp8: d_idx_q_fp8.ptr,
                index_weights: d_idx_w_out.ptr,
                index_k_cache: d_idx_k_cache.ptr,
                out_topk_indices: d_topk.ptr,
                candidate_blocks: DevicePtr::NULL,
                cu_seqlens_q: d_cu.ptr,
                seq_lens: d_seq.ptr,
                block_tables: d_cmp_bt.ptr,
                slot_mapping: d_swa_slots.ptr,
                num_tokens,
                num_reqs: 1,
                is_causal: true,
                compress_ratio: 4,
                max_seq_len: 4,
                is_candidate_source: false,
                topk: cfg.indexer_topk,
                block_table_stride: cfg.block_table_stride,
                k_page_tokens: SWA_PAGE_TOKENS,
                k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
            },
        )
        .unwrap();
        let d_out_full = DevBuf::new(num_tokens * 32 * 512 * 2);
        attn.sparse_mla_forward(
            stream.0,
            &SparseMlaParams {
                q: d_q.ptr,
                swa_kv_cache: d_swa_cache.ptr,
                swa_indices: kernels.swa_indices_ptr(),
                swa_lens: kernels.swa_lens_ptr(),
                swa_stride: cfg.swa_width(),
                swa_page_tokens: SWA_PAGE_TOKENS,
                swa_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
                cmp_kv_cache: d_cmp_cache.ptr,
                cmp_indices: d_topk.ptr,
                cmp_block_table: d_cmp_bt.ptr,
                token_to_req: kernels.token_to_req_ptr(),
                cmp_stride: cfg.indexer_topk,
                cmp_bt_stride: cfg.block_table_stride,
                cmp_page_tokens: SWA_PAGE_TOKENS,
                cmp_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
                cmp_indices_are_global: false,
                attn_sink: d_sink.ptr,
                out_o: d_out_full.ptr,
                num_tokens,
                local_heads: 32,
                num_splits: 4,
                bmm1_scale: (512.0f32).powf(-0.5),
            },
        )
        .unwrap();
        stream.sync();
        let o_ref = d_out_o.download::<bf16>(num_tokens * 32 * 512);
        let o_full = d_out_full.download::<bf16>(num_tokens * 32 * 512);
        for i in 0..o_ref.len() {
            assert_eq!(o_ref[i].to_bits(), o_full[i].to_bits());
        }
    }

    #[test]
    fn prefill_64tok_32h_mla_indexer_and_inv_rope_parity() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            eprintln!("skipping prefill_64tok_32h_mla_indexer_and_inv_rope_parity (no CUDA device)");
            return;
        }
        let local_heads = 32usize;
        let num_tokens = 64usize; // >= 48 (32h TILE_K=32 MLA) and >= 64 (prefill dense/cand indexer)
        let mut cfg = test_workspace_cfg(local_heads, 2048);
        cfg.indexer_topk = 64;
        cfg.candidate_topk_blocks = 32;
        cfg.candidate_block_size = 8;
        let kernels = CudaAttentionKernels::new(cfg.clone()).unwrap();
        let stream = OwnedStream::new();

        // 1. Verify rope_and_quant_swa_kv (32h smem sincos) + inv_rope_batch8 (rows=64,
        //    group_major=true and false, in-place and out-of-place) round-trip parity.
        let q_orig: Vec<bf16> = (0..num_tokens * local_heads * 512)
            .map(|i| bf16::from_f32(det_val(i + 77_001)))
            .collect();
        let kv_orig: Vec<bf16> = (0..num_tokens * 512)
            .map(|i| bf16::from_f32(det_val(i + 88_001)))
            .collect();
        let pos_64: Vec<i64> = (100..(100 + num_tokens as i64)).collect();
        let slots_64: Vec<i64> = (0..num_tokens as i64).collect();

        let d_q_rt = DevBuf::new(q_orig.len() * 2);
        let d_kv_rt = DevBuf::new(kv_orig.len() * 2);
        let d_pos_64 = DevBuf::new(pos_64.len() * 8);
        let d_slots_64 = DevBuf::new(slots_64.len() * 8);
        let d_swa_cache = DevBuf::new(3 * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
        d_q_rt.upload(&q_orig);
        d_kv_rt.upload(&kv_orig);
        d_pos_64.upload(&pos_64);
        d_slots_64.upload(&slots_64);

        let rt_meta = StepAttnMetadata {
            num_tokens,
            num_reqs: 1,
            is_causal: true,
            cu_seqlens_q: DevicePtr::NULL,
            seq_lens: DevicePtr::NULL,
            block_tables: DevicePtr::NULL,
            slot_mapping: d_slots_64.ptr,
            candidate_blocks: DevicePtr::NULL,
        };
        kernels
            .rope_and_quant_swa_kv(stream.0, d_q_rt.ptr, d_kv_rt.ptr, d_pos_64.ptr, d_swa_cache.ptr, &rt_meta, 2)
            .unwrap();
        let d_o_gmaj = DevBuf::new(q_orig.len() * 2);
        kernels
            .inv_rope_with_ratio(stream.0, d_q_rt.ptr, d_pos_64.ptr, d_o_gmaj.ptr, num_tokens, 4, 8, 2, true)
            .unwrap();
        // Also verify in-place non-group-major inv_rope_batch8.
        kernels
            .inv_rope_with_ratio(stream.0, d_q_rt.ptr, d_pos_64.ptr, d_q_rt.ptr, num_tokens, 4, 8, 2, false)
            .unwrap();
        stream.sync();

        let got_inplace = d_q_rt.download::<bf16>(q_orig.len());
        let got_gmaj = d_o_gmaj.download::<bf16>(q_orig.len());
        let mut max_rt_err = 0.0f32;
        for t in 0..num_tokens {
            for g in 0..4usize {
                for h_in_g in 0..8usize {
                    let gh = g * 8 + h_in_g;
                    let base_flat = (t * local_heads + gh) * 512;
                    let base_gmaj = ((g * num_tokens + t) * 8 + h_in_g) * 512;
                    for d in 0..512 {
                        assert_eq!(got_inplace[base_flat + d].to_bits(), got_gmaj[base_gmaj + d].to_bits());
                        let e = (got_inplace[base_flat + d].to_f32() - q_orig[base_flat + d].to_f32()).abs();
                        if e > max_rt_err {
                            max_rt_err = e;
                        }
                    }
                }
            }
        }
        assert!(max_rt_err < 2e-2, "prefill 64-tok RoPE/inv_rope round-trip err {max_rt_err}");

        // 2. Verify sparse_mla_prefill_32h_kernel (TILE_K=32, 32h, 50KB smem) with V4 Flash
        //    cr=4 (page_tokens=16, permuted block table) vs FP32 CPU ref.
        let swa_rows = 160usize;
        let cmp_cr4_pages = 16usize;
        let cmp_cr4_page_tokens = 16usize;
        let cmp_cr4_rows = cmp_cr4_pages * cmp_cr4_page_tokens; // 256 rows across 16 pages of 16
        let d_cmp_cr4 = DevBuf::new(cmp_cr4_pages * cmp_cr4_page_tokens * SWA_KV_BYTES_PER_TOKEN);
        let d_swa_kv_in = DevBuf::new(swa_rows * 512 * 2);
        let swa_kv_in: Vec<bf16> = (0..swa_rows * 512)
            .map(|i| bf16::from_f32(det_val(i + 303_000)))
            .collect();
        d_swa_kv_in.upload(&swa_kv_in);
        let d_pos_swa = DevBuf::new(swa_rows * 8);
        let d_slots_swa = DevBuf::new(swa_rows * 8);
        let swa_pos_host: Vec<i64> = (0..swa_rows as i64).collect();
        d_pos_swa.upload(&swa_pos_host);
        d_slots_swa.upload(&swa_pos_host);
        let d_dummy_q = DevBuf::new(cmp_cr4_rows * local_heads * 512 * 2);
        kernels
            .rope_and_quant_swa_kv(
                stream.0,
                d_dummy_q.ptr,
                d_swa_kv_in.ptr,
                d_pos_swa.ptr,
                d_swa_cache.ptr,
                &StepAttnMetadata {
                    num_tokens: swa_rows,
                    num_reqs: 1,
                    is_causal: true,
                    cu_seqlens_q: DevicePtr::NULL,
                    seq_lens: DevicePtr::NULL,
                    block_tables: DevicePtr::NULL,
                    slot_mapping: d_slots_swa.ptr,
                    candidate_blocks: DevicePtr::NULL,
                },
                0,
            )
            .unwrap();

        // Populate cr=4 compressed KV cache with page_tokens=16 via V4 compressor save.
        let cmp_kv_f32: Vec<f32> = (0..cmp_cr4_rows * 512)
            .map(|i| det_val(i + 404_000))
            .collect();
        let d_cmp_f32 = DevBuf::new(cmp_kv_f32.len() * 4);
        d_cmp_f32.upload(&cmp_kv_f32);
        let d_cmp_pos = DevBuf::new(cmp_cr4_rows * 8);
        let cmp_pos_host: Vec<i64> = (0..cmp_cr4_rows as i64).collect();
        d_cmp_pos.upload(&cmp_pos_host);
        let d_cmp_t2r = DevBuf::new(cmp_cr4_rows * 4);
        let d_rms = DevBuf::new(512 * 4);
        d_rms.upload(&vec![1.0f32; 512]);
        let d_pre = DevBuf::new(cmp_cr4_rows * 512 * 2);
        kernels
            .compress_kv_step_v4(
                stream.0,
                &V4CompressorStepParams {
                    kv_latent: d_cmp_f32.ptr,
                    gate_logits: DevicePtr::NULL,
                    ape: DevicePtr::NULL,
                    positions: d_cmp_pos.ptr,
                    token_to_req: d_cmp_t2r.ptr,
                    state_slot_mapping: d_cmp_pos.ptr,
                    kv_slot_mapping: d_cmp_pos.ptr,
                    state_ring: DevicePtr::NULL,
                    rms_norm_weight: d_rms.ptr,
                    out_pre_rope_latent: d_pre.ptr,
                    compressed_kv_cache: d_cmp_cr4.ptr,
                    num_tokens: cmp_cr4_rows,
                    compress_ratio: 1,
                    head_dim: 512,
                    coff: 1,
                    ring_capacity: 8,
                    input_is_bf16: false,
                    weight_is_bf16: false,
                    page_tokens: cmp_cr4_page_tokens,
                    page_stride_bytes: cmp_cr4_page_tokens * SWA_KV_BYTES_PER_TOKEN,
                },
            )
            .unwrap();

        // Non-trivial permuted block table for cr=4 pages: logical p -> physical (15 - p).
        let bt_perm: Vec<i32> = (0..cmp_cr4_pages as i32).rev().collect();
        let d_bt_perm = DevBuf::new(bt_perm.len() * 4);
        d_bt_perm.upload(&bt_perm);
        let d_t2r_64 = DevBuf::new(num_tokens * 4);
        let sink_host: Vec<f32> = (0..local_heads).map(|h| -1.2 + 0.08 * h as f32).collect();
        let d_sink = DevBuf::new(sink_host.len() * 4);
        d_sink.upload(&sink_host);

        let swa_w = 128usize;
        let cmp_w = 96usize;
        let mut swa_lens = vec![0i32; num_tokens];
        let mut swa_idx = vec![-1i32; num_tokens * swa_w];
        let mut cmp_idx = vec![-1i32; num_tokens * cmp_w];
        for t in 0..num_tokens {
            // Mix lengths across TILE_K=32 boundaries (including 0, 17, 32, 65, 128).
            let sl = match t {
                0 => 0,
                1 => 17,
                2 => 32,
                3 => 65,
                _ => (35 + (t * 3) % 94).min(128),
            };
            swa_lens[t] = sl as i32;
            for j in 0..sl {
                swa_idx[t * swa_w + j] = ((j * 3 + t) % swa_rows) as i32;
            }
            let cl = if t == 5 { 0 } else { (19 + (t * 5) % 78).min(cmp_w) };
            for j in 0..cl {
                cmp_idx[t * cmp_w + j] = ((j * 2 + t) % cmp_cr4_rows) as i32;
            }
        }
        let d_q = DevBuf::new(q_orig.len() * 2);
        d_q.upload(&q_orig);
        let d_swa_lens = DevBuf::new(swa_lens.len() * 4);
        let d_swa_idx = DevBuf::new(swa_idx.len() * 4);
        let d_cmp_idx = DevBuf::new(cmp_idx.len() * 4);
        d_swa_lens.upload(&swa_lens);
        d_swa_idx.upload(&swa_idx);
        d_cmp_idx.upload(&cmp_idx);
        let d_out_a = DevBuf::new(q_orig.len() * 2);
        let d_out_b = DevBuf::new(q_orig.len() * 2);

        let scale = (512.0f32).powf(-0.5);
        let mla_p = |out: DevicePtr| SparseMlaParams {
            q: d_q.ptr,
            swa_kv_cache: d_swa_cache.ptr,
            swa_indices: d_swa_idx.ptr,
            swa_lens: d_swa_lens.ptr,
            swa_stride: swa_w,
            swa_page_tokens: SWA_PAGE_TOKENS,
            swa_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
            cmp_kv_cache: d_cmp_cr4.ptr,
            cmp_indices: d_cmp_idx.ptr,
            cmp_block_table: d_bt_perm.ptr,
            token_to_req: d_t2r_64.ptr,
            cmp_stride: cmp_w,
            cmp_bt_stride: cmp_cr4_pages,
            cmp_page_tokens: cmp_cr4_page_tokens,
            cmp_page_stride_bytes: cmp_cr4_page_tokens * SWA_KV_BYTES_PER_TOKEN,
            cmp_indices_are_global: false,
            attn_sink: d_sink.ptr,
            out_o: out,
            num_tokens,
            local_heads,
            num_splits: 1,
            bmm1_scale: scale,
        };
        kernels.sparse_mla_forward(stream.0, &mla_p(d_out_a.ptr)).unwrap();
        kernels.sparse_mla_forward(stream.0, &mla_p(d_out_b.ptr)).unwrap();
        stream.sync();

        let out_a = d_out_a.download::<bf16>(q_orig.len());
        let out_b = d_out_b.download::<bf16>(q_orig.len());
        for i in 0..out_a.len() {
            assert_eq!(out_a[i].to_bits(), out_b[i].to_bits(), "32h prefill MLA non-deterministic at {i}");
        }

        let swa_bytes = d_swa_cache.download::<u8>(3 * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
        let cmp_bytes = d_cmp_cr4.download::<u8>(cmp_cr4_pages * cmp_cr4_page_tokens * SWA_KV_BYTES_PER_TOKEN);
        let mut max_mla_err = 0.0f32;
        for &t in &[0usize, 1, 2, 3, 5, 31, 63] {
            let mut keys: Vec<[f32; 512]> = Vec::new();
            for j in 0..swa_lens[t] as usize {
                let s = swa_idx[t * swa_w + j];
                if s >= 0 {
                    keys.push(decode_528b_row_cpu(&swa_bytes, s as usize, SWA_PAGE_TOKENS));
                }
            }
            for j in 0..cmp_w {
                let idx = cmp_idx[t * cmp_w + j];
                if idx >= 0 {
                    let pg = (idx as usize) / cmp_cr4_page_tokens;
                    let rw = (idx as usize) % cmp_cr4_page_tokens;
                    let phys_slot = (bt_perm[pg] as usize) * cmp_cr4_page_tokens + rw;
                    keys.push(decode_528b_row_cpu(&cmp_bytes, phys_slot, cmp_cr4_page_tokens));
                }
            }
            for h in 0..local_heads {
                let qbase = (t * local_heads + h) * 512;
                let mut logits = Vec::with_capacity(keys.len());
                let mut m = sink_host[h];
                for k in &keys {
                    let mut dot = 0.0f32;
                    for d in 0..512 {
                        dot += q_orig[qbase + d].to_f32() * k[d];
                    }
                    let s = dot * scale;
                    logits.push(s);
                    if s > m {
                        m = s;
                    }
                }
                let mut denom = (sink_host[h] - m).exp();
                let mut acc = [0.0f32; 512];
                for (ki, &lg) in logits.iter().enumerate() {
                    let w = (lg - m).exp();
                    denom += w;
                    for d in 0..512 {
                        acc[d] += w * keys[ki][d];
                    }
                }
                let inv_d = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                for d in 0..512 {
                    let e = (out_a[qbase + d].to_f32() - acc[d] * inv_d).abs();
                    if e > max_mla_err {
                        max_mla_err = e;
                    }
                }
            }
        }
        assert!(max_mla_err < 2e-2, "32h TILE_K=32 prefill MLA max err {max_mla_err}");

        // 3. Verify prefill dense (64-key/CTA, causal skip) + L20 candidates + L>20 candidates
        //    (blocks_per_warp=32, single-page fast path) at num_tokens=64 against FP32 CPU ref.
        let total_k = 320usize; // > topk=64 and spans 5 pages of 64 (and 10 pages of 32)
        let k_pages = 5usize;
        let d_k_cache = DevBuf::new(k_pages * SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW);
        let k_pre: Vec<f32> = (0..total_k * 128).map(|i| det_val(i + 505_000)).collect();
        let d_k_pre = DevBuf::new(k_pre.len() * 4);
        d_k_pre.upload(&k_pre);
        let d_knorm = DevBuf::new(128 * 4);
        d_knorm.upload(&vec![1.0f32; 128]);
        let k_pos: Vec<i64> = (0..total_k as i64).collect();
        let d_k_pos = DevBuf::new(total_k * 8);
        d_k_pos.upload(&k_pos);
        kernels
            .indexer_k_norm_rope_store(
                stream.0,
                d_k_pre.ptr,
                d_knorm.ptr,
                d_k_pos.ptr,
                d_k_pos.ptr,
                d_k_cache.ptr,
                total_k,
                1,
                false,
                false,
                SWA_PAGE_TOKENS,
                SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
            )
            .unwrap();

        let q_raw: Vec<bf16> = (0..num_tokens * 32 * 128)
            .map(|i| bf16::from_f32(det_val(i + 606_000)))
            .collect();
        let w_raw: Vec<f32> = (0..num_tokens * 32)
            .map(|i| 0.5 + 0.4 * det_val(i + 707_000).abs())
            .collect();
        let q_pos: Vec<i64> = ((total_k - num_tokens) as i64..total_k as i64).collect();
        let d_q_raw = DevBuf::new(q_raw.len() * 2);
        let d_w_raw = DevBuf::new(w_raw.len() * 4);
        let d_q_pos = DevBuf::new(q_pos.len() * 8);
        let d_q_fp8 = DevBuf::new(num_tokens * 32 * 128);
        let d_w_out = DevBuf::new(num_tokens * 32 * 4);
        d_q_raw.upload(&q_raw);
        d_w_raw.upload(&w_raw);
        d_q_pos.upload(&q_pos);
        kernels
            .indexer_q_rope_quant(
                stream.0,
                d_q_raw.ptr,
                d_w_raw.ptr,
                d_q_pos.ptr,
                d_q_fp8.ptr,
                d_w_out.ptr,
                num_tokens,
                1,
                false,
            )
            .unwrap();

        let d_cu = DevBuf::new(8);
        let d_seq = DevBuf::new(4);
        let d_bt = DevBuf::new(cfg.block_table_stride * 4);
        d_cu.upload(&[0i32, num_tokens as i32]);
        d_seq.upload(&[total_k as i32]);
        let mut bt = vec![0i32; cfg.block_table_stride];
        for p in 0..k_pages {
            bt[p] = p as i32;
        }
        d_bt.upload(&bt);
        let d_topk_l20 = DevBuf::new(num_tokens * cfg.indexer_topk * 4);
        let d_cands = DevBuf::new(num_tokens * cfg.candidate_topk_blocks * 4);
        let d_topk_l24 = DevBuf::new(num_tokens * cfg.indexer_topk * 4);

        kernels
            .sparse_indexer_topk_full(
                stream.0,
                &IndexerStepParams {
                    index_q_fp8: d_q_fp8.ptr,
                    index_weights: d_w_out.ptr,
                    index_k_cache: d_k_cache.ptr,
                    out_topk_indices: d_topk_l20.ptr,
                    candidate_blocks: d_cands.ptr,
                    cu_seqlens_q: d_cu.ptr,
                    seq_lens: d_seq.ptr,
                    block_tables: d_bt.ptr,
                    slot_mapping: d_q_pos.ptr,
                    num_tokens,
                    num_reqs: 1,
                    is_causal: true,
                    compress_ratio: 1,
                    max_seq_len: total_k,
                    is_candidate_source: true,
                    topk: cfg.indexer_topk,
                    block_table_stride: cfg.block_table_stride,
                    k_page_tokens: SWA_PAGE_TOKENS,
                    k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
                },
            )
            .unwrap();
        kernels
            .sparse_indexer_topk_full(
                stream.0,
                &IndexerStepParams {
                    index_q_fp8: d_q_fp8.ptr,
                    index_weights: d_w_out.ptr,
                    index_k_cache: d_k_cache.ptr,
                    out_topk_indices: d_topk_l24.ptr,
                    candidate_blocks: d_cands.ptr,
                    cu_seqlens_q: d_cu.ptr,
                    seq_lens: d_seq.ptr,
                    block_tables: d_bt.ptr,
                    slot_mapping: d_q_pos.ptr,
                    num_tokens,
                    num_reqs: 1,
                    is_causal: true,
                    compress_ratio: 1,
                    max_seq_len: total_k,
                    is_candidate_source: false,
                    topk: cfg.indexer_topk,
                    block_table_stride: cfg.block_table_stride,
                    k_page_tokens: SWA_PAGE_TOKENS,
                    k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
                },
            )
            .unwrap();
        stream.sync();

        let q_fp8 = d_q_fp8.download::<u8>(num_tokens * 32 * 128);
        let w_out = d_w_out.download::<f32>(num_tokens * 32);
        let k_bytes = d_k_cache.download::<u8>(k_pages * SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW);
        let gpu_l20 = d_topk_l20.download::<i32>(num_tokens * cfg.indexer_topk);
        let gpu_cands = d_cands.download::<i32>(num_tokens * cfg.candidate_topk_blocks);
        let gpu_l24 = d_topk_l24.download::<i32>(num_tokens * cfg.indexer_topk);

        let score_tok = |t: usize, vis: usize| -> Vec<f32> {
            let mut out = vec![f32::NEG_INFINITY; vis];
            for s in 0..vis {
                let pg = s / SWA_PAGE_TOKENS;
                let rw = s % SWA_PAGE_TOKENS;
                let pb = pg * SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW;
                let sc_off = pb + SWA_PAGE_TOKENS * 128 + rw * 4;
                let k_scale = f32::from_le_bytes(k_bytes[sc_off..sc_off + 4].try_into().unwrap());
                let mut acc = 0.0f32;
                for h in 0..32usize {
                    let mut dot = 0.0f32;
                    for d in 0..128usize {
                        let qv = fp8_e4m3_to_f32_cpu(q_fp8[(t * 32 + h) * 128 + d]);
                        let kv = fp8_e4m3_to_f32_cpu(k_bytes[pb + rw * 128 + d]);
                        dot += qv * kv;
                    }
                    acc += w_out[t * 32 + h] * (dot * k_scale).max(0.0);
                }
                out[s] = acc;
            }
            out
        };

        for &t in &[0usize, 15, 32, 63] {
            let vis = total_k - num_tokens + 1 + t;
            let scores = score_tok(t, vis);
            let mut order: Vec<usize> = (0..vis).collect();
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            let ref_l20: BTreeSet<i32> = order[..cfg.indexer_topk].iter().map(|&i| i as i32).collect();
            let got_l20: BTreeSet<i32> = gpu_l20[t * cfg.indexer_topk..(t + 1) * cfg.indexer_topk]
                .iter()
                .copied()
                .collect();
            assert_eq!(got_l20, ref_l20, "prefill 64-tok L20 top-k mismatch at token {t}");

            let n_blks = (vis + 7) / 8;
            let mut blk_scores = vec![f32::NEG_INFINITY; n_blks];
            for s in 0..vis {
                let b = s / 8;
                if scores[s] > blk_scores[b] {
                    blk_scores[b] = scores[s];
                }
            }
            let mut border: Vec<usize> = (0..n_blks).collect();
            border.sort_by(|&a, &b| blk_scores[b].total_cmp(&blk_scores[a]).then(a.cmp(&b)));
            let ref_cands: BTreeSet<i32> = border[..cfg.candidate_topk_blocks]
                .iter()
                .map(|&b| b as i32)
                .collect();
            let got_cands: BTreeSet<i32> = gpu_cands
                [t * cfg.candidate_topk_blocks..(t + 1) * cfg.candidate_topk_blocks]
                .iter()
                .copied()
                .collect();
            assert_eq!(got_cands, ref_cands, "prefill 64-tok L20 candidate blocks mismatch at token {t}");

            let mut allowed = Vec::new();
            for &b in &got_cands {
                let bu = b as usize;
                for s in (bu * 8)..((bu + 1) * 8).min(vis) {
                    allowed.push(s);
                }
            }
            allowed.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            let ref_l24: BTreeSet<i32> = allowed[..cfg.indexer_topk].iter().map(|&i| i as i32).collect();
            let got_l24: BTreeSet<i32> = gpu_l24[t * cfg.indexer_topk..(t + 1) * cfg.indexer_topk]
                .iter()
                .copied()
                .collect();
            assert_eq!(got_l24, ref_l24, "prefill 64-tok L24 candidate top-k mismatch at token {t}");
        }
    }

    #[test]
    fn indexer_l20_cuda_graph_padded_tokens_zero_num_blocks_regression() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            eprintln!(
                "skipping indexer_l20_cuda_graph_padded_tokens_zero_num_blocks_regression (no CUDA device)"
            );
            return;
        }
        let mut cfg = test_workspace_cfg(32, 1024);
        cfg.indexer_topk = 32;
        cfg.candidate_topk_blocks = 16;
        cfg.candidate_block_size = 8;
        let kernels = CudaAttentionKernels::new(cfg.clone()).unwrap();
        let stream = OwnedStream::new();

        let total_k = 192usize;
        let k_pages = 3usize;
        let d_k_cache = DevBuf::new(k_pages * SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW);
        let k_pre: Vec<f32> = (0..total_k * 128).map(|i| det_val(i + 909_000)).collect();
        let d_k_pre = DevBuf::new(k_pre.len() * 4);
        d_k_pre.upload(&k_pre);
        let d_knorm = DevBuf::new(128 * 4);
        d_knorm.upload(&vec![1.0f32; 128]);
        let k_pos: Vec<i64> = (0..total_k as i64).collect();
        let d_k_pos = DevBuf::new(total_k * 8);
        d_k_pos.upload(&k_pos);
        kernels
            .indexer_k_norm_rope_store(
                stream.0,
                d_k_pre.ptr,
                d_knorm.ptr,
                d_k_pos.ptr,
                d_k_pos.ptr,
                d_k_cache.ptr,
                total_k,
                1,
                false,
                false,
                SWA_PAGE_TOKENS,
                SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
            )
            .unwrap();

        let padded_tokens = 8usize;
        let q_raw: Vec<bf16> = (0..padded_tokens * 32 * 128)
            .map(|i| bf16::from_f32(det_val(i + 919_000)))
            .collect();
        let w_raw: Vec<f32> = vec![1.0f32; padded_tokens * 32];
        let q_pos: Vec<i64> = (180..180 + padded_tokens as i64).collect();
        let d_q_raw = DevBuf::new(q_raw.len() * 2);
        let d_w_raw = DevBuf::new(w_raw.len() * 4);
        let d_q_pos = DevBuf::new(q_pos.len() * 8);
        let d_q_fp8 = DevBuf::new(padded_tokens * 32 * 128);
        let d_w_out = DevBuf::new(padded_tokens * 32 * 4);
        d_q_raw.upload(&q_raw);
        d_w_raw.upload(&w_raw);
        d_q_pos.upload(&q_pos);
        kernels
            .indexer_q_rope_quant(
                stream.0,
                d_q_raw.ptr,
                d_w_raw.ptr,
                d_q_pos.ptr,
                d_q_fp8.ptr,
                d_w_out.ptr,
                padded_tokens,
                1,
                false,
            )
            .unwrap();

        let d_cu = DevBuf::new(8);
        let d_seq = DevBuf::new(4);
        let d_bt = DevBuf::new(cfg.block_table_stride * 4);
        let d_slots = DevBuf::new(padded_tokens * 8);
        let d_topk = DevBuf::new(padded_tokens * cfg.indexer_topk * 4);
        let d_cands = DevBuf::new(padded_tokens * cfg.candidate_topk_blocks * 4);
        let mut bt = vec![0i32; cfg.block_table_stride];
        for p in 0..k_pages {
            bt[p] = p as i32;
        }
        d_bt.upload(&bt);
        d_seq.upload(&[total_k as i32]);

        // Step 1: Prime scratch `num_blocks_dev` and `block_scores` with 8 active tokens!
        d_cu.upload(&[0i32, padded_tokens as i32]);
        d_slots.upload(&q_pos);
        kernels
            .sparse_indexer_topk_full(
                stream.0,
                &IndexerStepParams {
                    index_q_fp8: d_q_fp8.ptr,
                    index_weights: d_w_out.ptr,
                    index_k_cache: d_k_cache.ptr,
                    out_topk_indices: d_topk.ptr,
                    candidate_blocks: d_cands.ptr,
                    cu_seqlens_q: d_cu.ptr,
                    seq_lens: d_seq.ptr,
                    block_tables: d_bt.ptr,
                    slot_mapping: d_slots.ptr,
                    num_tokens: padded_tokens,
                    num_reqs: 1,
                    is_causal: true,
                    compress_ratio: 1,
                    max_seq_len: total_k,
                    is_candidate_source: true,
                    topk: cfg.indexer_topk,
                    block_table_stride: cfg.block_table_stride,
                    k_page_tokens: SWA_PAGE_TOKENS,
                    k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
                },
            )
            .unwrap();

        // Step 2: Replay padded CUDA-graph shape (`num_tokens=8`, active `cu_seqlens_q=[0,3]`,
        //         and token 2 also masked by `slot_mapping[2] = -1`). Padded rows MUST emit -1!
        d_cu.upload(&[0i32, 3]);
        d_slots.upload(&[180i64, 181, -1, -1, -1, -1, -1, -1]);
        kernels
            .sparse_indexer_topk_full(
                stream.0,
                &IndexerStepParams {
                    index_q_fp8: d_q_fp8.ptr,
                    index_weights: d_w_out.ptr,
                    index_k_cache: d_k_cache.ptr,
                    out_topk_indices: d_topk.ptr,
                    candidate_blocks: d_cands.ptr,
                    cu_seqlens_q: d_cu.ptr,
                    seq_lens: d_seq.ptr,
                    block_tables: d_bt.ptr,
                    slot_mapping: d_slots.ptr,
                    num_tokens: padded_tokens,
                    num_reqs: 1,
                    is_causal: true,
                    compress_ratio: 1,
                    max_seq_len: total_k,
                    is_candidate_source: true,
                    topk: cfg.indexer_topk,
                    block_table_stride: cfg.block_table_stride,
                    k_page_tokens: SWA_PAGE_TOKENS,
                    k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
                },
            )
            .unwrap();
        stream.sync();

        let topk_out = d_topk.download::<i32>(padded_tokens * cfg.indexer_topk);
        let cands_out = d_cands.download::<i32>(padded_tokens * cfg.candidate_topk_blocks);

        // Tokens 0 and 1 are active -> all top-k and candidate blocks must be valid (>= 0).
        for t in 0..2usize {
            assert!(
                topk_out[t * cfg.indexer_topk..(t + 1) * cfg.indexer_topk]
                    .iter()
                    .all(|&v| v >= 0),
                "active token {t} topk had invalid entry"
            );
            assert!(
                cands_out[t * cfg.candidate_topk_blocks..(t + 1) * cfg.candidate_topk_blocks]
                    .iter()
                    .all(|&v| v >= 0),
                "active token {t} candidate_blocks had invalid entry"
            );
        }
        // Token 2 (slot_mapping = -1) and tokens 3..8 (t >= cu_seqlens_q[1]) MUST be all -1!
        for t in 2..padded_tokens {
            assert!(
                topk_out[t * cfg.indexer_topk..(t + 1) * cfg.indexer_topk]
                    .iter()
                    .all(|&v| v == -1),
                "padded token {t} leaked non-(-1) topk entries"
            );
            assert!(
                cands_out[t * cfg.candidate_topk_blocks..(t + 1) * cfg.candidate_topk_blocks]
                    .iter()
                    .all(|&v| v == -1),
                "padded token {t} leaked stale candidate_blocks entries"
            );
        }
    }

    #[test]
    fn sparse_mla_fused_inv_rope_all_paths_parity() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            eprintln!("skipping sparse_mla_fused_inv_rope_all_paths_parity (no CUDA device)");
            return;
        }
        let stream = OwnedStream::new();
        let local_heads = 32usize;
        let local_groups = 4usize;
        let heads_per_group = 8usize;
        let max_tokens = 64usize;
        let swa_kv_len = 80usize;
        let cmp_kv_len = 64usize;
        let swa_pages = (swa_kv_len + SWA_PAGE_TOKENS - 1) / SWA_PAGE_TOKENS;
        let cmp_pages = (cmp_kv_len + SWA_PAGE_TOKENS - 1) / SWA_PAGE_TOKENS;

        let mut cfg = test_workspace_cfg(local_heads, 512);
        cfg.max_tokens = max_tokens;
        let kernels = CudaAttentionKernels::new(cfg.clone()).unwrap();

        // Populate realistic paged 528 B/tok SWA and compressed KV caches via `rope_and_quant_swa_kv`.
        let d_swa_cache = DevBuf::new(swa_pages * cfg.kv_page_stride_bytes);
        let d_cmp_cache = DevBuf::new(cmp_pages * cfg.kv_page_stride_bytes);
        let init_q = DevBuf::new(swa_kv_len * local_heads * 512 * 2);
        let init_kv = DevBuf::new(swa_kv_len * 512 * 2);
        let init_pos = DevBuf::new(swa_kv_len * 8);
        let init_slots = DevBuf::new(swa_kv_len * 8);

        let kv_host: Vec<bf16> = (0..swa_kv_len * 512)
            .map(|i| bf16::from_f32((((i * 37 + (i >> 4)) % 89) as f32 - 44.0) * 0.03125))
            .collect();
        let pos_host: Vec<i64> = (0..swa_kv_len).map(|i| (i * 17 + 5) as i64).collect();
        let slots_host: Vec<i64> = (0..swa_kv_len).map(|i| i as i64).collect();
        init_kv.upload(&kv_host);
        init_pos.upload(&pos_host);
        init_slots.upload(&slots_host);
        let init_meta = StepAttnMetadata {
            num_tokens: swa_kv_len,
            num_reqs: 1,
            is_causal: true,
            cu_seqlens_q: DevicePtr::NULL,
            seq_lens: DevicePtr::NULL,
            block_tables: DevicePtr::NULL,
            slot_mapping: init_slots.ptr,
            candidate_blocks: DevicePtr::NULL,
        };
        kernels
            .rope_and_quant_swa_kv(
                stream.0,
                init_q.ptr,
                init_kv.ptr,
                init_pos.ptr,
                d_swa_cache.ptr,
                &init_meta,
                0,
            )
            .unwrap();
        let cmp_meta = StepAttnMetadata {
            num_tokens: cmp_kv_len,
            ..init_meta.clone()
        };
        kernels
            .rope_and_quant_swa_kv(
                stream.0,
                init_q.ptr,
                init_kv.ptr,
                init_pos.ptr,
                d_cmp_cache.ptr,
                &cmp_meta,
                2,
            )
            .unwrap();
        stream.sync();

        let sink_host: Vec<f32> = (0..local_heads)
            .map(|h| -1.25 + (h as f32) * 0.07)
            .collect();
        let d_sink = DevBuf::new(local_heads * 4);
        d_sink.upload(&sink_host);

        // Test all 3 kernel paths:
        // 1) Multi-split merge (`num_tokens=6, num_splits=4`) -> `sparse_mla_merge_kernel<true>`
        // 2) 1-split part (`num_tokens=6, num_splits=1`)      -> `sparse_mla_part_kernel<true>`
        // 3) 1-split 32h prefill (`num_tokens=64, num_splits=1`) -> `sparse_mla_prefill_32h_kernel<true>`
        let cases = [
            ("merge_4split_cr0_rowmajor", 6usize, 4usize, 0usize, false),
            ("merge_4split_cr2_groupmajor", 6usize, 4usize, 2usize, true),
            ("part32h_4split_t24_cr0_rowmajor", 24usize, 4usize, 0usize, false),
            ("part32h_4split_t24_cr2_groupmajor", 24usize, 4usize, 2usize, true),
            ("part32h_2split_t48_cr2_groupmajor", 48usize, 2usize, 2usize, true),
            ("part_1split_cr0_rowmajor", 6usize, 1usize, 0usize, false),
            ("part_1split_cr2_groupmajor", 6usize, 1usize, 2usize, true),
            ("prefill_32h_cr0_rowmajor", 64usize, 1usize, 0usize, false),
            ("prefill_32h_cr2_groupmajor", 64usize, 1usize, 2usize, true),
        ];

        for (label, num_tokens, num_splits, compress_ratio, group_major) in cases {
            let q_host: Vec<bf16> = (0..num_tokens * local_heads * 512)
                .map(|i| bf16::from_f32((((i * 29 + (i >> 5)) % 73) as f32 - 36.0) * 0.03125))
                .collect();
            let q_pos: Vec<i64> = (0..num_tokens)
                .map(|t| 1200 + (t as i64) * 37)
                .collect();
            let swa_stride = swa_kv_len;
            let mut swa_indices = vec![-1i32; num_tokens * swa_stride];
            let mut swa_lens = vec![0i32; num_tokens];
            let cmp_stride = cmp_kv_len;
            let mut cmp_indices = vec![-1i32; num_tokens * cmp_stride];
            for t in 0..num_tokens {
                let len = 32 + (t % 40);
                swa_lens[t] = len as i32;
                for j in 0..len {
                    swa_indices[t * swa_stride + j] = j as i32;
                }
                for j in 0..cmp_stride {
                    cmp_indices[t * cmp_stride + j] = if j < 40 + (t % 20) { j as i32 } else { -1 };
                }
            }

            let d_q = DevBuf::new(q_host.len() * 2);
            let d_pos = DevBuf::new(q_pos.len() * 8);
            let d_swa_idx = DevBuf::new(swa_indices.len() * 4);
            let d_swa_len = DevBuf::new(swa_lens.len() * 4);
            let d_cmp_idx = DevBuf::new(cmp_indices.len() * 4);
            let d_o_tmp = DevBuf::new(num_tokens * local_heads * 512 * 2);
            let d_o_ref = DevBuf::new(num_tokens * local_heads * 512 * 2);
            let d_o_fused = DevBuf::new(num_tokens * local_heads * 512 * 2);
            d_q.upload(&q_host);
            d_pos.upload(&q_pos);
            d_swa_idx.upload(&swa_indices);
            d_swa_len.upload(&swa_lens);
            d_cmp_idx.upload(&cmp_indices);

            let params = SparseMlaParams {
                q: d_q.ptr,
                swa_kv_cache: d_swa_cache.ptr,
                swa_indices: d_swa_idx.ptr,
                swa_lens: d_swa_len.ptr,
                swa_stride,
                swa_page_tokens: SWA_PAGE_TOKENS,
                swa_page_stride_bytes: cfg.kv_page_stride_bytes,
                cmp_kv_cache: d_cmp_cache.ptr,
                cmp_indices: d_cmp_idx.ptr,
                cmp_block_table: DevicePtr::NULL,
                token_to_req: DevicePtr::NULL,
                cmp_stride,
                cmp_bt_stride: 0,
                cmp_page_tokens: SWA_PAGE_TOKENS,
                cmp_page_stride_bytes: cfg.kv_page_stride_bytes,
                cmp_indices_are_global: true,
                attn_sink: d_sink.ptr,
                out_o: d_o_tmp.ptr,
                num_tokens,
                local_heads,
                num_splits,
                bmm1_scale: (512.0f32).powf(-0.5),
            };

            // Unfused 2-kernel reference: `sparse_mla_forward` -> `inv_rope_with_ratio`.
            kernels.sparse_mla_forward(stream.0, &params).unwrap();
            kernels
                .inv_rope_with_ratio(
                    stream.0,
                    d_o_tmp.ptr,
                    d_pos.ptr,
                    d_o_ref.ptr,
                    num_tokens,
                    local_groups,
                    heads_per_group,
                    compress_ratio,
                    group_major,
                )
                .unwrap();

            // Fused 1-path kernel: `sparse_mla_forward_with_inv_rope`.
            kernels
                .sparse_mla_forward_with_inv_rope(
                    stream.0,
                    &params,
                    d_o_fused.ptr,
                    d_pos.ptr,
                    local_groups,
                    heads_per_group,
                    compress_ratio,
                    group_major,
                )
                .unwrap();
            stream.sync();

            let ref_out = d_o_ref.download::<bf16>(num_tokens * local_heads * 512);
            let fused_out = d_o_fused.download::<bf16>(num_tokens * local_heads * 512);

            let mut max_nope_bit_diff = 0u16;
            let mut max_rope_abs_diff = 0.0f32;
            let mut max_rope_ulp = 0i32;
            for idx in 0..ref_out.len() {
                let d = idx % 512;
                let r_bits = ref_out[idx].to_bits();
                let f_bits = fused_out[idx].to_bits();
                if d < 448 {
                    let bdiff = r_bits.abs_diff(f_bits);
                    if bdiff > max_nope_bit_diff {
                        max_nope_bit_diff = bdiff;
                    }
                    assert_eq!(
                        r_bits, f_bits,
                        "{label}: NoPE dim {d} idx {idx} must be 0-bit-exact (ref={r_bits:#x} fused={f_bits:#x})"
                    );
                } else {
                    let rv = ref_out[idx].to_f32();
                    let fv = fused_out[idx].to_f32();
                    let adiff = (rv - fv).abs();
                    if adiff > max_rope_abs_diff {
                        max_rope_abs_diff = adiff;
                    }
                    // Signed magnitude BF16 ULP check away from zero-crossings (where pre-rotation
                    // BF16 rounding cancels and jumps exponents despite tiny `abs_diff <= 2e-3`).
                    if rv.abs() >= 0.25 && (r_bits ^ f_bits) & 0x8000 == 0 {
                        let ulp = (r_bits as i32 - f_bits as i32).abs();
                        if ulp > max_rope_ulp {
                            max_rope_ulp = ulp;
                        }
                    }
                    assert!(
                        adiff <= 0.015 * rv.abs().max(1.0),
                        "{label}: RoPE dim {d} idx {idx} ref={rv} fused={fv} diff={adiff}"
                    );
                }
            }
            assert_eq!(max_nope_bit_diff, 0, "{label}: expected 0 NoPE bit diff");
            assert!(
                max_rope_abs_diff < 5e-3 && max_rope_ulp <= 2,
                "{label}: RoPE drift too large: max_abs={max_rope_abs_diff} max_ulp={max_rope_ulp}"
            );

            // For multi-split paths (including `part_32h` at T=24 sp=4 & T=48 sp=2), also verify
            // exact parity (`< 5e-3`) against the 1-split reference kernel!
            if num_splits > 1 {
                let d_o_sp1 = DevBuf::new(num_tokens * local_heads * 512 * 2);
                let sp1_params = SparseMlaParams {
                    num_splits: 1,
                    out_o: d_o_sp1.ptr,
                    ..params
                };
                kernels
                    .sparse_mla_forward_with_inv_rope(
                        stream.0,
                        &sp1_params,
                        d_o_sp1.ptr,
                        d_pos.ptr,
                        local_groups,
                        heads_per_group,
                        compress_ratio,
                        group_major,
                    )
                    .unwrap();
                stream.sync();
                let sp1_out = d_o_sp1.download::<bf16>(num_tokens * local_heads * 512);
                let mut max_sp_diff = 0.0f32;
                for idx in 0..sp1_out.len() {
                    let d = (sp1_out[idx].to_f32() - fused_out[idx].to_f32()).abs();
                    if d > max_sp_diff {
                        max_sp_diff = d;
                    }
                }
                assert!(
                    max_sp_diff < 5e-3,
                    "{label}: multi-split vs 1-split max_diff={max_sp_diff} >= 5e-3"
                );
            }
        }

        // Also verify `AttentionKernels::sparse_mla_decode_with_inv_rope` trait end-to-end!
        {
            let num_tokens = 6usize;
            let q_host: Vec<bf16> = (0..num_tokens * local_heads * 512)
                .map(|i| bf16::from_f32((((i * 19 + 7) % 53) as f32 - 26.0) * 0.03125))
                .collect();
            let q_pos: Vec<i64> = (0..num_tokens).map(|t| (64 + t) as i64).collect();
            let cu_q = [0i32, num_tokens as i32];
            let seq_lens = [(64 + num_tokens) as i32];
            let bt = [0i32, 1];
            let slots: Vec<i64> = (0..num_tokens).map(|t| (64 + t) as i64).collect();

            let d_q = DevBuf::new(q_host.len() * 2);
            let d_pos = DevBuf::new(q_pos.len() * 8);
            let d_cu = DevBuf::new(cu_q.len() * 4);
            let d_seq = DevBuf::new(seq_lens.len() * 4);
            let d_bt = DevBuf::new(cfg.block_table_stride * 4);
            let d_slots = DevBuf::new(slots.len() * 8);
            let d_o_tmp = DevBuf::new(num_tokens * local_heads * 512 * 2);
            let d_o_ref = DevBuf::new(num_tokens * local_heads * 512 * 2);
            let d_o_fused = DevBuf::new(num_tokens * local_heads * 512 * 2);
            d_q.upload(&q_host);
            d_pos.upload(&q_pos);
            d_cu.upload(&cu_q);
            d_seq.upload(&seq_lens);
            d_bt.upload(&bt);
            d_slots.upload(&slots);

            let meta = StepAttnMetadata {
                num_tokens,
                num_reqs: 1,
                is_causal: true,
                cu_seqlens_q: d_cu.ptr,
                seq_lens: d_seq.ptr,
                block_tables: d_bt.ptr,
                slot_mapping: d_slots.ptr,
                candidate_blocks: DevicePtr::NULL,
            };
            kernels.build_batched_swa_metadata(stream.0, &meta).unwrap();
            kernels
                .sparse_mla_decode(
                    stream.0,
                    d_q.ptr,
                    d_swa_cache.ptr,
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                    d_sink.ptr,
                    d_o_tmp.ptr,
                    &meta,
                    local_heads,
                )
                .unwrap();
            kernels
                .inv_rope_with_ratio(
                    stream.0,
                    d_o_tmp.ptr,
                    d_pos.ptr,
                    d_o_ref.ptr,
                    num_tokens,
                    local_groups,
                    heads_per_group,
                    0,
                    false,
                )
                .unwrap();
            kernels
                .sparse_mla_decode_with_inv_rope(
                    stream.0,
                    d_q.ptr,
                    d_swa_cache.ptr,
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                    d_sink.ptr,
                    d_o_tmp.ptr,
                    d_o_fused.ptr,
                    d_pos.ptr,
                    &meta,
                    local_heads,
                    local_groups,
                    heads_per_group,
                    0,
                    false,
                )
                .unwrap();
            stream.sync();

            let ref_out = d_o_ref.download::<bf16>(num_tokens * local_heads * 512);
            let fused_out = d_o_fused.download::<bf16>(num_tokens * local_heads * 512);
            for idx in 0..ref_out.len() {
                let d = idx % 512;
                if d < 448 {
                    assert_eq!(ref_out[idx].to_bits(), fused_out[idx].to_bits());
                } else {
                    let adiff = (ref_out[idx].to_f32() - fused_out[idx].to_f32()).abs();
                    assert!(adiff < 1e-2, "decode_with_inv_rope RoPE diff={adiff} at idx={idx}");
                }
            }
        }
    }

    #[test]
    fn bounded_decode_candidate_mask_and_dense_indexer_bit_exact() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            eprintln!("skipping bounded_decode_candidate_mask_and_dense_indexer_bit_exact (no CUDA device)");
            return;
        }
        // Wave 3 `#4`: Verify strictly bounded L2/8/14/20 dense indexer AND L24/28/32/36
        // candidate-masked indexer (`active_blocks = min(ceil(vis_lens[t]/8), cand_active_cap)`
        // + per-row `cand_row_lens` radix top-K) across:
        //   1. Mixed-length verify bucket (`T=24`, `cu_seqlens_q=[0,6,12,18]`, trailing `18..24`
        //      padded, token 5 `slot_mapping=-1`), `seq_bucket=4096` (`cand_active_cap=512 < 2048`)
        //      AND `seq_bucket=20480` (`cand_active_cap=2048`), captured in a CUDA Graph and
        //      replayed with shrinking `seq_lens` (proving zero stale scratch leaks!).
        //   2. Causal prefill (`T=72 >= 64` hitting `dense_fp8_prefill_kernel` + `blocks_per_warp=32`).
        let mut cfg = test_workspace_cfg(32, 20480);
        cfg.max_tokens = 96;
        cfg.max_reqs = 4;
        cfg.candidate_topk_blocks = 2048;
        cfg.candidate_block_size = 8;
        cfg.indexer_topk = 128;
        let kernels = CudaAttentionKernels::new(cfg.clone()).unwrap();
        kernels.reserve_indexer_scratch(72, 20480, 1).unwrap();
        let stream = OwnedStream::new();

        let num_keys = 1536usize;
        let num_pages = num_keys / SWA_PAGE_TOKENS; // 24 pages
        let d_k_cache = DevBuf::new(num_pages * SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW);
        let d_k_norm = DevBuf::new(128 * 4);
        d_k_norm.upload(&vec![1.0f32; 128]);

        let page_perm: Vec<i32> = (0..num_pages as i32).rev().collect();
        let k_pre: Vec<f32> = (0..num_keys * 128).map(|i| det_val(i + 17_000)).collect();
        let k_pos: Vec<i64> = (0..num_keys as i64).collect();
        let k_slots: Vec<i64> = (0..num_keys)
            .map(|s| {
                (page_perm[s / SWA_PAGE_TOKENS] as i64) * (SWA_PAGE_TOKENS as i64)
                    + (s % SWA_PAGE_TOKENS) as i64
            })
            .collect();
        let d_k_pre = DevBuf::new(k_pre.len() * 4);
        let d_k_pos = DevBuf::new(k_pos.len() * 8);
        let d_k_slots = DevBuf::new(k_slots.len() * 8);
        d_k_pre.upload(&k_pre);
        d_k_pos.upload(&k_pos);
        d_k_slots.upload(&k_slots);
        kernels
            .indexer_k_norm_rope_store(
                stream.0,
                d_k_pre.ptr,
                d_k_norm.ptr,
                d_k_pos.ptr,
                d_k_slots.ptr,
                d_k_cache.ptr,
                num_keys,
                1,
                false,
                false,
                SWA_PAGE_TOKENS,
                SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
            )
            .unwrap();
        stream.sync();
        let k_cache_bytes =
            d_k_cache.download::<u8>(num_pages * SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW);

        let score_cpu = |q_bytes: &[u8], w_slice: &[f32], t: usize, nkeys: usize| -> Vec<f32> {
            let mut scores = vec![0.0f32; nkeys];
            for s in 0..nkeys {
                let slot = (page_perm[s / SWA_PAGE_TOKENS] as usize) * SWA_PAGE_TOKENS
                    + (s % SWA_PAGE_TOKENS);
                let (k_vec, k_sc) = decode_132b_idx_row_cpu(&k_cache_bytes, slot, SWA_PAGE_TOKENS);
                let mut acc = 0.0f32;
                for h in 0..32 {
                    let qbase = (t * 32 + h) * 128;
                    let mut dot = 0.0f32;
                    for d in 0..128 {
                        dot += fp8_e4m3_to_f32_cpu(q_bytes[qbase + d]) * k_vec[d];
                    }
                    acc += w_slice[t * 32 + h] * (dot * k_sc).max(0.0);
                }
                scores[s] = acc;
            }
            scores
        };

        // --- Subtest 1: Verify bucket (`T=24`, mixed req lengths + padded/masked rows) ---
        // Test BOTH `max_seq_len = 4096` (`cand_active_cap = 512 < 2048`) and `20480` (`2048`),
        // captured in a CUDA Graph and replayed across shrinking `seq_lens`.
        let num_q = 24usize;
        let num_reqs = 3usize;
        let q1_raw: Vec<bf16> = (0..num_q * 32 * 128)
            .map(|i| bf16::from_f32(det_val(i + 51_000)))
            .collect();
        let q2_raw: Vec<bf16> = (0..num_q * 32 * 128)
            .map(|i| bf16::from_f32(det_val(i + 97_000)))
            .collect();
        let w1_raw: Vec<f32> = (0..num_q * 32)
            .map(|i| det_val(i + 120_000).abs() + 0.1)
            .collect();
        let w2_raw: Vec<f32> = (0..num_q * 32)
            .map(|i| det_val(i + 140_000).abs() + 0.1)
            .collect();
        let q_pos: Vec<i64> = (0..num_q as i64).map(|i| 100 + i * 7).collect();

        let d_q_raw = DevBuf::new(q1_raw.len() * 2);
        let d_w_raw = DevBuf::new(w1_raw.len() * 4);
        let d_q_pos = DevBuf::new(q_pos.len() * 8);
        let d_q1_fp8 = DevBuf::new(num_q * 32 * 128);
        let d_w1_out = DevBuf::new(num_q * 32 * 4);
        let d_q2_fp8 = DevBuf::new(num_q * 32 * 128);
        let d_w2_out = DevBuf::new(num_q * 32 * 4);
        d_q_pos.upload(&q_pos);

        d_q_raw.upload(&q1_raw);
        d_w_raw.upload(&w1_raw);
        kernels
            .indexer_q_rope_quant(
                stream.0,
                d_q_raw.ptr,
                d_w_raw.ptr,
                d_q_pos.ptr,
                d_q1_fp8.ptr,
                d_w1_out.ptr,
                num_q,
                1,
                false,
            )
            .unwrap();
        d_q_raw.upload(&q2_raw);
        d_w_raw.upload(&w2_raw);
        kernels
            .indexer_q_rope_quant(
                stream.0,
                d_q_raw.ptr,
                d_w_raw.ptr,
                d_q_pos.ptr,
                d_q2_fp8.ptr,
                d_w2_out.ptr,
                num_q,
                1,
                false,
            )
            .unwrap();
        stream.sync();
        let q1_fp8 = d_q1_fp8.download::<u8>(num_q * 32 * 128);
        let w1 = d_w1_out.download::<f32>(num_q * 32);
        let q2_fp8 = d_q2_fp8.download::<u8>(num_q * 32 * 128);
        let w2 = d_w2_out.download::<f32>(num_q * 32);

        let d_cu = DevBuf::new((num_reqs + 1) * 4);
        let d_seq = DevBuf::new(num_reqs * 4);
        let d_bt = DevBuf::new(num_reqs * cfg.block_table_stride * 4);
        let d_slots = DevBuf::new(num_q * 8);
        let d_cand_blocks = DevBuf::new(num_q * cfg.candidate_topk_blocks * 4);
        let d_topk_l20 = DevBuf::new(num_q * cfg.indexer_topk * 4);
        let d_topk_l24 = DevBuf::new(num_q * cfg.indexer_topk * 4);

        let mut bt = vec![0i32; num_reqs * cfg.block_table_stride];
        for r in 0..num_reqs {
            bt[r * cfg.block_table_stride..r * cfg.block_table_stride + num_pages]
                .copy_from_slice(&page_perm);
        }
        d_bt.upload(&bt);
        d_cu.upload(&[0i32, 6, 12, 18]);

        // Slot 5 explicitly masked (-1), plus trailing 18..24 padded (-1).
        let mut slots_host = vec![-1i64; num_q];
        for t in 0..18usize {
            if t != 5 {
                slots_host[t] = t as i64;
            }
        }
        d_slots.upload(&slots_host);

        for &bucket_max_seq in &[4096usize, 20480usize] {
            // Capture L20 + L24 back-to-back in a CUDA Graph!
            let p_l20 = IndexerStepParams {
                index_q_fp8: d_q1_fp8.ptr,
                index_weights: d_w1_out.ptr,
                index_k_cache: d_k_cache.ptr,
                out_topk_indices: d_topk_l20.ptr,
                candidate_blocks: d_cand_blocks.ptr,
                cu_seqlens_q: d_cu.ptr,
                seq_lens: d_seq.ptr,
                block_tables: d_bt.ptr,
                slot_mapping: d_slots.ptr,
                num_tokens: num_q,
                num_reqs,
                is_causal: false, // non-causal verify window!
                compress_ratio: 1,
                max_seq_len: bucket_max_seq,
                is_candidate_source: true,
                topk: cfg.indexer_topk,
                block_table_stride: cfg.block_table_stride,
                k_page_tokens: SWA_PAGE_TOKENS,
                k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
            };
            let p_l24 = IndexerStepParams {
                index_q_fp8: d_q2_fp8.ptr,
                index_weights: d_w2_out.ptr,
                out_topk_indices: d_topk_l24.ptr,
                is_candidate_source: false,
                ..p_l20.clone()
            };

            ffi::cuda_check(
                unsafe { ffi::dsv4_attn_stream_begin_capture(stream.0 .0) },
                "bounded_idx_graph_begin",
            )
            .unwrap();
            kernels.sparse_indexer_topk_full(stream.0, &p_l20).unwrap();
            kernels.sparse_indexer_topk_full(stream.0, &p_l24).unwrap();
            let mut g_exec = 0u64;
            ffi::cuda_check(
                unsafe { ffi::dsv4_attn_stream_end_capture_instantiate(stream.0 .0, &mut g_exec) },
                "bounded_idx_graph_end",
            )
            .unwrap();

            // Replay 0 (larger seq_lens) -> Replay 1 (shrunk seq_lens, testing zero stale leaks!).
            let replay_seqs: &[[i32; 3]] = &[[100, 523, 1205], [45, 260, 777]];
            for (rep, seqs) in replay_seqs.iter().enumerate() {
                d_seq.upload(seqs);
                // Poison outputs before launch so any skipped/unwritten active or padded slot fails!
                d_cand_blocks.upload(&vec![999_999i32; num_q * cfg.candidate_topk_blocks]);
                d_topk_l20.upload(&vec![999_999i32; num_q * cfg.indexer_topk]);
                d_topk_l24.upload(&vec![999_999i32; num_q * cfg.indexer_topk]);

                ffi::cuda_check(
                    unsafe { ffi::dsv4_attn_graph_launch(g_exec, stream.0 .0) },
                    "bounded_idx_graph_launch",
                )
                .unwrap();
                stream.sync();

                let gpu_cands = d_cand_blocks.download::<i32>(num_q * cfg.candidate_topk_blocks);
                let gpu_l20 = d_topk_l20.download::<i32>(num_q * cfg.indexer_topk);
                let gpu_l24 = d_topk_l24.download::<i32>(num_q * cfg.indexer_topk);

                for t in 0..num_q {
                    let c_row =
                        &gpu_cands[t * cfg.candidate_topk_blocks..(t + 1) * cfg.candidate_topk_blocks];
                    let l20_row = &gpu_l20[t * cfg.indexer_topk..(t + 1) * cfg.indexer_topk];
                    let l24_row = &gpu_l24[t * cfg.indexer_topk..(t + 1) * cfg.indexer_topk];

                    if t >= 18 || slots_host[t] < 0 {
                        assert!(
                            c_row.iter().all(|&v| v == -1),
                            "bucket={bucket_max_seq} rep={rep} padded t={t} leaked candidate_blocks"
                        );
                        assert!(
                            l20_row.iter().all(|&v| v == -1),
                            "bucket={bucket_max_seq} rep={rep} padded t={t} leaked L20 topk"
                        );
                        assert!(
                            l24_row.iter().all(|&v| v == -1),
                            "bucket={bucket_max_seq} rep={rep} padded t={t} leaked L24 topk"
                        );
                        continue;
                    }

                    let req = t / 6;
                    let vis = seqs[req] as usize;
                    let nblocks = (vis + 7) / 8;
                    let expected_cands = nblocks.min(cfg.candidate_topk_blocks);

                    // Verify prefix-packed candidate blocks + exact trailing `-1`s.
                    assert!(
                        c_row[..expected_cands].iter().all(|&b| b >= 0 && (b as usize) < nblocks),
                        "bucket={bucket_max_seq} rep={rep} t={t} invalid active candidate block"
                    );
                    assert!(
                        c_row[expected_cands..].iter().all(|&b| b == -1),
                        "bucket={bucket_max_seq} rep={rep} t={t} trailing candidate block != -1"
                    );

                    // Verify L20 & L24 exact CPU parity on representative tokens per request.
                    if t % 6 == 0 || t % 6 == 4 {
                        let s1 = score_cpu(&q1_fp8, &w1, t, vis);
                        let mut order1: Vec<usize> = (0..vis).collect();
                        order1.sort_by(|&a, &b| s1[b].total_cmp(&s1[a]).then(a.cmp(&b)));
                        let keep = vis.min(cfg.indexer_topk);
                        let ref_l20: BTreeSet<i32> =
                            order1[..keep].iter().map(|&i| i as i32).collect();
                        let got_l20: BTreeSet<i32> = l20_row[..keep].iter().copied().collect();
                        assert_eq!(
                            got_l20, ref_l20,
                            "bucket={bucket_max_seq} rep={rep} t={t} L20 topk mismatch"
                        );
                        assert!(l20_row[keep..].iter().all(|&v| v == -1));

                        let s2 = score_cpu(&q2_fp8, &w2, t, vis);
                        let mut allowed: Vec<usize> = Vec::new();
                        for &b in &c_row[..expected_cands] {
                            let bu = b as usize;
                            for s in (bu * 8)..((bu + 1) * 8).min(vis) {
                                allowed.push(s);
                            }
                        }
                        allowed.sort_by(|&a, &b| s2[b].total_cmp(&s2[a]).then(a.cmp(&b)));
                        let keep24 = allowed.len().min(cfg.indexer_topk);
                        let ref_l24: BTreeSet<i32> =
                            allowed[..keep24].iter().map(|&i| i as i32).collect();
                        let got_l24: BTreeSet<i32> = l24_row[..keep24].iter().copied().collect();
                        assert_eq!(
                            got_l24, ref_l24,
                            "bucket={bucket_max_seq} rep={rep} t={t} L24 bounded topk mismatch"
                        );
                        assert!(l24_row[keep24..].iter().all(|&v| v == -1));
                    }
                }
            }

            ffi::cuda_check(
                unsafe { ffi::dsv4_attn_graph_destroy(g_exec) },
                "bounded_idx_graph_destroy",
            )
            .unwrap();
        }

        // --- Subtest 2: Causal prefill (`T=72 >= 64` -> `dense_fp8_prefill_kernel` + `blocks_per_warp=32`) ---
        {
            let pf_t = 72usize;
            let pf_seq = 1200usize;
            let q1_pf: Vec<bf16> = (0..pf_t * 32 * 128)
                .map(|i| bf16::from_f32(det_val(i + 210_000)))
                .collect();
            let q2_pf: Vec<bf16> = (0..pf_t * 32 * 128)
                .map(|i| bf16::from_f32(det_val(i + 290_000)))
                .collect();
            let w1_pf: Vec<f32> = (0..pf_t * 32)
                .map(|i| det_val(i + 350_000).abs() + 0.1)
                .collect();
            let w2_pf: Vec<f32> = (0..pf_t * 32)
                .map(|i| det_val(i + 380_000).abs() + 0.1)
                .collect();
            let pos_pf: Vec<i64> = ((pf_seq - pf_t) as i64..pf_seq as i64).collect();
            let slots_pf: Vec<i64> = (0..pf_t as i64).collect();

            let d_qr = DevBuf::new(q1_pf.len() * 2);
            let d_wr = DevBuf::new(w1_pf.len() * 4);
            let d_pos = DevBuf::new(pos_pf.len() * 8);
            let d_q1 = DevBuf::new(pf_t * 32 * 128);
            let d_w1 = DevBuf::new(pf_t * 32 * 4);
            let d_q2 = DevBuf::new(pf_t * 32 * 128);
            let d_w2 = DevBuf::new(pf_t * 32 * 4);
            let d_cu_pf = DevBuf::new(8);
            let d_seq_pf = DevBuf::new(4);
            let d_sl_pf = DevBuf::new(pf_t * 8);
            let d_cb_pf = DevBuf::new(pf_t * cfg.candidate_topk_blocks * 4);
            let d_l20_pf = DevBuf::new(pf_t * cfg.indexer_topk * 4);
            let d_l24_pf = DevBuf::new(pf_t * cfg.indexer_topk * 4);

            d_pos.upload(&pos_pf);
            d_cu_pf.upload(&[0i32, pf_t as i32]);
            d_seq_pf.upload(&[pf_seq as i32]);
            d_sl_pf.upload(&slots_pf);

            d_qr.upload(&q1_pf);
            d_wr.upload(&w1_pf);
            kernels
                .indexer_q_rope_quant(
                    stream.0,
                    d_qr.ptr,
                    d_wr.ptr,
                    d_pos.ptr,
                    d_q1.ptr,
                    d_w1.ptr,
                    pf_t,
                    1,
                    false,
                )
                .unwrap();
            d_qr.upload(&q2_pf);
            d_wr.upload(&w2_pf);
            kernels
                .indexer_q_rope_quant(
                    stream.0,
                    d_qr.ptr,
                    d_wr.ptr,
                    d_pos.ptr,
                    d_q2.ptr,
                    d_w2.ptr,
                    pf_t,
                    1,
                    false,
                )
                .unwrap();

            let p_l20 = IndexerStepParams {
                index_q_fp8: d_q1.ptr,
                index_weights: d_w1.ptr,
                index_k_cache: d_k_cache.ptr,
                out_topk_indices: d_l20_pf.ptr,
                candidate_blocks: d_cb_pf.ptr,
                cu_seqlens_q: d_cu_pf.ptr,
                seq_lens: d_seq_pf.ptr,
                block_tables: d_bt.ptr,
                slot_mapping: d_sl_pf.ptr,
                num_tokens: pf_t,
                num_reqs: 1,
                is_causal: true,
                compress_ratio: 1,
                max_seq_len: 4096,
                is_candidate_source: true,
                topk: cfg.indexer_topk,
                block_table_stride: cfg.block_table_stride,
                k_page_tokens: SWA_PAGE_TOKENS,
                k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
            };
            let p_l24 = IndexerStepParams {
                index_q_fp8: d_q2.ptr,
                index_weights: d_w2.ptr,
                out_topk_indices: d_l24_pf.ptr,
                is_candidate_source: false,
                ..p_l20.clone()
            };
            kernels.sparse_indexer_topk_full(stream.0, &p_l20).unwrap();
            kernels.sparse_indexer_topk_full(stream.0, &p_l24).unwrap();
            stream.sync();

            let q1_b = d_q1.download::<u8>(pf_t * 32 * 128);
            let w1_b = d_w1.download::<f32>(pf_t * 32);
            let q2_b = d_q2.download::<u8>(pf_t * 32 * 128);
            let w2_b = d_w2.download::<f32>(pf_t * 32);
            let cb_got = d_cb_pf.download::<i32>(pf_t * cfg.candidate_topk_blocks);
            let l20_got = d_l20_pf.download::<i32>(pf_t * cfg.indexer_topk);
            let l24_got = d_l24_pf.download::<i32>(pf_t * cfg.indexer_topk);

            for &t in &[0usize, 7, 31, 32, 63, 71] {
                let vis = pf_seq - pf_t + t + 1;
                let nblocks = (vis + 7) / 8;
                let c_row =
                    &cb_got[t * cfg.candidate_topk_blocks..(t + 1) * cfg.candidate_topk_blocks];
                assert!(c_row[..nblocks].iter().all(|&b| b >= 0 && (b as usize) < nblocks));
                assert!(c_row[nblocks..].iter().all(|&b| b == -1));

                let s1 = score_cpu(&q1_b, &w1_b, t, vis);
                let mut o1: Vec<usize> = (0..vis).collect();
                o1.sort_by(|&a, &b| s1[b].total_cmp(&s1[a]).then(a.cmp(&b)));
                let ref_l20: BTreeSet<i32> =
                    o1[..cfg.indexer_topk].iter().map(|&i| i as i32).collect();
                let got_l20: BTreeSet<i32> = l20_got
                    [t * cfg.indexer_topk..(t + 1) * cfg.indexer_topk]
                    .iter()
                    .copied()
                    .collect();
                assert_eq!(got_l20, ref_l20, "prefill t={t} L20 mismatch");

                let s2 = score_cpu(&q2_b, &w2_b, t, vis);
                let mut o2: Vec<usize> = (0..vis).collect();
                o2.sort_by(|&a, &b| s2[b].total_cmp(&s2[a]).then(a.cmp(&b)));
                let ref_l24: BTreeSet<i32> =
                    o2[..cfg.indexer_topk].iter().map(|&i| i as i32).collect();
                let got_l24: BTreeSet<i32> = l24_got
                    [t * cfg.indexer_topk..(t + 1) * cfg.indexer_topk]
                    .iter()
                    .copied()
                    .collect();
                assert_eq!(got_l24, ref_l24, "prefill t={t} L24 mismatch");
            }
        }
    }

    #[test]
    fn recommend_mla_splits_sm121_policy_unit() {
        // Pure-CPU unit test for SM121 split-K policy (no GPU required).
        // TP=2 (`local_heads=32`, default workspace `partial_max_token_splits=128`):
        // - r < 6: 16h TILE_K=16 (40 CTAs at r=1, 96 CTAs at r=2..5)
        // - r >= 6: 32h TILE_K=32 targeting <= 48 CTAs (`48 / r`), halving partial_o at r=16..24
        // - r >= 25: 1 split (direct BF16 output with fused inv_rope, zero partial_o / merge)
        let tp2_cmp_cases = [
            (0usize, 1usize),
            (1, 20),
            (2, 20),
            (4, 12),
            (5, 10),
            (6, 8),
            (7, 6),
            (8, 6),
            (9, 5),
            (10, 4),
            (12, 4),
            (16, 3),
            (20, 2),
            (24, 2),
            (25, 1),
            (32, 1),
            (48, 1),
            (64, 1),
            (2048, 1),
        ];
        for (r, expected) in tp2_cmp_cases {
            let got = recommend_mla_splits_for(r, 32, 32, true, 128);
            assert_eq!(got, expected, "TP2 has_cmp=true r={r}: got {got}, expected {expected}");
            if r >= 6 && got > 1 {
                assert!(
                    r * got <= 48,
                    "TP2 32h multi-split r={r} s={got} exceeded 48-CTA single-wave budget"
                );
            }
        }

        // Workspace buffer bound (`max_by_buf = partial_max_token_splits / num_tokens`).
        assert_eq!(recommend_mla_splits_for(6, 32, 32, true, 96), 8);
        assert_eq!(recommend_mla_splits_for(8, 32, 32, true, 32), 4);
        assert_eq!(recommend_mla_splits_for(24, 32, 32, true, 96), 2);
        assert_eq!(recommend_mla_splits_for(12, 32, 32, true, 96), 4);

        // SWA-only (`has_cmp = false`) keeps low-overhead split schedule.
        assert_eq!(recommend_mla_splits_for(1, 32, 32, false, 128), 8);
        assert_eq!(recommend_mla_splits_for(4, 32, 32, false, 128), 4);
        assert_eq!(recommend_mla_splits_for(6, 32, 32, false, 128), 2);
        assert_eq!(recommend_mla_splits_for(8, 32, 32, false, 128), 2);
        assert_eq!(recommend_mla_splits_for(12, 32, 32, false, 128), 1);
        assert_eq!(recommend_mla_splits_for(24, 32, 32, false, 128), 1);

        // TP=4 (`local_heads=16`, 16h path) stays untouched (`target_ctas = 96`).
        assert_eq!(recommend_mla_splits_for(6, 16, 16, true, 128), 16);
        assert_eq!(recommend_mla_splits_for(8, 16, 16, true, 128), 12);
        assert_eq!(recommend_mla_splits_for(12, 16, 16, true, 128), 8);
        assert_eq!(recommend_mla_splits_for(16, 16, 16, true, 128), 6);
        assert_eq!(recommend_mla_splits_for(24, 16, 16, true, 128), 4);

        // TP=1 (`local_heads=64`, 32h `head_blocks=2`): `<= 48` CTAs (`48 / (2 * r)`).
        assert_eq!(recommend_mla_splits_for(6, 64, 64, true, 128), 4);
        assert_eq!(recommend_mla_splits_for(8, 64, 64, true, 128), 3);
        assert_eq!(recommend_mla_splits_for(12, 64, 64, true, 128), 2);
        assert_eq!(recommend_mla_splits_for(16, 64, 64, true, 128), 1);
        assert_eq!(recommend_mla_splits_for(24, 64, 64, true, 128), 1);

        // Out-of-bounds local_heads safely falls back to 1.
        assert_eq!(recommend_mla_splits_for(8, 64, 32, true, 128), 1);
        assert_eq!(recommend_mla_splits_for(8, 0, 32, true, 128), 1);
    }

    #[test]
    fn gpu_mode0_sparse_mla_tune_parity_and_cold_l2_bench() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            return;
        }

        struct OwnedEvent(u64);
        impl OwnedEvent {
            fn new() -> Self {
                let mut raw = 0u64;
                ffi::cuda_check(
                    unsafe { ffi::dsv4_attn_event_create_timed(&mut raw) },
                    "event_create_timed",
                )
                .unwrap();
                Self(raw)
            }

            fn record(&self, stream: CudaStream) {
                ffi::cuda_check(
                    unsafe { ffi::dsv4_attn_event_record(self.0, stream.0) },
                    "event_record",
                )
                .unwrap();
            }

            fn sync(&self) {
                ffi::cuda_check(unsafe { ffi::dsv4_attn_event_sync(self.0) }, "event_sync")
                    .unwrap();
            }

            fn elapsed_ms(start: &Self, stop: &Self) -> f32 {
                let mut ms = 0.0f32;
                ffi::cuda_check(
                    unsafe { ffi::dsv4_attn_event_elapsed_ms(start.0, stop.0, &mut ms) },
                    "event_elapsed_ms",
                )
                .unwrap();
                ms
            }
        }
        impl Drop for OwnedEvent {
            fn drop(&mut self) {
                unsafe {
                    let _ = ffi::dsv4_attn_event_destroy(self.0);
                }
            }
        }

        let legacy_splits = |r: usize, has_cmp: bool| -> usize {
            if r > 48 {
                return 1;
            }
            let max_by_buf = 128 / r.max(1);
            if max_by_buf <= 1 {
                return 1;
            }
            let hb = if r >= 16 { 1usize } else { 2usize };
            let want = if !has_cmp {
                match r {
                    1 => 8,
                    2..=4 => 4,
                    5..=8 => 2,
                    _ => 1,
                }
            } else {
                let target_ctas = if r == 1 { 40 } else { 96 };
                ((target_ctas + r * hb - 1) / (r * hb)).clamp(1, 20)
            };
            want.min(max_by_buf).max(1)
        };

        let stream = OwnedStream::new();
        let local_heads = 32usize;
        let local_groups = 4usize;
        let heads_per_group = 8usize;
        let scale = (512.0f32).powf(-0.5);

        let mut cfg = test_workspace_cfg(local_heads, 16384);
        cfg.max_tokens = 2048;
        cfg.max_reqs = 8;
        let kernels = CudaAttentionKernels::new(cfg.clone()).unwrap();

        // =====================================================================
        // Part A: Always-on lossless parity across r=8,12,16,24,48,64
        // (0-ULP bit-exact prefetch=1 vs prefetch=0 + <5e-3 vs legacy & CPU FP32 ref
        //  + CUDA graph capture/replay bit-exactness).
        // =====================================================================
        {
            let swa_rows = 256usize;
            let swa_pages = swa_rows / SWA_PAGE_TOKENS; // 4 pages of 64
            let cmp_cr4_pt = 16usize;
            let cmp_cr4_pages = 32usize;
            let cmp_cr4_rows = cmp_cr4_pages * cmp_cr4_pt; // 512 rows across 32 pages of 16
            let cmp_dense_pt = 64usize;
            let cmp_dense_pages = 8usize;
            let cmp_dense_rows = cmp_dense_pages * cmp_dense_pt; // 512 rows across 8 pages of 64

            let d_swa_cache = DevBuf::new(swa_pages * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
            let d_cmp_cr4 = DevBuf::new(cmp_cr4_pages * cmp_cr4_pt * SWA_KV_BYTES_PER_TOKEN);
            let d_cmp_dense = DevBuf::new(cmp_dense_pages * cmp_dense_pt * SWA_KV_BYTES_PER_TOKEN);

            // Populate SWA cache via KV-only `rope_and_quant_swa_kv` (real 528 B/tok FP8+UE8M0).
            let swa_kv_in: Vec<bf16> = (0..swa_rows * 512)
                .map(|i| bf16::from_f32(det_val(i + 510_000) * 0.8))
                .collect();
            let swa_pos: Vec<i64> = (0..swa_rows as i64).collect();
            let d_swa_kv_in = DevBuf::new(swa_kv_in.len() * 2);
            let d_swa_pos = DevBuf::new(swa_pos.len() * 8);
            d_swa_kv_in.upload(&swa_kv_in);
            d_swa_pos.upload(&swa_pos);
            kernels
                .rope_and_quant_swa_kv(
                    stream.0,
                    DevicePtr::NULL,
                    d_swa_kv_in.ptr,
                    d_swa_pos.ptr,
                    d_swa_cache.ptr,
                    &StepAttnMetadata {
                        num_tokens: swa_rows,
                        num_reqs: 1,
                        is_causal: true,
                        cu_seqlens_q: DevicePtr::NULL,
                        seq_lens: DevicePtr::NULL,
                        block_tables: DevicePtr::NULL,
                        slot_mapping: d_swa_pos.ptr,
                        candidate_blocks: DevicePtr::NULL,
                    },
                    2,
                )
                .unwrap();

            // Populate cr=4 (page_tokens=16) and dense (page_tokens=64) compressed caches.
            let cmp_f32: Vec<f32> = (0..cmp_cr4_rows * 512)
                .map(|i| det_val(i + 620_000) * 0.8)
                .collect();
            let cmp_pos: Vec<i64> = (0..cmp_cr4_rows as i64).collect();
            let d_cmp_f32 = DevBuf::new(cmp_f32.len() * 4);
            let d_cmp_pos = DevBuf::new(cmp_pos.len() * 8);
            let d_cmp_t2r = DevBuf::new(cmp_cr4_rows * 4);
            let d_rms = DevBuf::new(512 * 4);
            let d_pre = DevBuf::new(cmp_cr4_rows * 512 * 2);
            d_cmp_f32.upload(&cmp_f32);
            d_cmp_pos.upload(&cmp_pos);
            d_rms.upload(&vec![1.0f32; 512]);
            kernels
                .compress_kv_step_v4(
                    stream.0,
                    &V4CompressorStepParams {
                        kv_latent: d_cmp_f32.ptr,
                        gate_logits: DevicePtr::NULL,
                        ape: DevicePtr::NULL,
                        positions: d_cmp_pos.ptr,
                        token_to_req: d_cmp_t2r.ptr,
                        state_slot_mapping: d_cmp_pos.ptr,
                        kv_slot_mapping: d_cmp_pos.ptr,
                        state_ring: DevicePtr::NULL,
                        rms_norm_weight: d_rms.ptr,
                        out_pre_rope_latent: d_pre.ptr,
                        compressed_kv_cache: d_cmp_cr4.ptr,
                        num_tokens: cmp_cr4_rows,
                        compress_ratio: 1,
                        head_dim: 512,
                        coff: 1,
                        ring_capacity: 8,
                        input_is_bf16: false,
                        weight_is_bf16: false,
                        page_tokens: cmp_cr4_pt,
                        page_stride_bytes: cmp_cr4_pt * SWA_KV_BYTES_PER_TOKEN,
                    },
                )
                .unwrap();
            kernels
                .compress_kv_step_v4(
                    stream.0,
                    &V4CompressorStepParams {
                        kv_latent: d_cmp_f32.ptr,
                        gate_logits: DevicePtr::NULL,
                        ape: DevicePtr::NULL,
                        positions: d_cmp_pos.ptr,
                        token_to_req: d_cmp_t2r.ptr,
                        state_slot_mapping: d_cmp_pos.ptr,
                        kv_slot_mapping: d_cmp_pos.ptr,
                        state_ring: DevicePtr::NULL,
                        rms_norm_weight: d_rms.ptr,
                        out_pre_rope_latent: d_pre.ptr,
                        compressed_kv_cache: d_cmp_dense.ptr,
                        num_tokens: cmp_dense_rows,
                        compress_ratio: 1,
                        head_dim: 512,
                        coff: 1,
                        ring_capacity: 8,
                        input_is_bf16: false,
                        weight_is_bf16: false,
                        page_tokens: cmp_dense_pt,
                        page_stride_bytes: cmp_dense_pt * SWA_KV_BYTES_PER_TOKEN,
                    },
                )
                .unwrap();
            stream.sync();

            let swa_bytes =
                d_swa_cache.download::<u8>(swa_pages * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
            let cmp_cr4_bytes =
                d_cmp_cr4.download::<u8>(cmp_cr4_pages * cmp_cr4_pt * SWA_KV_BYTES_PER_TOKEN);
            let cmp_dense_bytes =
                d_cmp_dense.download::<u8>(cmp_dense_pages * cmp_dense_pt * SWA_KV_BYTES_PER_TOKEN);

            // Reversed page tables so logical->physical translation is thoroughly exercised.
            let bt_cr4: Vec<i32> = (0..cmp_cr4_pages as i32).rev().collect();
            let bt_dense: Vec<i32> = (0..cmp_dense_pages as i32).rev().collect();
            let d_bt_cr4 = DevBuf::new(bt_cr4.len() * 4);
            let d_bt_dense = DevBuf::new(bt_dense.len() * 4);
            d_bt_cr4.upload(&bt_cr4);
            d_bt_dense.upload(&bt_dense);

            let sink_host: Vec<f32> = (0..local_heads).map(|h| -1.1 + 0.06 * h as f32).collect();
            let d_sink = DevBuf::new(local_heads * 4);
            d_sink.upload(&sink_host);

            let parity_cases = [
                ("r6_cr4_gmaj", 6usize, true, 4usize, true),
                ("r6_swa_only_gmaj", 6, false, 0, true),
                ("r8_cr4_gmaj", 8, true, 4, true),
                ("r8_swa_only_gmaj", 8, false, 0, true),
                ("r12_cr4_gmaj", 12, true, 4, true),
                ("r12_swa_only_rowmaj", 12, false, 0, false),
                ("r16_cr128_gmaj", 16, true, 128, true),
                ("r24_cr4_gmaj", 24, true, 4, true),
                ("r48_cr4_gmaj_direct", 48, true, 4, true),
                ("r64_cr0_rowmaj_direct", 64, true, 0, false),
            ];

            for (label, num_tokens, has_cmp, cr, group_major) in parity_cases {
                let swa_stride = 133usize;
                let cmp_stride = if has_cmp { 512usize } else { 0usize };
                let cmp_pt = if cr == 4 { cmp_cr4_pt } else { cmp_dense_pt };
                let cmp_pages = if cr == 4 { cmp_cr4_pages } else { cmp_dense_pages };
                let cmp_rows = cmp_pages * cmp_pt;

                let q_host: Vec<bf16> = (0..num_tokens * local_heads * 512)
                    .map(|i| bf16::from_f32(det_val(i + num_tokens * 7919 + cr * 131) * 0.7))
                    .collect();
                let pos_host: Vec<i64> =
                    (0..num_tokens).map(|t| 1500 + (t as i64) * 29).collect();
                let t2r_host = vec![0i32; num_tokens];

                let mut swa_lens = vec![0i32; num_tokens];
                let mut swa_idx = vec![-1i32; num_tokens * swa_stride];
                let mut cmp_idx = vec![-1i32; num_tokens * cmp_stride.max(1)];

                for t in 0..num_tokens {
                    // Mix edge cases: empty row (t=0), partial single SWA tile + all-invalid CMP
                    // tile holes (t=1), partial CMP tail (t=2), and full 128..133 SWA + 512 CMP.
                    let sl = match t {
                        0 => 0,
                        1 => 17,
                        2 => 128,
                        _ => 128 + (t % 6),
                    };
                    swa_lens[t] = sl as i32;
                    for j in 0..sl {
                        swa_idx[t * swa_stride + j] = ((j * 3 + t * 5) % swa_rows) as i32;
                    }
                    if has_cmp {
                        match t {
                            0 => {} // completely empty row (0 SWA + 0 CMP)
                            1 => {
                                // Skip tile 0 (0..32 all -1) AND tile 2 (64..96 all -1) so
                                // advance_valid_tile skips all-invalid tiles at start & mid-loop!
                                for j in 32..64 {
                                    cmp_idx[t * cmp_stride + j] = ((j * 5 + 3) % cmp_rows) as i32;
                                }
                                for j in 96..140 {
                                    cmp_idx[t * cmp_stride + j] = ((j * 7 + 1) % cmp_rows) as i32;
                                }
                            }
                            2 => {
                                for j in 0..100 {
                                    cmp_idx[t * cmp_stride + j] = ((j * 3 + 7) % cmp_rows) as i32;
                                }
                            }
                            _ => {
                                for j in 0..cmp_stride {
                                    cmp_idx[t * cmp_stride + j] =
                                        ((j * 5 + t * 11) % cmp_rows) as i32;
                                }
                            }
                        }
                    }
                }

                let d_q = DevBuf::new(q_host.len() * 2);
                let d_pos = DevBuf::new(pos_host.len() * 8);
                let d_t2r = DevBuf::new(t2r_host.len() * 4);
                let d_swa_idx = DevBuf::new(swa_idx.len() * 4);
                let d_swa_lens = DevBuf::new(swa_lens.len() * 4);
                let d_cmp_idx = DevBuf::new(cmp_idx.len() * 4);
                let d_out_tuned = DevBuf::new(q_host.len() * 2);
                let d_out_nopref = DevBuf::new(q_host.len() * 2);
                let d_out_legacy = DevBuf::new(q_host.len() * 2);

                d_q.upload(&q_host);
                d_pos.upload(&pos_host);
                d_t2r.upload(&t2r_host);
                d_swa_idx.upload(&swa_idx);
                d_swa_lens.upload(&swa_lens);
                d_cmp_idx.upload(&cmp_idx);

                let tuned_splits = if num_tokens <= 48 {
                    kernels.recommend_mla_splits(num_tokens, local_heads, has_cmp)
                } else {
                    1
                };
                let leg_splits = legacy_splits(num_tokens, has_cmp);

                let base_params = SparseMlaParams {
                    q: d_q.ptr,
                    swa_kv_cache: d_swa_cache.ptr,
                    swa_indices: d_swa_idx.ptr,
                    swa_lens: d_swa_lens.ptr,
                    swa_stride,
                    swa_page_tokens: SWA_PAGE_TOKENS,
                    swa_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
                    cmp_kv_cache: if has_cmp {
                        if cr == 4 {
                            d_cmp_cr4.ptr
                        } else {
                            d_cmp_dense.ptr
                        }
                    } else {
                        DevicePtr::NULL
                    },
                    cmp_indices: if has_cmp {
                        d_cmp_idx.ptr
                    } else {
                        DevicePtr::NULL
                    },
                    cmp_block_table: if has_cmp {
                        if cr == 4 {
                            d_bt_cr4.ptr
                        } else {
                            d_bt_dense.ptr
                        }
                    } else {
                        DevicePtr::NULL
                    },
                    token_to_req: d_t2r.ptr,
                    cmp_stride,
                    cmp_bt_stride: if has_cmp { cmp_pages } else { 0 },
                    cmp_page_tokens: cmp_pt,
                    cmp_page_stride_bytes: cmp_pt * SWA_KV_BYTES_PER_TOKEN,
                    cmp_indices_are_global: false,
                    attn_sink: d_sink.ptr,
                    out_o: d_out_tuned.ptr,
                    num_tokens,
                    local_heads,
                    num_splits: tuned_splits,
                    bmm1_scale: scale,
                };

                // 1. Production tuned path (`min_t=6, prefetch=(T<=32)`, `num_splits=0` auto-recommend).
                kernels
                    .sparse_mla_forward_with_inv_rope(
                        stream.0,
                        &SparseMlaParams {
                            num_splits: 0,
                            ..base_params
                        },
                        d_out_tuned.ptr,
                        d_pos.ptr,
                        local_groups,
                        heads_per_group,
                        cr,
                        group_major,
                    )
                    .unwrap();

                // 2. Same splits, `min_t=6, prefetch=false` (MUST be 0-ULP bit-exact!).
                kernels
                    .sparse_mla_bench_variant_with_inv_rope(
                        stream.0,
                        &SparseMlaParams {
                            out_o: d_out_nopref.ptr,
                            ..base_params
                        },
                        d_out_nopref.ptr,
                        d_pos.ptr,
                        local_groups,
                        heads_per_group,
                        cr,
                        group_major,
                        6,
                        false,
                    )
                    .unwrap();

                // 3. Legacy `origin/main` path (`min_t=16, prefetch=false`, old splits).
                kernels
                    .sparse_mla_bench_variant_with_inv_rope(
                        stream.0,
                        &SparseMlaParams {
                            num_splits: leg_splits,
                            out_o: d_out_legacy.ptr,
                            ..base_params
                        },
                        d_out_legacy.ptr,
                        d_pos.ptr,
                        local_groups,
                        heads_per_group,
                        cr,
                        group_major,
                        16,
                        false,
                    )
                    .unwrap();
                stream.sync();

                let out_tuned = d_out_tuned.download::<bf16>(q_host.len());
                let out_nopref = d_out_nopref.download::<bf16>(q_host.len());
                let out_legacy = d_out_legacy.download::<bf16>(q_host.len());

                // Bit-exact check: cp.async + L1 KV prefetch MUST produce 0-ULP identical bits!
                for i in 0..out_tuned.len() {
                    assert_eq!(
                        out_tuned[i].to_bits(),
                        out_nopref[i].to_bits(),
                        "{label}: prefetch=true vs prefetch=false bit mismatch at idx {i}"
                    );
                }

                // Legacy vs tuned numerical parity (<5e-3 BF16 tolerance across different split counts).
                let mut max_leg_diff = 0.0f32;
                for i in 0..out_tuned.len() {
                    let d = (out_tuned[i].to_f32() - out_legacy[i].to_f32()).abs();
                    if d > max_leg_diff {
                        max_leg_diff = d;
                    }
                }
                assert!(
                    max_leg_diff < 5e-3,
                    "{label}: tuned vs legacy max_abs_diff={max_leg_diff} >= 5e-3"
                );

                // Exact CPU FP32 reference check (incl. fused inverse RoPE) on representative tokens.
                let inv_freq = kernels.inv_freq_for(cr);
                let cmp_bytes_ref: &[u8] = if cr == 4 { &cmp_cr4_bytes } else { &cmp_dense_bytes };
                let bt_ref: &[i32] = if cr == 4 { &bt_cr4 } else { &bt_dense };
                let mut max_cpu_diff = 0.0f32;
                for &t in &[0usize, 1, 2, num_tokens - 1] {
                    let mut keys: Vec<[f32; 512]> = Vec::new();
                    for j in 0..swa_lens[t] as usize {
                        let s = swa_idx[t * swa_stride + j];
                        if s >= 0 {
                            keys.push(decode_528b_row_cpu(&swa_bytes, s as usize, SWA_PAGE_TOKENS));
                        }
                    }
                    if has_cmp {
                        for j in 0..cmp_stride {
                            let idx = cmp_idx[t * cmp_stride + j];
                            if idx >= 0 {
                                let pg = (idx as usize) / cmp_pt;
                                let rw = (idx as usize) % cmp_pt;
                                let phys = (bt_ref[pg] as usize) * cmp_pt + rw;
                                keys.push(decode_528b_row_cpu(cmp_bytes_ref, phys, cmp_pt));
                            }
                        }
                    }
                    for h in 0..local_heads {
                        let qbase = (t * local_heads + h) * 512;
                        let mut m = sink_host[h];
                        let mut logits = Vec::with_capacity(keys.len());
                        for k in &keys {
                            let mut dot = 0.0f32;
                            for d in 0..512 {
                                dot += q_host[qbase + d].to_f32() * k[d];
                            }
                            let s = dot * scale;
                            logits.push(s);
                            if s > m {
                                m = s;
                            }
                        }
                        let mut denom = (sink_host[h] - m).exp();
                        let mut acc = [0.0f32; 512];
                        for (ki, &lg) in logits.iter().enumerate() {
                            let w = (lg - m).exp();
                            denom += w;
                            for d in 0..512 {
                                acc[d] += w * keys[ki][d];
                            }
                        }
                        let inv_d = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                        for v in &mut acc {
                            *v *= inv_d;
                        }
                        // Apply inverse GPT-J/YaRN RoPE to last 64 dims.
                        for p in 0..HALF_ROPE_DIM {
                            let ang = (pos_host[t] as f64) * inv_freq[p];
                            let (rs, rc) = (ang.sin() as f32, ang.cos() as f32);
                            let d0 = 448 + 2 * p;
                            let d1 = d0 + 1;
                            let v0 = acc[d0];
                            let v1 = acc[d1];
                            acc[d0] = v0 * rc + v1 * rs;
                            acc[d1] = v1 * rc - v0 * rs;
                        }
                        let out_base = if group_major {
                            let g = h / heads_per_group;
                            let h_in_g = h % heads_per_group;
                            ((g * num_tokens + t) * heads_per_group + h_in_g) * 512
                        } else {
                            (t * local_heads + h) * 512
                        };
                        for d in 0..512 {
                            let e = (out_tuned[out_base + d].to_f32() - acc[d]).abs();
                            if e > max_cpu_diff {
                                max_cpu_diff = e;
                            }
                        }
                    }
                }
                assert!(
                    max_cpu_diff < 5e-3,
                    "{label}: tuned vs exact CPU FP32 ref max_diff={max_cpu_diff} >= 5e-3"
                );

                // CUDA Graph capture + replay bit-exact check on newly promoted r=12 32h path!
                if label == "r12_cr4_gmaj" {
                    let d_out_graph = DevBuf::new(q_host.len() * 2);
                    let graph_params = SparseMlaParams {
                        out_o: d_out_graph.ptr,
                        ..base_params
                    };
                    ffi::cuda_check(
                        unsafe { ffi::dsv4_attn_stream_begin_capture(stream.0 .0) },
                        "mla_tune_graph_begin",
                    )
                    .unwrap();
                    kernels
                        .sparse_mla_forward_with_inv_rope(
                            stream.0,
                            &graph_params,
                            d_out_graph.ptr,
                            d_pos.ptr,
                            local_groups,
                            heads_per_group,
                            cr,
                            group_major,
                        )
                        .unwrap();
                    let mut g_exec = 0u64;
                    ffi::cuda_check(
                        unsafe {
                            ffi::dsv4_attn_stream_end_capture_instantiate(stream.0 .0, &mut g_exec)
                        },
                        "mla_tune_graph_end",
                    )
                    .unwrap();
                    for rep in 0..2 {
                        ffi::cuda_check(
                            unsafe { ffi::dsv4_attn_graph_launch(g_exec, stream.0 .0) },
                            "mla_tune_graph_launch",
                        )
                        .unwrap();
                        stream.sync();
                        let g_out = d_out_graph.download::<bf16>(q_host.len());
                        for i in 0..g_out.len() {
                            assert_eq!(
                                g_out[i].to_bits(),
                                out_tuned[i].to_bits(),
                                "r12 CUDA graph replay {rep} bit mismatch at idx {i}"
                            );
                        }
                    }
                    ffi::cuda_check(
                        unsafe { ffi::dsv4_attn_graph_destroy(g_exec) },
                        "mla_tune_graph_destroy",
                    )
                    .unwrap();
                }
            }
        }

        // =====================================================================
        // Part B: Opt-in cold-L2 paired microbench (`DSV4_MLA_BENCH=1`, ~5s on GB10)
        // Flushes 48 MiB (> 2x GB10 24 MiB L2) before each CUDA-graphed replay across
        // r = 4, 6, 8, 12, 16, 24 (SWA=128 + CMP=512 multi-req verify) and r = 2048 (2K prefill).
        // =====================================================================
        if std::env::var("DSV4_MLA_BENCH").ok().as_deref() != Some("1") {
            return;
        }

        let l2_flush_bytes = 48usize * 1024 * 1024;
        let d_l2_flush = DevBuf::new(l2_flush_bytes);
        let ev_start = OwnedEvent::new();
        let ev_stop = OwnedEvent::new();

        // Realistic 16,384-row paged SWA (256 pages of 64) & cr=2 CMP (512 pages of 32) caches
        // populated with valid finite FP8 E4M3 + UE8M0 bytes (8.65 MiB each -> realistic DRAM traffic).
        let swa_pages = 256usize;
        let swa_total_rows = swa_pages * SWA_PAGE_TOKENS;
        let cmp_pt = 32usize;
        let cmp_pages = 512usize;
        let cmp_total_rows = cmp_pages * cmp_pt;
        let make_valid_528b_cache = |pages: usize, pt: usize, seed: usize| -> Vec<u8> {
            let page_stride = pt * SWA_KV_BYTES_PER_TOKEN;
            let mut buf = vec![0u8; pages * page_stride];
            for p in 0..pages {
                let pbase = p * page_stride;
                let data_bytes = pt * 512;
                for i in 0..data_bytes {
                    // Valid finite FP8 E4M3FN byte (exponent 1..13, avoiding NaN 0x7F/0xFF).
                    let v = ((i.wrapping_mul(37) ^ p.wrapping_mul(131) ^ seed) & 0x5F) as u8;
                    buf[pbase + i] = v | 0x20;
                }
                for i in 0..(pt * 16) {
                    buf[pbase + data_bytes + i] = 123u8 + ((i + p) % 7) as u8;
                }
            }
            buf
        };
        let d_swa_cache = DevBuf::new(swa_pages * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
        let d_cmp_cache = DevBuf::new(cmp_pages * cmp_pt * SWA_KV_BYTES_PER_TOKEN);
        d_swa_cache.upload(&make_valid_528b_cache(swa_pages, SWA_PAGE_TOKENS, 11));
        d_cmp_cache.upload(&make_valid_528b_cache(cmp_pages, cmp_pt, 29));

        // 8 requests each mapping a distinct strided permutation of 64 compressed pages (2048 keys/req).
        let max_reqs = 8usize;
        let bt_stride = 64usize;
        let mut bt_host = vec![0i32; max_reqs * bt_stride];
        for req in 0..max_reqs {
            for pg in 0..bt_stride {
                bt_host[req * bt_stride + pg] = ((req * bt_stride + (bt_stride - 1 - pg)) % cmp_pages) as i32;
            }
        }
        let d_bt = DevBuf::new(bt_host.len() * 4);
        d_bt.upload(&bt_host);

        let sink_host: Vec<f32> = (0..local_heads).map(|h| -1.1 + 0.05 * h as f32).collect();
        let d_sink = DevBuf::new(local_heads * 4);
        d_sink.upload(&sink_host);

        let max_r = 2048usize;
        let d_q = DevBuf::new(max_r * local_heads * 512 * 2);
        let d_out = DevBuf::new(max_r * local_heads * 512 * 2);
        let d_pos = DevBuf::new(max_r * 8);
        let d_t2r = DevBuf::new(max_r * 4);
        let swa_stride = 133usize;
        let cmp_stride = 512usize;
        let d_swa_idx = DevBuf::new(max_r * swa_stride * 4);
        let d_swa_lens = DevBuf::new(max_r * 4);
        let d_cmp_idx = DevBuf::new(max_r * cmp_stride * 4);

        let q_init: Vec<bf16> = (0..max_r * local_heads * 512)
            .map(|i| bf16::from_f32((((i * 29 + (i >> 5)) % 73) as f32 - 36.0) * 0.02))
            .collect();
        d_q.upload(&q_init);

        let bench_variant = |params: &SparseMlaParams,
                             d_pos_ptr: DevicePtr,
                             min_t: usize,
                             prefetch: bool|
         -> f32 {
            // Capture single-layer kernel invocation in a CUDA Graph.
            ffi::cuda_check(
                unsafe { ffi::dsv4_attn_stream_begin_capture(stream.0 .0) },
                "bench_graph_begin",
            )
            .unwrap();
            kernels
                .sparse_mla_bench_variant_with_inv_rope(
                    stream.0,
                    params,
                    params.out_o,
                    d_pos_ptr,
                    local_groups,
                    heads_per_group,
                    2,
                    true,
                    min_t,
                    prefetch,
                )
                .unwrap();
            let mut g_exec = 0u64;
            ffi::cuda_check(
                unsafe {
                    ffi::dsv4_attn_stream_end_capture_instantiate(stream.0 .0, &mut g_exec)
                },
                "bench_graph_end",
            )
            .unwrap();

            let warmup = 4usize;
            let iters = 15usize;
            let mut samples_us = Vec::with_capacity(iters);
            for it in 0..(warmup + iters) {
                ffi::cuda_check(
                    unsafe {
                        ffi::dsv4_attn_memset_async(
                            d_l2_flush.ptr.0,
                            (it & 0xFF) as std::ffi::c_int,
                            l2_flush_bytes,
                            stream.0 .0,
                        )
                    },
                    "bench_l2_flush",
                )
                .unwrap();
                ev_start.record(stream.0);
                ffi::cuda_check(
                    unsafe { ffi::dsv4_attn_graph_launch(g_exec, stream.0 .0) },
                    "bench_graph_launch",
                )
                .unwrap();
                ev_stop.record(stream.0);
                ev_stop.sync();
                if it >= warmup {
                    samples_us.push(OwnedEvent::elapsed_ms(&ev_start, &ev_stop) * 1000.0);
                }
            }
            ffi::cuda_check(
                unsafe { ffi::dsv4_attn_graph_destroy(g_exec) },
                "bench_graph_destroy",
            )
            .unwrap();
            samples_us.sort_by(|a, b| a.total_cmp(b));
            samples_us[samples_us.len() / 2]
        };

        println!();
        println!("=== Sparse MLA Mode-0 Cold-L2 Paired Microbench (48 MiB L2 flush, 32h, SWA=128 + CMP=512, fused inv_rope) ===");
        println!(
            "{:<6} {:<18} {:<5} {:<4} {:<5} {:<5} {:>10} {:>10} {:>10} {:>10}",
            "r", "variant", "path", "sp", "ctas", "pref", "p50_us/L", "38L_ms", "d_pct", "d_38L_ms"
        );

        let bench_shapes: &[(usize, &[(&str, usize, usize, bool)])] = &[
            (4, &[("legacy_16h", 12, 16, false), ("tuned_16h", 12, 6, true)]),
            (
                6,
                &[
                    ("legacy_16h_s8", 8, 16, false),
                    ("32h_s8_nopref", 8, 6, false),
                    ("tuned_32h_s8", 8, 6, true),
                ],
            ),
            (
                8,
                &[
                    ("legacy_16h_s6", 6, 16, false),
                    ("32h_s6_nopref", 6, 6, false),
                    ("tuned_32h_s6", 6, 6, true),
                ],
            ),
            (
                12,
                &[
                    ("legacy_16h_s4", 4, 16, false),
                    ("32h_s4_nopref", 4, 6, false),
                    ("tuned_32h_s4", 4, 6, true),
                ],
            ),
            (
                16,
                &[
                    ("legacy_32h_s6", 6, 16, false),
                    ("32h_s3_nopref", 3, 6, false),
                    ("tuned_32h_s3", 3, 6, true),
                ],
            ),
            (
                24,
                &[
                    ("legacy_32h_s4", 4, 16, false),
                    ("32h_s2_nopref", 2, 6, false),
                    ("tuned_32h_s2", 2, 6, true),
                ],
            ),
            (
                2048,
                &[
                    ("legacy_32h_s1", 1, 16, false),
                    ("tuned_32h_s1", 1, 6, false),
                ],
            ),
        ];

        for &(r, variants) in bench_shapes {
            let mut pos_h = vec![0i64; r];
            let mut t2r_h = vec![0i32; r];
            let mut swa_lens_h = vec![128i32; r];
            let mut swa_idx_h = vec![-1i32; r * swa_stride];
            let mut cmp_idx_h = vec![-1i32; r * cmp_stride];

            for t in 0..r {
                let req = if r == 2048 { 0usize } else { (t / 6) % max_reqs };
                pos_h[t] = 4096 + (t as i64);
                t2r_h[t] = req as i32;
                let sl = if r == 2048 { (t + 1).min(128) } else { 128 };
                swa_lens_h[t] = sl as i32;
                let swa_req_base = (req * 512) % swa_total_rows;
                for j in 0..sl {
                    swa_idx_h[t * swa_stride + j] =
                        ((swa_req_base + j + (t & 7)) % swa_total_rows) as i32;
                }
                let max_req_cmp = bt_stride * cmp_pt; // 2048 compressed keys/req
                let stride_step = if cmp_total_rows > 0 { 3 } else { 1 };
                for j in 0..cmp_stride {
                    cmp_idx_h[t * cmp_stride + j] =
                        ((j * stride_step + (t % 17)) % max_req_cmp) as i32;
                }
            }
            d_pos.upload(&pos_h);
            d_t2r.upload(&t2r_h);
            d_swa_lens.upload(&swa_lens_h);
            d_swa_idx.upload(&swa_idx_h);
            d_cmp_idx.upload(&cmp_idx_h);

            let mut legacy_us = 0.0f32;
            for (vi, &(name, sp, min_t, pref)) in variants.iter().enumerate() {
                let params = SparseMlaParams {
                    q: d_q.ptr,
                    swa_kv_cache: d_swa_cache.ptr,
                    swa_indices: d_swa_idx.ptr,
                    swa_lens: d_swa_lens.ptr,
                    swa_stride,
                    swa_page_tokens: SWA_PAGE_TOKENS,
                    swa_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
                    cmp_kv_cache: d_cmp_cache.ptr,
                    cmp_indices: d_cmp_idx.ptr,
                    cmp_block_table: d_bt.ptr,
                    token_to_req: d_t2r.ptr,
                    cmp_stride,
                    cmp_bt_stride: bt_stride,
                    cmp_page_tokens: cmp_pt,
                    cmp_page_stride_bytes: cmp_pt * SWA_KV_BYTES_PER_TOKEN,
                    cmp_indices_are_global: false,
                    attn_sink: d_sink.ptr,
                    out_o: d_out.ptr,
                    num_tokens: r,
                    local_heads,
                    num_splits: sp,
                    bmm1_scale: scale,
                };
                let p50_us = bench_variant(&params, d_pos.ptr, min_t, pref);
                if vi == 0 {
                    legacy_us = p50_us;
                }
                let is_32h = (sp == 1 && r >= 24) || (sp > 1 && r >= min_t);
                let hb = if is_32h { 1usize } else { 2usize };
                let ctas = r * hb * sp;
                let ms38 = p50_us * 38.0 / 1000.0;
                let d_pct = if legacy_us > 0.0 {
                    (p50_us - legacy_us) / legacy_us * 100.0
                } else {
                    0.0
                };
                let d_ms38 = (p50_us - legacy_us) * 38.0 / 1000.0;
                println!(
                    "{:<6} {:<18} {:<5} {:<4} {:<5} {:<5} {:>10.1} {:>10.3} {:>+9.1}% {:>+10.3}",
                    r,
                    name,
                    if is_32h { "32h" } else { "16h" },
                    sp,
                    ctas,
                    if is_32h && pref && sp > 1 && r <= 32 { "on" } else { "off" },
                    p50_us,
                    ms38,
                    d_pct,
                    d_ms38
                );
            }
        }
    }

    #[test]
    fn gpu_p3b_strided_compressor_and_colpar_indexer_parity() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            return;
        }
        let mut cfg = test_workspace_cfg(32, 4096);
        cfg.compressor_ring_capacity = 16;
        let kernels = CudaAttentionKernels::new(cfg).unwrap();
        let stream = OwnedStream::new();

        // 1. Strided compressor (`cr=4` stride=1056 and `cr=128` stride=544) vs contiguous stride=512:
        //    must produce 0-ULP bit-exact `out_pre_rope_latent` AND `compressed_kv_cache` bytes.
        let num_tokens = 24usize;
        let head_dim = 512usize;
        let idx_heads = 32usize;
        let ring_cap = 16usize;
        let page_tokens = SWA_PAGE_TOKENS;
        let page_stride = page_tokens * SWA_KV_BYTES_PER_TOKEN;
        let cache_bytes = 2 * page_stride;

        let mut kv_contig = vec![0.0f32; num_tokens * head_dim];
        let mut gate_contig = vec![0.0f32; num_tokens * head_dim];
        let mut norm_w = vec![bf16::ZERO; head_dim];
        for i in 0..kv_contig.len() {
            kv_contig[i] = det_val(10_000 + i);
            gate_contig[i] = det_val(50_000 + i);
        }
        for d in 0..head_dim {
            norm_w[d] = bf16::from_f32(0.75 + 0.25 * det_val(90_000 + d).abs());
        }
        let mut pos_h = vec![0i64; num_tokens];
        let mut t2r_h = vec![0i32; num_tokens];
        let mut state_slot_h = vec![0i64; num_tokens];
        for t in 0..num_tokens {
            let req = (t / 12) as i32;
            let local_p = (t % 12) as i64;
            pos_h[t] = 16 + local_p;
            t2r_h[t] = req;
            state_slot_h[t] = t as i64;
        }

        let d_kv_c = DevBuf::new(kv_contig.len() * 4);
        let d_gate_c = DevBuf::new(gate_contig.len() * 4);
        let d_norm_w = DevBuf::new(norm_w.len() * 2);
        let d_pos = DevBuf::new(pos_h.len() * 8);
        let d_t2r = DevBuf::new(t2r_h.len() * 4);
        let d_state_slot = DevBuf::new(state_slot_h.len() * 8);
        d_kv_c.upload(&kv_contig);
        d_gate_c.upload(&gate_contig);
        d_norm_w.upload(&norm_w);
        d_pos.upload(&pos_h);
        d_t2r.upload(&t2r_h);
        d_state_slot.upload(&state_slot_h);

        for &(cr, fused_stride) in &[(4usize, 2 * head_dim + idx_heads), (1usize, head_dim + idx_heads)] {
            let kv_slot_h: Vec<i64> = (0..num_tokens)
                .map(|t| (t / cr) as i64)
                .collect();
            let d_kv_slot = DevBuf::new(kv_slot_h.len() * 8);
            d_kv_slot.upload(&kv_slot_h);

            let mut fused_h = vec![0.0f32; num_tokens * fused_stride];
            for t in 0..num_tokens {
                let frow = t * fused_stride;
                let crow = t * head_dim;
                fused_h[frow..frow + head_dim].copy_from_slice(&kv_contig[crow..crow + head_dim]);
                if cr > 1 {
                    fused_h[frow + head_dim..frow + 2 * head_dim]
                        .copy_from_slice(&gate_contig[crow..crow + head_dim]);
                }
                let w_off = if cr > 1 { 2 * head_dim } else { head_dim };
                for h in 0..idx_heads {
                    fused_h[frow + w_off + h] = det_val(120_000 + t * idx_heads + h);
                }
            }
            let d_fused = DevBuf::new(fused_h.len() * 4);
            d_fused.upload(&fused_h);

            let ring_bytes = 2 * ring_cap * (2 * head_dim) * 4;
            let d_ring_ref = DevBuf::new(ring_bytes);
            let d_ring_str = DevBuf::new(ring_bytes);
            let d_pre_ref = DevBuf::new(num_tokens * head_dim * 2);
            let d_pre_str = DevBuf::new(num_tokens * head_dim * 2);
            let d_cache_ref = DevBuf::new(cache_bytes);
            let d_cache_str = DevBuf::new(cache_bytes);

            let p_ref = V4CompressorStepParams {
                kv_latent: d_kv_c.ptr,
                gate_logits: if cr > 1 { d_gate_c.ptr } else { DevicePtr::NULL },
                ape: DevicePtr::NULL,
                positions: d_pos.ptr,
                token_to_req: d_t2r.ptr,
                state_slot_mapping: d_state_slot.ptr,
                kv_slot_mapping: d_kv_slot.ptr,
                state_ring: d_ring_ref.ptr,
                rms_norm_weight: d_norm_w.ptr,
                out_pre_rope_latent: d_pre_ref.ptr,
                compressed_kv_cache: d_cache_ref.ptr,
                num_tokens,
                compress_ratio: cr,
                head_dim,
                coff: 1,
                ring_capacity: ring_cap,
                input_is_bf16: false,
                weight_is_bf16: true,
                page_tokens,
                page_stride_bytes: page_stride,
            };
            kernels.compress_kv_step_v4(stream.0, &p_ref).unwrap();

            let p_str = V4CompressorStepParams {
                kv_latent: d_fused.ptr,
                gate_logits: if cr > 1 {
                    d_fused.ptr.offset_bytes(head_dim * 4)
                } else {
                    DevicePtr::NULL
                },
                state_ring: d_ring_str.ptr,
                out_pre_rope_latent: d_pre_str.ptr,
                compressed_kv_cache: d_cache_str.ptr,
                ..p_ref
            };
            kernels
                .compress_kv_step_v4_strided(stream.0, &p_str, fused_stride, fused_stride)
                .unwrap();
            stream.sync();

            let pre_ref = d_pre_ref.download::<u16>(num_tokens * head_dim);
            let pre_str = d_pre_str.download::<u16>(num_tokens * head_dim);
            assert_eq!(
                pre_str, pre_ref,
                "cr={cr} strided compressor pre_rope_latent must be 0-ULP bit-exact"
            );
            let cache_ref = d_cache_ref.download::<u8>(cache_bytes);
            let cache_str = d_cache_str.download::<u8>(cache_bytes);
            assert_eq!(
                cache_str, cache_ref,
                "cr={cr} strided compressor compressed_kv_cache must be 0-ULP bit-exact"
            );
        }

        // 2. ColumnParallel TP=2 `indexer_q_rope_quant_strided` + simulated `all_gather_bytes` +
        //    `indexer_unpack_gathered_q_weights` vs contiguous single-rank `indexer_q_rope_quant`
        //    across decode/verify/prefill shapes `r = 6, 12, 24, 64` + CUDA Graph 2x replay.
        let idx_dim = 128usize;
        let local_h = idx_heads / 2; // 16
        for &r in &[6usize, 12, 24, 64] {
            let mut q_full = vec![bf16::ZERO; r * idx_heads * idx_dim];
            let mut q_r0 = vec![bf16::ZERO; r * local_h * idx_dim];
            let mut q_r1 = vec![bf16::ZERO; r * local_h * idx_dim];
            let mut w_bf16 = vec![bf16::ZERO; r * idx_heads];
            let fused_stride = 2 * head_dim + idx_heads; // 1056
            let w_base_col = 2 * head_dim; // 1024
            let mut w_fused_f32 = vec![0.0f32; r * fused_stride];
            let mut r_pos = vec![0i64; r];

            for t in 0..r {
                r_pos[t] = 2048 + t as i64;
                for h in 0..idx_heads {
                    let w_val = det_val(200_000 + t * idx_heads + h);
                    let w_b = bf16::from_f32(w_val);
                    w_bf16[t * idx_heads + h] = w_b;
                    // Store exact pre-rounded f32 whose `__float2bfloat16` equals `w_b`.
                    w_fused_f32[t * fused_stride + w_base_col + h] = w_val;
                    for d in 0..idx_dim {
                        let v = bf16::from_f32(det_val(300_000 + (t * idx_heads + h) * idx_dim + d));
                        q_full[(t * idx_heads + h) * idx_dim + d] = v;
                        if h < local_h {
                            q_r0[(t * local_h + h) * idx_dim + d] = v;
                        } else {
                            q_r1[(t * local_h + (h - local_h)) * idx_dim + d] = v;
                        }
                    }
                }
            }

            let d_q_full = DevBuf::new(q_full.len() * 2);
            let d_q_r0 = DevBuf::new(q_r0.len() * 2);
            let d_q_r1 = DevBuf::new(q_r1.len() * 2);
            let d_w_bf16 = DevBuf::new(w_bf16.len() * 2);
            let d_w_fused = DevBuf::new(w_fused_f32.len() * 4);
            let d_r_pos = DevBuf::new(r_pos.len() * 8);
            d_q_full.upload(&q_full);
            d_q_r0.upload(&q_r0);
            d_q_r1.upload(&q_r1);
            d_w_bf16.upload(&w_bf16);
            d_w_fused.upload(&w_fused_f32);
            d_r_pos.upload(&r_pos);

            let d_q_fp8_ref = DevBuf::new(r * idx_heads * idx_dim);
            let d_w_f32_ref = DevBuf::new(r * idx_heads * 4);
            kernels
                .indexer_q_rope_quant(
                    stream.0,
                    d_q_full.ptr,
                    d_w_bf16.ptr,
                    d_r_pos.ptr,
                    d_q_fp8_ref.ptr,
                    d_w_f32_ref.ptr,
                    r,
                    2,
                    true,
                )
                .unwrap();

            let q_shard_bytes = r * local_h * idx_dim;
            let shard_stride = (q_shard_bytes + r * local_h * 4 + 15) & !15;
            let d_gathered = DevBuf::new(2 * shard_stride);
            let d_q_fp8_col = DevBuf::new(r * idx_heads * idx_dim);
            let d_w_f32_col = DevBuf::new(r * idx_heads * 4);

            // Check both Case A (standalone BF16 weights) and Case B (fused FP32 weights + BF16 round).
            for &(label, w_ptr, is_bf16, w_stride, w_base, round_bf16) in &[
                ("standalone_bf16", d_w_bf16.ptr, true, idx_heads, 0usize, false),
                ("fused_f32_round", d_w_fused.ptr, false, fused_stride, w_base_col, true),
            ] {
                let r0_base = d_gathered.ptr;
                let r1_base = d_gathered.ptr.offset_bytes(shard_stride);
                kernels
                    .indexer_q_rope_quant_strided(
                        stream.0,
                        d_q_r0.ptr,
                        w_ptr,
                        d_r_pos.ptr,
                        r0_base,
                        r0_base.offset_bytes(q_shard_bytes),
                        r,
                        local_h,
                        idx_heads,
                        2,
                        is_bf16,
                        w_stride,
                        w_base,
                        round_bf16,
                    )
                    .unwrap();
                kernels
                    .indexer_q_rope_quant_strided(
                        stream.0,
                        d_q_r1.ptr,
                        w_ptr,
                        d_r_pos.ptr,
                        r1_base,
                        r1_base.offset_bytes(q_shard_bytes),
                        r,
                        local_h,
                        idx_heads,
                        2,
                        is_bf16,
                        w_stride,
                        w_base + local_h,
                        round_bf16,
                    )
                    .unwrap();
                kernels
                    .indexer_unpack_gathered_q_weights(
                        stream.0,
                        d_gathered.ptr,
                        d_q_fp8_col.ptr,
                        d_w_f32_col.ptr,
                        r,
                        2,
                        local_h,
                        shard_stride,
                    )
                    .unwrap();
                stream.sync();

                let ref_q = d_q_fp8_ref.download::<u8>(r * idx_heads * idx_dim);
                let col_q = d_q_fp8_col.download::<u8>(r * idx_heads * idx_dim);
                assert_eq!(
                    col_q, ref_q,
                    "r={r} {label}: ColumnParallel unpacked q_fp8 must be 0-ULP bit-exact"
                );
                let ref_w = d_w_f32_ref.download::<u32>(r * idx_heads);
                let col_w = d_w_f32_col.download::<u32>(r * idx_heads);
                assert_eq!(
                    col_w, ref_w,
                    "r={r} {label}: ColumnParallel unpacked out_weights must be 0-ULP bit-exact"
                );

                // CUDA Graph capture + 2x replay verification on decode shape r=6.
                if r == 6 && !is_bf16 {
                    let d_q_g = DevBuf::new(r * idx_heads * idx_dim);
                    let d_w_g = DevBuf::new(r * idx_heads * 4);
                    ffi::cuda_check(
                        unsafe { ffi::dsv4_attn_stream_begin_capture(stream.0 .0) },
                        "p3b_graph_begin",
                    )
                    .unwrap();
                    kernels
                        .indexer_q_rope_quant_strided(
                            stream.0,
                            d_q_r0.ptr,
                            w_ptr,
                            d_r_pos.ptr,
                            r0_base,
                            r0_base.offset_bytes(q_shard_bytes),
                            r,
                            local_h,
                            idx_heads,
                            2,
                            is_bf16,
                            w_stride,
                            w_base,
                            round_bf16,
                        )
                        .unwrap();
                    kernels
                        .indexer_q_rope_quant_strided(
                            stream.0,
                            d_q_r1.ptr,
                            w_ptr,
                            d_r_pos.ptr,
                            r1_base,
                            r1_base.offset_bytes(q_shard_bytes),
                            r,
                            local_h,
                            idx_heads,
                            2,
                            is_bf16,
                            w_stride,
                            w_base + local_h,
                            round_bf16,
                        )
                        .unwrap();
                    kernels
                        .indexer_unpack_gathered_q_weights(
                            stream.0,
                            d_gathered.ptr,
                            d_q_g.ptr,
                            d_w_g.ptr,
                            r,
                            2,
                            local_h,
                            shard_stride,
                        )
                        .unwrap();
                    let mut g_exec = 0u64;
                    ffi::cuda_check(
                        unsafe {
                            ffi::dsv4_attn_stream_end_capture_instantiate(stream.0 .0, &mut g_exec)
                        },
                        "p3b_graph_end",
                    )
                    .unwrap();
                    for rep in 0..2 {
                        ffi::cuda_check(
                            unsafe { ffi::dsv4_attn_graph_launch(g_exec, stream.0 .0) },
                            "p3b_graph_launch",
                        )
                        .unwrap();
                        stream.sync();
                        assert_eq!(
                            d_q_g.download::<u8>(r * idx_heads * idx_dim),
                            ref_q,
                            "p3b CUDA graph replay {rep} q_fp8 mismatch"
                        );
                        assert_eq!(
                            d_w_g.download::<u32>(r * idx_heads),
                            ref_w,
                            "p3b CUDA graph replay {rep} out_weights mismatch"
                        );
                    }
                    ffi::cuda_check(
                        unsafe { ffi::dsv4_attn_graph_destroy(g_exec) },
                        "p3b_graph_destroy",
                    )
                    .unwrap();
                }
            }
        }
    }

    #[test]
    fn v21_p7_indexer_subbatch_sizing_and_vram_budget() {
        assert_eq!(INDEXER_L2_SUBBATCH_BYTES, 16 * 1024 * 1024);
        assert_eq!(INDEXER_L2_SUBBATCH_LOGITS_ELEMS, 4_194_304);
        assert_eq!(INDEXER_L2_SUBBATCH_CAND_ELEMS, 2_097_152);
        assert_eq!(INDEXER_L2_SUBBATCH_MAX_ROWS, 256);
        assert_eq!(INDEXER_SUBBATCH_MIN_TOKENS, 33);

        // 1. Dense prefill sub-batch sizing (`align = 64`, `min_rows = 16`, `max_rows = 256`).
        let dense_cases: &[(usize, usize, usize)] = &[
            (2_048, 2_048, 256),
            (4_096, 4_096, 256),
            (4_096, 8_192, 256),
            (4_096, 16_384, 256),
            (4_096, 17_408, 192),  // 34.8K -> 12.75 MiB
            (2_670, 32_768, 128),  // 32K dense -> 16.0 MiB
            (2_670, 34_816, 64),   // 34.8K dense -> 8.5 MiB (1x 64-tok K-reuse tile)
            (4_096, 65_536, 64),   // 64K dense -> 16.0 MiB
            (4_096, 121_811, 32),  // AgentX 244K -> 14.87 MiB
            (2_670, 243_622, 16),  // AgentX 244K dense -> 14.87 MiB
            (2_670, 262_144, 16),  // 256K dense -> 16.0 MiB exact
            (72, 1_536, 72),       // Short prefill caps cleanly to num_tokens
        ];
        for &(num_tokens, max_vis, want_q_sub) in dense_cases {
            let q_sub = indexer_prefill_subbatch_rows(
                num_tokens,
                max_vis * 4,
                64,
                16,
                INDEXER_L2_SUBBATCH_MAX_ROWS,
            );
            assert_eq!(
                q_sub, want_q_sub,
                "dense q_sub mismatch for num_tokens={num_tokens} max_vis={max_vis}"
            );
            assert!(
                q_sub * max_vis * 4 <= INDEXER_L2_SUBBATCH_BYTES,
                "dense logits working set exceeds 16 MiB for max_vis={max_vis}"
            );
        }

        // 2. Candidate-masked prefill sub-batch sizing (`align = 16`, `8 B/cand`).
        assert_eq!(
            indexer_prefill_subbatch_rows(2_670, 16_384 * 8, 16, 16, INDEXER_L2_SUBBATCH_MAX_ROWS),
            128
        );
        assert_eq!(
            indexer_prefill_subbatch_rows(2_670, 8_192 * 8, 16, 16, INDEXER_L2_SUBBATCH_MAX_ROWS),
            256
        );
        assert_eq!(
            indexer_prefill_subbatch_rows(2_670, 4_096 * 8, 16, 16, INDEXER_L2_SUBBATCH_MAX_ROWS),
            256
        );

        // 3. Exact preallocation VRAM savings for 24 x 262,144: 43 MiB vs legacy 580 MiB (-537 MiB/rank).
        let (logits_elems, block_elems, cand_elems) =
            indexer_subbatch_scratch_elems(24, 262_144, 1, 2048, 8);
        assert_eq!(logits_elems, 24 * 262_144);
        assert_eq!(block_elems, 24 * 32_768);
        assert_eq!(cand_elems, INDEXER_L2_SUBBATCH_CAND_ELEMS);
        let p7_bytes = logits_elems * 4 + block_elems * 4 + cand_elems * 8;
        let legacy_bytes = (2048 * 36_864 * 4) + (2048 * 4_608 * 4) + (2048 * 2048 * 8 * 8);
        assert_eq!(p7_bytes, 43 * 1024 * 1024);
        assert_eq!(legacy_bytes, 580 * 1024 * 1024);
        assert_eq!(legacy_bytes - p7_bytes, 537 * 1024 * 1024);

        // Verify EVERY dense & candidate sub-batch up to 262,144 fits inside preallocated caps!
        for &max_vis in &[2_048usize, 17_408, 34_816, 65_536, 121_811, 243_622, 262_144] {
            let q_sub = indexer_prefill_subbatch_rows(
                4_096,
                max_vis * 4,
                64,
                16,
                INDEXER_L2_SUBBATCH_MAX_ROWS,
            );
            assert!(q_sub * max_vis <= logits_elems);
            assert!(q_sub * max_vis.div_ceil(8) <= block_elems);
        }
    }

    #[test]
    fn v21_p7_indexer_l2_subbatch_bit_exact_and_zero_realloc() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            return;
        }

        let max_model_len = 262_144usize;
        let mut cfg = test_workspace_cfg(32, max_model_len);
        cfg.max_tokens = 4_096;
        cfg.max_reqs = 4;
        cfg.candidate_topk_blocks = 2048;
        cfg.candidate_block_size = 8;
        cfg.indexer_topk = 512;

        let kernels_p7 = CudaAttentionKernels::new(cfg.clone()).unwrap();
        kernels_p7
            .reserve_indexer_scratch_subbatched(24, max_model_len, 1)
            .unwrap();
        let caps_before = kernels_p7.indexer_scratch_caps_for_test();
        assert_eq!(
            caps_before,
            (24 * max_model_len, 24 * (max_model_len / 8), INDEXER_L2_SUBBATCH_CAND_ELEMS)
        );
        let kernels_mono = CudaAttentionKernels::new(cfg.clone()).unwrap();
        let stream = OwnedStream::new();

        // Populate 544 physical pages (34,816 unique compressed keys) via real `indexer_k_norm_rope_store`.
        let num_phys_keys = 34_816usize;
        let num_phys_pages = num_phys_keys / SWA_PAGE_TOKENS;
        let d_k_cache = DevBuf::new(num_phys_pages * SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW);
        let d_k_norm = DevBuf::new(128 * 4);
        d_k_norm.upload(&vec![1.0f32; 128]);
        let page_perm: Vec<i32> = (0..num_phys_pages as i32).rev().collect();
        {
            let k_pre: Vec<f32> = (0..num_phys_keys * 128)
                .map(|i| det_val(i + 71_000))
                .collect();
            let k_pos: Vec<i64> = (0..num_phys_keys as i64).collect();
            let k_slots: Vec<i64> = (0..num_phys_keys)
                .map(|s| {
                    (page_perm[s / SWA_PAGE_TOKENS] as i64) * (SWA_PAGE_TOKENS as i64)
                        + (s % SWA_PAGE_TOKENS) as i64
                })
                .collect();
            let d_k_pre = DevBuf::new(k_pre.len() * 4);
            let d_k_pos = DevBuf::new(k_pos.len() * 8);
            let d_k_slots = DevBuf::new(k_slots.len() * 8);
            d_k_pre.upload(&k_pre);
            d_k_pos.upload(&k_pos);
            d_k_slots.upload(&k_slots);
            kernels_p7
                .indexer_k_norm_rope_store(
                    stream.0,
                    d_k_pre.ptr,
                    d_k_norm.ptr,
                    d_k_pos.ptr,
                    d_k_slots.ptr,
                    d_k_cache.ptr,
                    num_phys_keys,
                    1,
                    false,
                    false,
                    SWA_PAGE_TOKENS,
                    SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
                )
                .unwrap();
            stream.sync();
        }

        // Quantize 4096 realistic FP8 Q + weight rows once for both L20 (q1) and L24 (q2).
        let max_q = 4_096usize;
        let d_q1_fp8 = DevBuf::new(max_q * 32 * 128);
        let d_w1 = DevBuf::new(max_q * 32 * 4);
        let d_q2_fp8 = DevBuf::new(max_q * 32 * 128);
        let d_w2 = DevBuf::new(max_q * 32 * 4);
        {
            let q1_raw: Vec<bf16> = (0..max_q * 32 * 128)
                .map(|i| bf16::from_f32(det_val(i + 301_000)))
                .collect();
            let q2_raw: Vec<bf16> = (0..max_q * 32 * 128)
                .map(|i| bf16::from_f32(det_val(i + 901_000)))
                .collect();
            let w1_raw: Vec<f32> = (0..max_q * 32)
                .map(|i| det_val(i + 1_500_000).abs() + 0.1)
                .collect();
            let w2_raw: Vec<f32> = (0..max_q * 32)
                .map(|i| det_val(i + 1_700_000).abs() + 0.1)
                .collect();
            let q_pos: Vec<i64> = (0..max_q as i64).map(|i| 20_000 + i).collect();
            let d_q_raw = DevBuf::new(q1_raw.len() * 2);
            let d_w_raw = DevBuf::new(w1_raw.len() * 4);
            let d_q_pos = DevBuf::new(q_pos.len() * 8);
            d_q_pos.upload(&q_pos);

            d_q_raw.upload(&q1_raw);
            d_w_raw.upload(&w1_raw);
            kernels_p7
                .indexer_q_rope_quant(
                    stream.0,
                    d_q_raw.ptr,
                    d_w_raw.ptr,
                    d_q_pos.ptr,
                    d_q1_fp8.ptr,
                    d_w1.ptr,
                    max_q,
                    1,
                    false,
                )
                .unwrap();

            d_q_raw.upload(&q2_raw);
            d_w_raw.upload(&w2_raw);
            kernels_p7
                .indexer_q_rope_quant(
                    stream.0,
                    d_q_raw.ptr,
                    d_w_raw.ptr,
                    d_q_pos.ptr,
                    d_q2_fp8.ptr,
                    d_w2.ptr,
                    max_q,
                    1,
                    false,
                )
                .unwrap();
            stream.sync();
        }

        // Build block table covering all 4096 logical pages (262,144 tokens) across 3 requests.
        let bt_stride = cfg.block_table_stride;
        let mut bt = vec![0i32; 3 * bt_stride];
        for r in 0..3usize {
            for p in 0..bt_stride {
                bt[r * bt_stride + p] = page_perm[(p + r * 37) % num_phys_pages];
            }
        }
        let d_bt = DevBuf::new(bt.len() * 4);
        d_bt.upload(&bt);

        let d_cand_p7 = DevBuf::new(max_q * cfg.candidate_topk_blocks * 4);
        let d_l20_p7 = DevBuf::new(max_q * cfg.indexer_topk * 4);
        let d_l24_p7 = DevBuf::new(max_q * cfg.indexer_topk * 4);
        let d_cand_mono = DevBuf::new(max_q * cfg.candidate_topk_blocks * 4);
        let d_l20_mono = DevBuf::new(max_q * cfg.indexer_topk * 4);
        let d_l24_mono = DevBuf::new(max_q * cfg.indexer_topk * 4);

        // Parity cases: (label, cu_seqlens_q, seq_lens, max_seq_len, compress_ratio).
        // - 2048 at 20K (single-req, dense q_sub=192, cand q_sub=128)
        // - 2670 at 34.8K (dense q_sub=64 w/ 46-row tail, cand q_sub=128 w/ 110-row tail)
        // - 4096 at 18.4K multi-req (3 reqs, BOTH cr=4 dense AND cr=1 dense + cand!)
        let parity_cases: &[(&str, &[i32], &[i32], usize, usize)] = &[
            ("pp2048_20k_cr1", &[0, 2048], &[20_480], 20_480, 1),
            ("pp2670_34k_cr1", &[0, 2670], &[34_816], 34_816, 1),
            ("pp4096_18k_3req_cr4", &[0, 1000, 2700, 4096], &[1000, 14_000, 18_432], 18_432, 4),
            ("pp4096_18k_3req_cr1", &[0, 1000, 2700, 4096], &[1000, 14_000, 18_432], 18_432, 1),
        ];

        for &(label, cu_h, seq_h, max_seq, cr) in parity_cases {
            let num_tokens = *cu_h.last().unwrap() as usize;
            let num_reqs = seq_h.len();
            let d_cu = DevBuf::new(cu_h.len() * 4);
            let d_seq = DevBuf::new(seq_h.len() * 4);
            let slots_h: Vec<i64> = (0..num_tokens as i64).collect();
            let d_slots = DevBuf::new(slots_h.len() * 8);
            d_cu.upload(cu_h);
            d_seq.upload(seq_h);
            d_slots.upload(&slots_h);

            let poison_cand = vec![-777i32; num_tokens * cfg.candidate_topk_blocks];
            let poison_topk = vec![-777i32; num_tokens * cfg.indexer_topk];
            d_cand_p7.upload(&poison_cand);
            d_l20_p7.upload(&poison_topk);
            d_l24_p7.upload(&poison_topk);
            d_cand_mono.upload(&poison_cand);
            d_l20_mono.upload(&poison_topk);
            d_l24_mono.upload(&poison_topk);

            let p_l20_p7 = IndexerStepParams {
                index_q_fp8: d_q1_fp8.ptr,
                index_weights: d_w1.ptr,
                index_k_cache: d_k_cache.ptr,
                out_topk_indices: d_l20_p7.ptr,
                candidate_blocks: if cr == 1 { d_cand_p7.ptr } else { DevicePtr::NULL },
                cu_seqlens_q: d_cu.ptr,
                seq_lens: d_seq.ptr,
                block_tables: d_bt.ptr,
                slot_mapping: d_slots.ptr,
                num_tokens,
                num_reqs,
                is_causal: true,
                compress_ratio: cr,
                max_seq_len: max_seq,
                is_candidate_source: cr == 1,
                topk: cfg.indexer_topk,
                block_table_stride: bt_stride,
                k_page_tokens: SWA_PAGE_TOKENS,
                k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
            };
            let p_l20_mono = IndexerStepParams {
                out_topk_indices: d_l20_mono.ptr,
                candidate_blocks: if cr == 1 { d_cand_mono.ptr } else { DevicePtr::NULL },
                ..p_l20_p7.clone()
            };

            kernels_p7.sparse_indexer_topk_full(stream.0, &p_l20_p7).unwrap();
            kernels_mono
                .sparse_indexer_topk_full_monolithic_for_test(stream.0, &p_l20_mono)
                .unwrap();

            if cr == 1 {
                let p_l24_p7 = IndexerStepParams {
                    index_q_fp8: d_q2_fp8.ptr,
                    index_weights: d_w2.ptr,
                    out_topk_indices: d_l24_p7.ptr,
                    candidate_blocks: d_cand_p7.ptr,
                    is_candidate_source: false,
                    ..p_l20_p7.clone()
                };
                let p_l24_mono = IndexerStepParams {
                    out_topk_indices: d_l24_mono.ptr,
                    candidate_blocks: d_cand_mono.ptr,
                    ..p_l24_p7.clone()
                };
                kernels_p7.sparse_indexer_topk_full(stream.0, &p_l24_p7).unwrap();
                kernels_mono
                    .sparse_indexer_topk_full_monolithic_for_test(stream.0, &p_l24_mono)
                    .unwrap();
            }
            stream.sync();

            let l20_p7 = d_l20_p7.download::<i32>(num_tokens * cfg.indexer_topk);
            let l20_mono = d_l20_mono.download::<i32>(num_tokens * cfg.indexer_topk);
            assert_eq!(l20_p7, l20_mono, "{label}: dense top-K mismatch (subbatch vs monolithic)");

            if cr == 1 {
                let cand_p7 = d_cand_p7.download::<i32>(num_tokens * cfg.candidate_topk_blocks);
                let cand_mono = d_cand_mono.download::<i32>(num_tokens * cfg.candidate_topk_blocks);
                assert_eq!(
                    cand_p7, cand_mono,
                    "{label}: candidate_blocks mismatch (subbatch vs monolithic)"
                );
                let l24_p7 = d_l24_p7.download::<i32>(num_tokens * cfg.indexer_topk);
                let l24_mono = d_l24_mono.download::<i32>(num_tokens * cfg.indexer_topk);
                assert_eq!(
                    l24_p7, l24_mono,
                    "{label}: candidate-masked L24 top-K mismatch (subbatch vs monolithic)"
                );
            }
        }

        // Non-8 `candidate_block_size = 4` (!fuse_block_reduce) multi-sub-batch parity check
        // (`nt = 320`, `max_seq = 16_384` -> `q_sub = 256`, exercising `[0..256)` + `[256..320)`).
        {
            let mut cfg4 = cfg.clone();
            cfg4.candidate_block_size = 4;
            cfg4.max_tokens = 384;
            let k4_p7 = CudaAttentionKernels::new(cfg4.clone()).unwrap();
            k4_p7.reserve_indexer_scratch_subbatched(24, 16_384, 1).unwrap();
            let caps4_before = k4_p7.indexer_scratch_caps_for_test();
            let k4_mono = CudaAttentionKernels::new(cfg4.clone()).unwrap();
            let nt = 320usize;
            let d_cu = DevBuf::new(8);
            let d_seq = DevBuf::new(4);
            let d_slots = DevBuf::new(nt * 8);
            d_cu.upload(&[0i32, nt as i32]);
            d_seq.upload(&[16_384i32]);
            d_slots.upload(&(0..nt as i64).collect::<Vec<_>>());
            let p4_p7 = IndexerStepParams {
                index_q_fp8: d_q1_fp8.ptr,
                index_weights: d_w1.ptr,
                index_k_cache: d_k_cache.ptr,
                out_topk_indices: d_l20_p7.ptr,
                candidate_blocks: d_cand_p7.ptr,
                cu_seqlens_q: d_cu.ptr,
                seq_lens: d_seq.ptr,
                block_tables: d_bt.ptr,
                slot_mapping: d_slots.ptr,
                num_tokens: nt,
                num_reqs: 1,
                is_causal: true,
                compress_ratio: 1,
                max_seq_len: 16_384,
                is_candidate_source: true,
                topk: cfg4.indexer_topk,
                block_table_stride: bt_stride,
                k_page_tokens: SWA_PAGE_TOKENS,
                k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
            };
            let p4_mono = IndexerStepParams {
                out_topk_indices: d_l20_mono.ptr,
                candidate_blocks: d_cand_mono.ptr,
                ..p4_p7.clone()
            };
            k4_p7.sparse_indexer_topk_full(stream.0, &p4_p7).unwrap();
            k4_mono
                .sparse_indexer_topk_full_monolithic_for_test(stream.0, &p4_mono)
                .unwrap();
            stream.sync();
            assert_eq!(
                k4_p7.indexer_scratch_caps_for_test(),
                caps4_before,
                "non-8 block_size=4 sub-batching must not realloc"
            );
            assert_eq!(
                d_cand_p7.download::<i32>(nt * cfg4.candidate_topk_blocks),
                d_cand_mono.download::<i32>(nt * cfg4.candidate_topk_blocks),
                "non-8 block_size=4 candidate_blocks mismatch"
            );
            assert_eq!(
                d_l20_p7.download::<i32>(nt * cfg4.indexer_topk),
                d_l20_mono.download::<i32>(nt * cfg4.indexer_topk),
                "non-8 block_size=4 topk mismatch"
            );
        }

        // AgentX 244K (`243,622`) zero-realloc smoke + bounds check across cr=4, dense source, and candidate-masked.
        {
            let ax_seq = 243_622usize;
            let nt = 2_670usize;
            let d_cu = DevBuf::new(8);
            let d_seq = DevBuf::new(4);
            let d_slots = DevBuf::new(nt * 8);
            d_cu.upload(&[0i32, nt as i32]);
            d_seq.upload(&[ax_seq as i32]);
            d_slots.upload(&(0..nt as i64).collect::<Vec<_>>());

            let p_l14 = IndexerStepParams {
                index_q_fp8: d_q1_fp8.ptr,
                index_weights: d_w1.ptr,
                index_k_cache: d_k_cache.ptr,
                out_topk_indices: d_l20_p7.ptr,
                candidate_blocks: DevicePtr::NULL,
                cu_seqlens_q: d_cu.ptr,
                seq_lens: d_seq.ptr,
                block_tables: d_bt.ptr,
                slot_mapping: d_slots.ptr,
                num_tokens: nt,
                num_reqs: 1,
                is_causal: true,
                compress_ratio: 4,
                max_seq_len: ax_seq,
                is_candidate_source: false,
                topk: cfg.indexer_topk,
                block_table_stride: bt_stride,
                k_page_tokens: SWA_PAGE_TOKENS,
                k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
            };
            let p_l20 = IndexerStepParams {
                candidate_blocks: d_cand_p7.ptr,
                compress_ratio: 1,
                is_candidate_source: true,
                ..p_l14.clone()
            };
            let p_l24 = IndexerStepParams {
                index_q_fp8: d_q2_fp8.ptr,
                index_weights: d_w2.ptr,
                out_topk_indices: d_l24_p7.ptr,
                is_candidate_source: false,
                ..p_l20.clone()
            };
            kernels_p7.sparse_indexer_topk_full(stream.0, &p_l14).unwrap();
            kernels_p7.sparse_indexer_topk_full(stream.0, &p_l20).unwrap();
            kernels_p7.sparse_indexer_topk_full(stream.0, &p_l24).unwrap();
            stream.sync();

            let l20_out = d_l20_p7.download::<i32>(nt * cfg.indexer_topk);
            let l24_out = d_l24_p7.download::<i32>(nt * cfg.indexer_topk);
            for &row in &[0usize, 15, 16, 1335, 2669] {
                let vis = ax_seq - nt + row + 1;
                let r20 = &l20_out[row * cfg.indexer_topk..(row + 1) * cfg.indexer_topk];
                let r24 = &l24_out[row * cfg.indexer_topk..(row + 1) * cfg.indexer_topk];
                assert!(
                    r20.iter().all(|&v| v >= 0 && (v as usize) < vis),
                    "AgentX 244K L20 row {row} out-of-range key"
                );
                assert!(
                    r24.iter().all(|&v| v >= 0 && (v as usize) < vis),
                    "AgentX 244K L24 row {row} out-of-range key"
                );
            }
        }

        // Regression test for eager multi-turn prefill chunks (`num_tokens = 28, 32` in `25..=32`)
        // at `243,622` and `262,144` AFTER capturing an `r = 24` decode CUDA graph:
        // must sub-batch without reallocating/freeing `logits_dev`/`block_scores_dev` (zero UAF on
        // subsequent `g24` replay), match monolithic bit-for-bit, and still fail loudly if an
        // unreserved `28`-row shape is attempted during CUDA graph capture.
        {
            let sync_default_h2d = || {
                ffi::cuda_check(unsafe { ffi::dsv4_attn_stream_sync(0) }, "p7_sync_h2d").unwrap();
            };
            let d_cu_24 = DevBuf::new(8);
            let d_seq_24 = DevBuf::new(4);
            let d_slots_24 = DevBuf::new(24 * 8);
            d_cu_24.upload(&[0i32, 24]);
            d_seq_24.upload(&[262_144i32]);
            d_slots_24.upload(&(0..24i64).collect::<Vec<_>>());
            sync_default_h2d();
            let p_g24_l20 = IndexerStepParams {
                index_q_fp8: d_q1_fp8.ptr,
                index_weights: d_w1.ptr,
                index_k_cache: d_k_cache.ptr,
                out_topk_indices: d_l20_p7.ptr,
                candidate_blocks: d_cand_p7.ptr,
                cu_seqlens_q: d_cu_24.ptr,
                seq_lens: d_seq_24.ptr,
                block_tables: d_bt.ptr,
                slot_mapping: d_slots_24.ptr,
                num_tokens: 24,
                num_reqs: 1,
                is_causal: false,
                compress_ratio: 1,
                max_seq_len: 262_144,
                is_candidate_source: true,
                topk: cfg.indexer_topk,
                block_table_stride: bt_stride,
                k_page_tokens: SWA_PAGE_TOKENS,
                k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
            };
            let p_g24_l24 = IndexerStepParams {
                index_q_fp8: d_q2_fp8.ptr,
                index_weights: d_w2.ptr,
                out_topk_indices: d_l24_p7.ptr,
                is_candidate_source: false,
                ..p_g24_l20.clone()
            };
            ffi::cuda_check(
                unsafe { ffi::dsv4_attn_stream_begin_capture(stream.0 .0) },
                "p7_g24_begin_capture",
            )
            .unwrap();
            kernels_p7.sparse_indexer_topk_full(stream.0, &p_g24_l20).unwrap();
            kernels_p7.sparse_indexer_topk_full(stream.0, &p_g24_l24).unwrap();
            let mut g24_exec = 0u64;
            ffi::cuda_check(
                unsafe { ffi::dsv4_attn_stream_end_capture_instantiate(stream.0 .0, &mut g24_exec) },
                "p7_g24_end_capture",
            )
            .unwrap();

            for &seq in &[243_622usize, 262_144usize] {
                for &nt in &[28usize, 32usize] {
                    let d_cu = DevBuf::new(8);
                    let d_seq = DevBuf::new(4);
                    let d_slots = DevBuf::new(nt * 8);
                    d_cu.upload(&[0i32, nt as i32]);
                    d_seq.upload(&[seq as i32]);
                    d_slots.upload(&(0..nt as i64).collect::<Vec<_>>());

                    let poison_cand = vec![-777i32; nt * cfg.candidate_topk_blocks];
                    let poison_topk = vec![-777i32; nt * cfg.indexer_topk];
                    d_cand_p7.upload(&poison_cand);
                    d_l20_p7.upload(&poison_topk);
                    d_l24_p7.upload(&poison_topk);
                    d_cand_mono.upload(&poison_cand);
                    d_l20_mono.upload(&poison_topk);
                    d_l24_mono.upload(&poison_topk);
                    sync_default_h2d();

                    let p_l20_p7 = IndexerStepParams {
                        index_q_fp8: d_q1_fp8.ptr,
                        index_weights: d_w1.ptr,
                        index_k_cache: d_k_cache.ptr,
                        out_topk_indices: d_l20_p7.ptr,
                        candidate_blocks: d_cand_p7.ptr,
                        cu_seqlens_q: d_cu.ptr,
                        seq_lens: d_seq.ptr,
                        block_tables: d_bt.ptr,
                        slot_mapping: d_slots.ptr,
                        num_tokens: nt,
                        num_reqs: 1,
                        is_causal: true,
                        compress_ratio: 1,
                        max_seq_len: seq,
                        is_candidate_source: true,
                        topk: cfg.indexer_topk,
                        block_table_stride: bt_stride,
                        k_page_tokens: SWA_PAGE_TOKENS,
                        k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
                    };
                    let p_l20_mono = IndexerStepParams {
                        out_topk_indices: d_l20_mono.ptr,
                        candidate_blocks: d_cand_mono.ptr,
                        ..p_l20_p7.clone()
                    };
                    let p_l24_p7 = IndexerStepParams {
                        index_q_fp8: d_q2_fp8.ptr,
                        index_weights: d_w2.ptr,
                        out_topk_indices: d_l24_p7.ptr,
                        candidate_blocks: d_cand_p7.ptr,
                        is_candidate_source: false,
                        ..p_l20_p7.clone()
                    };
                    let p_l24_mono = IndexerStepParams {
                        out_topk_indices: d_l24_mono.ptr,
                        candidate_blocks: d_cand_mono.ptr,
                        ..p_l24_p7.clone()
                    };

                    kernels_p7.sparse_indexer_topk_full(stream.0, &p_l20_p7).unwrap();
                    kernels_p7.sparse_indexer_topk_full(stream.0, &p_l24_p7).unwrap();
                    kernels_mono
                        .sparse_indexer_topk_full_monolithic_for_test(stream.0, &p_l20_mono)
                        .unwrap();
                    kernels_mono
                        .sparse_indexer_topk_full_monolithic_for_test(stream.0, &p_l24_mono)
                        .unwrap();
                    stream.sync();

                    assert_eq!(
                        kernels_p7.indexer_scratch_caps_for_test(),
                        caps_before,
                        "eager nt={nt} seq={seq} must sub-batch without reallocating reserved scratch"
                    );
                    assert_eq!(
                        d_cand_p7.download::<i32>(nt * cfg.candidate_topk_blocks),
                        d_cand_mono.download::<i32>(nt * cfg.candidate_topk_blocks),
                        "eager nt={nt} seq={seq} L20 candidate_blocks mismatch"
                    );
                    assert_eq!(
                        d_l20_p7.download::<i32>(nt * cfg.indexer_topk),
                        d_l20_mono.download::<i32>(nt * cfg.indexer_topk),
                        "eager nt={nt} seq={seq} L20 topk mismatch"
                    );
                    assert_eq!(
                        d_l24_p7.download::<i32>(nt * cfg.indexer_topk),
                        d_l24_mono.download::<i32>(nt * cfg.indexer_topk),
                        "eager nt={nt} seq={seq} L24 topk mismatch"
                    );

                    // Unreserved `nt = 28` during CUDA graph capture MUST still fail loudly!
                    if seq == 262_144 && nt == 28 {
                        let cap_stream = OwnedStream::new();
                        ffi::cuda_check(
                            unsafe { ffi::dsv4_attn_stream_begin_capture(cap_stream.0 .0) },
                            "p7_unreserved_cap_begin",
                        )
                        .unwrap();
                        let cap_res = kernels_p7.sparse_indexer_topk_full(cap_stream.0, &p_l20_p7);
                        let mut dummy_exec = 0u64;
                        let _ = unsafe {
                            ffi::dsv4_attn_stream_end_capture_instantiate(
                                cap_stream.0 .0,
                                &mut dummy_exec,
                            )
                        };
                        if dummy_exec != 0 {
                            unsafe {
                                let _ = ffi::dsv4_attn_graph_destroy(dummy_exec);
                            }
                        }
                        assert!(
                            cap_res.is_err(),
                            "capturing unreserved nt=28 seq=262144 must fail loudly via check_not_capturing"
                        );
                    }
                }
            }

            // Replay captured `g24` AFTER `nt = 28, 32` eager calls -> proves zero CUDA Graph UAF!
            d_l20_p7.upload(&vec![-777i32; 24 * cfg.indexer_topk]);
            d_l24_p7.upload(&vec![-777i32; 24 * cfg.indexer_topk]);
            sync_default_h2d();
            ffi::cuda_check(
                unsafe { ffi::dsv4_attn_graph_launch(g24_exec, stream.0 .0) },
                "p7_g24_graph_launch_after_eager_28_32",
            )
            .unwrap();
            stream.sync();
            let g24_l20 = d_l20_p7.download::<i32>(24 * cfg.indexer_topk);
            let g24_l24 = d_l24_p7.download::<i32>(24 * cfg.indexer_topk);
            assert!(g24_l20.iter().all(|&v| v >= 0 && (v as usize) < 262_144));
            assert!(g24_l24.iter().all(|&v| v >= 0 && (v as usize) < 262_144));
            unsafe {
                let _ = ffi::dsv4_attn_graph_destroy(g24_exec);
            }
        }

        // Prove ZERO late `cudaMalloc` realloc across ALL 20K / 34.8K / 18K / 244K / 262K prefill shapes!
        assert_eq!(
            kernels_p7.indexer_scratch_caps_for_test(),
            caps_before,
            "P7 L2 sub-batching must never trigger late cudaMalloc realloc up to 244K"
        );

        // Optional cold-L2 microbench (`DSV4_P7_BENCH=1`, test-only).
        if std::env::var("DSV4_P7_BENCH").ok().as_deref() == Some("1") {
            struct P7Event(u64);
            impl P7Event {
                fn new() -> Self {
                    let mut raw = 0u64;
                    ffi::cuda_check(
                        unsafe { ffi::dsv4_attn_event_create_timed(&mut raw) },
                        "p7_event_create",
                    )
                    .unwrap();
                    Self(raw)
                }
                fn record(&self, s: CudaStream) {
                    ffi::cuda_check(unsafe { ffi::dsv4_attn_event_record(self.0, s.0) }, "rec")
                        .unwrap();
                }
                fn sync(&self) {
                    ffi::cuda_check(unsafe { ffi::dsv4_attn_event_sync(self.0) }, "sync").unwrap();
                }
                fn elapsed_ms(a: &Self, b: &Self) -> f32 {
                    let mut ms = 0.0f32;
                    ffi::cuda_check(
                        unsafe { ffi::dsv4_attn_event_elapsed_ms(a.0, b.0, &mut ms) },
                        "elapsed",
                    )
                    .unwrap();
                    ms
                }
            }
            impl Drop for P7Event {
                fn drop(&mut self) {
                    unsafe {
                        let _ = ffi::dsv4_attn_event_destroy(self.0);
                    }
                }
            }

            let l2_flush_bytes = 48usize * 1024 * 1024;
            let d_flush = DevBuf::new(l2_flush_bytes);
            let ev0 = P7Event::new();
            let ev1 = P7Event::new();
            let time_cold = |f: &dyn Fn()| -> f32 {
                for _ in 0..3 {
                    f();
                }
                stream.sync();
                let mut samples = Vec::with_capacity(9);
                for it in 0..9 {
                    ffi::cuda_check(
                        unsafe {
                            ffi::dsv4_attn_memset_async(
                                d_flush.ptr.0,
                                (it & 0xff) as i32,
                                l2_flush_bytes,
                                stream.0 .0,
                            )
                        },
                        "p7_l2_flush",
                    )
                    .unwrap();
                    ev0.record(stream.0);
                    f();
                    ev1.record(stream.0);
                    ev1.sync();
                    samples.push(P7Event::elapsed_ms(&ev0, &ev1) * 1000.0);
                }
                samples.sort_by(|a, b| a.total_cmp(b));
                samples[samples.len() / 2]
            };

            let d_cu = DevBuf::new(8);
            let d_seq = DevBuf::new(4);
            let d_slots = DevBuf::new(max_q * 8);
            d_slots.upload(&(0..max_q as i64).collect::<Vec<_>>());

            for &(name, nt, seq, cr, is_src, use_cand, bench_mono) in &[
                ("34.8K_cr4_4096", 4096usize, 34_816usize, 4usize, false, false, true),
                ("34.8K_dense_2670", 2670, 34_816, 1, true, false, true),
                ("34.8K_cand_2670", 2670, 34_816, 1, false, true, true),
                ("244K_cr4_4096", 4096, 243_622, 4, false, false, false),
                ("244K_dense_2670", 2670, 243_622, 1, true, false, false),
                ("244K_cand_2670", 2670, 243_622, 1, false, true, false),
            ] {
                d_cu.upload(&[0i32, nt as i32]);
                d_seq.upload(&[seq as i32]);
                let p = IndexerStepParams {
                    index_q_fp8: if use_cand { d_q2_fp8.ptr } else { d_q1_fp8.ptr },
                    index_weights: if use_cand { d_w2.ptr } else { d_w1.ptr },
                    index_k_cache: d_k_cache.ptr,
                    out_topk_indices: if use_cand { d_l24_p7.ptr } else { d_l20_p7.ptr },
                    candidate_blocks: if is_src || use_cand {
                        d_cand_p7.ptr
                    } else {
                        DevicePtr::NULL
                    },
                    cu_seqlens_q: d_cu.ptr,
                    seq_lens: d_seq.ptr,
                    block_tables: d_bt.ptr,
                    slot_mapping: d_slots.ptr,
                    num_tokens: nt,
                    num_reqs: 1,
                    is_causal: true,
                    compress_ratio: cr,
                    max_seq_len: seq,
                    is_candidate_source: is_src,
                    topk: cfg.indexer_topk,
                    block_table_stride: bt_stride,
                    k_page_tokens: SWA_PAGE_TOKENS,
                    k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
                };
                if use_cand {
                    let p_seed = IndexerStepParams {
                        index_q_fp8: d_q1_fp8.ptr,
                        index_weights: d_w1.ptr,
                        out_topk_indices: d_l20_p7.ptr,
                        candidate_blocks: d_cand_p7.ptr,
                        is_candidate_source: true,
                        ..p.clone()
                    };
                    kernels_p7.sparse_indexer_topk_full(stream.0, &p_seed).unwrap();
                    stream.sync();
                }
                let p7_us = time_cold(&|| {
                    kernels_p7.sparse_indexer_topk_full(stream.0, &p).unwrap();
                });
                if bench_mono {
                    let mono_us = time_cold(&|| {
                        kernels_mono
                            .sparse_indexer_topk_full_monolithic_for_test(stream.0, &p)
                            .unwrap();
                    });
                    println!(
                        "DSV4_P7_BENCH {:<20} mono={:>8.1} us  p7={:>8.1} us  speedup={:.3}x",
                        name,
                        mono_us,
                        p7_us,
                        mono_us / p7_us.max(1e-6)
                    );
                } else {
                    println!("DSV4_P7_BENCH {:<20} p7={:>8.1} us", name, p7_us);
                }
            }
        }
    }

    #[test]
    fn gpu_v21_w5p1_sparse_mla_prefill_barsync_parity_and_bench() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            return;
        }
        let local_heads = 32usize;
        let local_groups = 4usize;
        let heads_per_group = 8usize;
        let head_dim = 512usize;
        let bmm1_scale = (head_dim as f32).powf(-0.5);

        let mut cfg = test_workspace_cfg(local_heads, 16_384);
        cfg.max_tokens = 256;
        let kernels = CudaAttentionKernels::new(cfg).unwrap();
        let stream = OwnedStream::new();

        let make_528b_cache = |pages: usize, pt: usize, seed: usize| -> Vec<u8> {
            let page_stride = pt * SWA_KV_BYTES_PER_TOKEN;
            let mut buf = vec![0u8; pages * page_stride];
            for p in 0..pages {
                let pbase = p * page_stride;
                let data_bytes = pt * head_dim;
                for i in 0..data_bytes {
                    // Strictly finite signed FP8 E4M3FN: exp in [4..7] (zero 0x7F/0xFF NaN).
                    let h = i.wrapping_mul(41) ^ p.wrapping_mul(137) ^ seed;
                    let sign = ((h >> 6) as u8) & 0x80;
                    let mag = (h as u8) & 0x1F;
                    buf[pbase + i] = sign | 0x20 | mag;
                }
                for i in 0..(pt * 16) {
                    buf[pbase + data_bytes + i] = 122u8 + ((i + p * 3 + seed) % 9) as u8;
                }
            }
            buf
        };

        // Part A: FP32 CPU reference parity + CUDA Graph determinism for 32h `bar.sync 1/2, 128`
        // across both head-groups (`hb_local = 0` heads 0..15 and `hb_local = 1` heads 16..31)
        // and non-32-aligned `local_heads = 24`.
        let swa_pages = 8usize;
        let cmp_pt = 32usize;
        let cmp_pages = 16usize;
        let swa_host = make_528b_cache(swa_pages, SWA_PAGE_TOKENS, 17);
        let cmp_host = make_528b_cache(cmp_pages, cmp_pt, 53);
        let d_swa = DevBuf::new(swa_host.len());
        let d_cmp = DevBuf::new(cmp_host.len());
        d_swa.upload(&swa_host);
        d_cmp.upload(&cmp_host);

        let sink_h: Vec<f32> = (0..local_heads).map(|h| -1.2 + 0.06 * h as f32).collect();
        let d_sink = DevBuf::new(local_heads * 4);
        d_sink.upload(&sink_h);

        let rows = 64usize;
        let swa_stride = 128usize;
        let cmp_stride = 256usize;
        let bt_stride = 16usize;
        let q_h: Vec<bf16> = (0..rows * local_heads * head_dim)
            .map(|i| bf16::from_f32((((i * 31 + (i >> 4)) % 83) as f32 - 41.0) * 0.02))
            .collect();
        let pos_h: Vec<i64> = (0..rows).map(|t| (t + 64) as i64).collect();
        let t2r_h = vec![0i32; rows];
        let bt_h: Vec<i32> = (0..bt_stride).map(|pg| (bt_stride - 1 - pg) as i32).collect();
        let mut swa_idx_h = vec![-1i32; rows * swa_stride];
        let mut swa_lens_h = vec![0i32; rows];
        let mut cmp_idx_h = vec![-1i32; rows * cmp_stride];
        for t in 0..rows {
            let slen = 32 + (t % 97);
            swa_lens_h[t] = slen as i32;
            for j in 0..slen {
                swa_idx_h[t * swa_stride + j] = ((t * 5 + j * 3) % (swa_pages * SWA_PAGE_TOKENS)) as i32;
            }
            let clen = 64 + ((t * 11) % 192);
            for j in 0..clen {
                cmp_idx_h[t * cmp_stride + j] = ((j * 7 + t * 3) % (cmp_pages * cmp_pt)) as i32;
            }
        }

        let d_q = DevBuf::new(rows * local_heads * head_dim * 2);
        let d_out = DevBuf::new(rows * local_heads * head_dim * 2);
        let d_pos = DevBuf::new(rows * 8);
        let d_t2r = DevBuf::new(rows * 4);
        let d_bt = DevBuf::new(bt_h.len() * 4);
        let d_swa_idx = DevBuf::new(swa_idx_h.len() * 4);
        let d_swa_lens = DevBuf::new(swa_lens_h.len() * 4);
        let d_cmp_idx = DevBuf::new(cmp_idx_h.len() * 4);
        d_q.upload(&q_h);
        d_pos.upload(&pos_h);
        d_t2r.upload(&t2r_h);
        d_bt.upload(&bt_h);
        d_swa_idx.upload(&swa_idx_h);
        d_swa_lens.upload(&swa_lens_h);
        d_cmp_idx.upload(&cmp_idx_h);

        let params = SparseMlaParams {
            q: d_q.ptr,
            swa_kv_cache: d_swa.ptr,
            swa_indices: d_swa_idx.ptr,
            swa_lens: d_swa_lens.ptr,
            swa_stride,
            swa_page_tokens: SWA_PAGE_TOKENS,
            swa_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
            cmp_kv_cache: d_cmp.ptr,
            cmp_indices: d_cmp_idx.ptr,
            cmp_block_table: d_bt.ptr,
            token_to_req: d_t2r.ptr,
            cmp_stride,
            cmp_bt_stride: bt_stride,
            cmp_page_tokens: cmp_pt,
            cmp_page_stride_bytes: cmp_pt * SWA_KV_BYTES_PER_TOKEN,
            cmp_indices_are_global: false,
            attn_sink: d_sink.ptr,
            out_o: d_out.ptr,
            num_tokens: rows,
            local_heads,
            num_splits: 1,
            bmm1_scale,
        };
        kernels.sparse_mla_forward(stream.0, &params).unwrap();
        stream.sync();
        let gpu_out = d_out.download::<bf16>(rows * local_heads * head_dim);

        // Verify sampled tokens across BOTH head-groups (`h=0, 15, 16, 31`) against FP32 CPU ref.
        for &t in &[0usize, 19, 41, 63] {
            let slen = swa_lens_h[t] as usize;
            let mut kv_rows = Vec::with_capacity(slen + cmp_stride);
            for j in 0..slen {
                let slot = swa_idx_h[t * swa_stride + j] as usize;
                kv_rows.push(decode_528b_row_cpu(&swa_host, slot, SWA_PAGE_TOKENS));
            }
            for j in 0..cmp_stride {
                let idx = cmp_idx_h[t * cmp_stride + j];
                if idx >= 0 {
                    let pg = (idx as usize) / cmp_pt;
                    let rw = (idx as usize) % cmp_pt;
                    let phys_slot = (bt_h[pg] as usize) * cmp_pt + rw;
                    kv_rows.push(decode_528b_row_cpu(&cmp_host, phys_slot, cmp_pt));
                }
            }
            for &h in &[0usize, 15, 16, 31] {
                let q_base = (t * local_heads + h) * head_dim;
                let mut scores = Vec::with_capacity(kv_rows.len());
                let mut m = sink_h[h];
                for kv in &kv_rows {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_h[q_base + d].to_f32() * kv[d];
                    }
                    let sc = dot * bmm1_scale;
                    if sc > m {
                        m = sc;
                    }
                    scores.push(sc);
                }
                let mut denom = (sink_h[h] - m).exp();
                let mut acc = vec![0.0f32; head_dim];
                for (sc, kv) in scores.iter().zip(kv_rows.iter()) {
                    let w = (sc - m).exp();
                    denom += w;
                    for d in 0..head_dim {
                        acc[d] += w * kv[d];
                    }
                }
                let mut max_abs = 0.0f32;
                for d in 0..head_dim {
                    let got = gpu_out[q_base + d].to_f32();
                    let exp = acc[d] / denom;
                    assert!(got.is_finite(), "t={t} h={h} d={d} non-finite");
                    max_abs = max_abs.max((got - exp).abs());
                }
                assert!(
                    max_abs < 0.025,
                    "bar.sync 32h parity t={t} h={h}: max_abs={max_abs:.5} >= 0.025"
                );
            }
        }

        // Verify non-32-aligned `local_heads = 24` and fused `inv_rope` + CUDA Graph 2x replay.
        let p24 = SparseMlaParams {
            local_heads: 24,
            ..params
        };
        kernels.sparse_mla_forward(stream.0, &p24).unwrap();
        stream.sync();
        let out24 = d_out.download::<u16>(rows * 24 * head_dim);
        assert!(out24.iter().all(|&b| bf16::from_bits(b).to_f32().is_finite()));

        kernels
            .sparse_mla_forward_with_inv_rope(
                stream.0,
                &params,
                d_out.ptr,
                d_pos.ptr,
                local_groups,
                heads_per_group,
                2,
                true,
            )
            .unwrap();
        stream.sync();
        let ref_rot = d_out.download::<u16>(rows * local_heads * head_dim);

        ffi::cuda_check(
            unsafe { ffi::dsv4_attn_stream_begin_capture(stream.0 .0) },
            "w5p1_barsync_graph_begin",
        )
        .unwrap();
        kernels
            .sparse_mla_forward_with_inv_rope(
                stream.0,
                &params,
                d_out.ptr,
                d_pos.ptr,
                local_groups,
                heads_per_group,
                2,
                true,
            )
            .unwrap();
        let mut g_exec = 0u64;
        ffi::cuda_check(
            unsafe { ffi::dsv4_attn_stream_end_capture_instantiate(stream.0 .0, &mut g_exec) },
            "w5p1_barsync_graph_end",
        )
        .unwrap();
        for rep in 0..2 {
            ffi::cuda_check(
                unsafe {
                    ffi::dsv4_attn_memset_async(
                        d_out.ptr.0,
                        0xA5,
                        rows * local_heads * head_dim * 2,
                        stream.0 .0,
                    )
                },
                "w5p1_barsync_clear",
            )
            .unwrap();
            ffi::cuda_check(
                unsafe { ffi::dsv4_attn_graph_launch(g_exec, stream.0 .0) },
                "w5p1_barsync_graph_launch",
            )
            .unwrap();
            stream.sync();
            assert_eq!(
                d_out.download::<u16>(rows * local_heads * head_dim),
                ref_rot,
                "bar.sync CUDA graph replay {rep} must be 0-ULP bit-exact"
            );
        }
        ffi::cuda_check(
            unsafe { ffi::dsv4_attn_graph_destroy(g_exec) },
            "w5p1_barsync_graph_destroy",
        )
        .unwrap();

        // Part B: Opt-in Cold-L2 Microbench (`DSV4_W5P1_BENCH=1`, 64 MiB L2 flush).
        if std::env::var("DSV4_W5P1_BENCH").ok().as_deref() != Some("1") {
            return;
        }

        struct BenchEvent(u64);
        impl BenchEvent {
            fn new() -> Self {
                let mut raw = 0u64;
                ffi::cuda_check(
                    unsafe { ffi::dsv4_attn_event_create_timed(&mut raw) },
                    "w5p1_ev_create",
                )
                .unwrap();
                Self(raw)
            }
            fn record(&self, s: CudaStream) {
                ffi::cuda_check(
                    unsafe { ffi::dsv4_attn_event_record(self.0, s.0) },
                    "w5p1_ev_record",
                )
                .unwrap();
            }
            fn sync(&self) {
                ffi::cuda_check(unsafe { ffi::dsv4_attn_event_sync(self.0) }, "w5p1_ev_sync")
                    .unwrap();
            }
            fn elapsed_ms(a: &Self, b: &Self) -> f32 {
                let mut ms = 0.0f32;
                ffi::cuda_check(
                    unsafe { ffi::dsv4_attn_event_elapsed_ms(a.0, b.0, &mut ms) },
                    "w5p1_ev_elapsed",
                )
                .unwrap();
                ms
            }
        }
        impl Drop for BenchEvent {
            fn drop(&mut self) {
                unsafe {
                    let _ = ffi::dsv4_attn_event_destroy(self.0);
                }
            }
        }

        let l2_flush_bytes = 64usize * 1024 * 1024;
        let d_l2_flush = DevBuf::new(l2_flush_bytes);
        let ev_start = BenchEvent::new();
        let ev_stop = BenchEvent::new();

        let max_rows = 4096usize;
        let max_kv = 16_384usize;
        let max_swa_pages = max_kv / SWA_PAGE_TOKENS;
        let max_cmp_pages_cr4 = (max_kv / 4) / cmp_pt;
        let max_topk = 2048usize;
        let d_swa_big = DevBuf::new(max_swa_pages * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
        let d_cmp_big = DevBuf::new(max_cmp_pages_cr4 * cmp_pt * SWA_KV_BYTES_PER_TOKEN);
        d_swa_big.upload(&make_528b_cache(max_swa_pages, SWA_PAGE_TOKENS, 313));
        d_cmp_big.upload(&make_528b_cache(max_cmp_pages_cr4, cmp_pt, 419));

        let d_q_big = DevBuf::new(max_rows * local_heads * head_dim * 2);
        let d_out_big = DevBuf::new(max_rows * local_heads * head_dim * 2);
        let d_pos_big = DevBuf::new(max_rows * 8);
        let d_t2r_big = DevBuf::new(max_rows * 4);
        let d_bt_big = DevBuf::new(max_swa_pages.max(max_cmp_pages_cr4) * 4);
        let d_swa_idx_big = DevBuf::new(max_rows * swa_stride * 4);
        let d_swa_lens_big = DevBuf::new(max_rows * 4);
        let d_cmp_idx_big = DevBuf::new(max_rows * max_topk * 4);

        let q_big_h: Vec<bf16> = (0..max_rows * local_heads * head_dim)
            .map(|i| bf16::from_f32((((i * 29 + (i >> 5)) % 73) as f32 - 36.0) * 0.02))
            .collect();
        d_q_big.upload(&q_big_h);
        d_t2r_big.upload(&vec![0i32; max_rows]);

        println!();
        println!("=== W5-P1 BarSync(4w) Sparse MLA Prefill Cold-L2 Microbench (64 MiB L2 flush, 32h) ===");
        println!("{:<30} {:>10} {:>10}", "shape", "p50_us/L", "40L_ms");
        let shapes: &[(&str, usize, usize, usize, bool, usize)] = &[
            ("r2048_kv2048_cr4_sep_tk512", 2048, 2048, 4, false, 512),
            ("r2048_kv2048_cr1_same_tk512", 2048, 2048, 1, true, 512),
            ("r2048_kv2048_cr1_same_tk2048", 2048, 2048, 1, true, 2048),
            ("r4096_kv4096_cr4_sep_tk512", 4096, 4096, 4, false, 512),
            ("r4096_kv4096_cr1_same_tk512", 4096, 4096, 1, true, 512),
            ("r4096_kv12288_cr1_same_tk512", 4096, 12_288, 1, true, 512),
            ("r4096_kv16384_cr1_same_tk512", 4096, 16_384, 1, true, 512),
        ];
        for &(name, r, kv_len, cr, same_cache, topk) in shapes {
            let chunk_start = kv_len - r;
            let pos_big_h: Vec<i64> = (0..r).map(|t| (chunk_start + t) as i64).collect();
            let c_pt = if cr > 1 { cmp_pt } else { SWA_PAGE_TOKENS };
            let c_pages = ((kv_len / cr) + c_pt - 1) / c_pt;
            let bt_big_h: Vec<i32> = (0..c_pages).map(|pg| (c_pages - 1 - pg) as i32).collect();
            let mut s_idx = vec![-1i32; r * swa_stride];
            let mut s_lens = vec![0i32; r];
            let mut c_idx = vec![-1i32; r * topk];
            for t in 0..r {
                let abs_pos = chunk_start + t;
                let s0 = abs_pos.saturating_sub(swa_stride - 1);
                let slen = abs_pos - s0 + 1;
                s_lens[t] = slen as i32;
                for j in 0..slen {
                    s_idx[t * swa_stride + j] = (s0 + j) as i32;
                }
                let vis = (abs_pos + 1) / cr;
                let clen = vis.min(topk);
                let stride = (vis / clen.max(1)).max(1);
                for j in 0..clen {
                    c_idx[t * topk + j] = ((j * stride + (t % stride)) % vis) as i32;
                }
            }
            stream.sync();
            d_pos_big.upload(&pos_big_h);
            d_bt_big.upload(&bt_big_h);
            d_swa_idx_big.upload(&s_idx);
            d_swa_lens_big.upload(&s_lens);
            d_cmp_idx_big.upload(&c_idx);

            let bp = SparseMlaParams {
                q: d_q_big.ptr,
                swa_kv_cache: d_swa_big.ptr,
                swa_indices: d_swa_idx_big.ptr,
                swa_lens: d_swa_lens_big.ptr,
                swa_stride,
                swa_page_tokens: SWA_PAGE_TOKENS,
                swa_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
                cmp_kv_cache: if same_cache { d_swa_big.ptr } else { d_cmp_big.ptr },
                cmp_indices: d_cmp_idx_big.ptr,
                cmp_block_table: d_bt_big.ptr,
                token_to_req: d_t2r_big.ptr,
                cmp_stride: topk,
                cmp_bt_stride: c_pages,
                cmp_page_tokens: c_pt,
                cmp_page_stride_bytes: c_pt * SWA_KV_BYTES_PER_TOKEN,
                cmp_indices_are_global: false,
                attn_sink: d_sink.ptr,
                out_o: d_out_big.ptr,
                num_tokens: r,
                local_heads,
                num_splits: 1,
                bmm1_scale,
            };

            ffi::cuda_check(
                unsafe { ffi::dsv4_attn_stream_begin_capture(stream.0 .0) },
                "w5p1_bench_begin",
            )
            .unwrap();
            kernels
                .sparse_mla_forward_with_inv_rope(
                    stream.0,
                    &bp,
                    d_out_big.ptr,
                    d_pos_big.ptr,
                    local_groups,
                    heads_per_group,
                    cr,
                    true,
                )
                .unwrap();
            let mut bg = 0u64;
            ffi::cuda_check(
                unsafe { ffi::dsv4_attn_stream_end_capture_instantiate(stream.0 .0, &mut bg) },
                "w5p1_bench_end",
            )
            .unwrap();

            let mut samples_us = Vec::with_capacity(11);
            for it in 0..14usize {
                ffi::cuda_check(
                    unsafe {
                        ffi::dsv4_attn_memset_async(
                            d_l2_flush.ptr.0,
                            (it & 0xFF) as std::ffi::c_int,
                            l2_flush_bytes,
                            stream.0 .0,
                        )
                    },
                    "w5p1_bench_l2_flush",
                )
                .unwrap();
                ev_start.record(stream.0);
                ffi::cuda_check(
                    unsafe { ffi::dsv4_attn_graph_launch(bg, stream.0 .0) },
                    "w5p1_bench_launch",
                )
                .unwrap();
                ev_stop.record(stream.0);
                ev_stop.sync();
                if it >= 3 {
                    samples_us.push(BenchEvent::elapsed_ms(&ev_start, &ev_stop) * 1000.0);
                }
            }
            ffi::cuda_check(unsafe { ffi::dsv4_attn_graph_destroy(bg) }, "w5p1_bench_destroy")
                .unwrap();
            samples_us.sort_by(|a, b| a.total_cmp(b));
            let p50 = samples_us[samples_us.len() / 2];
            println!("{:<30} {:>10.1} {:>10.2}", name, p50, p50 * 40.0 / 1000.0);
        }
    }

    #[test]
    fn gpu_v4_weightless_q_rmsnorm() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            eprintln!("skipping gpu_v4_weightless_q_rmsnorm (no CUDA device)");
            return;
        }
        let cfg = test_workspace_cfg(64, 256);
        let kernels = CudaAttentionKernels::new(cfg.clone()).unwrap();
        let stream = OwnedStream::new();

        let num_tokens = 3usize;
        let local_heads = 64usize;
        let q_elems = num_tokens * local_heads * 512;
        let q_host: Vec<bf16> = (0..q_elems)
            .map(|i| bf16::from_f32(((i % 97) as f32 - 48.0) * 0.03125))
            .collect();
        let kv_host: Vec<bf16> = (0..num_tokens * 512)
            .map(|i| bf16::from_f32(((i % 43) as f32 - 21.0) * 0.05))
            .collect();
        let pos_host = vec![0i64, 5, 17];
        let slot_host = vec![0i64, 1, 2];

        let d_q = DevBuf::new(q_elems * 2);
        let d_kv = DevBuf::new(num_tokens * 512 * 2);
        let d_pos = DevBuf::new(num_tokens * 8);
        let d_slots = DevBuf::new(num_tokens * 8);
        let d_cache = DevBuf::new(cfg.kv_page_stride_bytes);
        d_q.upload(&q_host);
        d_kv.upload(&kv_host);
        d_pos.upload(&pos_host);
        d_slots.upload(&slot_host);

        let meta = StepAttnMetadata {
            num_tokens,
            num_reqs: 1,
            is_causal: true,
            cu_seqlens_q: DevicePtr::NULL,
            seq_lens: DevicePtr::NULL,
            block_tables: DevicePtr::NULL,
            slot_mapping: d_slots.ptr,
            candidate_blocks: DevicePtr::NULL,
        };

        let eps = 1e-6f32;
        kernels
            .rope_and_quant_swa_kv_with_q_norm(
                stream.0,
                d_q.ptr,
                d_kv.ptr,
                d_pos.ptr,
                d_cache.ptr,
                &meta,
                4,
                true,
                eps,
            )
            .unwrap();
        stream.sync();

        let q_gpu = d_q.download::<bf16>(q_elems);
        let freqs = cfg.rope.compress_inv_freqs();

        let mut max_err = 0.0f32;
        for t in 0..num_tokens {
            let pos = pos_host[t] as f64;
            for h in 0..local_heads {
                let base = (t * local_heads + h) * 512;
                let mut sum_sq = 0.0f32;
                for d in 0..512 {
                    let x = q_host[base + d].to_f32();
                    sum_sq += x * x;
                }
                let rrms = 1.0f32 / (sum_sq / 512.0 + eps).sqrt();
                for d in 0..448 {
                    let expected = q_host[base + d].to_f32() * rrms;
                    max_err = max_err.max((q_gpu[base + d].to_f32() - expected).abs());
                }
                for p in 0..32 {
                    let theta = pos * freqs[p];
                    let c = theta.cos() as f32;
                    let s_val = theta.sin() as f32;
                    let x0 = q_host[base + 448 + 2 * p].to_f32() * rrms;
                    let x1 = q_host[base + 448 + 2 * p + 1].to_f32() * rrms;
                    let e0 = x0 * c - x1 * s_val;
                    let e1 = x1 * c + x0 * s_val;
                    max_err = max_err.max((q_gpu[base + 448 + 2 * p].to_f32() - e0).abs());
                    max_err = max_err.max((q_gpu[base + 448 + 2 * p + 1].to_f32() - e1).abs());
                }
            }
        }
        assert!(max_err < 2e-2, "weightless Q RMSNorm max_err={max_err}");
    }

    #[test]
    fn gpu_v4_c4_overlap_ape_512_and_128_compressor() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            eprintln!("skipping gpu_v4_c4_overlap_ape_512_and_128_compressor (no CUDA device)");
            return;
        }
        let cfg = test_workspace_cfg(32, 256);
        let kernels = CudaAttentionKernels::new(cfg.clone()).unwrap();
        let stream = OwnedStream::new();

        let num_tokens = 8usize;
        let cr = 4usize;
        let coff = 2usize;
        let ring_cap = 8usize;
        let pos_host: Vec<i64> = (0..num_tokens as i64).collect();
        let t2r_host = vec![0i32; num_tokens];
        let state_slots: Vec<i64> = (0..num_tokens as i64).collect();
        let kv_slots: Vec<i64> = pos_host
            .iter()
            .map(|&p| if (p + 1) % cr as i64 == 0 { p / cr as i64 } else { -1 })
            .collect();

        for &head_dim in &[512usize, 128usize] {
            let kv_host: Vec<bf16> = (0..num_tokens * coff * head_dim)
                .map(|i| bf16::from_f32(((i % 53) as f32 - 26.0) * 0.04))
                .collect();
            let gate_host: Vec<bf16> = (0..num_tokens * coff * head_dim)
                .map(|i| bf16::from_f32(((i % 37) as f32 - 18.0) * 0.08))
                .collect();
            let ape_host: Vec<f32> = (0..cr * coff * head_dim)
                .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
                .collect();
            let norm_w: Vec<bf16> = (0..head_dim)
                .map(|i| bf16::from_f32(1.0 + (i % 11) as f32 * 0.02))
                .collect();

            let d_kv = DevBuf::new(kv_host.len() * 2);
            let d_gate = DevBuf::new(gate_host.len() * 2);
            let d_ape = DevBuf::new(ape_host.len() * 4);
            let d_pos = DevBuf::new(num_tokens * 8);
            let d_t2r = DevBuf::new(num_tokens * 4);
            let d_st_slots = DevBuf::new(num_tokens * 8);
            let d_kv_slots = DevBuf::new(num_tokens * 8);
            let d_ring = DevBuf::new(ring_cap * 2 * coff * head_dim * 4);
            let d_w = DevBuf::new(head_dim * 2);
            let page_tokens = cfg.page_tokens;
            let page_stride_bytes = if head_dim == 512 {
                page_tokens * SWA_KV_BYTES_PER_TOKEN
            } else {
                page_tokens * INDEXER_K_BYTES_PER_ROW
            };
            let d_cache = DevBuf::new(page_stride_bytes);

            d_kv.upload(&kv_host);
            d_gate.upload(&gate_host);
            d_ape.upload(&ape_host);
            d_pos.upload(&pos_host);
            d_t2r.upload(&t2r_host);
            d_st_slots.upload(&state_slots);
            d_kv_slots.upload(&kv_slots);
            d_w.upload(&norm_w);

            let p = V4CompressorStepParams {
                kv_latent: d_kv.ptr,
                gate_logits: d_gate.ptr,
                ape: d_ape.ptr,
                positions: d_pos.ptr,
                token_to_req: d_t2r.ptr,
                state_slot_mapping: d_st_slots.ptr,
                kv_slot_mapping: d_kv_slots.ptr,
                state_ring: d_ring.ptr,
                rms_norm_weight: d_w.ptr,
                out_pre_rope_latent: DevicePtr::NULL,
                compressed_kv_cache: d_cache.ptr,
                num_tokens,
                compress_ratio: cr,
                head_dim,
                coff,
                ring_capacity: ring_cap,
                input_is_bf16: true,
                weight_is_bf16: true,
                page_tokens,
                page_stride_bytes,
            };
            kernels.compress_kv_step_v4(stream.0, &p).unwrap();
            stream.sync();

            let cache_bytes = d_cache.download::<u8>(page_stride_bytes);
            let freqs = cfg.rope.compress_inv_freqs();

            for &boundary_pos in &[3usize, 7usize] {
                let cslot = boundary_pos / cr;
                let mut pooled = vec![0.0f32; head_dim];
                for d in 0..head_dim {
                    let mut scores = Vec::new();
                    let mut vals = Vec::new();
                    let start = boundary_pos as i64 - (cr * coff) as i64 + 1;
                    for j in 0..(cr * coff) {
                        let pp = start + j as i64;
                        if pp < 0 {
                            continue;
                        }
                        let ppu = pp as usize;
                        let head_off = if j >= cr { head_dim } else { 0 };
                        let g = gate_host[ppu * coff * head_dim + head_off + d].to_f32()
                            + ape_host[(ppu % cr) * coff * head_dim + head_off + d];
                        scores.push(g);
                        vals.push(kv_host[ppu * coff * head_dim + head_off + d].to_f32());
                    }
                    let max_g = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sw = 0.0f32;
                    let mut acc = 0.0f32;
                    for (g, v) in scores.iter().zip(vals.iter()) {
                        let w = (g - max_g).exp();
                        sw += w;
                        acc += w * v;
                    }
                    pooled[d] = acc / sw;
                }
                let sum_sq: f32 = pooled.iter().map(|x| x * x).sum();
                let rrms = 1.0f32 / (sum_sq / head_dim as f32 + cfg.rms_norm_eps).sqrt();
                let mut normed: Vec<f32> = (0..head_dim)
                    .map(|d| pooled[d] * rrms * norm_w[d].to_f32())
                    .collect();
                let cpos = ((boundary_pos / cr) * cr) as f64;
                let nope_dim = head_dim - 64;
                for pr in 0..32 {
                    let theta = cpos * freqs[pr];
                    let c = theta.cos() as f32;
                    let s_val = theta.sin() as f32;
                    let x0 = normed[nope_dim + 2 * pr];
                    let x1 = normed[nope_dim + 2 * pr + 1];
                    normed[nope_dim + 2 * pr] = x0 * c - x1 * s_val;
                    normed[nope_dim + 2 * pr + 1] = x1 * c + x0 * s_val;
                }

                let mut max_err = 0.0f32;
                if head_dim == 512 {
                    let scale_off = page_tokens * 512 + cslot * 16;
                    for d in 0..512 {
                        let q_b = cache_bytes[cslot * 512 + d];
                        let sc = ue8m0_to_f32_cpu(cache_bytes[scale_off + (d >> 5)]);
                        let got = fp8_e4m3_to_f32_cpu(q_b) * sc;
                        max_err = max_err.max((got - normed[d]).abs());
                    }
                    assert!(max_err < 0.25, "C4 512-dim cslot={cslot} max_err={max_err}");
                } else {
                    let scale_bytes = &cache_bytes[page_tokens * 128 + cslot * 4..][..4];
                    let sc = f32::from_le_bytes(scale_bytes.try_into().unwrap());
                    for d in 0..128 {
                        let got = fp8_e4m3_to_f32_cpu(cache_bytes[cslot * 128 + d]) * sc;
                        max_err = max_err.max((got - normed[d]).abs());
                    }
                    assert!(max_err < 0.2, "C4 128-dim cslot={cslot} max_err={max_err}");
                }
            }
        }
    }

    #[test]
    fn gpu_v4_c128_compressor() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            eprintln!("skipping gpu_v4_c128_compressor (no CUDA device)");
            return;
        }
        let cfg = test_workspace_cfg(32, 256);
        let kernels = CudaAttentionKernels::new(cfg.clone()).unwrap();
        let stream = OwnedStream::new();

        let num_tokens = 128usize;
        let cr = 128usize;
        let coff = 1usize;
        let ring_cap = 128usize;
        let head_dim = 512usize;
        let pos_host: Vec<i64> = (0..num_tokens as i64).collect();
        let t2r_host = vec![0i32; num_tokens];
        let state_slots: Vec<i64> = (0..num_tokens as i64).collect();
        let kv_slots: Vec<i64> = pos_host
            .iter()
            .map(|&p| if p == 127 { 0 } else { -1 })
            .collect();

        let kv_host: Vec<bf16> = (0..num_tokens * head_dim)
            .map(|i| bf16::from_f32(((i % 71) as f32 - 35.0) * 0.03))
            .collect();
        let gate_host: Vec<bf16> = (0..num_tokens * head_dim)
            .map(|i| bf16::from_f32(((i % 41) as f32 - 20.0) * 0.06))
            .collect();
        let norm_w: Vec<bf16> = vec![bf16::from_f32(1.0); head_dim];

        let d_kv = DevBuf::new(kv_host.len() * 2);
        let d_gate = DevBuf::new(gate_host.len() * 2);
        let d_pos = DevBuf::new(num_tokens * 8);
        let d_t2r = DevBuf::new(num_tokens * 4);
        let d_st_slots = DevBuf::new(num_tokens * 8);
        let d_kv_slots = DevBuf::new(num_tokens * 8);
        let d_ring = DevBuf::new(ring_cap * 2 * head_dim * 4);
        let d_w = DevBuf::new(head_dim * 2);
        let page_tokens = cfg.page_tokens;
        let page_stride_bytes = page_tokens * SWA_KV_BYTES_PER_TOKEN;
        let d_cache = DevBuf::new(page_stride_bytes);

        d_kv.upload(&kv_host);
        d_gate.upload(&gate_host);
        d_pos.upload(&pos_host);
        d_t2r.upload(&t2r_host);
        d_st_slots.upload(&state_slots);
        d_kv_slots.upload(&kv_slots);
        d_w.upload(&norm_w);

        let p = V4CompressorStepParams {
            kv_latent: d_kv.ptr,
            gate_logits: d_gate.ptr,
            ape: DevicePtr::NULL,
            positions: d_pos.ptr,
            token_to_req: d_t2r.ptr,
            state_slot_mapping: d_st_slots.ptr,
            kv_slot_mapping: d_kv_slots.ptr,
            state_ring: d_ring.ptr,
            rms_norm_weight: d_w.ptr,
            out_pre_rope_latent: DevicePtr::NULL,
            compressed_kv_cache: d_cache.ptr,
            num_tokens,
            compress_ratio: cr,
            head_dim,
            coff,
            ring_capacity: ring_cap,
            input_is_bf16: true,
            weight_is_bf16: true,
            page_tokens,
            page_stride_bytes,
        };
        kernels.compress_kv_step_v4(stream.0, &p).unwrap();
        stream.sync();

        let cache_bytes = d_cache.download::<u8>(page_stride_bytes);
        let mut pooled = vec![0.0f32; head_dim];
        for d in 0..head_dim {
            let max_g = (0..128)
                .map(|j| gate_host[j * head_dim + d].to_f32())
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sw = 0.0f32;
            let mut acc = 0.0f32;
            for j in 0..128 {
                let w = (gate_host[j * head_dim + d].to_f32() - max_g).exp();
                sw += w;
                acc += w * kv_host[j * head_dim + d].to_f32();
            }
            pooled[d] = acc / sw;
        }
        let sum_sq: f32 = pooled.iter().map(|x| x * x).sum();
        let rrms = 1.0f32 / (sum_sq / head_dim as f32 + cfg.rms_norm_eps).sqrt();
        // compressed_pos = 0 -> RoPE is identity.
        let mut max_err = 0.0f32;
        for d in 0..head_dim {
            let expected = pooled[d] * rrms;
            let sc = ue8m0_to_f32_cpu(cache_bytes[page_tokens * 512 + (d >> 5)]);
            let got = fp8_e4m3_to_f32_cpu(cache_bytes[d]) * sc;
            max_err = max_err.max((got - expected).abs());
        }
        assert!(max_err < 0.25, "C128 compressor max_err={max_err}");
    }

    #[test]
    fn gpu_v4_64head_sparse_indexer() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            eprintln!("skipping gpu_v4_64head_sparse_indexer (no CUDA device)");
            return;
        }
        let mut cfg = test_workspace_cfg(64, 512);
        cfg.indexer_n_heads = 64;
        cfg.validate().unwrap();
        let kernels = CudaAttentionKernels::new(cfg.clone()).unwrap();
        let stream = OwnedStream::new();

        let n_heads = 64usize;
        let num_tokens = 64usize;
        let num_keys = 128usize;
        let topk = 16usize;
        let cr = 2usize;

        let q_raw: Vec<bf16> = (0..num_tokens * n_heads * 128)
            .map(|i| bf16::from_f32(((i % 29) as f32 - 14.0) * 0.05))
            .collect();
        let w_in: Vec<bf16> = (0..num_tokens * n_heads)
            .map(|i| bf16::from_f32(0.5 + (i % 7) as f32 * 0.1))
            .collect();
        let pos_q: Vec<i64> = (0..num_tokens as i64).map(|i| i * 2 + 128).collect();

        let k_pre: Vec<bf16> = (0..num_keys * 128)
            .map(|i| bf16::from_f32(((i % 31) as f32 - 15.0) * 0.05))
            .collect();
        let k_pos: Vec<i64> = (0..num_keys as i64).map(|i| i * 2 + 1).collect();
        let k_slots: Vec<i64> = (0..num_keys as i64).collect();
        let k_w: Vec<bf16> = vec![bf16::from_f32(1.0); 128];

        let d_q_raw = DevBuf::new(q_raw.len() * 2);
        let d_w_in = DevBuf::new(w_in.len() * 2);
        let d_pos_q = DevBuf::new(pos_q.len() * 8);
        let d_q_fp8 = DevBuf::new(num_tokens * n_heads * 128);
        let d_w_out = DevBuf::new(num_tokens * n_heads * 4);
        d_q_raw.upload(&q_raw);
        d_w_in.upload(&w_in);
        d_pos_q.upload(&pos_q);

        kernels
            .indexer_q_rope_quant_strided(
                stream.0,
                d_q_raw.ptr,
                d_w_in.ptr,
                d_pos_q.ptr,
                d_q_fp8.ptr,
                d_w_out.ptr,
                num_tokens,
                n_heads,
                n_heads,
                cr,
                true,
                n_heads,
                0,
                false,
            )
            .unwrap();

        let num_pages = (num_keys + cfg.indexer_page_tokens - 1) / cfg.indexer_page_tokens;
        let d_k_pre = DevBuf::new(k_pre.len() * 2);
        let d_k_w = DevBuf::new(128 * 2);
        let d_k_pos = DevBuf::new(k_pos.len() * 8);
        let d_k_slots = DevBuf::new(k_slots.len() * 8);
        let d_k_cache = DevBuf::new(num_pages * cfg.indexer_page_stride_bytes);
        d_k_pre.upload(&k_pre);
        d_k_w.upload(&k_w);
        d_k_pos.upload(&k_pos);
        d_k_slots.upload(&k_slots);

        kernels
            .indexer_k_norm_rope_store(
                stream.0,
                d_k_pre.ptr,
                d_k_w.ptr,
                d_k_pos.ptr,
                d_k_slots.ptr,
                d_k_cache.ptr,
                num_keys,
                cr,
                true,
                true,
                cfg.indexer_page_tokens,
                cfg.indexer_page_stride_bytes,
            )
            .unwrap();

        let d_cu = DevBuf::new(2 * 4);
        let d_seq = DevBuf::new(4);
        let d_bt = DevBuf::new(num_pages * 4);
        let d_slots = DevBuf::new(num_tokens * 8);
        let d_topk = DevBuf::new(num_tokens * topk * 4);
        d_cu.upload(&[0i32, num_tokens as i32]);
        d_seq.upload(&[(num_keys * cr) as i32]);
        d_bt.upload(&(0..num_pages as i32).collect::<Vec<_>>());
        d_slots.upload(&(0..num_tokens as i64).map(|i| i * 2 + 128).collect::<Vec<_>>());

        let idx_p = IndexerStepParams {
            index_q_fp8: d_q_fp8.ptr,
            index_weights: d_w_out.ptr,
            index_k_cache: d_k_cache.ptr,
            out_topk_indices: d_topk.ptr,
            candidate_blocks: DevicePtr::NULL,
            cu_seqlens_q: d_cu.ptr,
            seq_lens: d_seq.ptr,
            block_tables: d_bt.ptr,
            slot_mapping: d_slots.ptr,
            num_tokens,
            num_reqs: 1,
            is_causal: true,
            compress_ratio: cr,
            max_seq_len: num_keys * cr,
            is_candidate_source: false,
            topk,
            block_table_stride: num_pages,
            k_page_tokens: cfg.indexer_page_tokens,
            k_page_stride_bytes: cfg.indexer_page_stride_bytes,
        };
        kernels.sparse_indexer_topk_full(stream.0, &idx_p).unwrap();
        stream.sync();

        let got_topk = d_topk.download::<i32>(num_tokens * topk);
        let q_fp8_host = d_q_fp8.download::<u8>(num_tokens * n_heads * 128);
        let w_host = d_w_out.download::<f32>(num_tokens * n_heads);
        let k_cache_host = d_k_cache.download::<u8>(num_pages * cfg.indexer_page_stride_bytes);

        // Verify token 0 top-k against CPU FP8 MQA ReLU logits over 0..vis_len0.
        let vis_len0 = (num_keys * cr - num_tokens + 1) / cr;
        let mut cpu_scores: Vec<(f32, i32)> = (0..vis_len0)
            .map(|s| {
                let pg = s / cfg.indexer_page_tokens;
                let rw = s % cfg.indexer_page_tokens;
                let pbase = pg * cfg.indexer_page_stride_bytes;
                let k_sc = f32::from_le_bytes(
                    k_cache_host[pbase + cfg.indexer_page_tokens * 128 + rw * 4..][..4]
                        .try_into()
                        .unwrap(),
                );
                let mut total = 0.0f32;
                for h in 0..n_heads {
                    let mut dot = 0.0f32;
                    for d in 0..128 {
                        let qv = fp8_e4m3_to_f32_cpu(q_fp8_host[h * 128 + d]);
                        let kv = fp8_e4m3_to_f32_cpu(k_cache_host[pbase + rw * 128 + d]);
                        dot += qv * kv;
                    }
                    total += w_host[h] * (dot * k_sc).max(0.0);
                }
                (total, s as i32)
            })
            .collect();
        cpu_scores.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let expected_set: BTreeSet<i32> = cpu_scores.iter().take(topk).map(|x| x.1).collect();
        let got_set: BTreeSet<i32> = got_topk[..topk].iter().copied().collect();
        assert_eq!(got_set, expected_set, "64-head indexer top-k mismatch");
    }

    #[test]
    fn gpu_v4_dense_c128_mla_64heads() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            eprintln!("skipping gpu_v4_dense_c128_mla_64heads (no CUDA device)");
            return;
        }
        let cfg = test_workspace_cfg(64, 512);
        let kernels = CudaAttentionKernels::new(cfg.clone()).unwrap();
        let stream = OwnedStream::new();

        let local_heads = 64usize;
        let cmp_len = 24usize;
        let page_tokens = cfg.page_tokens;
        let num_pages = 1usize;

        let cmp_kv_f32: Vec<bf16> = (0..cmp_len * 512)
            .map(|i| bf16::from_f32(((i % 41) as f32 - 20.0) * 0.04))
            .collect();
        let pos_cmp: Vec<i64> = vec![0i64; cmp_len];
        let slots_cmp: Vec<i64> = (0..cmp_len as i64).collect();
        let d_kv_in = DevBuf::new(cmp_kv_f32.len() * 2);
        let d_pos_cmp = DevBuf::new(pos_cmp.len() * 8);
        let d_slots_cmp = DevBuf::new(slots_cmp.len() * 8);
        let d_cmp_cache = DevBuf::new(num_pages * cfg.kv_page_stride_bytes);
        d_kv_in.upload(&cmp_kv_f32);
        d_pos_cmp.upload(&pos_cmp);
        d_slots_cmp.upload(&slots_cmp);

        let cmp_meta = StepAttnMetadata {
            num_tokens: cmp_len,
            num_reqs: 1,
            is_causal: false,
            cu_seqlens_q: DevicePtr::NULL,
            seq_lens: DevicePtr::NULL,
            block_tables: DevicePtr::NULL,
            slot_mapping: d_slots_cmp.ptr,
            candidate_blocks: DevicePtr::NULL,
        };
        kernels
            .rope_and_quant_swa_kv(
                stream.0,
                DevicePtr::NULL,
                d_kv_in.ptr,
                d_pos_cmp.ptr,
                d_cmp_cache.ptr,
                &cmp_meta,
                1,
            )
            .unwrap();
        stream.sync();

        let d_deq = DevBuf::new(cmp_len * 512 * 4);
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_attn_dequant_528b_kv_rows(
                    d_cmp_cache.ptr.0,
                    d_slots_cmp.ptr.0,
                    d_deq.ptr.0,
                    cmp_len as i32,
                    page_tokens as i32,
                    cfg.kv_page_stride_bytes as i64,
                    stream.0 .0,
                )
            },
            "dequant_cmp",
        )
        .unwrap();
        stream.sync();
        let cmp_deq = d_deq.download::<f32>(cmp_len * 512);

        for &num_tokens in &[4usize, 32usize] {
            let q_host: Vec<bf16> = (0..num_tokens * local_heads * 512)
                .map(|i| bf16::from_f32(((i % 37) as f32 - 18.0) * 0.05))
                .collect();
            let sink_host: Vec<f32> = (0..local_heads).map(|h| -1.0 + h as f32 * 0.02).collect();
            let dense_lens = vec![cmp_len as i32; num_tokens];
            let bt = vec![0i32];
            let t2r = vec![0i32; num_tokens];
            let swa_lens = vec![0i32; num_tokens];

            let d_q = DevBuf::new(q_host.len() * 2);
            let d_sink = DevBuf::new(sink_host.len() * 4);
            let d_dlens = DevBuf::new(dense_lens.len() * 4);
            let d_bt = DevBuf::new(4);
            let d_t2r = DevBuf::new(t2r.len() * 4);
            let d_swa_lens = DevBuf::new(swa_lens.len() * 4);
            let d_swa_idx = DevBuf::new(num_tokens * 4);
            let d_swa_cache = DevBuf::new(cfg.kv_page_stride_bytes);
            let d_out = DevBuf::new(num_tokens * local_heads * 512 * 2);
            d_q.upload(&q_host);
            d_sink.upload(&sink_host);
            d_dlens.upload(&dense_lens);
            d_bt.upload(&bt);
            d_t2r.upload(&t2r);
            d_swa_lens.upload(&swa_lens);

            let bmm1_scale = (512.0f32).powf(-0.5);
            let p = SparseMlaParams {
                q: d_q.ptr,
                swa_kv_cache: d_swa_cache.ptr,
                swa_indices: d_swa_idx.ptr,
                swa_lens: d_swa_lens.ptr,
                swa_stride: 1,
                swa_page_tokens: page_tokens,
                swa_page_stride_bytes: cfg.kv_page_stride_bytes,
                cmp_kv_cache: d_cmp_cache.ptr,
                cmp_indices: DevicePtr::NULL,
                cmp_block_table: d_bt.ptr,
                token_to_req: d_t2r.ptr,
                cmp_stride: 0,
                cmp_bt_stride: 1,
                cmp_page_tokens: page_tokens,
                cmp_page_stride_bytes: cfg.kv_page_stride_bytes,
                cmp_indices_are_global: false,
                attn_sink: d_sink.ptr,
                out_o: d_out.ptr,
                num_tokens,
                local_heads,
                num_splits: if num_tokens == 4 { 4 } else { 1 },
                bmm1_scale,
            };
            kernels
                .sparse_mla_forward_dense_cmp(stream.0, &p, d_dlens.ptr)
                .unwrap();
            stream.sync();

            let got = d_out.download::<bf16>(num_tokens * local_heads * 512);
            let mut max_err = 0.0f32;
            for h in [0usize, 31, 63] {
                let qh = &q_host[h * 512..(h + 1) * 512];
                let mut scores = vec![0.0f32; cmp_len];
                for j in 0..cmp_len {
                    let mut dot = 0.0f32;
                    for d in 0..512 {
                        dot += qh[d].to_f32() * cmp_deq[j * 512 + d];
                    }
                    scores[j] = dot * bmm1_scale;
                }
                let m = scores
                    .iter()
                    .copied()
                    .fold(sink_host[h], f32::max);
                let mut denom = (sink_host[h] - m).exp();
                let mut w = vec![0.0f32; cmp_len];
                for j in 0..cmp_len {
                    w[j] = (scores[j] - m).exp();
                    denom += w[j];
                }
                for d in 0..512 {
                    let mut acc = 0.0f32;
                    for j in 0..cmp_len {
                        acc += w[j] * cmp_deq[j * 512 + d];
                    }
                    let expected = acc / denom;
                    max_err = max_err.max((got[h * 512 + d].to_f32() - expected).abs());
                }
            }
            assert!(
                max_err < 3e-2,
                "dense C128 MLA (T={num_tokens}, 64h) max_err={max_err}"
            );
        }
    }

    #[test]
    fn gpu_v4_c4_and_c128_subbatch_ring_wrap_parity() {
        if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
            eprintln!("skipping gpu_v4_c4_and_c128_subbatch_ring_wrap_parity (no CUDA device)");
            return;
        }
        let cfg = test_workspace_cfg(64, 4096);
        let kernels = CudaAttentionKernels::new(cfg).unwrap();
        let stream = OwnedStream::new();

        // Test both (cr=4, coff=2, dim=128) and (cr=128, coff=1, dim=512) with num_tokens=300 > ring_cap=256.
        for &(cr, coff, dim) in &[(4usize, 2usize, 128usize), (128usize, 1usize, 512usize)] {
            let num_tokens = 300usize;
            let page_tokens = SWA_PAGE_TOKENS.div_ceil(cr);
            let row_bytes = if dim == 128 {
                INDEXER_K_BYTES_PER_ROW
            } else {
                SWA_KV_BYTES_PER_TOKEN
            };
            let page_stride_bytes = page_tokens * row_bytes;
            let num_pages = (num_tokens / cr).div_ceil(page_tokens).max(2);

            let kv_host: Vec<f32> = (0..num_tokens * coff * dim)
                .map(|i| det_val(i + cr * 17))
                .collect();
            let gate_host: Vec<f32> = (0..num_tokens * coff * dim)
                .map(|i| det_val(i + 5000 + cr * 31) * 0.5)
                .collect();
            let ape_host: Vec<f32> = (0..cr * coff * dim)
                .map(|i| det_val(i + 9000 + dim) * 0.1)
                .collect();
            let norm_host: Vec<bf16> = (0..dim)
                .map(|i| bf16::from_f32(1.0 + det_val(i + 1234) * 0.1))
                .collect();
            let pos_host: Vec<i64> = (0..num_tokens as i64).collect();
            let t2r_host = vec![0i32; num_tokens];
            let sm_host: Vec<i64> = (0..num_tokens as i64).collect();
            let kv_sm_host: Vec<i64> = (0..num_tokens).map(|p| (p / cr) as i64).collect();

            let d_kv = DevBuf::new(kv_host.len() * 4);
            let d_gate = DevBuf::new(gate_host.len() * 4);
            let d_ape = DevBuf::new(ape_host.len() * 4);
            let d_norm = DevBuf::new(norm_host.len() * 2);
            let d_pos = DevBuf::new(pos_host.len() * 8);
            let d_t2r = DevBuf::new(t2r_host.len() * 4);
            let d_sm = DevBuf::new(sm_host.len() * 8);
            let d_kv_sm = DevBuf::new(kv_sm_host.len() * 8);
            d_kv.upload(&kv_host);
            d_gate.upload(&gate_host);
            d_ape.upload(&ape_host);
            d_norm.upload(&norm_host);
            d_pos.upload(&pos_host);
            d_t2r.upload(&t2r_host);
            d_sm.upload(&sm_host);
            d_kv_sm.upload(&kv_sm_host);

            let run_with_ring = |ring_cap: usize| -> Vec<u8> {
                let d_ring = DevBuf::new(ring_cap * 2 * coff * dim * 4);
                let d_cache = DevBuf::new(num_pages * page_stride_bytes);
                let p = V4CompressorStepParams {
                    kv_latent: d_kv.ptr,
                    gate_logits: d_gate.ptr,
                    ape: d_ape.ptr,
                    positions: d_pos.ptr,
                    token_to_req: d_t2r.ptr,
                    state_slot_mapping: d_sm.ptr,
                    kv_slot_mapping: d_kv_sm.ptr,
                    state_ring: d_ring.ptr,
                    rms_norm_weight: d_norm.ptr,
                    out_pre_rope_latent: DevicePtr::NULL,
                    compressed_kv_cache: d_cache.ptr,
                    num_tokens,
                    compress_ratio: cr,
                    head_dim: dim,
                    coff,
                    ring_capacity: ring_cap,
                    input_is_bf16: false,
                    weight_is_bf16: true,
                    page_tokens,
                    page_stride_bytes,
                };
                kernels.compress_kv_step_v4(stream.0, &p).unwrap();
                stream.sync();
                d_cache.download::<u8>(num_pages * page_stride_bytes)
            };

            let ref_bytes = run_with_ring(1024);
            let sub_bytes = run_with_ring(256);
            assert_eq!(
                sub_bytes, ref_bytes,
                "sub-batched cr={cr} coff={coff} dim={dim} ring_cap=256 must be bit-identical to ring_cap=1024"
            );
        }
    }
}
